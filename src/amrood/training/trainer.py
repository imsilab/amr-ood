"""Trainer supporting ERM, class-balanced, Group DRO, structure-aware, and robust losses."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .early_stopping import EarlyStopping

logger = logging.getLogger(__name__)

# Losses that require model.encode() for intermediate representations
_ENCODE_LOSSES = frozenset({"coral", "drug_mixup", "contrastive_drug"})

# Losses that require scaffold environment IDs in the batch
_ENV_LOSSES = frozenset({"group_dro", "irm", "vrex", "coral"})

# Losses that replace the base supervised loss (instead of adding a regulariser)
_REPLACE_BASE_LOSSES = frozenset({"focal"})

# ALC variants. "alc" = ERM base + eval-time posterior recalibration only.
# "alc_la" additionally applies train-time logit adjustment (per-sample
# log-odds bias of the *train* prior) so the network does not bake in the
# training prevalence; recalibration toward the future prior is applied at eval.
_ALC_LOSSES = frozenset({"alc", "alc_la"})


class Trainer:
    """Train and evaluate an AMR prediction model.

    Supported ``loss.type`` values:

    Baselines:
        ``erm``, ``class_balanced``

    Group-robust:
        ``group_dro``, ``irm``, ``vrex``, ``coral``

    Structure-aware:
        ``edit_aware``, ``graph_laplacian``, ``lipschitz``, ``edit_effect``

    Hard-example / regularisation:
        ``focal``, ``spectral_decoupling``

    Embedding-level:
        ``drug_mixup``, ``contrastive_drug``
    """

    def __init__(self, model: nn.Module, config: dict, device: str = "auto"):
        self.model = model
        self.config = config
        self.device = self._resolve_device(device)
        self.model.to(self.device)

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        self.loss_type: str = config.get("loss", {}).get("type", "erm")
        self.task: str = config.get("task", "classification")
        self.class_weights: Optional[torch.Tensor] = None
        self.group_dro_loss: Optional[nn.Module] = None
        self.edit_pair_dataset = None
        self.train_dataset = None
        self.drug_similarity_dataset = None

        # ALC (Anticipatory Label-shift Correction)
        self.alc_table = None              # ALCPriorTable, set by setup_alc()
        self._alc_train_bias = None        # (n_train,) train-time logit-adj bias
        self._alc_use_logit_adjust = self.loss_type == "alc_la"

        # Recency weighting (TDR hybrid, recoverable-share recovery)
        self._recency_w = None             # (n_train,) per-sample loss weight, mean≈1
        self.recency_meta = None           # dict: ESS, tau, beta, ... set by setup_recency()

        # For robust losses: use worst-group AUROC as val metric
        val_metric_cfg = config.get("val_metric", "auto")
        if val_metric_cfg == "auto":
            self._use_worst_group_metric = self.loss_type in ("group_dro",)
        else:
            self._use_worst_group_metric = val_metric_cfg == "worst_group_auroc"
        self._val_group_labels: Optional[np.ndarray] = None

        es_cfg = config.get("early_stopping", {})
        self.early_stopping = EarlyStopping(
            patience=es_cfg.get("patience", 15),
            mode=es_cfg.get("mode", "max"),
        )
        self.history: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_metric": []}

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        lr = self.config.get("learning_rate", 1e-3)
        wd = self.config.get("weight_decay", 1e-4)
        return torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)

    def _build_scheduler(self):
        s = self.config.get("scheduler", {})
        stype = s.get("type", "none")
        if stype == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.get("epochs", 100))
        if stype == "step":
            return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.1)
        return None

    def setup_class_weights(self, labels: np.ndarray) -> None:
        from ..models.losses import compute_class_weights
        self.class_weights = compute_class_weights(labels).to(self.device)

    def setup_group_dro(self, n_groups: int, eta: float = 0.1) -> None:
        from ..models.group_dro import GroupDROLoss
        self.group_dro_loss = GroupDROLoss(n_groups=n_groups, eta=eta).to(self.device)

    def setup_edit_regularization(self, edit_pair_dataset) -> None:
        self.edit_pair_dataset = edit_pair_dataset

    def setup_val_groups(self, group_labels: np.ndarray) -> None:
        """Set group labels for validation set (for worst-group early stopping)."""
        self._val_group_labels = group_labels

    def setup_graph_laplacian(self, drug_similarity_dataset) -> None:
        """Set drug-similarity pair dataset for graph Laplacian regularisation."""
        self.drug_similarity_dataset = drug_similarity_dataset

    def setup_alc(self, alc_table, train_groups=None) -> None:
        """Attach an ALC prior table (and, for alc_la, per-sample train bias).

        Parameters
        ----------
        alc_table : amrood.training.alc.ALCPriorTable
            Holds per-group train/future priors.
        train_groups : optional sequence of group keys aligned with the train
            dataset rows. Required only for ``alc_la`` (train-time logit
            adjustment); ignored for plain ``alc`` (eval-time recalibration).
        """
        self.alc_table = alc_table
        if self._alc_use_logit_adjust and train_groups is not None:
            from .alc import train_logit_bias
            bias = train_logit_bias(train_groups, alc_table)
            self._alc_train_bias = torch.as_tensor(
                bias, dtype=torch.float32, device=self.device,
            )

    def setup_recency(
        self,
        years,
        cutoff: float,
        tau: float = 5.0,
        beta: float = 1.0,
        clip: Optional[float] = None,
        ess_floor: float = 0.3,
    ) -> dict:
        """Attach per-train-sample recency weights (TDR hybrid).

        Computes ``w_i = exp(-(cutoff - year_i)/tau)`` (temperature ``beta``,
        optional ``clip``), self-normalized to mean 1, and stores it as a
        device tensor indexed by ``row_idx`` in :meth:`_train_epoch` — exactly
        the ALC ``_alc_train_bias[row_idx]`` rail. ``years`` must be aligned
        with the train dataset rows. Returns the meta dict (ESS etc.).

        ESS-floor guardrail: warns when the effective sample size fraction
        drops below ``ess_floor`` (over-concentration on the latest years).
        """
        from .recency import compute_recency_weights
        w, meta = compute_recency_weights(
            years, cutoff=cutoff, tau=tau, beta=beta, clip=clip,
            self_normalize=True,
        )
        self._recency_w = torch.as_tensor(w, dtype=torch.float32, device=self.device)
        self.recency_meta = {**meta, "ess_floor": float(ess_floor)}
        if meta["ess_frac"] < ess_floor:
            logger.warning(
                "recency ESS=%.1f%% < floor %.0f%% (tau=%.1f, beta=%.2f) — "
                "weights over-concentrated on recent years; consider larger tau/beta.",
                100 * meta["ess_frac"], 100 * ess_floor, tau, beta,
            )
        else:
            logger.info(
                "recency ESS=%.1f%% (floor %.0f%%, tau=%.1f, beta=%.2f, "
                "w_max=%.2f, n_missing_year=%d)",
                100 * meta["ess_frac"], 100 * ess_floor, tau, beta,
                meta["w_max"], meta["n_missing_year"],
            )
        return self.recency_meta

    # ------------------------------------------------------------------
    # Train loop
    # ------------------------------------------------------------------
    def train(
        self,
        train_dataset,
        val_dataset,
        save_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        self.train_dataset = train_dataset
        epochs = self.config.get("epochs", 100)
        bs = self.config.get("batch_size", 256)

        train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False)

        best_state = None
        best_metric = float("-inf")
        t0 = time.time()

        epoch_bar = tqdm(range(epochs), desc="Training", unit="epoch")
        for epoch in epoch_bar:
            train_loss = self._train_epoch(train_loader)
            val_loss, val_metric = self._evaluate(val_loader)

            if self.scheduler is not None:
                self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_metric"].append(val_metric)

            epoch_bar.set_postfix(
                loss=f"{train_loss:.4f}",
                val=f"{val_metric:.4f}",
                best=f"{best_metric:.4f}",
            )

            stop = self.early_stopping.step(val_metric)
            if self.early_stopping.improved:
                best_metric = val_metric
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                if save_dir:
                    self.save_model(Path(save_dir) / "best_model.pt")
            if stop:
                epoch_bar.set_description(f"Early stop @ epoch {epoch + 1}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        summary = {
            "best_val_metric": best_metric,
            "epochs_trained": len(self.history["train_loss"]),
            "total_seconds": time.time() - t0,
            "history": self.history,
        }
        if save_dir:
            from ..utils.io import ensure_dir
            ensure_dir(Path(save_dir))
            with open(Path(save_dir) / "training_summary.json", "w") as f:
                json.dump({k: v for k, v in summary.items() if k != "history"}, f, indent=2, default=float)
        return summary

    # ------------------------------------------------------------------
    @property
    def _is_gnn(self) -> bool:
        return getattr(self.model, "uses_drug_graphs", False)

    def _drug_input(self, batch: dict) -> torch.Tensor:
        """Return the appropriate drug input for the model type."""
        if self._is_gnn:
            return batch["drug_idx"].to(self.device)
        return batch["drug"].to(self.device)

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total, n = 0.0, 0
        need_encode = self.loss_type in _ENCODE_LOSSES

        for batch in loader:
            bact = batch["bacteria"].to(self.device)
            drug = self._drug_input(batch)
            labels = batch["label"].to(self.device)

            # Step 1: Forward pass
            enc = None
            if need_encode:
                enc = self.model.encode(bact, drug)
                logits = enc["logit"]
            else:
                logits = self.model(bact, drug).squeeze(-1)

            # ALC train-time logit adjustment: shift logits by the per-sample
            # *train* prior log-odds so the network fits a prior-free boundary.
            # (Plain "alc" skips this and behaves like ERM during training; its
            # correction is applied at eval via recalibrate_probs.)
            if self._alc_use_logit_adjust and self._alc_train_bias is not None:
                row_idx = batch.get("row_idx")
                if row_idx is not None:
                    bias = self._alc_train_bias[row_idx.to(self.device)]
                    logits = logits + bias

            # Step 2: Base loss
            from ..models.losses import supervised_loss, focal_loss
            if self.loss_type == "focal":
                cfg = self.config.get("loss", {}).get("focal", {})
                per_sample = focal_loss(
                    logits, labels,
                    gamma=cfg.get("gamma", 2.0),
                    alpha=cfg.get("alpha", 0.25),
                )
            else:
                use_cw = self.loss_type in ("class_balanced",)
                per_sample = supervised_loss(
                    logits, labels, task=self.task,
                    class_weights=self.class_weights if use_cw else None,
                    reduction="none",
                )

            # Step 2b: Recency weighting (TDR hybrid). Multiply the per-sample
            # loss by the precomputed, self-normalized recency weight indexed by
            # row_idx (same rail as ALC's _alc_train_bias). No-op for losses that
            # never call setup_recency (_recency_w stays None -> weight 1).
            if self._recency_w is not None:
                row_idx = batch.get("row_idx")
                if row_idx is not None:
                    per_sample = per_sample * self._recency_w[row_idx.to(self.device)]

            # Step 3: Loss aggregation (group-based or mean)
            env_ids = batch.get("group")
            if env_ids is not None:
                env_ids = env_ids.to(self.device)

            if self.loss_type == "group_dro" and self.group_dro_loss is not None:
                if env_ids is not None:
                    loss = self.group_dro_loss(per_sample, env_ids)
                else:
                    loss = per_sample.mean()
            elif self.loss_type == "irm" and env_ids is not None:
                from ..models.losses import irm_penalty
                cfg = self.config.get("loss", {}).get("irm", {})
                lam = cfg.get("lambda", 1.0)
                loss = per_sample.mean() + lam * irm_penalty(logits, labels, env_ids)
            elif self.loss_type == "vrex" and env_ids is not None:
                from ..models.losses import vrex_penalty
                cfg = self.config.get("loss", {}).get("vrex", {})
                lam = cfg.get("lambda", 1.0)
                loss = per_sample.mean() + lam * vrex_penalty(per_sample, env_ids)
            elif self.loss_type == "coral" and env_ids is not None and enc is not None:
                from ..models.losses import coral_penalty
                cfg = self.config.get("loss", {}).get("coral", {})
                lam = cfg.get("lambda", 0.1)
                loss = per_sample.mean() + lam * coral_penalty(enc["fused"], env_ids)
            else:
                loss = per_sample.mean()

            # Step 4: Additive regularisation
            if self.loss_type == "spectral_decoupling":
                from ..models.losses import spectral_decoupling_penalty
                cfg = self.config.get("loss", {}).get("spectral_decoupling", {})
                lam = cfg.get("lambda", 0.01)
                loss = loss + lam * spectral_decoupling_penalty(logits)

            elif self.loss_type == "edit_aware" and self.edit_pair_dataset is not None:
                loss = loss + self._edit_reg()
            elif self.loss_type == "graph_laplacian" and self.drug_similarity_dataset is not None:
                loss = loss + self._graph_laplacian_reg()
            elif self.loss_type == "lipschitz" and self.drug_similarity_dataset is not None:
                loss = loss + self._lipschitz_reg()
            elif self.loss_type == "edit_effect" and self.edit_pair_dataset is not None:
                loss = loss + self._edit_effect_reg()
            elif self.loss_type == "drug_mixup" and enc is not None:
                loss = loss + self._drug_mixup_reg(bact, drug, labels)
            elif self.loss_type == "contrastive_drug" and enc is not None:
                loss = loss + self._contrastive_drug_reg(enc["drug_enc"], labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item()
            n += 1
        return total / max(n, 1)

    def _get_drug_for_indices(self, indices: list) -> torch.Tensor:
        """Get the appropriate drug input tensor for given sample indices."""
        if self._is_gnn:
            return self.train_dataset.drug_indices[indices].to(self.device)
        return self.train_dataset.drug_features[indices].to(self.device)

    # ── Structure-aware regularisers ──────────────────────────────────

    def _edit_reg(self) -> torch.Tensor:
        """Compute edit-aware regularisation loss (MMP consistency + ranking)."""
        if self.train_dataset is None or self.edit_pair_dataset is None:
            return torch.tensor(0.0, device=self.device)

        from ..models.losses import consistency_loss, ranking_loss
        cfg = self.config.get("loss", {}).get("edit_regularization", {})
        lam_s = cfg.get("lambda_same", 0.1)
        lam_r = cfg.get("lambda_rank", 0.1)
        margin = cfg.get("margin", 1.0)
        n_pairs = cfg.get("n_pairs_per_batch", 32)

        reg = torch.tensor(0.0, device=self.device)

        same = self.edit_pair_dataset.sample_same_pairs(n_pairs)
        if same:
            ia, ib = zip(*same)
            ba = self.train_dataset.bacteria_features[list(ia)].to(self.device)
            da = self._get_drug_for_indices(list(ia))
            bb = self.train_dataset.bacteria_features[list(ib)].to(self.device)
            db = self._get_drug_for_indices(list(ib))
            la = self.model(ba, da).reshape(-1)
            lb = self.model(bb, db).reshape(-1)
            reg = reg + lam_s * consistency_loss(la, lb)

        diff = self.edit_pair_dataset.sample_diff_pairs(n_pairs)
        if diff:
            _, _, hi_list, lo_list = zip(*diff)
            bh = self.train_dataset.bacteria_features[list(hi_list)].to(self.device)
            dh = self._get_drug_for_indices(list(hi_list))
            bl = self.train_dataset.bacteria_features[list(lo_list)].to(self.device)
            dl = self._get_drug_for_indices(list(lo_list))
            lh = self.model(bh, dh).reshape(-1)
            ll_ = self.model(bl, dl).reshape(-1)
            reg = reg + lam_r * ranking_loss(lh, ll_, margin)

        return reg

    def _graph_laplacian_reg(self) -> torch.Tensor:
        """Graph-Laplacian regularisation: smooth predictions across similar drugs."""
        if self.train_dataset is None or self.drug_similarity_dataset is None:
            return torch.tensor(0.0, device=self.device)

        from ..models.losses import graph_laplacian_loss
        cfg = self.config.get("loss", {}).get("graph_laplacian", {})
        lam = cfg.get("lambda", 0.1)
        n_pairs = cfg.get("n_pairs_per_batch", 64)

        ia, ib, ws = self.drug_similarity_dataset.sample_weighted_pairs(n_pairs)
        if not ia:
            return torch.tensor(0.0, device=self.device)

        ba = self.train_dataset.bacteria_features[ia].to(self.device)
        da = self._get_drug_for_indices(ia)
        bb = self.train_dataset.bacteria_features[ib].to(self.device)
        db = self._get_drug_for_indices(ib)
        la = self.model(ba, da).reshape(-1)
        lb = self.model(bb, db).reshape(-1)

        return lam * graph_laplacian_loss(la, lb, ws.to(self.device))

    def _lipschitz_reg(self) -> torch.Tensor:
        """Lipschitz constraint: limit prediction change per unit structural distance."""
        if self.train_dataset is None or self.drug_similarity_dataset is None:
            return torch.tensor(0.0, device=self.device)

        from ..models.losses import lipschitz_loss
        cfg = self.config.get("loss", {}).get("lipschitz", {})
        lam = cfg.get("lambda", 0.1)
        lipschitz_constant = cfg.get("lipschitz_constant", 5.0)
        n_pairs = cfg.get("n_pairs_per_batch", 64)

        hi_list, lo_list, ws, ds = self.drug_similarity_dataset.sample_weighted_diff_pairs(n_pairs)
        if not hi_list:
            ia, ib, ws = self.drug_similarity_dataset.sample_weighted_pairs(n_pairs)
            if not ia:
                return torch.tensor(0.0, device=self.device)
            ba = self.train_dataset.bacteria_features[ia].to(self.device)
            da = self._get_drug_for_indices(ia)
            bb = self.train_dataset.bacteria_features[ib].to(self.device)
            db = self._get_drug_for_indices(ib)
            la = self.model(ba, da).reshape(-1)
            lb = self.model(bb, db).reshape(-1)
            ds = (1.0 - ws).to(self.device)
            return lam * lipschitz_loss(la, lb, ds, lipschitz_constant)

        bh = self.train_dataset.bacteria_features[hi_list].to(self.device)
        dh = self._get_drug_for_indices(hi_list)
        bl = self.train_dataset.bacteria_features[lo_list].to(self.device)
        dl = self._get_drug_for_indices(lo_list)
        lh = self.model(bh, dh).reshape(-1)
        ll_ = self.model(bl, dl).reshape(-1)

        return lam * lipschitz_loss(lh, ll_, ds.to(self.device), lipschitz_constant)

    def _edit_effect_reg(self) -> torch.Tensor:
        """Auxiliary task: predict whether structural edit changes resistance."""
        if self.train_dataset is None or self.edit_pair_dataset is None:
            return torch.tensor(0.0, device=self.device)

        from ..models.losses import edit_effect_loss, consistency_loss
        cfg = self.config.get("loss", {}).get("edit_effect", {})
        lam_effect = cfg.get("lambda_effect", 0.1)
        lam_consist = cfg.get("lambda_consist", 0.05)
        n_pairs = cfg.get("n_pairs_per_batch", 32)

        reg = torch.tensor(0.0, device=self.device)

        same = self.edit_pair_dataset.sample_same_pairs(n_pairs)
        if same:
            ia, ib = zip(*same)
            ba = self.train_dataset.bacteria_features[list(ia)].to(self.device)
            da = self._get_drug_for_indices(list(ia))
            bb = self.train_dataset.bacteria_features[list(ib)].to(self.device)
            db = self._get_drug_for_indices(list(ib))
            la = self.model(ba, da).reshape(-1)
            lb = self.model(bb, db).reshape(-1)
            labels_a = self.train_dataset.labels[list(ia)].to(self.device).reshape(-1)
            labels_b = self.train_dataset.labels[list(ib)].to(self.device).reshape(-1)
            reg = reg + lam_consist * consistency_loss(la, lb)
            reg = reg + lam_effect * edit_effect_loss(la, lb, labels_a, labels_b)

        diff = self.edit_pair_dataset.sample_diff_pairs(n_pairs)
        if diff:
            _, _, hi_list, lo_list = zip(*diff)
            bh = self.train_dataset.bacteria_features[list(hi_list)].to(self.device)
            dh = self._get_drug_for_indices(list(hi_list))
            bl = self.train_dataset.bacteria_features[list(lo_list)].to(self.device)
            dl = self._get_drug_for_indices(list(lo_list))
            lh = self.model(bh, dh).reshape(-1)
            ll_ = self.model(bl, dl).reshape(-1)
            labels_h = self.train_dataset.labels[list(hi_list)].to(self.device).reshape(-1)
            labels_l = self.train_dataset.labels[list(lo_list)].to(self.device).reshape(-1)
            reg = reg + lam_effect * edit_effect_loss(lh, ll_, labels_h, labels_l)

        return reg

    # ── Embedding-level regularisers ──────────────────────────────────

    def _drug_mixup_reg(self, bact, drug, labels) -> torch.Tensor:
        """Drug Mixup regularisation: interpolate drug embeddings."""
        from ..models.losses import drug_mixup_loss
        cfg = self.config.get("loss", {}).get("drug_mixup", {})
        lam = cfg.get("lambda", 0.1)
        alpha = cfg.get("alpha", 0.4)

        # Shuffle to create random pairs within batch
        perm = torch.randperm(bact.shape[0], device=self.device)
        return lam * drug_mixup_loss(
            self.model, bact, drug, drug if not self._is_gnn else drug,
            labels, labels[perm], alpha=alpha,
        )

    def _contrastive_drug_reg(self, drug_enc, labels) -> torch.Tensor:
        """Contrastive drug embedding regularisation."""
        from ..models.losses import contrastive_drug_loss
        cfg = self.config.get("loss", {}).get("contrastive_drug", {})
        lam = cfg.get("lambda", 0.1)
        margin = cfg.get("margin", 1.0)
        n_pairs = min(cfg.get("n_pairs", 32), drug_enc.shape[0] // 2)

        if n_pairs < 2:
            return torch.tensor(0.0, device=self.device)

        # Sample random pairs from batch
        idx = torch.randperm(drug_enc.shape[0], device=self.device)[:n_pairs * 2]
        idx_a, idx_b = idx[:n_pairs], idx[n_pairs:]
        same = (labels[idx_a] == labels[idx_b]).long()

        return lam * contrastive_drug_loss(
            drug_enc[idx_a], drug_enc[idx_b], same, margin=margin,
        )

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _evaluate(self, loader: DataLoader):
        self.model.eval()
        all_labels, all_logits = [], []
        total, n = 0.0, 0
        for batch in loader:
            bact = batch["bacteria"].to(self.device)
            drug = self._drug_input(batch)
            labels = batch["label"].to(self.device)
            logits = self.model(bact, drug).squeeze(-1)
            from ..models.losses import supervised_loss
            total += supervised_loss(logits, labels, self.task, reduction="mean").item()
            n += 1
            all_labels.append(labels.cpu().numpy())
            all_logits.append(logits.cpu().numpy())

        val_loss = total / max(n, 1)
        y_true = np.concatenate(all_labels)
        y_logits = np.concatenate(all_logits)

        if self.task == "classification":
            from ..evaluation.metrics_classification import compute_classification_metrics
            y_prob = 1.0 / (1.0 + np.exp(-y_logits))
            m = compute_classification_metrics(y_true, y_prob)
            val_metric = m.get("auroc", 0.0)
            if np.isnan(val_metric):
                val_metric = 0.0

            # For robust losses: use worst-group AUROC as selection metric
            if self._use_worst_group_metric and self._val_group_labels is not None:
                from ..evaluation.metrics_classification import compute_stratified_metrics
                per_group = compute_stratified_metrics(
                    y_true, y_prob, self._val_group_labels, min_samples=10,
                )
                valid_aurocs = per_group["auroc"].dropna()
                if len(valid_aurocs) > 0:
                    val_metric = float(valid_aurocs.min())
                    if np.isnan(val_metric):
                        val_metric = 0.0
        else:
            from ..evaluation.metrics_regression import compute_regression_metrics
            m = compute_regression_metrics(y_true, y_logits)
            val_metric = -m.get("rmse", float("inf"))

        return val_loss, val_metric

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, dataset) -> np.ndarray:
        self.model.eval()
        loader = DataLoader(dataset, batch_size=self.config.get("batch_size", 256), shuffle=False)
        preds = []
        for batch in loader:
            drug = self._drug_input(batch)
            logits = self.model(
                batch["bacteria"].to(self.device), drug,
            ).squeeze(-1)
            if self.task == "classification":
                preds.append(torch.sigmoid(logits).cpu().numpy())
            else:
                preds.append(logits.cpu().numpy())
        return np.concatenate(preds)

    # ------------------------------------------------------------------
    def save_model(self, path: Path) -> None:
        from ..utils.io import ensure_dir
        path = Path(path)
        ensure_dir(path.parent)
        torch.save(self.model.state_dict(), path)

    def load_model(self, path: Path) -> None:
        sd = torch.load(path, map_location=self.device)
        self.model.load_state_dict(sd)
        logger.info("Model loaded from %s", path)
