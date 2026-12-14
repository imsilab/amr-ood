"""GNN-based fusion model for AMR prediction.

Replaces the MLP drug encoder with a GNN that operates on molecular graphs.
Keeps the same interface as MLPFusionModel (forward, encode) but uses drug
indices to look up pre-built molecular graphs internally.

Usage::

    from .mol_graph import build_drug_graph_bank
    from .graph_fusion import GNNFusionModel

    graph_bank = build_drug_graph_bank(drugs_df)
    model = GNNFusionModel(bact_dim, graph_bank, drug_id_list, config)

    # forward takes bacteria features + drug index (int) per sample
    logits = model(bact_features, drug_idx_tensor)
"""

import logging
from typing import Dict, List

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from .gnn_drug import build_drug_encoder
from .mlp_fusion import MLPEncoder

logger = logging.getLogger(__name__)


class GNNFusionModel(nn.Module):
    """Bacteria MLP + Drug GNN fusion model.

    Parameters
    ----------
    bacteria_input_dim : int
        Dimension of bacteria (genome) feature vectors.
    drug_graphs : dict[str, Data]
        Mapping from drug_id to PyG molecular graph.
    drug_id_list : list[str]
        Ordered list of drug_ids.  ``drug_idx`` in forward() indexes into this.
    config : dict
        Model configuration.  Expected keys:

        - ``gnn_type``: one of ``"gcn"``, ``"gin"``, ``"gat"``, ``"mpnn"``, ``"attentivefp"``, ``"gatedgcn"`` (default ``"gin"``)
        - ``graph_encoder``: ``{hidden_dim, n_layers, dropout, ...}``
        - ``bacteria_encoder``: ``{hidden_dims, dropout}``
        - ``fusion``: ``{method, hidden_dims, dropout}``
    """

    # flag for trainer to detect model type
    uses_drug_graphs = True

    def __init__(
        self,
        bacteria_input_dim: int,
        drug_graphs: Dict[str, Data],
        drug_id_list: List[str],
        config: dict,
    ):
        super().__init__()
        self.bacteria_input_dim = bacteria_input_dim

        # --- Drug graph bank ---
        # Store as list indexed by integer drug_idx
        self._drug_id_list = drug_id_list
        self._drug_id_to_idx = {d: i for i, d in enumerate(drug_id_list)}

        # Build a placeholder graph for drugs with no valid SMILES
        sample_graph = next(iter(drug_graphs.values()))
        node_dim = sample_graph.x.shape[1]
        edge_dim = sample_graph.edge_attr.shape[1] if sample_graph.edge_attr is not None and sample_graph.edge_attr.numel() > 0 else 0

        placeholder = Data(
            x=torch.zeros((1, node_dim)),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, edge_dim)) if edge_dim > 0 else None,
        )

        self._graph_bank: List[Data] = []
        for d in drug_id_list:
            g = drug_graphs.get(d)
            if g is None:
                logger.warning("No graph for drug %s, using placeholder", d)
                self._graph_bank.append(placeholder)
            else:
                self._graph_bank.append(g)

        # --- GNN drug encoder ---
        gnn_type = config.get("gnn_type", "gin")
        g_cfg = config.get("graph_encoder", {})
        self.drug_encoder = build_drug_encoder(
            gnn_type=gnn_type,
            node_feat_dim=node_dim,
            edge_feat_dim=edge_dim,
            hidden_dim=g_cfg.get("hidden_dim", 128),
            n_layers=g_cfg.get("n_layers", 3),
            dropout=g_cfg.get("dropout", 0.3),
            n_heads=g_cfg.get("n_heads", 4),
        )
        drug_enc_dim = self.drug_encoder.output_dim

        # --- Bacteria MLP encoder ---
        if bacteria_input_dim > 0:
            b_cfg = config.get("bacteria_encoder", {})
            bact_hidden = b_cfg.get("hidden_dims", [256, 128])
            self.bacteria_encoder = MLPEncoder(
                bacteria_input_dim, bact_hidden, b_cfg.get("dropout", 0.3),
            )
            bact_enc_dim = self.bacteria_encoder.output_dim
        else:
            self.bacteria_encoder = None
            bact_enc_dim = 0

        # --- Fusion ---
        method = config.get("fusion", {}).get("method", "concat_product")
        self.method = method
        if method == "concat":
            fusion_in = bact_enc_dim + drug_enc_dim
        elif method == "product":
            assert bact_enc_dim == drug_enc_dim, (
                f"'product' fusion needs same dim: {bact_enc_dim} vs {drug_enc_dim}"
            )
            fusion_in = bact_enc_dim
        elif method == "concat_product":
            min_dim = min(bact_enc_dim, drug_enc_dim) if bact_enc_dim > 0 and drug_enc_dim > 0 else 0
            fusion_in = bact_enc_dim + drug_enc_dim + min_dim
        else:
            raise ValueError(f"Unknown fusion method: {method}")

        f_cfg = config.get("fusion", {})
        layers: list = []
        in_d = fusion_in
        for h in f_cfg.get("hidden_dims", [128, 64]):
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.Dropout(f_cfg.get("dropout", 0.3))]
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.prediction_head = nn.Sequential(*layers)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "GNNFusionModel(%s): bact_in=%d, drug_gnn=%s(%d->%d), fusion=%s, params=%d",
            gnn_type, bacteria_input_dim, gnn_type, node_dim, drug_enc_dim,
            method, total_params,
        )

    # -----------------------------------------------------------------
    def _get_drug_batch(self, drug_idx: torch.Tensor) -> Batch:
        """Build a PyG Batch from drug indices."""
        graphs = [self._graph_bank[i.item()] for i in drug_idx]
        batch = Batch.from_data_list(graphs)
        return batch.to(drug_idx.device)

    def _encode_drugs(self, drug_idx: torch.Tensor) -> torch.Tensor:
        """Encode drugs with deduplication for efficiency.

        Since there are only ~91 unique drugs, a batch of 128 samples
        typically contains only 20-30 unique drugs.  We encode each
        unique drug once and scatter back.
        """
        unique_idx, inverse = torch.unique(drug_idx, return_inverse=True)
        drug_batch = self._get_drug_batch(unique_idx)
        unique_enc = self.drug_encoder(drug_batch)  # (n_unique, drug_enc_dim)
        return unique_enc[inverse]  # (batch, drug_enc_dim)

    def encode(
        self,
        bacteria_features: torch.Tensor,
        drug_idx: torch.Tensor,
    ) -> dict:
        """Return intermediate representations and final logit.

        Parameters
        ----------
        bacteria_features : (batch, bact_dim)
        drug_idx : (batch,) integer drug indices

        Returns
        -------
        dict with ``'bact_enc'``, ``'drug_enc'``, ``'fused'``, ``'logit'``.
        """
        # Encode drugs via GNN (deduplicated)
        drug_enc = self._encode_drugs(drug_idx)  # (batch, drug_enc_dim)

        # Encode bacteria via MLP
        bact_enc = self.bacteria_encoder(bacteria_features) if self.bacteria_encoder else None

        # Fuse
        parts = []
        if self.method == "concat":
            if bact_enc is not None:
                parts.append(bact_enc)
            parts.append(drug_enc)
        elif self.method == "product":
            parts.append(bact_enc * drug_enc)
        elif self.method == "concat_product":
            if bact_enc is not None:
                parts.append(bact_enc)
            parts.append(drug_enc)
            if bact_enc is not None:
                min_d = min(bact_enc.shape[1], drug_enc.shape[1])
                parts.append(bact_enc[:, :min_d] * drug_enc[:, :min_d])

        fused = torch.cat(parts, dim=1)
        logit = self.prediction_head(fused).squeeze(-1)

        return {
            "bact_enc": bact_enc,
            "drug_enc": drug_enc,
            "fused": fused,
            "logit": logit,
        }

    def forward(
        self,
        bacteria_features: torch.Tensor,
        drug_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits of shape ``(batch,)``."""
        return self.encode(bacteria_features, drug_idx)["logit"]
