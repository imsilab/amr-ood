"""MLP-based fusion model for bacteria + drug features."""

import logging
from typing import List

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class MLPEncoder(nn.Module):
    """Simple MLP encoder: Linear → ReLU → Dropout for each hidden dim."""

    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.3):
        super().__init__()
        layers: List[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.Dropout(dropout)]
            in_d = h
        self.net = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1] if hidden_dims else input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPFusionModel(nn.Module):
    """Fusion model combining bacteria and drug encoders.

    Fusion methods
    ~~~~~~~~~~~~~~
    * ``"concat"`` – ``[bact_enc, drug_enc]``
    * ``"product"`` – ``bact_enc * drug_enc`` (requires same dim)
    * ``"concat_product"`` – ``[bact_enc, drug_enc, bact_enc * drug_enc]``

    Set *bacteria_input_dim=0* or *drug_input_dim=0* for ablation modes.
    """

    def __init__(self, bacteria_input_dim: int, drug_input_dim: int, config: dict):
        super().__init__()
        self.bacteria_input_dim = bacteria_input_dim
        self.drug_input_dim = drug_input_dim
        method = config.get("fusion", {}).get("method", "concat_product")

        # Bacteria encoder
        if bacteria_input_dim > 0:
            b_cfg = config.get("bacteria_encoder", {})
            self.bacteria_encoder = MLPEncoder(
                bacteria_input_dim,
                b_cfg.get("hidden_dims", [256, 128]),
                b_cfg.get("dropout", 0.3),
            )
            bact_dim = self.bacteria_encoder.output_dim
        else:
            self.bacteria_encoder = None
            bact_dim = 0

        # Drug encoder
        if drug_input_dim > 0:
            d_cfg = config.get("drug_encoder", {})
            self.drug_encoder = MLPEncoder(
                drug_input_dim,
                d_cfg.get("hidden_dims", [256, 128]),
                d_cfg.get("dropout", 0.3),
            )
            drug_dim = self.drug_encoder.output_dim
        else:
            self.drug_encoder = None
            drug_dim = 0

        # Fusion dimension
        if method == "concat":
            fusion_in = bact_dim + drug_dim
        elif method == "product":
            if bact_dim != drug_dim:
                raise ValueError(
                    f"'product' fusion requires same encoder dim; got {bact_dim} vs {drug_dim}"
                )
            fusion_in = bact_dim
        elif method == "concat_product":
            min_dim = min(bact_dim, drug_dim) if (bact_dim > 0 and drug_dim > 0) else 0
            fusion_in = bact_dim + drug_dim + min_dim
        else:
            raise ValueError(f"Unknown fusion method: {method}")

        self.method = method

        # Prediction head
        f_cfg = config.get("fusion", {})
        head_dims = f_cfg.get("hidden_dims", [128, 64])
        head_dropout = f_cfg.get("dropout", 0.3)

        layers: List[nn.Module] = []
        in_d = fusion_in
        for h in head_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.Dropout(head_dropout)]
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.prediction_head = nn.Sequential(*layers)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "MLPFusionModel: bact_in=%d, drug_in=%d, fusion=%s, params=%d",
            bacteria_input_dim, drug_input_dim, method, total_params,
        )

    def encode(
        self, bacteria_features: torch.Tensor, drug_features: torch.Tensor,
    ) -> dict:
        """Return intermediate representations and final logit.

        Returns
        -------
        dict with keys ``'bact_enc'``, ``'drug_enc'``, ``'fused'``, ``'logit'``.
        Encoder outputs are ``None`` when the corresponding input dim is 0.
        """
        parts = []

        bact_enc = self.bacteria_encoder(bacteria_features) if self.bacteria_encoder else None
        drug_enc = self.drug_encoder(drug_features) if self.drug_encoder else None

        if self.method == "concat":
            if bact_enc is not None:
                parts.append(bact_enc)
            if drug_enc is not None:
                parts.append(drug_enc)
        elif self.method == "product":
            parts.append(bact_enc * drug_enc)
        elif self.method == "concat_product":
            if bact_enc is not None:
                parts.append(bact_enc)
            if drug_enc is not None:
                parts.append(drug_enc)
            if bact_enc is not None and drug_enc is not None:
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
        self, bacteria_features: torch.Tensor, drug_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits of shape ``(batch,)``."""
        return self.encode(bacteria_features, drug_features)["logit"]
