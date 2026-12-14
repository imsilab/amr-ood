"""Group DRO loss (Sagawa et al., 2020)."""

import logging
from typing import Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class GroupDROLoss(nn.Module):
    """Distributionally robust optimisation over pre-defined groups.

    Per-batch algorithm:
    1. Compute per-sample loss.
    2. Average within each group.
    3. Update group weights: ``q_g ← q_g * exp(η · L_g)``.
    4. Normalise: ``q ← q / Σq``.
    5. Return ``Σ q_g · L_g``.

    Parameters
    ----------
    n_groups : int
        Number of groups.
    eta : float
        Step size for weight update.
    """

    def __init__(self, n_groups: int, eta: float = 0.1):
        super().__init__()
        self.n_groups = n_groups
        self.eta = eta
        self.register_buffer("group_weights", torch.ones(n_groups) / n_groups)
        self.register_buffer("group_losses", torch.zeros(n_groups))
        self.register_buffer("group_counts", torch.zeros(n_groups))

    def forward(
        self,
        per_sample_loss: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the Group-DRO weighted loss.

        Parameters
        ----------
        per_sample_loss : Tensor (batch,)
            Unreduced per-sample loss.
        group_ids : Tensor (batch,)
            Integer group assignment for each sample.
        """
        device = per_sample_loss.device
        group_losses = torch.zeros(self.n_groups, device=device)
        group_counts = torch.zeros(self.n_groups, device=device)

        for g in range(self.n_groups):
            mask = group_ids == g
            if mask.any():
                group_losses[g] = per_sample_loss[mask].mean()
                group_counts[g] = mask.sum().float()

        # Update weights
        with torch.no_grad():
            active = group_counts > 0
            self.group_weights[active] *= torch.exp(self.eta * group_losses[active])
            # Normalise
            total = self.group_weights.sum()
            if total > 0:
                self.group_weights /= total

            # Accumulate stats for logging
            self.group_losses += group_losses.detach()
            self.group_counts += group_counts.detach()

        # Weighted loss
        weighted = (self.group_weights * group_losses).sum()
        return weighted

    def get_group_stats(self) -> Dict[str, float]:
        """Per-group average losses and weights since last :meth:`reset_stats`."""
        stats: Dict[str, float] = {}
        for g in range(self.n_groups):
            cnt = self.group_counts[g].item()
            avg_loss = (self.group_losses[g].item() / max(cnt, 1))
            stats[f"group_{g}_avg_loss"] = avg_loss
            stats[f"group_{g}_weight"] = self.group_weights[g].item()
        return stats

    def reset_stats(self) -> None:
        self.group_losses.zero_()
        self.group_counts.zero_()
