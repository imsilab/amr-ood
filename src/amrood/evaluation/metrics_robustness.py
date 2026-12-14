"""Robustness metrics across groups."""

import logging
from typing import Any, Dict

import numpy as np

from .metrics_classification import compute_classification_metrics

logger = logging.getLogger(__name__)

_MIN_GROUP_SIZE = 5


def compute_robustness_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    metric_name: str = "auroc",
) -> Dict[str, Any]:
    """Worst-group metric, average metric, and group gap.

    Groups with < 5 samples are excluded.
    """
    lower_is_better = metric_name in ("rmse", "mae")
    per_group: Dict[str, float] = {}

    for gid in np.unique(groups):
        mask = groups == gid
        if mask.sum() < _MIN_GROUP_SIZE:
            logger.warning("Group %s has <%d samples – excluded", gid, _MIN_GROUP_SIZE)
            continue
        if metric_name in ("auroc", "auprc", "mcc", "balanced_accuracy", "macro_f1"):
            gm = compute_classification_metrics(y_true[mask], y_prob[mask])
        else:
            from .metrics_regression import compute_regression_metrics
            gm = compute_regression_metrics(y_true[mask], y_prob[mask])
        per_group[str(gid)] = gm.get(metric_name, float("nan"))

    valid = {k: v for k, v in per_group.items() if not np.isnan(v)}
    if not valid:
        return {"worst_group_metric": float("nan"), "avg_metric": float("nan"),
                "group_gap": float("nan"), "per_group": per_group,
                "n_groups": 0, "worst_group_id": None}

    vals = list(valid.values())
    avg_m = float(np.mean(vals))
    if lower_is_better:
        worst_val = float(np.max(vals))
        worst_id = max(valid, key=valid.get)  # type: ignore[arg-type]
        gap = worst_val - avg_m
    else:
        worst_val = float(np.min(vals))
        worst_id = min(valid, key=valid.get)  # type: ignore[arg-type]
        gap = avg_m - worst_val

    return {
        "worst_group_metric": worst_val,
        "avg_metric": avg_m,
        "group_gap": gap,
        "per_group": per_group,
        "n_groups": len(per_group),
        "worst_group_id": worst_id,
    }
