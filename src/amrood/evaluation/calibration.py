"""Calibration metrics: ECE, Brier score, reliability bins."""

import logging
from typing import Any, Dict, List

import numpy as np

logger = logging.getLogger(__name__)


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Expected Calibration Error and Brier score."""
    if len(y_true) == 0 or np.any(np.isnan(y_prob)):
        return {"ece": float("nan"), "brier": float("nan"), "bins": []}

    brier = float(np.mean((y_prob - y_true) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_info: List[Dict[str, Any]] = []
    ece = 0.0

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_info.append({"bin_lower": float(lo), "bin_upper": float(hi),
                              "avg_confidence": float("nan"), "avg_accuracy": float("nan"), "count": 0})
            continue
        avg_conf = float(np.mean(y_prob[mask]))
        avg_acc = float(np.mean(y_true[mask]))
        ece += (cnt / len(y_true)) * abs(avg_conf - avg_acc)
        bins_info.append({"bin_lower": float(lo), "bin_upper": float(hi),
                          "avg_confidence": avg_conf, "avg_accuracy": avg_acc, "count": cnt})

    return {"ece": float(ece), "brier": brier, "bins": bins_info}
