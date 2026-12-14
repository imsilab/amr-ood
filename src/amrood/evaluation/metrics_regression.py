"""Regression metrics."""

import logging
from typing import Dict

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute RMSE, MAE, Spearman, and 1-tier accuracy."""
    nan_result = {k: float("nan") for k in ("rmse", "mae", "spearman", "one_tier_accuracy")}

    if len(y_true) == 0 or np.any(np.isnan(y_pred)) or np.any(np.isnan(y_true)):
        logger.error("Invalid input to regression metrics")
        return nan_result

    res = y_pred - y_true
    r: Dict[str, float] = {
        "rmse": float(np.sqrt(np.mean(res ** 2))),
        "mae": float(np.mean(np.abs(res))),
        "one_tier_accuracy": float(np.mean(np.abs(res) <= 1.0)),
    }

    if len(y_true) >= 3 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        corr, _ = stats.spearmanr(y_true, y_pred)
        r["spearman"] = float(corr)
    else:
        r["spearman"] = float("nan")

    return r
