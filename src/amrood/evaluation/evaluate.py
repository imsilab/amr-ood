"""Main evaluation orchestrator."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def run_evaluation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    config: dict,
    groups: Optional[np.ndarray] = None,
    pred_df: Optional[pd.DataFrame] = None,
    edit_pairs: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the full evaluation suite and optionally save results."""
    results: Dict[str, Any] = {}
    task = config.get("task", "classification")

    if task == "classification":
        from .metrics_classification import compute_classification_metrics
        results["classification"] = compute_classification_metrics(y_true, y_prob)
    else:
        from .metrics_regression import compute_regression_metrics
        results["regression"] = compute_regression_metrics(y_true, y_prob)

    if groups is not None:
        from .metrics_robustness import compute_robustness_metrics
        mn = "auroc" if task == "classification" else "rmse"
        results["robustness"] = compute_robustness_metrics(y_true, y_prob, groups, mn)

    if task == "classification" and config.get("calibration", {}).get("enabled", True):
        from .calibration import compute_calibration_metrics
        results["calibration"] = compute_calibration_metrics(
            y_true, y_prob, config.get("calibration", {}).get("n_bins", 10))

    if pred_df is not None and edit_pairs is not None:
        from .counterfactual import compute_counterfactual_metrics
        results["counterfactual"] = compute_counterfactual_metrics(pred_df, edit_pairs)

    if output_dir is not None:
        from ..utils.io import ensure_dir
        ensure_dir(output_dir)
        with open(Path(output_dir) / "evaluation_results.json", "w") as f:
            json.dump(_serializable(results), f, indent=2)
        logger.info("Results saved to %s", output_dir)

    return results


def _serializable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if np.isnan(v) else v
    if isinstance(obj, np.ndarray):
        return _serializable(obj.tolist())
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
