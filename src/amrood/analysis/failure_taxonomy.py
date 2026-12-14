"""Failure analysis by group."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def analyze_failures(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    group_names: Dict[int, str],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Per-group failure statistics sorted by error rate (descending)."""
    y_pred = (y_prob >= threshold).astype(int)
    records = []

    for gid in np.unique(groups):
        mask = groups == gid
        gt = y_true[mask]
        pp = y_prob[mask]
        pd_ = y_pred[mask]
        errors = gt != pd_
        n_err = int(errors.sum())
        n_samp = int(mask.sum())

        fp = int(((pd_ == 1) & (gt == 0)).sum())
        fn = int(((pd_ == 0) & (gt == 1)).sum())
        n_neg = int((gt == 0).sum())
        n_pos = int((gt == 1).sum())

        records.append({
            "group_id": gid,
            "group_name": group_names.get(int(gid), str(gid)),
            "n_samples": n_samp,
            "n_errors": n_err,
            "error_rate": n_err / n_samp if n_samp else 0.0,
            "avg_confidence_on_errors": float(pp[errors].mean()) if n_err > 0 else float("nan"),
            "false_positive_rate": fp / n_neg if n_neg else 0.0,
            "false_negative_rate": fn / n_pos if n_pos else 0.0,
        })

    df = pd.DataFrame(records).sort_values("error_rate", ascending=False).reset_index(drop=True)
    logger.info("Failure analysis: %d groups analysed", len(df))
    return df
