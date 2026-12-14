"""Structural novelty gradient: AUROC as a function of chemical distance."""

import logging
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """Tanimoto (Jaccard) similarity between two binary fingerprint vectors."""
    dot = np.dot(fp_a, fp_b)
    denom = fp_a.sum() + fp_b.sum() - dot
    if denom == 0:
        return 0.0
    return float(dot / denom)


def compute_structural_novelty_gradient(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    test_drug_ids: np.ndarray,
    train_drug_ids: np.ndarray,
    fp_matrix: np.ndarray,
    drug_id_to_fp_idx: Dict[str, int],
    n_bins: int = 5,
) -> pd.DataFrame:
    """Compute AUROC stratified by structural novelty of test drugs.

    For each unique test drug *d*, novelty is defined as::

        novelty(d) = 1 - max_i Tanimoto(d, train_drug_i)

    Test samples are binned by their drug's novelty score and per-bin
    classification metrics are computed.

    Parameters
    ----------
    y_true, y_prob : test labels and predicted probabilities.
    test_drug_ids : ``(n_test,)`` drug id for each test sample.
    train_drug_ids : ``(n_train,)`` drug id for each train sample.
    fp_matrix : ``(n_drugs, n_bits)`` fingerprint matrix.
    drug_id_to_fp_idx : ``{drug_id: row_index}`` into *fp_matrix*.
    n_bins : number of equal-width bins on ``[0, 1]``.

    Returns
    -------
    DataFrame with columns ``novelty_bin_lower``, ``novelty_bin_upper``,
    ``mean_novelty``, ``auroc``, ``auprc``, ``n_samples``, ``n_drugs``.
    """
    from .metrics_classification import compute_classification_metrics

    # Unique train / test drug sets
    unique_train = sorted(set(train_drug_ids))
    unique_test = sorted(set(test_drug_ids))

    # Collect train fingerprints
    train_fps: List[np.ndarray] = []
    for d in unique_train:
        if d in drug_id_to_fp_idx:
            train_fps.append(fp_matrix[drug_id_to_fp_idx[d]])
    if not train_fps:
        logger.warning("No train fingerprints found; returning empty DataFrame")
        return pd.DataFrame()
    train_fp_mat = np.array(train_fps)

    # Compute novelty per unique test drug
    drug_novelty: Dict[str, float] = {}
    for d in unique_test:
        if d not in drug_id_to_fp_idx:
            drug_novelty[d] = 1.0
            continue
        fp = fp_matrix[drug_id_to_fp_idx[d]]
        # Vectorised Tanimoto with all train fps
        dots = train_fp_mat @ fp
        sums = train_fp_mat.sum(axis=1) + fp.sum() - dots
        sums = np.where(sums == 0, 1.0, sums)
        sims = dots / sums
        drug_novelty[d] = float(1.0 - sims.max())

    # Assign novelty to each test sample
    sample_novelty = np.array([drug_novelty.get(str(d), 1.0) for d in test_drug_ids])

    # Bin edges
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i < n_bins - 1:
            mask = (sample_novelty >= lo) & (sample_novelty < hi)
        else:
            mask = (sample_novelty >= lo) & (sample_novelty <= hi)

        n_samples = int(mask.sum())
        if n_samples < 5:
            rows.append({
                "novelty_bin_lower": round(lo, 3),
                "novelty_bin_upper": round(hi, 3),
                "mean_novelty": float("nan"),
                "auroc": float("nan"),
                "auprc": float("nan"),
                "n_samples": n_samples,
                "n_drugs": 0,
            })
            continue

        yt = y_true[mask]
        yp = y_prob[mask]
        mn = float(sample_novelty[mask].mean())
        n_drugs = len(set(test_drug_ids[mask]))

        metrics = compute_classification_metrics(yt, yp)
        rows.append({
            "novelty_bin_lower": round(lo, 3),
            "novelty_bin_upper": round(hi, 3),
            "mean_novelty": round(mn, 4),
            "auroc": metrics.get("auroc"),
            "auprc": metrics.get("auprc"),
            "n_samples": n_samples,
            "n_drugs": n_drugs,
        })

    result = pd.DataFrame(rows)
    logger.info(
        "structural_novelty_gradient: %d bins, %d total samples",
        len(result), len(y_true),
    )
    return result
