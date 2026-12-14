"""Classification metrics."""

import logging
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC, MCC, balanced accuracy, and macro-F1.

    Edge cases:
    * Single class → AUROC/AUPRC = NaN (logged as warning).
    * NaN predictions → all metrics NaN.
    """
    nan_result = {k: float("nan") for k in ("auroc", "auprc", "mcc", "balanced_accuracy", "macro_f1", "prevalence", "normalized_auprc")}

    if np.any(np.isnan(y_prob)):
        logger.error("Predictions contain NaN")
        return nan_result

    single_class = len(np.unique(y_true)) < 2
    if single_class:
        logger.warning("Only one class in y_true – AUROC/AUPRC undefined")

    r: Dict[str, float] = {}

    # AUROC / AUPRC
    if single_class:
        r["auroc"] = float("nan")
        r["auprc"] = float("nan")
    else:
        try:
            r["auroc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            r["auroc"] = float("nan")
        try:
            r["auprc"] = float(average_precision_score(y_true, y_prob))
        except ValueError:
            r["auprc"] = float("nan")

    y_pred = (y_prob >= threshold).astype(int)
    try:
        r["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        r["mcc"] = float("nan")
    try:
        r["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        r["balanced_accuracy"] = float("nan")
    try:
        r["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    except Exception:
        r["macro_f1"] = float("nan")

    # Prevalence and normalized AUPRC (AUPRC / prevalence — random baseline = 1.0)
    prevalence = float(np.mean(y_true))
    r["prevalence"] = prevalence
    if prevalence > 0 and not np.isnan(r.get("auprc", float("nan"))):
        r["normalized_auprc"] = r["auprc"] / prevalence
    else:
        r["normalized_auprc"] = float("nan")

    r["threshold_used"] = threshold
    return r


def tune_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "mcc",
    n_thresholds: int = 100,
) -> float:
    """Find the threshold that maximizes a metric on the given data.

    Parameters
    ----------
    y_true : binary labels
    y_prob : predicted probabilities
    metric : ``"mcc"``, ``"f1"``, or ``"balanced_accuracy"``
    n_thresholds : number of candidate thresholds

    Returns
    -------
    Optimal threshold (float).
    """
    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    best_score, best_t = -np.inf, 0.5

    metric_fn = {
        "mcc": matthews_corrcoef,
        "f1": lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score,
    }
    fn = metric_fn.get(metric, matthews_corrcoef)

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        if len(np.unique(y_pred)) < 2:
            continue
        try:
            score = fn(y_true, y_pred)
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_t = t

    return float(best_t)


def selective_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ood_score: np.ndarray,
    coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
    risk: str = "error",
    threshold: float = 0.5,
    min_covered: int = 10,
) -> Dict[str, object]:
    """Selective-prediction (abstention) metrics driven by an OOD score.

    Samples are ranked by ``ood_score`` ascending (least-OOD first); for a
    target ``coverage`` we keep the lowest-``coverage`` fraction (the most
    in-distribution points) and report performance on that retained set. The
    most-OOD points are abstained on first, exactly as in the TDR hybrid
    design (most-OOD abstained, residual coverage scored).

    Parameters
    ----------
    y_true : (n,) binary labels.
    y_prob : (n,) predicted probabilities.
    ood_score : (n,) per-sample OOD score; *higher = more OOD* (e.g. nearest-
        train genome Jaccard distance). Abstention removes the highest scores.
    coverages : iterable of target coverage fractions in (0, 1].
    risk : ``"error"`` (1 - accuracy at ``threshold``) or ``"auroc"``
        (risk = 1 - AUROC). Used for the risk-coverage curve / AUC.
    threshold : decision threshold for the error risk.
    min_covered : minimum retained samples (or positives/negatives for AUROC)
        below which a coverage point reports NaN metrics.

    Returns
    -------
    dict with:
        ``curve`` : list of per-coverage dicts
            (coverage, n_covered, ood_threshold, auroc, auprc, error, risk).
        ``auroc_at_coverage`` : {"0.8": ..., "0.9": ...} convenience lookup.
        ``risk_at_coverage`` : same keyed by coverage.
        ``risk_coverage_auc`` : trapezoidal area under the (coverage, risk)
            curve over the evaluated coverages (lower is better).

    Notes
    -----
    * ``coverage == 1.0`` reproduces the raw pooled metrics (no abstention).
    * NaN OOD scores are treated as most-OOD (sorted last → abstained first).
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_prob = np.asarray(y_prob).reshape(-1)
    ood = np.asarray(ood_score, dtype=float).reshape(-1)
    n = len(y_true)

    # Rank ascending by OOD score; NaN → +inf so it is abstained on first.
    ood_sort = np.where(np.isnan(ood), np.inf, ood)
    order = np.argsort(ood_sort, kind="stable")

    def _risk_from_metrics(yt, yp, auroc):
        if risk == "auroc":
            return float("nan") if np.isnan(auroc) else 1.0 - auroc
        # default: classification error at threshold
        if len(yt) == 0:
            return float("nan")
        y_pred = (yp >= threshold).astype(int)
        return float(np.mean(y_pred != yt))

    curve = []
    auroc_at = {}
    risk_at = {}
    cov_pts, risk_pts = [], []

    for cov in coverages:
        cov = float(cov)
        k = int(round(cov * n))
        k = max(0, min(n, k))
        keep = order[:k]
        yt = y_true[keep]
        yp = y_prob[keep]
        # OOD threshold = score of the last retained sample (= the operating
        # abstention boundary for this coverage).
        if k > 0:
            ood_thr = float(ood_sort[keep[-1]])
            if np.isinf(ood_thr):
                ood_thr = float("nan")
        else:
            ood_thr = float("nan")

        has_two = k >= min_covered and len(np.unique(yt)) >= 2
        if has_two:
            m = compute_classification_metrics(yt, yp, threshold)
            auroc = m["auroc"]
            auprc = m["auprc"]
        else:
            auroc = float("nan")
            auprc = float("nan")
        err = _risk_from_metrics(yt, yp, auroc)
        rsk = _risk_from_metrics(yt, yp, auroc)

        rec = {
            "coverage": cov,
            "n_covered": int(k),
            "ood_threshold": ood_thr,
            "auroc": auroc,
            "auprc": auprc,
            "error": err,
            "risk": rsk,
        }
        curve.append(rec)
        key = f"{cov:.2f}"
        auroc_at[key] = auroc
        risk_at[key] = rsk
        if not np.isnan(rsk):
            cov_pts.append(cov)
            risk_pts.append(rsk)

    # Risk-coverage AUC over the evaluated coverages (sorted ascending coverage).
    if len(cov_pts) >= 2:
        order_c = np.argsort(cov_pts)
        cp = np.asarray(cov_pts)[order_c]
        rp = np.asarray(risk_pts)[order_c]
        rc_auc = float(np.trapz(rp, cp))
    else:
        rc_auc = float("nan")

    return {
        "curve": curve,
        "auroc_at_coverage": auroc_at,
        "risk_at_coverage": risk_at,
        "risk_coverage_auc": rc_auc,
        "risk_type": risk,
        "n_total": int(n),
    }


def compute_stratified_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    group_labels: np.ndarray,
    threshold: float = 0.5,
    min_samples: int = 5,
) -> pd.DataFrame:
    """Compute per-group classification metrics.

    Parameters
    ----------
    y_true : array of true binary labels
    y_prob : array of predicted probabilities
    group_labels : array of group identifiers (e.g. drug_id or species)
    threshold : classification threshold
    min_samples : minimum samples per group to compute metrics (otherwise NaN)

    Returns
    -------
    DataFrame with columns: group, auroc, auprc, mcc, n_samples, n_pos, n_neg
    """
    records = []
    unique_groups = np.unique(group_labels)

    for grp in unique_groups:
        mask = group_labels == grp
        yt = y_true[mask]
        yp = y_prob[mask]
        n_samples = int(mask.sum())
        n_pos = int(yt.sum())
        n_neg = n_samples - n_pos

        row = {
            "group": grp,
            "n_samples": n_samples,
            "n_pos": n_pos,
            "n_neg": n_neg,
        }

        if n_samples < min_samples or n_pos == 0 or n_neg == 0:
            row.update({"auroc": float("nan"), "auprc": float("nan"), "mcc": float("nan")})
        else:
            m = compute_classification_metrics(yt, yp, threshold)
            row["auroc"] = m["auroc"]
            row["auprc"] = m["auprc"]
            row["mcc"] = m["mcc"]

        records.append(row)

    df = pd.DataFrame(records)
    df = df.sort_values("n_samples", ascending=False).reset_index(drop=True)
    return df
