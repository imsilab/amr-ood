"""Recency weighting — TDR hybrid, recoverable-share recovery.

Design 1.1 (CONVERSATION_LOG 2026-06-16):

    w_i = exp(-(cutoff - year_i) / tau)          # raw recency weight
    w_i <- w_i ** beta                            # temperature flatten (optional)
    w_i <- min(w_i, clip)                         # clip (optional)
    w_i <- w_i / mean(w_i)                        # self-normalize, mean == 1

Rationale (vs raw importance weighting): recency is a *1-D monotone function of
year*, not an estimated density ratio. With sufficiently large tau the weights
are bounded in ``[exp(-span/tau), 1]`` (after normalization, mean 1), so the
p99/max ratio is 1-2 orders of magnitude smaller than raw IW -> the effective
sample size (ESS) collapses far less. It directly targets the in-support
density shift ("later-train looks more like test") while protecting ESS.

ESS = (sum w)^2 / sum(w^2). For self-normalized w (mean 1, sum = n),
ESS = n^2 / sum(w^2) = n / mean(w^2). ESS/n in (0, 1]; == 1 iff all weights
are equal (ERM). An ESS-floor guardrail warns when too few effective samples
remain (over-concentration on the latest years -> variance / overfit risk).

This module is pure-numpy and device-agnostic so it can be unit tested without
a GPU; the trainer converts the result to a tensor (mirroring the ALC rail).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def effective_sample_size(w: np.ndarray) -> float:
    """ESS = (sum w)^2 / sum(w^2). Returns 0 for empty/degenerate input."""
    w = np.asarray(w, dtype=np.float64)
    s2 = float(np.sum(w * w))
    if s2 <= 0:
        return 0.0
    return float(np.sum(w) ** 2 / s2)


def compute_recency_weights(
    years: Sequence[float],
    cutoff: float,
    tau: float = 5.0,
    beta: float = 1.0,
    clip: Optional[float] = None,
    self_normalize: bool = True,
    missing_year_fill: str = "min_weight",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Compute self-normalized recency weights for train samples.

    Parameters
    ----------
    years : (n,) collection year per train sample (may contain NaN).
    cutoff : temporal cutoff (train years are <= cutoff).
    tau : decay constant in years. Larger tau -> flatter weights -> higher ESS.
    beta : temperature exponent applied to raw weights (1.0 = full recency,
        0.0 = uniform/ERM). Continuous ESS knob (alternative to tau).
    clip : optional upper bound applied *before* self-normalization (recency is
        already bounded, so this is auxiliary; mainly relevant for +IW hybrids).
    self_normalize : divide by the mean so weights average to 1 (keeps the
        overall loss scale comparable to ERM).
    missing_year_fill : how to weight samples whose year is NaN:
        ``"min_weight"`` (down-weight like the oldest sample, default),
        ``"mean"`` (assign weight 1 after normalization neutral), or
        ``"drop"`` (weight 0 -> effectively excluded).

    Returns
    -------
    (weights, meta) where ``weights`` is (n,) float64 (mean 1 if
    self-normalized) and ``meta`` records ESS, ESS fraction, min/max/p99 and
    the number of missing years.
    """
    years_arr = np.asarray(years, dtype=np.float64)
    n = len(years_arr)
    if n == 0:
        return np.array([], dtype=np.float64), {"n": 0, "ess": 0.0, "ess_frac": 0.0}

    nan_mask = np.isnan(years_arr)
    # age = cutoff - year (>= 0 for train, but clamp negatives from val/noise).
    age = cutoff - years_arr
    age = np.where(np.isnan(age), np.nan, np.clip(age, 0.0, None))

    with np.errstate(over="ignore"):
        raw = np.exp(-age / float(tau))
    # Temperature flatten.
    if beta != 1.0:
        raw = np.power(raw, float(beta))

    # Fill missing years.
    if nan_mask.any():
        if missing_year_fill == "drop":
            raw[nan_mask] = 0.0
        elif missing_year_fill == "mean":
            finite = raw[~nan_mask & np.isfinite(raw)]
            raw[nan_mask] = float(np.mean(finite)) if len(finite) else 1.0
        else:  # "min_weight": treat as oldest -> smallest finite weight
            finite = raw[~nan_mask & np.isfinite(raw)]
            raw[nan_mask] = float(np.min(finite)) if len(finite) else 0.0

    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

    if clip is not None:
        raw = np.minimum(raw, float(clip))

    w = raw.copy()
    if self_normalize:
        m = float(np.mean(w))
        if m > 0:
            w = w / m

    ess = effective_sample_size(w)
    meta = {
        "n": int(n),
        "tau": float(tau),
        "beta": float(beta),
        "clip": (float(clip) if clip is not None else None),
        "cutoff": float(cutoff),
        "ess": ess,
        "ess_frac": (ess / n if n else 0.0),
        "w_min": float(np.min(w)),
        "w_max": float(np.max(w)),
        "w_mean": float(np.mean(w)),
        "w_p99": float(np.quantile(w, 0.99)),
        "n_missing_year": int(nan_mask.sum()),
        "missing_year_fill": missing_year_fill,
    }
    return w, meta
