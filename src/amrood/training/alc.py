"""ALC — Anticipatory Label-shift Correction.

Motivation
----------
Re-verified diagnosis (CONVERSATION_LOG 2026-06-15 night) showed the temporal
degradation in AMR prediction is *not* dominated by unseen future
drugs/scaffolds (~2% of the drop) but by:

  (A) covariate shift of the **seen** drug/genome population (future
      extrapolation), and
  (B) **label prevalence shift** — AUPRC drops 1.65-1.84x more than AUROC.

Crucially, the *global* prevalence shift over time is tiny (~-0.008 train→test
at cut=2008), but the **per-drug conditional** prevalence shift is large
(test-size-weighted mean |Δ| ≈ 0.104; e.g. cefotetan -0.81, doripenem +0.48,
clindamycin -0.45). So a single global prior correction is useless — ALC must
operate **conditionally on the drug (antibiotic) group**.

What ALC does
-------------
1. Bin the *training* pairs by collection year (or temporal cutoff bins).
2. Estimate per-bin P(Y=1) — both globally and conditioned on the drug
   (and, if available, a coarse antibiotic class) — with Laplace smoothing
   and a minimum-sample fallback that backs off to the parent (class →
   global) prior for sparse cells.
3. Extrapolate the per-cell prevalence trend to the future test horizon to get
   pi_hat_future. Supported modes:
       - "holdover" (default, conservative): pi_future = last-bin prior.
       - "linear":   OLS trend over bin midpoints, clipped to [eps, 1-eps].
       - "ewma":     exponentially-weighted recency mean of bin priors.
   A "shrink" coefficient blends any extrapolation toward the conservative
   holdover prior to bound extrapolation risk.
4. Apply the correction. Two equivalent-in-spirit mechanisms:
       - eval-time **posterior recalibration** (default): given a model trained
         under the *train* prior pi_train, rescale the predicted odds by the
         prior ratio (pi_future/(1-pi_future)) / (pi_train/(1-pi_train)).
         No retraining of the base model needed — wraps ANY trained model.
       - train-time **logit adjustment** (ablation): add a per-sample bias
         log(pi_train/(1-pi_train)) to the logit during training (logit
         adjustment / LA), so the network's bias term does not bake in the
         training prevalence; recalibration toward pi_future is then applied at
         eval time on top.

Why AUPRC/ECE/Brier are the primary metrics
-------------------------------------------
AUROC is a *ranking* metric and is invariant to any strictly-monotone
transform of the scores. The posterior recalibration here is a per-drug
monotone (within-drug) rescaling, so it leaves *within-drug* AUROC essentially
unchanged and only changes scores *across* drugs / the operating point.
Therefore ALC is expected to move AUPRC, ECE and Brier — not pooled AUROC,
which we track only to confirm non-degradation.

This module is dependency-light (numpy + pandas) and has no torch import at the
top level so it can be unit-tested on CPU-only boxes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_EPS = 1e-4


def _clip_prob(p: float) -> float:
    return float(min(max(p, _EPS), 1.0 - _EPS))


def _logit(p: float) -> float:
    p = _clip_prob(p)
    return float(np.log(p / (1.0 - p)))


def laplace_prevalence(n_pos: float, n: float, alpha: float = 1.0) -> float:
    """Laplace/Beta(alpha,alpha)-smoothed P(Y=1) = (n_pos+alpha)/(n+2*alpha)."""
    return float((n_pos + alpha) / (n + 2.0 * alpha))


# ----------------------------------------------------------------------
# Prior table (per-group, per-bin) with hierarchical back-off
# ----------------------------------------------------------------------
@dataclass
class ALCPriorTable:
    """Holds extrapolated future priors per group with hierarchical back-off.

    Attributes
    ----------
    pi_train : dict[group_key -> float]
        Smoothed *training* prior P(Y=1) per group (used for posterior ratio
        denominator and for train-time logit adjustment).
    pi_future : dict[group_key -> float]
        Extrapolated future prior per group.
    global_pi_train, global_pi_future : float
        Fallbacks used when a group is unseen or too sparse.
    group_key : str
        Name of the column used as the conditioning group ("drug_id" by
        default; could be a coarse antibiotic class).
    min_bin_samples : int
    """

    pi_train: Dict[str, float] = field(default_factory=dict)
    pi_future: Dict[str, float] = field(default_factory=dict)
    global_pi_train: float = 0.5
    global_pi_future: float = 0.5
    group_key: str = "drug_id"
    min_cell_samples: int = 50
    meta: Dict = field(default_factory=dict)

    def train_prior(self, group: Optional[str]) -> float:
        if group is not None and group in self.pi_train:
            return self.pi_train[group]
        return self.global_pi_train

    def future_prior(self, group: Optional[str]) -> float:
        if group is not None and group in self.pi_future:
            return self.pi_future[group]
        return self.global_pi_future

    def log_ratio(self, group: Optional[str]) -> float:
        """log[ odds(pi_future) / odds(pi_train) ] for a group (posterior shift)."""
        return _logit(self.future_prior(group)) - _logit(self.train_prior(group))

    def as_dict(self) -> Dict:
        return {
            "group_key": self.group_key,
            "global_pi_train": self.global_pi_train,
            "global_pi_future": self.global_pi_future,
            "n_groups": len(self.pi_future),
            "min_cell_samples": self.min_cell_samples,
            "meta": self.meta,
        }


# ----------------------------------------------------------------------
# Trend extrapolation over year bins
# ----------------------------------------------------------------------
def _extrapolate_trend(
    bin_mids: np.ndarray,
    bin_priors: np.ndarray,
    bin_weights: np.ndarray,
    target_x: float,
    mode: str = "holdover",
    shrink: float = 0.5,
    ewma_halflife: float = 2.0,
) -> float:
    """Extrapolate a prevalence trend to ``target_x`` (future bin midpoint).

    Parameters
    ----------
    bin_mids : sorted ascending bin midpoints (years).
    bin_priors : smoothed P(Y=1) per bin.
    bin_weights : n per bin (used for weighted OLS / EWMA recency).
    target_x : future horizon x to extrapolate to.
    mode : {"holdover","linear","ewma","none"}.
        "none" returns the (weighted) overall prior — i.e. no extrapolation,
        used as an ablation control.
    shrink : blend extrapolation toward holdover prior:
        pi = (1-shrink)*pi_extrap + shrink*pi_holdover.
        shrink=1 → fully conservative (== holdover); shrink=0 → raw extrapolation.
    """
    if len(bin_priors) == 0:
        return 0.5
    holdover = float(bin_priors[-1])  # last (most recent) bin

    if mode == "holdover" or len(bin_priors) < 2:
        return _clip_prob(holdover)

    if mode == "none":
        # weighted mean over all bins (no recency / no extrapolation)
        return _clip_prob(float(np.average(bin_priors, weights=bin_weights)))

    if mode == "ewma":
        # recency-weighted mean; more recent bins weigh more
        decay = np.log(2.0) / max(ewma_halflife, 1e-6)
        age = bin_mids[-1] - bin_mids  # 0 for most recent
        w = np.exp(-decay * age) * bin_weights
        pi_extrap = float(np.average(bin_priors, weights=w))
    elif mode == "linear":
        # weighted least squares on logit(prior) for stability, then map back
        y = np.array([_logit(p) for p in bin_priors])
        w = bin_weights.astype(float)
        x = bin_mids.astype(float)
        xm = np.average(x, weights=w)
        ym = np.average(y, weights=w)
        var = np.average((x - xm) ** 2, weights=w)
        if var <= 1e-9:
            pi_extrap = holdover
        else:
            slope = np.average((x - xm) * (y - ym), weights=w) / var
            y_pred = ym + slope * (target_x - xm)
            pi_extrap = 1.0 / (1.0 + np.exp(-y_pred))
    else:
        raise ValueError(f"Unknown extrapolation mode: {mode}")

    pi = (1.0 - shrink) * pi_extrap + shrink * holdover
    return _clip_prob(float(pi))


# ----------------------------------------------------------------------
# Build the prior table from training pairs
# ----------------------------------------------------------------------
def build_alc_prior_table(
    train_df: pd.DataFrame,
    *,
    label_col: str = "label",
    year_col: str = "year",
    group_col: str = "drug_id",
    class_map: Optional[Dict[str, str]] = None,
    n_bins: int = 4,
    bin_edges: Optional[Sequence[float]] = None,
    target_year: Optional[float] = None,
    mode: str = "holdover",
    shrink: float = 0.5,
    alpha: float = 1.0,
    min_cell_samples: int = 50,
    min_bin_samples: int = 20,
) -> ALCPriorTable:
    """Estimate per-group future priors from training pairs.

    Hierarchical back-off: a group's per-bin estimate is used only if the bin
    cell has >= ``min_bin_samples``; otherwise that bin falls back to the
    class-level (if ``class_map`` given) then global per-bin prevalence. A
    group's *overall* train prior is required to have >= ``min_cell_samples``
    pooled samples, else the group is dropped and the global prior is used at
    inference time.

    Parameters
    ----------
    train_df : DataFrame with at least ``label_col``, ``year_col``, ``group_col``.
    class_map : optional group -> coarse antibiotic class for second-level
        back-off.
    target_year : future horizon to extrapolate to. If None, uses
        ``max(year)+3`` (mid of the temporal test window for cut+2.. splits).
    mode, shrink, alpha : passed to extrapolation / smoothing.
    """
    df = train_df[[label_col, year_col, group_col]].copy()
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce")
    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    df = df.dropna(subset=[label_col, year_col])
    if len(df) == 0:
        logger.warning("ALC: empty training frame; falling back to pi=0.5 everywhere")
        return ALCPriorTable(group_key=group_col, min_cell_samples=min_cell_samples)

    years = df[year_col].astype(float)
    # --- Build year bins (quantile bins to balance counts) ---
    if bin_edges is not None:
        edges = np.asarray(bin_edges, dtype=float)
    else:
        qs = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(years, qs))
        if len(edges) < 2:
            edges = np.array([years.min() - 0.5, years.max() + 0.5])
    # assign bin index
    bin_idx = np.clip(np.digitize(years, edges[1:-1], right=False), 0, len(edges) - 2)
    df = df.assign(_bin=bin_idx)
    bin_mids = np.array([
        0.5 * (edges[i] + edges[i + 1]) for i in range(len(edges) - 1)
    ])
    present_bins = sorted(df["_bin"].unique())
    bin_mids_present = np.array([bin_mids[b] for b in present_bins])

    if target_year is None:
        target_year = float(years.max()) + 3.0

    # --- Global per-bin prior ---
    g_bin = df.groupby("_bin")[label_col].agg(["sum", "size"])
    g_bin_prior = {
        b: laplace_prevalence(r["sum"], r["size"], alpha)
        for b, r in g_bin.iterrows()
    }
    g_bin_w = {b: float(r["size"]) for b, r in g_bin.iterrows()}
    global_pi_train = laplace_prevalence(df[label_col].sum(), len(df), alpha)
    g_priors_arr = np.array([g_bin_prior[b] for b in present_bins])
    g_w_arr = np.array([g_bin_w[b] for b in present_bins])
    global_pi_future = _extrapolate_trend(
        bin_mids_present, g_priors_arr, g_w_arr, target_year,
        mode=mode, shrink=shrink,
    )

    # --- Optional class-level per-bin prior (back-off level 2) ---
    class_bin_prior: Dict[Tuple[str, int], float] = {}
    if class_map is not None:
        df = df.assign(_cls=df[group_col].map(class_map))
        cb = df.dropna(subset=["_cls"]).groupby(["_cls", "_bin"])[label_col].agg(["sum", "size"])
        for (cls, b), r in cb.iterrows():
            if r["size"] >= min_bin_samples:
                class_bin_prior[(cls, b)] = laplace_prevalence(r["sum"], r["size"], alpha)

    # --- Per-group future prior ---
    pi_train: Dict[str, float] = {}
    pi_future: Dict[str, float] = {}
    grp = df.groupby(group_col)
    n_dropped = 0
    for g, sub in grp:
        if len(sub) < min_cell_samples:
            n_dropped += 1
            continue
        pi_train[g] = laplace_prevalence(sub[label_col].sum(), len(sub), alpha)
        # per-bin priors with back-off
        per_bin = sub.groupby("_bin")[label_col].agg(["sum", "size"])
        priors, weights, mids = [], [], []
        cls = class_map.get(g) if class_map is not None else None
        for b in present_bins:
            if b in per_bin.index and per_bin.loc[b, "size"] >= min_bin_samples:
                p = laplace_prevalence(per_bin.loc[b, "sum"], per_bin.loc[b, "size"], alpha)
                w = float(per_bin.loc[b, "size"])
            elif cls is not None and (cls, b) in class_bin_prior:
                p = class_bin_prior[(cls, b)]
                w = float(per_bin.loc[b, "size"]) if b in per_bin.index else 1.0
            else:
                p = g_bin_prior[b]
                w = float(per_bin.loc[b, "size"]) if b in per_bin.index else 1.0
            priors.append(p)
            weights.append(max(w, 1.0))
            mids.append(bin_mids[b])
        pi_future[g] = _extrapolate_trend(
            np.array(mids), np.array(priors), np.array(weights), target_year,
            mode=mode, shrink=shrink,
        )

    table = ALCPriorTable(
        pi_train=pi_train,
        pi_future=pi_future,
        global_pi_train=global_pi_train,
        global_pi_future=global_pi_future,
        group_key=group_col,
        min_cell_samples=min_cell_samples,
        meta={
            "mode": mode,
            "shrink": shrink,
            "alpha": alpha,
            "n_bins": int(len(present_bins)),
            "bin_edges": [float(e) for e in edges],
            "target_year": float(target_year),
            "n_groups_kept": len(pi_future),
            "n_groups_dropped": int(n_dropped),
            "used_class_backoff": class_map is not None,
        },
    )
    logger.info(
        "ALC prior table: groups kept=%d dropped=%d | global pi_train=%.3f pi_future=%.3f | "
        "mode=%s shrink=%.2f target_year=%.0f",
        len(pi_future), n_dropped, global_pi_train, global_pi_future,
        mode, shrink, target_year,
    )
    return table


# ----------------------------------------------------------------------
# Apply: eval-time posterior recalibration
# ----------------------------------------------------------------------
def recalibrate_probs(
    y_prob: np.ndarray,
    groups: Sequence[Optional[str]],
    table: ALCPriorTable,
    model_removed_train_prior: bool = False,
) -> np.ndarray:
    """Posterior recalibration by per-group prior ratio.

    Plain ERM-trained model (``model_removed_train_prior=False``): the model's
    scores embed the *training* prior pi_train(g). To target the future prior
    pi_future(g) we rescale the odds by the prior ratio::

        odds'  = odds(p) * [ pi_future/(1-pi_future) ] / [ pi_train/(1-pi_train) ]
        logit' = logit(p) + log_ratio(g)
               = logit(p) + logit(pi_future) - logit(pi_train)

    Train-time logit-adjusted model (``model_removed_train_prior=True``, i.e.
    ``alc_la``): the network already fits a prior-free boundary because we added
    ``logit(pi_train)`` to the logit during training. So at eval we only need to
    *inject* the future prior, not subtract the train prior again::

        logit' = logit(p) + logit(pi_future)

    Subtracting pi_train here too would double-count and is the bug this flag
    guards against.
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    p = np.clip(y_prob, _EPS, 1.0 - _EPS)
    logits = np.log(p / (1.0 - p))
    if model_removed_train_prior:
        adj = np.array([_logit(table.future_prior(g)) for g in groups], dtype=np.float64)
    else:
        adj = np.array([table.log_ratio(g) for g in groups], dtype=np.float64)
    z = logits + adj
    return 1.0 / (1.0 + np.exp(-z))


def train_logit_bias(
    groups: Sequence[Optional[str]],
    table: ALCPriorTable,
) -> np.ndarray:
    """Per-sample logit-adjustment bias for *train-time* LA.

    Adds ``log(pi_train/(1-pi_train))`` to the logit so the model fits the
    prior-free decision boundary; the future prior is then injected at eval
    via :func:`recalibrate_probs`.
    """
    return np.array([_logit(table.train_prior(g)) for g in groups], dtype=np.float64)


# ======================================================================
# BBSE / Saerens-EM transductive label-shift correction (eval-time)
# ======================================================================
#
# Motivation (CONVERSATION_LOG 2026-06-15 ALC diagnosis)
# ------------------------------------------------------
# The *train-extrapolation* ALC (holdover/ewma/linear) was falsified: the true
# future per-drug resistance prior moves *net opposite* to the late-train trend
# (within-train trend ↔ train→test shift agreement ~0.60), so every
# extrapolation made calibration worse (6/6 cells). The prior simply does not
# transfer temporally.
#
# BBSE/Saerens-EM avoids extrapolation entirely: instead of guessing the future
# prior from the *training* timeline, it *estimates the deployment (test) prior
# directly from the unlabeled test inputs* using only the model's output
# probabilities (the test labels y are never used). This is the classical
# black-box-shift / EM-for-prior-shift estimator (Saerens et al. 2002; Lipton
# et al. BBSE 2018), applied **per drug group** because the label shift in AMR
# is conditional on the antibiotic.
#
# The recalibration mechanism is unchanged: once we have pi_test_hat(g) we apply
# the exact same logit shift as before,
#     logit' = logit(p) + logit(pi_test_hat(g)) - logit(pi_train(g)),
# i.e. we just *replace* table.pi_future with the EM-estimated test prior and
# reuse :func:`recalibrate_probs`. So BBSE/EM is a drop-in alternative source of
# pi_future, not a new correction formula.
#
# Saerens-EM per binary group (closed form)
# -----------------------------------------
# For a group g with train prior r = pi_train(g) and current estimate t = pi_hat:
#   for each test sample i with raw model prob p_i = P_train(y=1|x_i):
#     adjusted posterior  q_i = (p_i * t/r) /
#                               (p_i * t/r + (1-p_i) * (1-t)/(1-r))
#   update  t <- mean_i q_i   over samples in the group.
# Iterate to convergence (|Δt| < tol) or max_iter. Initialise t = r.
# Labels y are never read — only p_i and the train prior.


def _em_binary_prior(
    p: np.ndarray,
    pi_train: float,
    *,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> Tuple[float, int]:
    """Saerens-EM estimate of the test prior P_test(y=1) for one binary group.

    Parameters
    ----------
    p : raw model probabilities P_train(y=1|x) for the test samples in the group.
    pi_train : the train prior the model's scores embed (denominator).
    Returns (pi_test_hat, n_iter).
    """
    p = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    r = _clip_prob(float(pi_train))
    if p.size == 0:
        return r, 0
    t = r  # initialise at train prior
    odds_r = r / (1.0 - r)
    for it in range(1, max_iter + 1):
        ratio = (t / (1.0 - t)) / odds_r        # = [t/(1-t)] / [r/(1-r)]
        num = p * ratio
        q = num / (num + (1.0 - p))             # adjusted posterior per sample
        t_new = float(np.mean(q))
        t_new = _clip_prob(t_new)
        if abs(t_new - t) < tol:
            t = t_new
            break
        t = t_new
    return t, it


def estimate_test_prior_table(
    y_prob: np.ndarray,
    groups: Sequence[Optional[str]],
    table: ALCPriorTable,
    *,
    mode: str = "em",
    max_iter: int = 200,
    tol: float = 1e-6,
    shrink: float = 0.0,
    min_group_n: int = 30,
) -> ALCPriorTable:
    """Build a *new* prior table whose ``pi_future`` is the EM/BBSE-estimated
    **test** prior per group, estimated from unlabeled test predictions.

    The returned table keeps the same ``pi_train`` (so the recalibration
    denominator is unchanged) and the same group keys / fallbacks, but replaces
    ``pi_future(g)`` with ``pi_test_hat(g)``. Feed it to
    :func:`recalibrate_probs` exactly like the extrapolation tables.

    Parameters
    ----------
    y_prob : raw model probabilities P_train(y=1|x) on the test set.
    groups : per-sample group key (drug_id) aligned with ``y_prob``.
    table : the train-built ALCPriorTable (provides pi_train(g) and fallbacks).
    mode : "em"/"bbse" — both use the Saerens-EM closed form here (per-group EM
        is the maximum-likelihood BBSE estimator under the label-shift
        assumption for the binary case).
    shrink : blend the EM estimate toward pi_train(g):
        pi_hat = (1-shrink)*pi_em + shrink*pi_train(g). Stabilises tiny groups.
    min_group_n : groups with fewer than this many test samples fall back to
        pi_train(g) (no EM update) to avoid variance blow-up.
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    groups = list(groups)
    # bucket sample indices by group
    by_group: Dict[Optional[str], List[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)

    # global EM (used for fallback groups and as the new global_pi_future)
    global_em, _ = _em_binary_prior(
        y_prob, table.global_pi_train, max_iter=max_iter, tol=tol,
    )

    pi_test: Dict[str, float] = {}
    n_small = 0
    n_unseen = 0
    iters: List[int] = []
    for g, idxs in by_group.items():
        if g is None:
            continue
        # train prior for this group (group-specific if known, else global)
        r = table.train_prior(g)
        if len(idxs) < min_group_n:
            # too few test samples → keep train prior (conservative no-op)
            n_small += 1
            pi_test[g] = _clip_prob(r)
            continue
        pi_em, it = _em_binary_prior(
            y_prob[idxs], r, max_iter=max_iter, tol=tol,
        )
        iters.append(it)
        if shrink > 0.0:
            pi_em = (1.0 - shrink) * pi_em + shrink * r
        pi_test[g] = _clip_prob(float(pi_em))
        if g not in table.pi_train:
            n_unseen += 1

    new_meta = dict(table.meta or {})
    new_meta.update({
        "prior_source": mode,
        "em_max_iter": max_iter,
        "em_tol": tol,
        "em_shrink": shrink,
        "em_min_group_n": min_group_n,
        "em_n_groups_estimated": len(pi_test) - n_small,
        "em_n_groups_smallfallback": n_small,
        "em_mean_iters": float(np.mean(iters)) if iters else 0.0,
        "global_pi_test_em": float(global_em),
    })
    new_table = ALCPriorTable(
        pi_train=dict(table.pi_train),
        pi_future=pi_test,
        global_pi_train=table.global_pi_train,
        global_pi_future=float(global_em),
        group_key=table.group_key,
        min_cell_samples=table.min_cell_samples,
        meta=new_meta,
    )
    logger.info(
        "BBSE/EM test-prior table: groups est=%d smallfallback=%d unseen=%d | "
        "global pi_train=%.3f pi_test_hat=%.3f | mean_iters=%.1f shrink=%.2f",
        len(pi_test) - n_small, n_small, n_unseen,
        table.global_pi_train, global_em, new_meta["em_mean_iters"], shrink,
    )
    return new_table
