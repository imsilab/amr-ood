"""OOD scoring for selective prediction (TDR hybrid, abstention side).

The primary OOD score is the **nearest-train genome Jaccard distance**:

    d_OOD(x) = min_{j in train} Jaccard(genome_x, genome_j)

This mirrors the diagnostic recipe in
``scripts/diag_covariate_density_vs_support.py`` (section C / B2), which
showed degradation is monotone in this distance (exact-match +0.09 ->
novel +0.38). Higher distance = more OOD = abstained on first.

The abstention threshold can be set either from the **train-self** nearest-
neighbour distribution (e.g. p95; diagnosis: train-self Jaccard p95 = 0.024
@cut2003 / 0.017 @cut2005) or by **target-coverage inversion** (the q-th
quantile of the test score distribution so that exactly ``coverage`` of test
is retained).

Genome vectors are binary gene-presence rows; Jaccard is the natural lineage
distance. Nothing here touches the training pipeline — it is eval-time only.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def genome_nn_jaccard_score(
    train_genomes: np.ndarray,
    test_genomes: np.ndarray,
    batch: int = 2000,
) -> np.ndarray:
    """Nearest-train Jaccard distance for each test genome.

    Parameters
    ----------
    train_genomes : (n_train, g) binary gene-presence matrix (unique train
        isolates).
    test_genomes : (n_test, g) binary gene-presence matrix.
    batch : query batch size to bound memory.

    Returns
    -------
    (n_test,) array of nearest-train Jaccard distances (0 = exact match).
    """
    from sklearn.neighbors import NearestNeighbors

    train_genomes = np.asarray(train_genomes, dtype=np.float32)
    test_genomes = np.asarray(test_genomes, dtype=np.float32)
    if len(train_genomes) == 0 or len(test_genomes) == 0:
        return np.full(len(test_genomes), np.nan, dtype=np.float64)

    nn = NearestNeighbors(n_neighbors=1, metric="jaccard")
    nn.fit(train_genomes)
    out = []
    for i in range(0, len(test_genomes), batch):
        d, _ = nn.kneighbors(test_genomes[i:i + batch])
        out.append(d[:, 0])
    return np.concatenate(out).astype(np.float64)


def train_self_nn_jaccard(
    train_genomes: np.ndarray,
    max_ref: int = 5000,
) -> np.ndarray:
    """Train-to-train nearest-neighbour Jaccard distances (excluding self).

    Used to set the abstention threshold (e.g. p95). Returns the 2nd-nearest
    neighbour distance (1st is self at distance 0).
    """
    from sklearn.neighbors import NearestNeighbors

    train_genomes = np.asarray(train_genomes, dtype=np.float32)
    if len(train_genomes) < 2:
        return np.array([], dtype=np.float64)
    nn2 = NearestNeighbors(n_neighbors=2, metric="jaccard")
    nn2.fit(train_genomes)
    ref = train_genomes[: min(len(train_genomes), max_ref)]
    d, _ = nn2.kneighbors(ref)
    return d[:, 1].astype(np.float64)


def ood_threshold(
    test_scores: np.ndarray,
    train_self_scores: Optional[np.ndarray] = None,
    mode: str = "train_p95",
    target_coverage: float = 0.8,
    quantile: float = 0.95,
) -> float:
    """Resolve the abstention threshold ``theta_OOD``.

    Parameters
    ----------
    test_scores : (n_test,) OOD scores.
    train_self_scores : train-self NN distances (required for ``train_p95`` /
        ``train_p99`` modes).
    mode : ``"train_p95"`` / ``"train_p99"`` (quantile of train-self) or
        ``"coverage"`` (the ``target_coverage`` quantile of test scores, so
        that fraction is retained).
    target_coverage : retained fraction for ``mode="coverage"``.
    quantile : explicit train-self quantile for ``mode="train_quantile"``.

    Returns
    -------
    Threshold float; ``d_OOD(x) > theta`` is abstained.
    """
    test_scores = np.asarray(test_scores, dtype=float)
    test_scores = test_scores[~np.isnan(test_scores)]

    if mode == "coverage":
        if len(test_scores) == 0:
            return float("nan")
        return float(np.quantile(test_scores, np.clip(target_coverage, 0.0, 1.0)))

    if train_self_scores is None or len(train_self_scores) == 0:
        logger.warning("ood_threshold: no train-self scores; falling back to coverage mode")
        if len(test_scores) == 0:
            return float("nan")
        return float(np.quantile(test_scores, np.clip(target_coverage, 0.0, 1.0)))

    q = {"train_p95": 0.95, "train_p99": 0.99}.get(mode, quantile)
    return float(np.quantile(train_self_scores, q))


def compute_genome_ood_from_vectors(
    train_genomes: np.ndarray,
    test_iso_genomes: Dict[str, np.ndarray],
    test_sample_isolates: Sequence[str],
    threshold_mode: str = "train_p95",
    target_coverage: float = 0.8,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Per-test-sample OOD score from explicit train matrix + test genome map.

    Parameters
    ----------
    train_genomes : (n_train_iso, g) unique-train genome matrix.
    test_iso_genomes : {test isolate_id -> genome vector}.
    test_sample_isolates : per-test-sample isolate_id (length n_test pairs).
    """
    n = len(test_sample_isolates)
    if len(train_genomes) == 0 or not test_iso_genomes:
        return np.full(n, np.nan), {"available": False, "reason": "missing_genomes"}

    uniq_iso = [i for i in dict.fromkeys(test_sample_isolates) if i in test_iso_genomes]
    if not uniq_iso:
        return np.full(n, np.nan), {"available": False, "reason": "no_test_genomes"}

    Gte = np.asarray([test_iso_genomes[i] for i in uniq_iso], dtype=np.float32)
    d_uniq = genome_nn_jaccard_score(train_genomes, Gte)
    iso2dist = {iso: float(dd) for iso, dd in zip(uniq_iso, d_uniq)}

    scores = np.array([iso2dist.get(iso, np.nan) for iso in test_sample_isolates], dtype=np.float64)

    train_self = train_self_nn_jaccard(train_genomes)
    thr = ood_threshold(
        scores, train_self_scores=train_self,
        mode=threshold_mode, target_coverage=target_coverage,
    )
    valid = scores[~np.isnan(scores)]
    abstain_frac = float(np.mean(valid > thr)) if len(valid) and not np.isnan(thr) else float("nan")

    meta = {
        "available": True,
        "threshold_mode": threshold_mode,
        "threshold": thr,
        "target_coverage": target_coverage,
        "n_test_samples": n,
        "n_with_genome": int(np.sum(~np.isnan(scores))),
        "abstain_frac_at_threshold": abstain_frac,
        "train_self_p95": float(np.quantile(train_self, 0.95)) if len(train_self) else None,
        "test_score_median": float(np.median(valid)) if len(valid) else None,
        "test_score_p90": float(np.quantile(valid, 0.90)) if len(valid) else None,
        "test_score_p99": float(np.quantile(valid, 0.99)) if len(valid) else None,
        "frac_exact_match": float(np.mean(valid <= 1e-9)) if len(valid) else None,
    }
    return scores, meta
