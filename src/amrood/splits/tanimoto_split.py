"""Tanimoto-stratified cold split: control structural distance between test and train drugs.

Instead of binary cold/warm, this split places test drugs at a specific
Tanimoto *distance band* from the nearest train drug.  This enables
measuring the model's generalisation frontier as a function of
continuous structural novelty.

Distance bands (distance = 1 − Tanimoto similarity):
    near  : 0.1–0.3  (very similar — analogue of local_edit_cold)
    mid   : 0.3–0.5  (moderate novelty)
    far   : 0.5–0.7  (high novelty)
    extra : 0.7+     (extreme novelty — analogue of cold_drug)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _tanimoto_matrix(fp_matrix: np.ndarray) -> np.ndarray:
    """Compute pairwise Tanimoto similarity matrix (vectorised)."""
    # fp_matrix: (n_drugs, n_bits), binary
    fp = fp_matrix.astype(np.float64)
    dot = fp @ fp.T
    row_sums = fp.sum(axis=1, keepdims=True)
    denom = row_sums + row_sums.T - dot
    denom = np.where(denom == 0, 1.0, denom)
    return dot / denom


def tanimoto_stratified_cold_split(
    df: pd.DataFrame,
    fp_matrix: np.ndarray,
    fp_map: Dict[str, int],
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    distance_band: Tuple[float, float] = (0.3, 0.5),
    band_widen_step: float = 0.05,
) -> Dict[str, np.ndarray]:
    """Split so that test drugs fall in a specific Tanimoto distance band from train.

    Algorithm
    ---------
    1. Compute full drug–drug Tanimoto similarity matrix.
    2. Greedily assign ~train_frac of drugs (by pair count) to train,
       preferring high-connectivity drugs.
    3. For each remaining drug, compute ``nearest_train_distance``.
    4. Select drugs whose nearest-train distance falls in
       ``[distance_band[0], distance_band[1]]`` as test candidates.
    5. If not enough test candidates, widen the band symmetrically.
    6. Remaining non-train drugs → val.
    7. Project drug assignments to pair indices.

    Returns
    -------
    dict with ``train``, ``val``, ``test`` index arrays and metadata.
    """
    rng = np.random.RandomState(seed)
    lo_dist, hi_dist = distance_band

    all_drugs = sorted(df["drug_id"].astype(str).unique())
    n_drugs = len(all_drugs)
    drug_pair_count = df["drug_id"].astype(str).value_counts().to_dict()

    # Only use drugs that have fingerprints
    drugs_with_fp = [d for d in all_drugs if d in fp_map]
    drugs_no_fp = [d for d in all_drugs if d not in fp_map]

    if len(drugs_with_fp) < 5:
        raise ValueError(f"Too few drugs with fingerprints: {len(drugs_with_fp)}")

    # Compute Tanimoto similarity matrix for drugs_with_fp
    fp_indices = [fp_map[d] for d in drugs_with_fp]
    fp_sub = fp_matrix[fp_indices]
    sim_matrix = _tanimoto_matrix(fp_sub)
    drug_idx_local = {d: i for i, d in enumerate(drugs_with_fp)}

    # Step 1: select train drugs (high-connectivity first)
    n_train_drugs = max(3, int(n_drugs * train_frac))
    sorted_by_pairs = sorted(drugs_with_fp, key=lambda d: -drug_pair_count.get(d, 0))
    rng.shuffle(sorted_by_pairs)  # randomise among similar-count drugs
    sorted_by_pairs.sort(key=lambda d: -drug_pair_count.get(d, 0))

    train_drugs = set(sorted_by_pairs[:n_train_drugs])
    train_drugs.update(drugs_no_fp)  # drugs without FP → train
    remaining = [d for d in drugs_with_fp if d not in train_drugs]

    if not remaining:
        logger.warning("No remaining drugs for val/test — falling back to cold_drug")
        from .cold_drug_split import cold_drug_split
        return cold_drug_split(df, seed, train_frac, val_frac)

    # Step 2: compute nearest-train distance for remaining drugs
    train_local_indices = [drug_idx_local[d] for d in train_drugs if d in drug_idx_local]
    if not train_local_indices:
        from .cold_drug_split import cold_drug_split
        return cold_drug_split(df, seed, train_frac, val_frac)

    drug_nearest_dist = {}
    for d in remaining:
        d_idx = drug_idx_local[d]
        sims = sim_matrix[d_idx, train_local_indices]
        nearest_sim = float(np.max(sims))
        drug_nearest_dist[d] = 1.0 - nearest_sim

    # Step 3: select test drugs in the distance band (widen if needed)
    lo, hi = lo_dist, hi_dist
    test_drugs = set()
    n_total = len(df)
    n_test_target = int(n_total * (1.0 - train_frac - val_frac))

    for attempt in range(20):
        candidates = [
            d for d in remaining
            if lo <= drug_nearest_dist[d] <= hi
        ]
        test_pairs = sum(drug_pair_count.get(d, 0) for d in candidates)

        if test_pairs >= n_test_target * 0.3 or len(candidates) >= 2:
            # Good enough — assign candidates to test
            rng.shuffle(candidates)
            test_pairs_so_far = 0
            for d in candidates:
                if test_pairs_so_far >= n_test_target:
                    break
                test_drugs.add(d)
                test_pairs_so_far += drug_pair_count.get(d, 0)
            break

        # Widen band
        lo = max(0.0, lo - band_widen_step)
        hi = min(1.0, hi + band_widen_step)

    # Step 4: remaining → val
    val_drugs = set(remaining) - test_drugs

    # If val is empty, move some test drugs to val
    if not val_drugs and len(test_drugs) > 1:
        test_list = sorted(test_drugs)
        rng.shuffle(test_list)
        n_move = max(1, len(test_list) // 3)
        val_drugs = set(test_list[:n_move])
        test_drugs -= val_drugs

    # Log distance statistics
    if test_drugs:
        test_dists = [drug_nearest_dist[d] for d in test_drugs if d in drug_nearest_dist]
        logger.info(
            "tanimoto_stratified_cold: target_band=(%.2f, %.2f), "
            "actual_band=(%.3f, %.3f), test_drugs=%d, mean_dist=%.3f",
            lo_dist, hi_dist,
            min(test_dists) if test_dists else 0,
            max(test_dists) if test_dists else 0,
            len(test_drugs),
            np.mean(test_dists) if test_dists else 0,
        )
    if val_drugs:
        val_dists = [drug_nearest_dist.get(d, 0) for d in val_drugs]
        logger.info(
            "  val_drugs=%d, val_dist_range=(%.3f, %.3f)",
            len(val_drugs),
            min(val_dists) if val_dists else 0,
            max(val_dists) if val_dists else 0,
        )

    # Step 5: project to pair indices
    drug_split = {}
    for d in train_drugs:
        drug_split[d] = "train"
    for d in val_drugs:
        drug_split[d] = "val"
    for d in test_drugs:
        drug_split[d] = "test"

    split_indices: Dict[str, list] = {"train": [], "val": [], "test": []}
    for idx, row in df.iterrows():
        d = str(row["drug_id"])
        split_indices[drug_split.get(d, "train")].append(idx)

    result = {k: np.array(v, dtype=int) for k, v in split_indices.items()}

    # Store metadata for analysis
    result["_metadata"] = {
        "target_band": distance_band,
        "actual_band": (lo, hi),
        "test_drug_distances": {
            d: round(drug_nearest_dist.get(d, 0), 4)
            for d in sorted(test_drugs)
        },
        "n_train_drugs": len(train_drugs),
        "n_val_drugs": len(val_drugs),
        "n_test_drugs": len(test_drugs),
    }

    logger.info(
        "tanimoto_stratified_cold: train=%d pairs (%d drugs), "
        "val=%d pairs (%d drugs), test=%d pairs (%d drugs)",
        len(result["train"]), len(train_drugs),
        len(result["val"]), len(val_drugs),
        len(result["test"]), len(test_drugs),
    )
    return result
