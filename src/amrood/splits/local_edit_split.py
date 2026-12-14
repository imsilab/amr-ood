"""S3: local-edit-cold split — true local-edit OOD.

Key constraint
--------------
Val/test drugs must be:
  1. **Cold** — never seen in train
  2. **Edit-connected** — at least one MMP (edit) neighbor IS in train

This ensures the benchmark actually measures local-edit OOD: predicting
resistance for a novel drug whose structurally similar neighbour was
observed during training.

Drugs outside the edit graph go to train (they have no edit anchor).
"""

import logging
from collections import defaultdict
from typing import Any, Dict, Set

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _move_smallest_drug(
    source: Set[str],
    target: Set[str],
    drug_pair_count: Dict[str, int],
) -> bool:
    """Move the smallest held-out drug between splits to avoid empty val/test."""
    if len(source) <= 1:
        return False
    candidate = min(source, key=lambda drug_id: (drug_pair_count.get(drug_id, 0), drug_id))
    source.remove(candidate)
    target.add(candidate)
    return True


def local_edit_cold_split(
    df: pd.DataFrame,
    edit_pairs: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    min_samples: int = 5,
    fallback_to_family: bool = True,
) -> Dict[str, np.ndarray]:
    """Split pairs so that val/test drugs are cold with edit-neighbor in train.

    Algorithm
    ---------
    1. Build the edit-neighbour graph from the MMP pairs.
    2. Every drug outside the graph goes to train (no edit anchor).
    3. ``max(1, int(train_frac * |D_E|))`` graph drugs, shuffled under *seed*,
       initialise the training anchors.
    4. The remaining drugs are traversed in a second seeded order. A drug with
       no training-side neighbour at that moment joins train; otherwise all of
       its pairs go to whichever of val/test is furthest below its target,
       measured as the fraction of that target already filled. A drug reached
       once both folds are at or above target returns to train.
    5. If either held-out fold is empty at the end, the smallest drug of the
       other is moved into it, so both are always non-empty.
    6. Project drug-level assignments to pair indices.
    """
    rng = np.random.RandomState(seed)

    if edit_pairs.empty:
        logger.warning("No edit pairs provided – falling back to cold_drug_split")
        from .cold_drug_split import cold_drug_split
        return cold_drug_split(df, seed, train_frac, val_frac)

    # --- 1. Build edit-neighbor graph ---
    edit_neighbours: Dict[str, Set[str]] = defaultdict(set)
    for _, row in edit_pairs.iterrows():
        a, b = str(row["drug_id_a"]), str(row["drug_id_b"])
        edit_neighbours[a].add(b)
        edit_neighbours[b].add(a)

    edit_drugs = set(edit_neighbours.keys())
    all_drugs = set(df["drug_id"].astype(str).unique())

    # --- 2. Non-edit drugs → train ---
    non_edit_drugs = all_drugs - edit_drugs
    logger.info("Edit graph: %d drugs, non-edit: %d drugs → all to train",
                len(edit_drugs), len(non_edit_drugs))

    # --- 3. Greedy selection of val/test from edit-graph drugs ---
    # Count pairs per drug for sizing
    drug_pair_count = df["drug_id"].astype(str).value_counts().to_dict()

    # Start: all edit-graph drugs are candidates.
    edit_drug_list = sorted(edit_drugs)
    rng.shuffle(edit_drug_list)

    # Deterministic pre-ordering by pair count.
    edit_drug_list.sort(key=lambda d: drug_pair_count.get(d, 0))

    n_total = len(df)
    n_val_target = int(n_total * val_frac)
    n_test_target = int(n_total * (1.0 - train_frac - val_frac))

    train_drugs: Set[str] = set(non_edit_drugs)
    val_drugs: Set[str] = set()
    test_drugs: Set[str] = set()
    val_pairs_count = 0
    test_pairs_count = 0

    # Anchors: train_frac of the edit-graph drugs go to train, so the remaining
    # drugs can find an edit neighbour there. Selected at random rather than by
    # pair count, so val/test also receive drugs with enough pairs to score.
    n_train_edit = max(1, int(len(edit_drug_list) * train_frac))

    rng.shuffle(edit_drug_list)
    initial_train = set(edit_drug_list[:n_train_edit])
    remaining = edit_drug_list[n_train_edit:]

    train_drugs |= initial_train

    # Second pass: assign remaining drugs to val/test if they have
    # at least one edit-neighbor in train
    rng.shuffle(remaining)
    for d in remaining:
        has_train_neighbour = any(nb in train_drugs for nb in edit_neighbours[d])
        n_pairs = drug_pair_count.get(d, 0)

        if not has_train_neighbour:
            # No edit anchor → must go to train
            train_drugs.add(d)
            continue

        # Assign to the held-out split that is currently furthest behind target.
        val_fill = val_pairs_count / max(n_val_target, 1)
        test_fill = test_pairs_count / max(n_test_target, 1)
        if val_fill <= test_fill:
            val_drugs.add(d)
            val_pairs_count += n_pairs
        elif test_fill < 1.0:
            test_drugs.add(d)
            test_pairs_count += n_pairs
        elif val_fill < 1.0:
            val_drugs.add(d)
            val_pairs_count += n_pairs
        else:
            train_drugs.add(d)

    # Verify: every val/test drug has at least one train edit-neighbor
    for d in val_drugs | test_drugs:
        train_neighbours = edit_neighbours[d] & train_drugs
        if not train_neighbours:
            logger.warning("Drug %s in val/test has no train edit-neighbor! Moving to train.", d)
            if d in val_drugs:
                val_drugs.remove(d)
            else:
                test_drugs.remove(d)
            train_drugs.add(d)

    if not val_drugs and _move_smallest_drug(test_drugs, val_drugs, drug_pair_count):
        logger.info("Rebalanced local_edit_cold split to keep validation non-empty")
    if not test_drugs and _move_smallest_drug(val_drugs, test_drugs, drug_pair_count):
        logger.info("Rebalanced local_edit_cold split to keep test non-empty")

    logger.info(
        "local_edit_cold_split: train_drugs=%d (edit=%d, non_edit=%d), "
        "val_drugs=%d, test_drugs=%d",
        len(train_drugs), len(train_drugs & edit_drugs), len(non_edit_drugs),
        len(val_drugs), len(test_drugs),
    )

    # Log edit-neighbor connectivity
    for split_name, split_drugs in [("val", val_drugs), ("test", test_drugs)]:
        for d in sorted(split_drugs):
            train_nbs = edit_neighbours[d] & train_drugs
            logger.info("  %s drug %s: %d train edit-neighbors %s",
                        split_name, d, len(train_nbs), sorted(train_nbs))

    # --- 5. Project to pair indices ---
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
    logger.info(
        "local_edit_cold_split: train=%d pairs, val=%d pairs, test=%d pairs",
        len(result["train"]), len(result["val"]), len(result["test"]),
    )
    return result


def check_leakage(
    split: Dict[str, np.ndarray],
    df: pd.DataFrame,
    edit_pairs: pd.DataFrame,
) -> Dict[str, Any]:
    """Check local-edit-cold split correctness.

    Verifies:
    1. No drug appears in multiple splits (cold-drug property).
    2. Every val/test drug has at least one edit-neighbor in train.
    """
    part_drugs: Dict[str, set] = {}
    for part_name, indices in split.items():
        part_drugs[part_name] = set(df.iloc[indices]["drug_id"].astype(str))

    # Check 1: drug-level disjointness
    leaked_drugs = []
    for d in part_drugs.get("val", set()) | part_drugs.get("test", set()):
        if d in part_drugs.get("train", set()):
            leaked_drugs.append(d)

    # Check 2: edit-neighbor connectivity
    edit_neighbours: Dict[str, set] = defaultdict(set)
    for _, row in edit_pairs.iterrows():
        a, b = str(row["drug_id_a"]), str(row["drug_id_b"])
        edit_neighbours[a].add(b)
        edit_neighbours[b].add(a)

    disconnected = []
    train_drugs = part_drugs.get("train", set())
    for split_name in ("val", "test"):
        for d in part_drugs.get(split_name, set()):
            train_nbs = edit_neighbours.get(d, set()) & train_drugs
            if not train_nbs:
                disconnected.append((split_name, d))

    issues = []
    if leaked_drugs:
        issues.append(f"{len(leaked_drugs)} drugs appear in both train and val/test")
    if disconnected:
        issues.append(f"{len(disconnected)} val/test drugs have no train edit-neighbor")

    summary = "; ".join(issues) if issues else "OK: all val/test drugs are cold with train edit-neighbors"
    logger.info("Leakage check: %s", summary)

    return {
        "leaked_drugs": leaked_drugs,
        "disconnected_drugs": disconnected,
        "n_leaked": len(leaked_drugs),
        "n_disconnected": len(disconnected),
        "summary": summary,
    }
