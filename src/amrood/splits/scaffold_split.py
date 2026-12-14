"""S2: scaffold-cold split (scaffold disjoint across train/val/test)."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def scaffold_cold_split(
    df: pd.DataFrame,
    scaffolds: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Split so that no scaffold appears in more than one partition.

    Uses a *greedy* assignment: scaffolds are sorted by the number of pairs
    they contribute (most common first), then each scaffold is placed in the
    split that is furthest below its target size.

    Parameters
    ----------
    scaffolds : DataFrame
        Columns: ``drug_id``, ``scaffold``.  Drugs with ``scaffold=NaN``
        are assigned to the training set.
    """
    # Map drug -> scaffold
    drug2scaffold = dict(zip(scaffolds["drug_id"], scaffolds["scaffold"]))
    df = df.copy()
    df["_scaffold"] = df["drug_id"].map(drug2scaffold)

    # Drugs without a scaffold go to train
    no_scaffold_mask = df["_scaffold"].isna()
    no_scaffold_idx = np.where(no_scaffold_mask)[0]

    # For drugs with scaffolds, sort scaffolds by frequency
    with_scaffold = df[~no_scaffold_mask]
    scaffold_counts = with_scaffold["_scaffold"].value_counts()
    sorted_scaffolds = scaffold_counts.index.tolist()

    rng = np.random.RandomState(seed)
    rng.shuffle(sorted_scaffolds)  # shuffle for randomness, then sort by size
    sorted_scaffolds.sort(key=lambda s: -scaffold_counts[s])

    n_total = len(with_scaffold)
    target = {
        "train": int(n_total * train_frac),
        "val": int(n_total * val_frac),
        "test": n_total - int(n_total * train_frac) - int(n_total * val_frac),
    }
    current = {"train": 0, "val": 0, "test": 0}
    assignment: Dict[str, str] = {}  # scaffold -> split

    for scaffold in sorted_scaffolds:
        # Pick the split that is most below its target
        deficit = {k: target[k] - current[k] for k in target}
        best = max(deficit, key=deficit.get)  # type: ignore[arg-type]
        assignment[scaffold] = best
        current[best] += int(scaffold_counts[scaffold])

    # Build index arrays
    train_idx, val_idx, test_idx = list(no_scaffold_idx), [], []
    for idx, row in with_scaffold.iterrows():
        part = assignment.get(row["_scaffold"], "train")
        if part == "train":
            train_idx.append(idx)
        elif part == "val":
            val_idx.append(idx)
        else:
            test_idx.append(idx)

    split = {
        "train": np.array(train_idx, dtype=int),
        "val": np.array(val_idx, dtype=int),
        "test": np.array(test_idx, dtype=int),
    }
    logger.info(
        "scaffold_cold_split: train=%d, val=%d, test=%d, scaffolds=%d",
        len(split["train"]), len(split["val"]), len(split["test"]),
        len(sorted_scaffolds),
    )
    return split
