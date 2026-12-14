"""B1: phylogeny-aware split (lineage / clade disjoint across splits)."""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def phylogeny_aware_split(
    df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    group_col: str = "lineage",
) -> Optional[Dict[str, np.ndarray]]:
    """Split by phylogenetic group so that each group is in one partition.

    Returns ``None`` (with a warning) if *group_col* is not in *df*.
    """
    if group_col not in df.columns:
        logger.warning(
            "Column '%s' not found in DataFrame – skipping phylogeny split", group_col
        )
        return None

    rng = np.random.RandomState(seed)
    groups = df[group_col].fillna("__unknown__")
    unique_groups = np.array(groups.unique())
    rng.shuffle(unique_groups)

    n = len(unique_groups)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_groups = set(unique_groups[:n_train])
    val_groups = set(unique_groups[n_train : n_train + n_val])
    test_groups = set(unique_groups[n_train + n_val :])

    split = {
        "train": np.where(groups.isin(train_groups))[0],
        "val": np.where(groups.isin(val_groups))[0],
        "test": np.where(groups.isin(test_groups))[0],
    }
    logger.info(
        "phylogeny_aware_split (%s): train=%d (%d groups), val=%d (%d groups), test=%d (%d groups)",
        group_col,
        len(split["train"]), len(train_groups),
        len(split["val"]), len(val_groups),
        len(split["test"]), len(test_groups),
    )
    return split
