"""S0 / B0: pair-random and isolate-random splits."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def pair_random_split(
    df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Randomly split isolate–drug pairs (no grouping constraint)."""
    rng = np.random.RandomState(seed)
    n = len(df)
    perm = rng.permutation(n)

    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    split = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }
    logger.info(
        "pair_random_split: train=%d, val=%d, test=%d",
        len(split["train"]), len(split["val"]), len(split["test"]),
    )
    return split
