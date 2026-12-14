"""S4: cold-species split — leave-one-species-out for cross-species generalization."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def cold_species_split(
    df: pd.DataFrame,
    test_species: str,
    seed: int = 42,
    val_frac: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Leave one species entirely in the test set.

    Parameters
    ----------
    df : pairs DataFrame with a 'species' column
    test_species : species name to hold out for testing
    seed : random seed for train/val split of remaining data
    val_frac : fraction of remaining data for validation

    Returns
    -------
    dict with 'train', 'val', 'test' index arrays
    """
    if "species" not in df.columns:
        raise ValueError("DataFrame must have a 'species' column for cold_species_split")

    test_mask = df["species"] == test_species
    n_test = test_mask.sum()
    if n_test == 0:
        raise ValueError(f"Species '{test_species}' not found in data. "
                         f"Available: {sorted(df['species'].unique())}")

    remaining_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]

    # Split remaining into train/val
    rng = np.random.RandomState(seed)
    rng.shuffle(remaining_idx)
    n_val = int(len(remaining_idx) * val_frac)
    val_idx = remaining_idx[:n_val]
    train_idx = remaining_idx[n_val:]

    split = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }

    remaining_species = df.loc[~test_mask, "species"].nunique()
    logger.info(
        "cold_species_split: test_species=%s, train=%d (%d species), val=%d, test=%d",
        test_species, len(train_idx), remaining_species, len(val_idx), len(test_idx),
    )
    return split
