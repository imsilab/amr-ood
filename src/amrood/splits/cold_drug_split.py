"""S1: cold-drug split (drug_id disjoint across train/val/test)."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def cold_drug_split(
    df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Split so that each drug_id appears in exactly one partition."""
    rng = np.random.RandomState(seed)
    drug_ids = np.array(df["drug_id"].unique())
    rng.shuffle(drug_ids)

    n = len(drug_ids)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_drugs = set(drug_ids[:n_train])
    val_drugs = set(drug_ids[n_train : n_train + n_val])
    test_drugs = set(drug_ids[n_train + n_val :])

    split = {
        "train": np.where(df["drug_id"].isin(train_drugs))[0],
        "val": np.where(df["drug_id"].isin(val_drugs))[0],
        "test": np.where(df["drug_id"].isin(test_drugs))[0],
    }
    logger.info(
        "cold_drug_split: train=%d (%d drugs), val=%d (%d drugs), test=%d (%d drugs)",
        len(split["train"]), len(train_drugs),
        len(split["val"]), len(val_drugs),
        len(split["test"]), len(test_drugs),
    )
    return split
