"""Temporal train-validation-test split for time-aware generalization.

Based on: "Structure-Aware Robust Learning Improves Temporal Generalization
in Antibiotic Response Prediction"

The temporal split evaluates whether models trained on historical data can
predict future antibiotic responses under temporal drift.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def temporal_split(
    pairs: pd.DataFrame,
    isolates: pd.DataFrame,
    train_cutoff: str,
    val_cutoff: str,
    seed: int = 42,
    date_column: str = "collection_date",
    undated_to_train: bool = False,
) -> Dict[str, np.ndarray]:
    """Split data temporally: train < train_cutoff <= val < val_cutoff <= test.

    Args:
        pairs: DataFrame with (isolate_id, drug_id, label_bin, ...)
        isolates: DataFrame with (isolate_id, collection_date, ...)
        train_cutoff: ISO date string (e.g., "2020-01-01")
            - Train: date < train_cutoff
        val_cutoff: ISO date string (e.g., "2021-01-01")
            - Val: train_cutoff <= date < val_cutoff
            - Test: date >= val_cutoff
        seed: Random seed for shuffling within each split
        date_column: Column name in isolates table containing collection date
        undated_to_train: If True, pairs from isolates without dates are
            assigned to the training set instead of being dropped.

    Returns:
        dict with keys "train", "val", "test" → np.ndarray of pair indices

    Example:
        >>> split = temporal_split(
        ...     pairs=pairs,
        ...     isolates=isolates,
        ...     train_cutoff="2019-01-01",
        ...     val_cutoff="2020-01-01",
        ... )
        >>> train_pairs = pairs.iloc[split["train"]]
        >>> test_pairs = pairs.iloc[split["test"]]
    """
    np.random.seed(seed)

    # Validate
    if date_column not in isolates.columns:
        raise ValueError(
            f"Isolates table missing '{date_column}' column. "
            f"Available: {list(isolates.columns)}"
        )

    if "isolate_id" not in pairs.columns or "isolate_id" not in isolates.columns:
        raise ValueError("Both pairs and isolates must have 'isolate_id' column")

    # Parse dates
    isolates = isolates.copy()
    isolates["_date_parsed"] = pd.to_datetime(isolates[date_column], errors="coerce")
    isolates_with_date = isolates[isolates["_date_parsed"].notna()].copy()

    if len(isolates_with_date) == 0:
        raise ValueError(
            f"No valid dates found in '{date_column}' column. "
            "Make sure collection_date is in ISO format (YYYY-MM-DD)."
        )

    n_missing = len(isolates) - len(isolates_with_date)
    if n_missing > 0:
        logger.warning(
            f"Dropping {n_missing}/{len(isolates)} isolates with missing/invalid dates"
        )

    # Convert cutoffs
    train_cutoff_dt = pd.to_datetime(train_cutoff)
    val_cutoff_dt = pd.to_datetime(val_cutoff)

    if train_cutoff_dt >= val_cutoff_dt:
        raise ValueError(
            f"train_cutoff ({train_cutoff}) must be < val_cutoff ({val_cutoff})"
        )

    # Assign isolates to temporal splits
    isolates_with_date["_split"] = "test"  # default
    isolates_with_date.loc[
        isolates_with_date["_date_parsed"] < train_cutoff_dt, "_split"
    ] = "train"
    isolates_with_date.loc[
        (isolates_with_date["_date_parsed"] >= train_cutoff_dt)
        & (isolates_with_date["_date_parsed"] < val_cutoff_dt),
        "_split",
    ] = "val"

    isolate_split_map = dict(zip(isolates_with_date["isolate_id"], isolates_with_date["_split"]))

    # Map pairs to splits via isolate_id
    pairs = pairs.copy()
    pairs["_split"] = pairs["isolate_id"].map(isolate_split_map)

    # Handle pairs without valid isolate dates
    if undated_to_train:
        n_undated = pairs["_split"].isna().sum()
        if n_undated > 0:
            pairs.loc[pairs["_split"].isna(), "_split"] = "train"
            logger.info(
                "Assigned %d/%d undated pairs to training set",
                n_undated, len(pairs),
            )
        pairs_with_split = pairs
    else:
        pairs_with_split = pairs[pairs["_split"].notna()].copy()
        n_dropped = len(pairs) - len(pairs_with_split)
        if n_dropped > 0:
            logger.warning(
                f"Dropped {n_dropped}/{len(pairs)} pairs due to missing isolate dates"
            )

    # Extract indices
    train_idx = pairs_with_split[pairs_with_split["_split"] == "train"].index.to_numpy()
    val_idx = pairs_with_split[pairs_with_split["_split"] == "val"].index.to_numpy()
    test_idx = pairs_with_split[pairs_with_split["_split"] == "test"].index.to_numpy()

    # Shuffle within each split
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)

    # Log summary
    logger.info(
        f"Temporal split ({train_cutoff} / {val_cutoff}):"
    )
    logger.info(f"  Train (< {train_cutoff}): {len(train_idx):,} pairs")
    logger.info(f"  Val ({train_cutoff} - {val_cutoff}): {len(val_idx):,} pairs")
    logger.info(f"  Test (>= {val_cutoff}): {len(test_idx):,} pairs")

    # Date range per split
    for split_name, split_idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        if len(split_idx) > 0:
            split_isolates = pairs_with_split.loc[split_idx, "isolate_id"].unique()
            split_dates = isolates_with_date[
                isolates_with_date["isolate_id"].isin(split_isolates)
            ]["_date_parsed"]
            date_min = split_dates.min()
            date_max = split_dates.max()
            logger.info(f"    {split_name.capitalize()} date range: {date_min.date()} to {date_max.date()}")

    return {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }


def quantile_temporal_split(
    pairs: pd.DataFrame,
    isolates: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
    date_column: str = "collection_date",
    undated_to_train: bool = False,
) -> Dict[str, np.ndarray]:
    """Temporal split that targets exact train/val/test count ratios.

    When a single day straddles a boundary (e.g., one bulk-upload day spans
    the 60% mark), pairs from that day are randomly assigned to the two
    adjacent partitions so the overall counts match the requested fractions.
    """
    rng = np.random.RandomState(seed)

    isolates = isolates.copy()
    isolates["_date_parsed"] = pd.to_datetime(isolates[date_column], errors="coerce")
    dated_iso = isolates[isolates["_date_parsed"].notna()]

    n_missing = len(isolates) - len(dated_iso)
    if n_missing > 0:
        logger.warning("Dropping %d/%d isolates with missing/invalid dates", n_missing, len(isolates))

    iso_date_map = dict(zip(dated_iso["isolate_id"], dated_iso["_date_parsed"]))

    pairs = pairs.copy()
    pairs["_date"] = pairs["isolate_id"].map(iso_date_map)

    if undated_to_train:
        undated_mask = pairs["_date"].isna()
        undated_idx = pairs.index[undated_mask].to_numpy()
        dated_pairs = pairs[~undated_mask].copy()
    else:
        dated_pairs = pairs[pairs["_date"].notna()].copy()
        n_dropped = len(pairs) - len(dated_pairs)
        if n_dropped > 0:
            logger.warning("Dropped %d/%d pairs due to missing isolate dates", n_dropped, len(pairs))
        undated_idx = np.array([], dtype=int)

    total = len(dated_pairs)
    target_train = int(total * train_frac)
    target_val = int(total * val_frac)

    dated_pairs = dated_pairs.sort_values("_date")
    sorted_idx = dated_pairs.index.to_numpy()
    sorted_dates = dated_pairs["_date"].values

    unique_dates = np.unique(sorted_dates)

    train_idx_list, val_idx_list, test_idx_list = [], [], []
    assigned = 0

    for d in unique_dates:
        day_mask = sorted_dates == d
        day_indices = sorted_idx[day_mask]
        day_count = len(day_indices)

        if assigned + day_count <= target_train:
            train_idx_list.append(day_indices)
            assigned += day_count
        elif assigned < target_train:
            need = target_train - assigned
            rng.shuffle(day_indices)
            train_idx_list.append(day_indices[:need])
            val_idx_list.append(day_indices[need:])
            assigned += day_count
            logger.info(
                "Boundary day %s: %d pairs split %d→train, %d→val",
                pd.Timestamp(d).date(), day_count, need, day_count - need,
            )
        elif assigned < target_train + target_val:
            remaining_for_val = (target_train + target_val) - assigned
            if day_count <= remaining_for_val:
                val_idx_list.append(day_indices)
            else:
                rng.shuffle(day_indices)
                val_idx_list.append(day_indices[:remaining_for_val])
                test_idx_list.append(day_indices[remaining_for_val:])
                logger.info(
                    "Boundary day %s: %d pairs split %d→val, %d→test",
                    pd.Timestamp(d).date(), day_count, remaining_for_val, day_count - remaining_for_val,
                )
            assigned += day_count
        else:
            test_idx_list.append(day_indices)
            assigned += day_count

    train_idx = np.concatenate(train_idx_list) if train_idx_list else np.array([], dtype=int)
    val_idx = np.concatenate(val_idx_list) if val_idx_list else np.array([], dtype=int)
    test_idx = np.concatenate(test_idx_list) if test_idx_list else np.array([], dtype=int)

    if undated_to_train and len(undated_idx) > 0:
        train_idx = np.concatenate([train_idx, undated_idx])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    logger.info("Quantile temporal split (%.0f/%.0f/%.0f):", train_frac*100, val_frac*100, (1-train_frac-val_frac)*100)
    logger.info("  Train: %d (%.1f%%)", len(train_idx), len(train_idx)/total*100)
    logger.info("  Val: %d (%.1f%%)", len(val_idx), len(val_idx)/total*100)
    logger.info("  Test: %d (%.1f%%)", len(test_idx), len(test_idx)/total*100)

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def auto_temporal_split(
    pairs: pd.DataFrame,
    isolates: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
    date_column: str = "collection_date",
    undated_to_train: bool = False,
) -> Dict[str, np.ndarray]:
    """Automatically determine temporal cutoffs based on date distribution.

    Args:
        pairs: DataFrame with (isolate_id, drug_id, label_bin, ...)
        isolates: DataFrame with (isolate_id, collection_date, ...)
        train_frac: Fraction of time range for training (default: 0.6)
        val_frac: Fraction of time range for validation (default: 0.2)
            - Test gets remaining (1 - train_frac - val_frac)
        seed: Random seed
        date_column: Column name in isolates table containing collection date

    Returns:
        dict with keys "train", "val", "test" → np.ndarray of pair indices

    Note:
        Cutoffs are determined by the date range of isolates, NOT by counts.
        This ensures true temporal separation.
    """
    # Parse dates
    isolates = isolates.copy()
    isolates["_date_parsed"] = pd.to_datetime(isolates[date_column], errors="coerce")
    isolates_with_date = isolates[isolates["_date_parsed"].notna()].copy()

    if len(isolates_with_date) == 0:
        raise ValueError(
            f"No valid dates found in '{date_column}' column. "
            "Make sure collection_date is in ISO format."
        )

    # Determine date range
    date_min = isolates_with_date["_date_parsed"].min()
    date_max = isolates_with_date["_date_parsed"].max()
    date_range = (date_max - date_min).days

    if date_range <= 0:
        raise ValueError(
            f"Insufficient date range: all samples from {date_min.date()}. "
            "Temporal split requires data spanning multiple time periods."
        )

    # Calculate cutoffs
    train_days = int(date_range * train_frac)
    val_days = int(date_range * val_frac)

    train_cutoff = date_min + pd.Timedelta(days=train_days)
    val_cutoff = train_cutoff + pd.Timedelta(days=val_days)

    logger.info(f"Auto-determined temporal cutoffs:")
    logger.info(f"  Date range: {date_min.date()} to {date_max.date()} ({date_range} days)")
    logger.info(f"  Train cutoff: {train_cutoff.date()} ({train_frac:.0%} of range)")
    logger.info(f"  Val cutoff: {val_cutoff.date()} (+ {val_frac:.0%})")

    return temporal_split(
        pairs=pairs,
        isolates=isolates,
        train_cutoff=train_cutoff.strftime("%Y-%m-%d"),
        val_cutoff=val_cutoff.strftime("%Y-%m-%d"),
        seed=seed,
        date_column=date_column,
        undated_to_train=undated_to_train,
    )


def temporal_split_by_year(
    pairs: pd.DataFrame,
    isolates: pd.DataFrame,
    train_years: Tuple[int, int],
    val_years: Tuple[int, int],
    test_years: Tuple[int, int],
    seed: int = 42,
    date_column: str = "collection_date",
    undated_to_train: bool = False,
) -> Dict[str, np.ndarray]:
    """Split data by year ranges.

    Args:
        pairs: DataFrame with (isolate_id, drug_id, label_bin, ...)
        isolates: DataFrame with (isolate_id, collection_date, ...)
        train_years: (start_year, end_year) inclusive for training
        val_years: (start_year, end_year) inclusive for validation
        test_years: (start_year, end_year) inclusive for testing
        seed: Random seed
        date_column: Column name in isolates table containing collection date

    Example:
        >>> split = temporal_split_by_year(
        ...     pairs=pairs,
        ...     isolates=isolates,
        ...     train_years=(2015, 2018),
        ...     val_years=(2019, 2019),
        ...     test_years=(2020, 2023),
        ... )
    """
    train_cutoff = f"{train_years[1] + 1}-01-01"
    val_cutoff = f"{val_years[1] + 1}-01-01"

    logger.info(
        f"Temporal split by years: "
        f"Train={train_years}, Val={val_years}, Test={test_years}"
    )

    return temporal_split(
        pairs=pairs,
        isolates=isolates,
        train_cutoff=train_cutoff,
        val_cutoff=val_cutoff,
        seed=seed,
        date_column=date_column,
        undated_to_train=undated_to_train,
    )
