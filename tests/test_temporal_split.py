"""Test temporal split functionality."""

import numpy as np
import pandas as pd
import pytest

from amrood.splits.temporal_split import (
    auto_temporal_split,
    temporal_split,
    temporal_split_by_year,
)


@pytest.fixture
def temporal_data():
    """Create synthetic temporal AMR data."""
    np.random.seed(42)

    # Create isolates with collection dates spanning 2015-2020
    dates = pd.date_range("2015-01-01", "2020-12-31", periods=100)
    isolates = pd.DataFrame({
        "isolate_id": [f"iso_{i}" for i in range(100)],
        "collection_date": dates.strftime("%Y-%m-%d"),
        "species": "Escherichia coli",
    })

    # Create pairs (multiple drugs per isolate)
    pairs_list = []
    drugs = ["drug_A", "drug_B", "drug_C"]
    for _, iso in isolates.iterrows():
        for drug in drugs:
            pairs_list.append({
                "isolate_id": iso["isolate_id"],
                "drug_id": drug,
                "label_bin": np.random.choice([0, 1]),
            })
    pairs = pd.DataFrame(pairs_list).reset_index(drop=True)

    return pairs, isolates


def test_temporal_split_basic(temporal_data):
    """Test basic temporal split with explicit cutoffs."""
    pairs, isolates = temporal_data

    split = temporal_split(
        pairs=pairs,
        isolates=isolates,
        train_cutoff="2018-01-01",
        val_cutoff="2019-01-01",
        seed=42,
    )

    assert "train" in split
    assert "val" in split
    assert "test" in split

    # Check no overlap
    train_set = set(split["train"])
    val_set = set(split["val"])
    test_set = set(split["test"])

    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0

    # Check all pairs assigned
    total_assigned = len(split["train"]) + len(split["val"]) + len(split["test"])
    assert total_assigned == len(pairs)

    print(f"Train: {len(split['train'])}, Val: {len(split['val'])}, Test: {len(split['test'])}")


def test_temporal_split_isolate_disjoint(temporal_data):
    """Test that isolates are disjoint across splits."""
    pairs, isolates = temporal_data

    split = temporal_split(
        pairs=pairs,
        isolates=isolates,
        train_cutoff="2018-01-01",
        val_cutoff="2019-01-01",
        seed=42,
    )

    train_isolates = set(pairs.iloc[split["train"]]["isolate_id"])
    val_isolates = set(pairs.iloc[split["val"]]["isolate_id"])
    test_isolates = set(pairs.iloc[split["test"]]["isolate_id"])

    # No isolate should appear in multiple splits
    assert len(train_isolates & val_isolates) == 0
    assert len(train_isolates & test_isolates) == 0
    assert len(val_isolates & test_isolates) == 0

    print(f"Train isolates: {len(train_isolates)}")
    print(f"Val isolates: {len(val_isolates)}")
    print(f"Test isolates: {len(test_isolates)}")


def test_auto_temporal_split(temporal_data):
    """Test auto-determined temporal split."""
    pairs, isolates = temporal_data

    split = auto_temporal_split(
        pairs=pairs,
        isolates=isolates,
        train_frac=0.6,
        val_frac=0.2,
        seed=42,
    )

    assert "train" in split
    assert "val" in split
    assert "test" in split

    # Check approximate proportions (won't be exact due to discrete dates)
    total = len(split["train"]) + len(split["val"]) + len(split["test"])
    train_ratio = len(split["train"]) / total
    val_ratio = len(split["val"]) / total
    test_ratio = len(split["test"]) / total

    print(f"Split ratios: Train={train_ratio:.2f}, Val={val_ratio:.2f}, Test={test_ratio:.2f}")

    # Should be roughly within expected ranges
    assert 0.4 < train_ratio < 0.8
    assert 0.1 < val_ratio < 0.4
    assert 0.1 < test_ratio < 0.4


def test_temporal_split_by_year(temporal_data):
    """Test year-based temporal split."""
    pairs, isolates = temporal_data

    split = temporal_split_by_year(
        pairs=pairs,
        isolates=isolates,
        train_years=(2015, 2017),
        val_years=(2018, 2018),
        test_years=(2019, 2020),
        seed=42,
    )

    assert "train" in split
    assert "val" in split
    assert "test" in split

    # Verify temporal ordering
    train_isolates = pairs.iloc[split["train"]]["isolate_id"].unique()
    test_isolates = pairs.iloc[split["test"]]["isolate_id"].unique()

    train_dates = pd.to_datetime(
        isolates[isolates["isolate_id"].isin(train_isolates)]["collection_date"]
    )
    test_dates = pd.to_datetime(
        isolates[isolates["isolate_id"].isin(test_isolates)]["collection_date"]
    )

    # Train should be before test
    assert train_dates.max() < test_dates.min()
    print(f"Train max date: {train_dates.max().date()}")
    print(f"Test min date: {test_dates.min().date()}")


def test_temporal_split_missing_dates(temporal_data):
    """Test handling of missing collection dates."""
    pairs, isolates = temporal_data

    # Add some isolates without dates
    isolates_missing = isolates.copy()
    isolates_missing.loc[0:10, "collection_date"] = None

    split = temporal_split(
        pairs=pairs,
        isolates=isolates_missing,
        train_cutoff="2018-01-01",
        val_cutoff="2019-01-01",
        seed=42,
    )

    # Pairs with missing dates should be dropped
    total_assigned = len(split["train"]) + len(split["val"]) + len(split["test"])
    assert total_assigned < len(pairs)

    print(f"Dropped {len(pairs) - total_assigned} pairs due to missing dates")


def test_temporal_split_invalid_cutoffs(temporal_data):
    """Test error handling for invalid cutoffs."""
    pairs, isolates = temporal_data

    # train_cutoff >= val_cutoff should raise error
    with pytest.raises(ValueError, match="train_cutoff.*must be"):
        temporal_split(
            pairs=pairs,
            isolates=isolates,
            train_cutoff="2020-01-01",
            val_cutoff="2019-01-01",
            seed=42,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
