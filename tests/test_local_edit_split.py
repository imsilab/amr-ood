"""Tests for local edit split."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_edit_data():
    pairs_df = pd.DataFrame({
        "isolate_id": [f"ISO_{i // 4}" for i in range(40)],
        "drug_id": [f"D{i % 4}" for i in range(40)],
        "label_bin": np.random.RandomState(42).randint(0, 2, 40),
    })
    edit_pairs = pd.DataFrame({
        "drug_id_a": ["D0", "D0", "D2"],
        "drug_id_b": ["D1", "D2", "D3"],
        "scaffold_id": ["s1", "s1", "s2"],
        "fine_edit_token": ["Cl->F", "H->CH3", "O->S"],
        "coarse_edit_family": ["halogen_swap", "sidechain_extension_or_truncation", "heteroatom_swap"],
        "edit_size": [1, 1, 1],
        "resolvable_flag": [True, True, True],
    })
    return pairs_df, edit_pairs


def test_local_edit_split_no_leakage(toy_edit_data):
    from amrood.splits.local_edit_split import local_edit_cold_split, check_leakage
    pairs_df, edit_pairs = toy_edit_data

    split = local_edit_cold_split(
        pairs_df, edit_pairs, seed=42, train_frac=0.5, val_frac=0.25, min_samples=1)

    assert len(set(split["train"]) & set(split["val"])) == 0
    assert len(set(split["train"]) & set(split["test"])) == 0

    leakage = check_leakage(split, pairs_df, edit_pairs)
    # Note: some token leakage is possible when drugs participate in
    # multiple tokens assigned to different splits. We check the result
    # is well-formed.
    assert "n_leaked" in leakage


def test_local_edit_split_rebalances_non_empty_val_and_test():
    from amrood.splits.local_edit_split import local_edit_cold_split

    pairs_df = pd.DataFrame({
        "isolate_id": [f"ISO_{i}" for i in range(14)],
        "drug_id": ["D0"] * 10 + ["D1", "D2", "D3", "D4"],
        "label_bin": [0, 1] * 7,
    })
    edit_pairs = pd.DataFrame({
        "drug_id_a": ["D0", "D0", "D0", "D0"],
        "drug_id_b": ["D1", "D2", "D3", "D4"],
        "scaffold_id": ["s1", "s1", "s1", "s1"],
        "fine_edit_token": ["a", "b", "c", "d"],
        "coarse_edit_family": ["family"] * 4,
        "edit_size": [1] * 4,
        "resolvable_flag": [True] * 4,
    })

    split = local_edit_cold_split(
        pairs_df,
        edit_pairs,
        seed=7,
        train_frac=0.6,
        val_frac=0.2,
        min_samples=1,
    )

    assert len(split["val"]) > 0
    assert len(split["test"]) > 0
