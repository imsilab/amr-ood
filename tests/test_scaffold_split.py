"""Tests for scaffold split."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_data():
    scaffolds = pd.DataFrame({
        "drug_id": [f"D{i}" for i in range(8)],
        "smiles": ["c1ccccc1"] * 8,
        "scaffold": ["sA", "sA", "sB", "sB", "sC", "sC", "sD", "sD"],
    })
    rows = []
    for iso in range(20):
        for d in range(8):
            rows.append({"isolate_id": f"ISO_{iso}", "drug_id": f"D{d}",
                         "label_bin": np.random.randint(0, 2)})
    return pd.DataFrame(rows), scaffolds


def test_scaffold_split_disjoint(toy_data):
    from amrood.splits.scaffold_split import scaffold_cold_split
    pairs_df, scaffolds = toy_data
    split = scaffold_cold_split(pairs_df, scaffolds, seed=42, train_frac=0.5, val_frac=0.25)

    assert len(set(split["train"]) & set(split["val"])) == 0
    assert len(set(split["train"]) & set(split["test"])) == 0
    assert len(set(split["val"]) & set(split["test"])) == 0

    all_idx = set(split["train"]) | set(split["val"]) | set(split["test"])
    assert all_idx == set(range(len(pairs_df)))

    # Scaffold disjointness
    train_drugs = set(pairs_df.iloc[split["train"]]["drug_id"])
    val_drugs = set(pairs_df.iloc[split["val"]]["drug_id"])
    test_drugs = set(pairs_df.iloc[split["test"]]["drug_id"])

    train_sc = set(scaffolds[scaffolds["drug_id"].isin(train_drugs)]["scaffold"])
    val_sc = set(scaffolds[scaffolds["drug_id"].isin(val_drugs)]["scaffold"])
    test_sc = set(scaffolds[scaffolds["drug_id"].isin(test_drugs)]["scaffold"])

    assert len(train_sc & val_sc) == 0
    assert len(train_sc & test_sc) == 0
    assert len(val_sc & test_sc) == 0
