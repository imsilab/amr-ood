"""Tests for identifier normalization across CSV loading and pair building."""

from pathlib import Path

import pandas as pd


def test_load_table_normalizes_identifier_columns(tmp_path: Path):
    from amrood.utils.io import load_table

    csv_path = tmp_path / "pairs.csv"
    pd.DataFrame({
        "isolate_id": [562.0, "562.145027", "SAMN1"],
        "drug_id": [1.0, "cefepime", "ampicillin"],
        "label_bin": [1, 0, 1],
        "mic": [4.0, 2.0, 8.0],
    }).to_csv(csv_path, index=False)

    loaded = load_table(csv_path)

    assert loaded["isolate_id"].tolist() == ["562", "562.145027", "SAMN1"]
    assert loaded["drug_id"].tolist() == ["1", "cefepime", "ampicillin"]
    assert loaded["mic"].dtype.kind in {"f", "i"}


def test_build_pair_dataset_drops_tied_duplicate_ids_after_normalization():
    from amrood.data.pair_dataset import build_pair_dataset

    pairs_df = pd.DataFrame({
        "isolate_id": [562.0, "562"],
        "drug_id": [1.0, "1"],
        "label_bin": [0, 1],
    })
    drugs_df = pd.DataFrame({
        "drug_id": ["1"],
        "drug_name": ["ampicillin"],
        "smiles": ["CCO"],
    })
    isolates_df = pd.DataFrame({
        "isolate_id": ["562"],
        "species": ["Escherichia coli"],
    })

    result = build_pair_dataset(
        pairs_df=pairs_df,
        drugs_df=drugs_df,
        isolates_df=isolates_df,
        genome_df=None,
        config={"single_agent_only": False, "species_filter": None},
    )

    assert result.empty


def test_build_pair_dataset_keeps_majority_label_after_normalization():
    from amrood.data.pair_dataset import build_pair_dataset

    pairs_df = pd.DataFrame({
        "isolate_id": [562.0, "562", "562"],
        "drug_id": [1.0, "1", "1"],
        "label_bin": [1, 1, 0],
    })
    drugs_df = pd.DataFrame({
        "drug_id": ["1"],
        "drug_name": ["ampicillin"],
        "smiles": ["CCO"],
    })
    isolates_df = pd.DataFrame({
        "isolate_id": ["562"],
        "species": ["Escherichia coli"],
    })

    result = build_pair_dataset(
        pairs_df=pairs_df,
        drugs_df=drugs_df,
        isolates_df=isolates_df,
        genome_df=None,
        config={"single_agent_only": False, "species_filter": None},
    )

    assert len(result) == 1
    assert result.iloc[0]["isolate_id"] == "562"
    assert result.iloc[0]["drug_id"] == "1"
    assert result.iloc[0]["label_bin"] == 1
