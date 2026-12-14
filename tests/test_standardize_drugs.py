"""Tests for drug standardization."""

import pandas as pd
import pytest


def test_standardize_valid_smiles():
    from amrood.data.standardize_drugs import standardize_smiles
    result = standardize_smiles("c1ccccc1")
    assert result is not None
    assert isinstance(result, str)
    assert len(result) > 0


def test_standardize_invalid_smiles():
    from amrood.data.standardize_drugs import standardize_smiles
    assert standardize_smiles("NOT_A_SMILES_XYZ") is None


def test_standardize_salt_removal():
    from amrood.data.standardize_drugs import standardize_smiles
    result = standardize_smiles("CC(=O)[O-].[Na+]")
    assert result is not None
    assert "Na" not in result


def test_standardize_drugs_table():
    from amrood.data.standardize_drugs import standardize_drugs_table
    df = pd.DataFrame({
        "drug_id": ["D1", "D2", "D3"],
        "drug_name": ["a", "b", "c"],
        "smiles": ["c1ccccc1", "CCO", "INVALID_SMILES"],
    })
    std, fail = standardize_drugs_table(df)
    assert len(std) == 2
    assert len(fail) == 1
    assert "smiles_std" in std.columns
