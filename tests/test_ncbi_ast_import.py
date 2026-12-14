"""Tests for NCBI AST import helpers."""

from pathlib import Path

import pandas as pd


def test_import_ncbi_ast_with_existing_drugs():
    from amrood.data.ncbi_ast import import_ncbi_ast

    ast_df = pd.DataFrame({
        "BioSample": ["SAMN0001", "SAMN0002", "SAMN0002", "SAMN0003"],
        "Scientific name": ["Escherichia coli"] * 4,
        "Antibiotic": ["ampicillin", "cefepime", "cefepime", "unknown_drug"],
        "Resistance phenotype": ["Resistant", "Susceptible", "Intermediate", "Resistant"],
        "MIC (mg/L)": ["32", "0.25", "1", "2"],
    })
    existing_drugs = pd.DataFrame({
        "drug_id": ["ampicillin", "cefepime"],
        "drug_name": ["ampicillin", "cefepime"],
        "smiles": ["CCO", "CCC"],
    })

    tables = import_ncbi_ast(ast_df, existing_drugs=existing_drugs, isolate_prefix="ncbi")

    assert len(tables["drugs"]) == 2
    assert len(tables["isolates"]) == 2
    assert len(tables["pairs"]) == 2
    assert set(tables["pairs"]["label_bin"]) == {0, 1}
    assert tables["pairs"]["isolate_id"].str.startswith("ncbi__").all()


def test_import_ncbi_ast_file_merge_with_existing_raw(tmp_path: Path):
    from amrood.data.ncbi_ast import import_ncbi_ast_file

    ast_path = tmp_path / "ncbi_ast.csv"
    ast_df = pd.DataFrame({
        "BioSample": ["SAMN1001"],
        "Scientific name": ["Klebsiella pneumoniae"],
        "Antibiotic": ["ampicillin"],
        "Resistance phenotype": ["Resistant"],
        "MIC": ["16"],
    })
    ast_df.to_csv(ast_path, index=False)

    base_dir = tmp_path / "base_raw"
    base_dir.mkdir()
    pd.DataFrame({
        "drug_id": ["ampicillin"],
        "drug_name": ["ampicillin"],
        "smiles": ["CCO"],
    }).to_csv(base_dir / "drugs.csv", index=False)
    pd.DataFrame({
        "isolate_id": ["base_1"],
        "species": ["Escherichia coli"],
    }).to_csv(base_dir / "isolates.csv", index=False)
    pd.DataFrame({
        "isolate_id": ["base_1"],
        "drug_id": ["ampicillin"],
        "label_bin": [0],
    }).to_csv(base_dir / "pairs.csv", index=False)
    pd.DataFrame({
        "isolate_id": ["base_1"],
        "gene_a": [1],
    }).to_csv(base_dir / "genome_features.csv", index=False)

    output_dir = tmp_path / "merged_raw"
    result = import_ncbi_ast_file(
        ast_path=ast_path,
        output_dir=output_dir,
        existing_drugs_path=base_dir / "drugs.csv",
        merge_with_raw_dir=base_dir,
    )

    merged_pairs = pd.read_csv(output_dir / "pairs.csv")
    merged_isolates = pd.read_csv(output_dir / "isolates.csv")
    merged_gf = pd.read_csv(output_dir / "genome_features.csv")

    assert len(result["imported"]["pairs"]) == 1
    assert len(result["saved"]["pairs"]) == 2
    assert len(merged_pairs) == 2
    assert len(merged_isolates) == 2
    assert "base_1" in set(merged_gf["isolate_id"])


def test_import_ncbi_ast_drops_missing_source_isolate():
    from amrood.data.ncbi_ast import import_ncbi_ast

    ast_df = pd.DataFrame({
        "BioSample": [pd.NA, "SAMN2001", ""],
        "Scientific name": ["Escherichia coli"] * 3,
        "Antibiotic": ["ampicillin", "ampicillin", "ampicillin"],
        "Resistance phenotype": ["Resistant", "Resistant", "Susceptible"],
    })
    existing_drugs = pd.DataFrame({
        "drug_id": ["ampicillin"],
        "drug_name": ["ampicillin"],
        "smiles": ["CCO"],
    })

    tables = import_ncbi_ast(ast_df, existing_drugs=existing_drugs)

    assert len(tables["isolates"]) == 1
    assert tables["isolates"]["isolate_id"].tolist() == ["ncbi_ast__SAMN2001"]
    assert len(tables["pairs"]) == 1


def test_import_ncbi_ast_uses_lookup_name_and_normalizes_collection_date():
    from amrood.data.ncbi_ast import import_ncbi_ast

    ast_df = pd.DataFrame({
        "BioSample": ["SAMN3001"],
        "Scientific name": ["Staphylococcus aureus"],
        "Antibiotic": ["benzylpenicillin"],
        "Resistance phenotype": ["Susceptible"],
        "Collection date": ["2020-07"],
    })
    existing_drugs = pd.DataFrame({
        "lookup_name": ["benzylpenicillin"],
        "drug_id": ["penicillin"],
        "drug_name": ["penicillin"],
        "smiles": ["PEN"],
    })

    tables = import_ncbi_ast(
        ast_df,
        existing_drugs=existing_drugs,
        isolate_prefix="ncbi_browser",
        source_dataset="ncbi_ast_browser",
    )

    assert tables["pairs"]["drug_id"].tolist() == ["penicillin"]
    assert tables["isolates"]["collection_date"].tolist() == ["2020-07-01"]
    assert tables["isolates"]["collection_date_source"].tolist() == ["ncbi_ast_browser_collection_date"]
    assert tables["isolates"]["source_dataset"].tolist() == ["ncbi_ast_browser"]


def test_import_ncbi_ast_drops_invalid_collection_date_strings():
    from amrood.data.ncbi_ast import import_ncbi_ast

    ast_df = pd.DataFrame({
        "BioSample": ["SAMN3002"],
        "Scientific name": ["Staphylococcus aureus"],
        "Antibiotic": ["benzylpenicillin"],
        "Resistance phenotype": ["Susceptible"],
        "Collection date": ["2012-01/2017-12"],
    })
    existing_drugs = pd.DataFrame({
        "lookup_name": ["benzylpenicillin"],
        "drug_id": ["penicillin"],
        "drug_name": ["penicillin"],
        "smiles": ["PEN"],
    })

    tables = import_ncbi_ast(ast_df, existing_drugs=existing_drugs)

    assert tables["isolates"]["collection_date"].isna().all()
    assert tables["isolates"]["collection_date_source"].tolist() == ["ncbi_ast_browser_collection_date"]


def test_merge_raw_tables_prefers_lower_priority_drug_rows():
    from amrood.data.ncbi_ast import merge_raw_tables

    base_tables = {
        "drugs": pd.DataFrame({
            "drug_id": ["amikacin"],
            "drug_name": ["amikacin"],
            "smiles": ["BASE"],
            "_merge_priority": [0],
        }),
        "isolates": pd.DataFrame({"isolate_id": ["iso_a"], "species": ["A"]}),
        "pairs": pd.DataFrame({"isolate_id": ["iso_a"], "drug_id": ["amikacin"], "label_bin": [1]}),
        "genome_features": pd.DataFrame({"isolate_id": ["iso_a"], "gene_a": [1]}),
    }
    extra_tables = {
        "drugs": pd.DataFrame({
            "drug_id": ["amikacin"],
            "drug_name": ["amikacin"],
            "smiles": ["EXTRA"],
            "_merge_priority": [3],
        }),
        "isolates": pd.DataFrame({"isolate_id": ["iso_b"], "species": ["B"]}),
        "pairs": pd.DataFrame({"isolate_id": ["iso_b"], "drug_id": ["amikacin"], "label_bin": [0]}),
        "genome_features": pd.DataFrame({"isolate_id": ["iso_b"], "gene_a": [0]}),
    }

    merged = merge_raw_tables(base_tables, extra_tables)

    assert merged["drugs"]["smiles"].tolist() == ["BASE"]
    assert merged["drugs"]["_merge_priority"].tolist() == [0]
