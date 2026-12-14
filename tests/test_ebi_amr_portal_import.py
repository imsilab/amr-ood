"""Tests for EBI AMR Portal import helpers."""

import pandas as pd


def test_import_ebi_amr_portal_filters_existing_sources_and_builds_raw_tables():
    from amrood.data.ebi_amr_portal import import_ebi_amr_portal

    phenotype = pd.DataFrame({
        "BioSample_ID": ["SAM1", "SAM2", "SAM3", "SAM4"],
        "assembly_ID": ["GCA_1", "GCA_2", "GCA_3", "GCA_4"],
        "SRA_accession": ["SRR1", "SRR2", "SRR3", "SRR4"],
        "collection_year": [2020, 2021, 2022, 2023],
        "species": ["Escherichia coli", "Escherichia coli", "Klebsiella pneumoniae", "Escherichia coli"],
        "antibiotic_name": ["ampicillin", "ampicillin", "cefepime", "cefepime"],
        "resistance_phenotype": ["resistant", "susceptible", "intermediate", "susceptible"],
        "database": ["NARMS", "PATRIC", "COMPARE_ML", "pathogenwatch"],
        "measurement": ["4", "2", "1", "0.5"],
    })
    drug_reference = pd.DataFrame({
        "drug_id": ["ampicillin", "cefepime"],
        "drug_name": ["ampicillin", "cefepime"],
        "smiles": ["CCO", "CCC"],
    })

    tables = import_ebi_amr_portal(
        phenotype,
        drug_reference=drug_reference,
        allowed_species=["Escherichia coli"],
        exclude_database_regex=r"PATRIC|NCBI_antibiogram|NDARO",
    )

    assert len(tables["drugs"]) == 2
    assert len(tables["isolates"]) == 2
    assert len(tables["pairs"]) == 2
    assert set(tables["pairs"]["source_database"]) == {"NARMS", "pathogenwatch"}
    assert tables["isolates"]["collection_date"].tolist() == ["2020-01-01", "2023-01-01"]
    assert tables["isolates"]["collection_date_source"].eq("ebi_amr_portal_collection_year").all()
    assert tables["pairs"]["label_bin"].tolist() == [1, 0]


def test_import_ebi_amr_portal_keeps_novel_drugs_from_excluded_sources():
    from amrood.data.ebi_amr_portal import import_ebi_amr_portal

    phenotype = pd.DataFrame({
        "BioSample_ID": ["SAM1", "SAM2"],
        "assembly_ID": ["GCA_1", "GCA_2"],
        "collection_year": [2020, 2021],
        "species": ["Escherichia coli", "Escherichia coli"],
        "antibiotic_name": ["ampicillin", "gatifloxacin"],
        "resistance_phenotype": ["resistant", "susceptible"],
        "database": ["PATRIC", "PATRIC"],
    })
    baseline_reference = pd.DataFrame({
        "drug_id": ["ampicillin"],
        "drug_name": ["ampicillin"],
        "smiles": ["CCO"],
    })
    expanded_reference = pd.DataFrame({
        "lookup_name": ["ampicillin", "gatifloxacin"],
        "drug_id": ["ampicillin", "gatifloxacin"],
        "drug_name": ["ampicillin", "gatifloxacin"],
        "smiles": ["CCO", "CCC"],
    })

    tables = import_ebi_amr_portal(
        phenotype,
        drug_reference=expanded_reference,
        baseline_drug_reference=baseline_reference,
        allowed_species=["Escherichia coli"],
        exclude_database_regex=r"PATRIC",
    )

    assert len(tables["pairs"]) == 1
    assert tables["pairs"]["drug_id"].tolist() == ["gatifloxacin"]


def test_filter_release_table_handles_missing_assembly_column():
    from amrood.data.ebi_amr_portal import filter_release_table

    phenotype = pd.DataFrame({
        "BioSample_ID": ["SAM1", "SAM2"],
        "species": ["Escherichia coli", "Escherichia coli"],
        "antibiotic_name": ["ampicillin", "ampicillin"],
        "resistance_phenotype": ["resistant", "susceptible"],
        "collection_year": [2020, 2021],
        "database": ["NARMS", "NARMS"],
    })
    drug_reference = pd.DataFrame({
        "drug_id": ["ampicillin"],
        "drug_name": ["ampicillin"],
        "smiles": ["CCO"],
    })

    filtered = filter_release_table(
        phenotype,
        allowed_species=None,
        drug_reference=drug_reference,
        baseline_drug_reference=drug_reference,
    )

    assert filtered["_source_id"].tolist() == ["SAM1", "SAM2"]


def test_build_ebi_genome_feature_matrix_prefers_amr_element_symbol_and_fills_missing_isolates():
    from amrood.data.ebi_amr_portal import build_ebi_genome_feature_matrix

    genotype = pd.DataFrame({
        "BioSample_ID": ["SAM1", "SAM1", "SAM2"],
        "gene_symbol": ["bla_1", "tetA", "gyrA"],
        "amr_element_symbol": ["blaTEM-1", pd.NA, "gyrA_S91F"],
    })

    matrix = build_ebi_genome_feature_matrix(
        genotype,
        isolate_ids=["ebi_amr__SAM1", "ebi_amr__SAM2", "ebi_amr__SAM3"],
    )

    assert matrix["isolate_id"].tolist() == ["ebi_amr__SAM1", "ebi_amr__SAM2", "ebi_amr__SAM3"]
    assert set(matrix.columns) == {"isolate_id", "blaTEM-1", "tetA", "gyrA_S91F"}
    sam1 = matrix[matrix["isolate_id"] == "ebi_amr__SAM1"].iloc[0]
    sam3 = matrix[matrix["isolate_id"] == "ebi_amr__SAM3"].iloc[0]
    assert sam1["blaTEM-1"] == 1
    assert sam1["tetA"] == 1
    assert sam3[["blaTEM-1", "tetA", "gyrA_S91F"]].sum() == 0
