"""Helpers for importing EBI AMR Portal phenotype and genotype releases."""

from __future__ import annotations

import re
from typing import Dict, Iterable, Optional

import pandas as pd

from .drug_reference import make_drug_id, normalize_name


def make_isolate_id(source_id: object, prefix: str = "ebi_amr") -> str:
    return f"{prefix}__{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(source_id).strip())}"


def parse_collection_year(value: object) -> tuple[object, object]:
    if pd.isna(value):
        return pd.NA, pd.NA
    try:
        year = int(float(value))
    except (TypeError, ValueError):
        return pd.NA, pd.NA
    return year, f"{year}-01-01"


def make_source_id_series(df: pd.DataFrame) -> pd.Series:
    """Return the EBI source identifier used for phenotype/genotype joins."""
    biosample = (
        df["BioSample_ID"]
        if "BioSample_ID" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="object")
    )
    assembly = (
        df["assembly_ID"]
        if "assembly_ID" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="object")
    )
    return biosample.fillna(assembly)


def _normalize_feature_name(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if not text or text.lower() in {"nan", "<na>", "none"}:
        return pd.NA
    return re.sub(r"\s+", "_", text)


def build_drug_reference(drugs_df: pd.DataFrame) -> Dict[str, dict]:
    ref: Dict[str, dict] = {}
    for _, row in drugs_df.iterrows():
        lookup_value = row["lookup_name"] if "lookup_name" in row and pd.notna(row["lookup_name"]) else row["drug_name"]
        norm = normalize_name(lookup_value)
        if not norm:
            continue
        ref[norm] = {
            "drug_id": row["drug_id"] if "drug_id" in row and pd.notna(row["drug_id"]) else make_drug_id(norm),
            "drug_name": row["drug_name"],
            "smiles": row["smiles"],
        }
    return ref


def filter_release_table(
    df: pd.DataFrame,
    *,
    allowed_species: Optional[Iterable[str]] = None,
    drug_reference: Optional[pd.DataFrame] = None,
    baseline_drug_reference: Optional[pd.DataFrame] = None,
    exclude_database_regex: Optional[str] = r"PATRIC|NCBI_antibiogram|NDARO",
    retain_novel_from_excluded_sources: bool = True,
) -> pd.DataFrame:
    """Apply the default quality filters used for the project import."""
    out = df.copy()

    if allowed_species is not None:
        allowed = {str(v) for v in allowed_species}
        out = out[out["species"].isin(allowed)].copy()

    out["drug_norm"] = out["antibiotic_name"].map(normalize_name)
    if drug_reference is not None:
        allowed_drugs = set(build_drug_reference(drug_reference))
        out = out[out["drug_norm"].isin(allowed_drugs)].copy()

    out = out[out["resistance_phenotype"].isin(["susceptible", "resistant"])].copy()
    out = out[out["collection_year"].notna()].copy()

    if exclude_database_regex:
        excluded_mask = out["database"].fillna("").str.contains(exclude_database_regex, regex=True)
        if retain_novel_from_excluded_sources and baseline_drug_reference is not None:
            baseline_allowed_drugs = set(build_drug_reference(baseline_drug_reference))
            keep_novel_excluded = excluded_mask & ~out["drug_norm"].isin(baseline_allowed_drugs)
            out = out[(~excluded_mask) | keep_novel_excluded].copy()
        else:
            out = out[~excluded_mask].copy()

    source_id = make_source_id_series(out)
    out = out[source_id.notna()].copy()
    out["_source_id"] = source_id[source_id.notna()]
    return out.reset_index(drop=True)


def build_ebi_genome_feature_matrix(
    genotype_df: pd.DataFrame,
    *,
    isolate_ids: Optional[Iterable[str]] = None,
    isolate_prefix: str = "ebi_amr",
) -> pd.DataFrame:
    """Build a binary AMR-gene presence matrix from EBI genotype rows."""
    work = genotype_df.copy()
    source_id = make_source_id_series(work)
    work = work[source_id.notna()].copy()
    work["_source_id"] = source_id[source_id.notna()].astype(str)

    if "amr_element_symbol" in work.columns:
        feature = work["amr_element_symbol"]
    else:
        feature = pd.Series(pd.NA, index=work.index, dtype="object")
    if "gene_symbol" in work.columns:
        feature = feature.fillna(work["gene_symbol"])
    work["_feature"] = feature.map(_normalize_feature_name)
    work = work[work["_feature"].notna()].copy()
    work["isolate_id"] = work["_source_id"].map(lambda value: make_isolate_id(value, prefix=isolate_prefix))

    target_ids = None
    if isolate_ids is not None:
        target_ids = sorted({str(value) for value in isolate_ids})
        work = work[work["isolate_id"].isin(target_ids)].copy()

    if work.empty:
        return pd.DataFrame({"isolate_id": target_ids or []})

    matrix = (
        pd.crosstab(work["isolate_id"], work["_feature"])
        .astype("int8")
        .reset_index()
    )

    if target_ids is not None:
        base = pd.DataFrame({"isolate_id": target_ids})
        matrix = base.merge(matrix, on="isolate_id", how="left").fillna(0)
        feat_cols = [col for col in matrix.columns if col != "isolate_id"]
        if feat_cols:
            matrix[feat_cols] = matrix[feat_cols].astype("int8")

    return matrix


def import_ebi_amr_portal(
    df: pd.DataFrame,
    *,
    drug_reference: pd.DataFrame,
    allowed_species: Optional[Iterable[str]] = None,
    isolate_prefix: str = "ebi_amr",
    baseline_drug_reference: Optional[pd.DataFrame] = None,
    exclude_database_regex: Optional[str] = r"PATRIC|NCBI_antibiogram|NDARO",
    retain_novel_from_excluded_sources: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Convert an EBI AMR Portal phenotype table into project raw tables."""
    filtered = filter_release_table(
        df,
        allowed_species=allowed_species,
        drug_reference=drug_reference,
        baseline_drug_reference=baseline_drug_reference,
        exclude_database_regex=exclude_database_regex,
        retain_novel_from_excluded_sources=retain_novel_from_excluded_sources,
    )

    drug_ref = build_drug_reference(drug_reference)
    filtered["isolate_id"] = filtered["_source_id"].map(lambda value: make_isolate_id(value, prefix=isolate_prefix))
    filtered["drug_id"] = filtered["drug_norm"].map(lambda name: drug_ref[name]["drug_id"])
    filtered["drug_name"] = filtered["drug_norm"].map(lambda name: drug_ref[name]["drug_name"])
    filtered["smiles"] = filtered["drug_norm"].map(lambda name: drug_ref[name]["smiles"])
    filtered["label_bin"] = filtered["resistance_phenotype"].map({"susceptible": 0, "resistant": 1}).astype(int)

    year_and_date = filtered["collection_year"].map(parse_collection_year)
    filtered["collection_year"] = year_and_date.map(lambda item: item[0])
    filtered["collection_date"] = year_and_date.map(lambda item: item[1])

    drugs = (
        filtered[["drug_id", "drug_name", "smiles"]]
        .drop_duplicates("drug_id")
        .sort_values("drug_id")
        .reset_index(drop=True)
    )

    isolate_cols = [
        "isolate_id",
        "species",
        "collection_year",
        "collection_date",
        "BioSample_ID",
        "assembly_ID",
        "SRA_accession",
        "country",
        "geographical_region",
        "geographical_subregion",
        "host",
    ]
    present_isolate_cols = [col for col in isolate_cols if col in filtered.columns]
    isolates = filtered[present_isolate_cols].copy()
    rename_map = {
        "BioSample_ID": "biosample",
        "assembly_ID": "assembly_id",
        "SRA_accession": "sra_accession",
    }
    isolates = isolates.rename(columns=rename_map)

    # Preserve the database provenance at isolate level as the unique joined set.
    isolate_db = (
        filtered.groupby("isolate_id")["database"]
        .agg(lambda values: ";".join(sorted({str(v) for v in values if pd.notna(v)})))
        .rename("source_database")
    )
    isolates = isolates.drop_duplicates("isolate_id").set_index("isolate_id")
    isolates["source_database"] = isolate_db
    isolates["collection_date_source"] = "ebi_amr_portal_collection_year"
    isolates["source_dataset"] = "ebi_amr_portal"
    isolates = isolates.reset_index()

    pair_cols = [
        "isolate_id",
        "drug_id",
        "label_bin",
        "drug_name",
        "measurement",
        "measurement_sign",
        "measurement_units",
        "ast_standard",
        "laboratory_typing_method",
        "platform",
        "database",
    ]
    present_pair_cols = [col for col in pair_cols if col in filtered.columns]
    pairs = filtered[present_pair_cols].copy().rename(columns={"database": "source_database"})
    pairs["source_dataset"] = "ebi_amr_portal"
    pairs = pairs.drop_duplicates().reset_index(drop=True)

    genome_features = pd.DataFrame({"isolate_id": isolates["isolate_id"].unique()})

    return {
        "drugs": drugs,
        "isolates": isolates,
        "pairs": pairs,
        "genome_features": genome_features,
    }
