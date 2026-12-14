"""Helpers for importing the ARMD (Antibiotic Resistance Microbiology Dataset).

ARMD is a Stanford Healthcare clinical dataset with 2.2M AST records,
54 antibiotics, 315 organisms, spanning 1999-2024.

Source: https://datadryad.org/dataset/doi:10.5061/dryad.jq2bvq8kp
License: CC0 1.0

Note: dates are jittered for de-identification.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, Iterable, Optional

import pandas as pd

from .drug_reference import make_drug_id, normalize_name

logger = logging.getLogger(__name__)


# Map ARMD drug names (with /) to our canonical names (with -)
ARMD_DRUG_NAME_MAP = {
    "amoxicillin/clavulanic acid": "amoxicillin-clavulanic acid",
    "ampicillin/sulbactam": "ampicillin-sulbactam",
    "ceftazidime/avibactam": "ceftazidime-avibactam",
    "ceftolozane/tazobactam": "ceftolozane-tazobactam",
    "cephalexin/cephalothin": "cephalexin",  # map to single component
    "imipenem/ebactam": "imipenem",  # imipenem/cilastatin -> just imipenem
    "meropenem/vaborbactam": "meropenem-vaborbactam",
    "piperacillin/tazobactam": "piperacillin-tazobactam",
    "quinupristin/dalfopristin": "synercid",
    "ticacarcillin/clavulanic acid": "ticarcillin-clavulanic acid",  # fix typo
    "trimethoprim/sulfamethoxazole": "trimethoprim-sulfamethoxazole",
}


def make_armd_isolate_id(row: pd.Series) -> str:
    """Generate a unique isolate ID from ARMD record."""
    anon_id = str(row.get("anon_id", ""))
    order_id = str(row.get("order_proc_id_coded", ""))
    organism = str(row.get("organism", "unknown")).strip()
    organism_clean = re.sub(r"[^A-Za-z0-9]+", "_", organism)[:30]
    return f"armd__{anon_id}__{order_id}__{organism_clean}"


def normalize_armd_drug_name(name: str) -> Optional[str]:
    """Normalize ARMD drug name to match our canonical names."""
    if pd.isna(name) or not name.strip():
        return None
    name_lower = name.strip().lower()
    if name_lower == "null":
        return None
    # Apply name mapping
    mapped = ARMD_DRUG_NAME_MAP.get(name_lower, name_lower)
    return mapped


def import_armd(
    cohort_df: pd.DataFrame,
    *,
    drug_reference: pd.DataFrame,
    allowed_species: Optional[Iterable[str]] = None,
    min_records_per_drug: int = 10,
) -> Dict[str, pd.DataFrame]:
    """Convert ARMD cohort CSV into project raw tables.

    Parameters
    ----------
    cohort_df : DataFrame
        The microbiology_cultures_cohort.csv file.
    drug_reference : DataFrame
        Drug reference with drug_id, drug_name, smiles columns.
    allowed_species : optional
        If given, only keep records for these species.
    min_records_per_drug : int
        Drop drugs with fewer than this many records.

    Returns
    -------
    Dict with keys: drugs, isolates, pairs, genome_features
    """
    from .ebi_amr_portal import build_drug_reference

    logger.info("Starting ARMD import: %d raw records", len(cohort_df))

    work = cohort_df.copy()

    # 1. Filter to positive cultures with valid antibiotic + susceptibility
    work = work[work["was_positive"] == 1].copy()
    work = work[work["antibiotic"].notna() & (work["antibiotic"] != "Null")].copy()
    work = work[work["susceptibility"].isin(["Susceptible", "Resistant"])].copy()
    work = work[work["organism"].notna() & (work["organism"] != "Null")].copy()
    logger.info("After filtering: %d records", len(work))

    # 2. Normalize drug names
    work["drug_norm"] = work["antibiotic"].map(normalize_armd_drug_name)
    work = work[work["drug_norm"].notna()].copy()

    # 3. Build drug reference lookup
    drug_ref = build_drug_reference(drug_reference)

    # Also try PubChem for new drugs
    work["drug_id"] = work["drug_norm"].map(
        lambda name: drug_ref[name]["drug_id"] if name in drug_ref else None
    )
    unmapped = work[work["drug_id"].isna()]["drug_norm"].unique()
    if len(unmapped) > 0:
        logger.warning("Unmapped ARMD drugs: %s", sorted(unmapped))
        # Try to resolve via make_drug_id for drugs we want to add
        for name in unmapped:
            canonical = normalize_name(name)
            if canonical in drug_ref:
                work.loc[work["drug_norm"] == name, "drug_id"] = drug_ref[canonical]["drug_id"]

    work = work[work["drug_id"].notna()].copy()
    logger.info("After drug mapping: %d records, %d unique drugs", len(work), work["drug_id"].nunique())

    # 4. Filter by species if requested
    if allowed_species is not None:
        allowed_set = set()
        for sp in allowed_species:
            allowed_set.add(sp.lower())
            allowed_set.add(sp.upper())
            allowed_set.add(sp)
        work["_species_lower"] = work["organism"].str.strip().str.lower()
        work = work[work["_species_lower"].isin({s.lower() for s in allowed_set})].copy()
        work.drop(columns=["_species_lower"], inplace=True)
        logger.info("After species filter: %d records", len(work))

    # 5. Filter by min records per drug
    drug_counts = work["drug_id"].value_counts()
    valid_drugs = drug_counts[drug_counts >= min_records_per_drug].index
    work = work[work["drug_id"].isin(valid_drugs)].copy()

    if work.empty:
        logger.warning("No ARMD records survived filtering")
        return {
            "drugs": pd.DataFrame(columns=["drug_id", "drug_name", "smiles"]),
            "isolates": pd.DataFrame(columns=["isolate_id", "species"]),
            "pairs": pd.DataFrame(columns=["isolate_id", "drug_id", "label_bin"]),
            "genome_features": pd.DataFrame(columns=["isolate_id"]),
        }

    # 6. Create isolate IDs
    work["isolate_id"] = work.apply(make_armd_isolate_id, axis=1)

    # 7. Binary labels
    work["label_bin"] = work["susceptibility"].map({"Susceptible": 0, "Resistant": 1}).astype(int)

    # 8. Parse dates (jittered but still useful for relative temporal ordering)
    work["order_time"] = pd.to_datetime(work["order_time_jittered_utc"], errors="coerce")
    work["collection_year"] = work["order_time"].dt.year
    work["collection_date"] = work["order_time"].dt.strftime("%Y-%m-%d")

    # 9. Build drugs table
    drug_rows = []
    for drug_id in sorted(work["drug_id"].unique()):
        drug_name = work[work["drug_id"] == drug_id]["drug_norm"].iloc[0]
        if drug_name in drug_ref:
            smiles = drug_ref[drug_name]["smiles"]
        else:
            smiles = None
        drug_rows.append({
            "drug_id": drug_id,
            "drug_name": drug_name,
            "smiles": smiles,
        })
    drugs = pd.DataFrame(drug_rows)

    # 10. Build isolates table
    isolate_cols = work[["isolate_id", "organism", "collection_date", "collection_year", "anon_id"]].copy()
    isolate_cols = isolate_cols.rename(columns={"organism": "species", "anon_id": "patient_id"})
    isolate_cols["source_dataset"] = "armd_stanford"
    isolate_cols["collection_date_source"] = "armd_jittered_order_time"
    isolates = isolate_cols.drop_duplicates("isolate_id").reset_index(drop=True)

    # 11. Build pairs table
    pairs = work[["isolate_id", "drug_id", "label_bin"]].copy()
    pairs["drug_name"] = work["drug_norm"]
    pairs["source_dataset"] = "armd_stanford"
    pairs = pairs.drop_duplicates(subset=["isolate_id", "drug_id"]).reset_index(drop=True)

    # 12. Genome features (empty - ARMD has no genome data)
    genome_features = pd.DataFrame({"isolate_id": isolates["isolate_id"].unique()})

    logger.info(
        "ARMD import complete: %d drugs, %d isolates, %d pairs",
        len(drugs), len(isolates), len(pairs),
    )
    return {
        "drugs": drugs,
        "isolates": isolates,
        "pairs": pairs,
        "genome_features": genome_features,
    }
