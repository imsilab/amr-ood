"""Import ARMD (Stanford) dataset and prepare raw tables.

Usage:
    python scripts/import_armd.py \
        --input data/archive/armd/microbiology_cultures_cohort.csv \
        --output-dir data/archive/armd/raw \
        --drug-reference data/archive/drug_reference/expanded_drugs.csv
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amrood.data.armd import import_armd
from amrood.data.drug_reference import (
    build_expanded_drug_reference,
    normalize_name,
    pubchem_smiles_lookup,
    requests_session,
)
from amrood.data.ncbi_ast import save_raw_tables

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("import_armd")

# Target species matching our project scope
TARGET_SPECIES = [
    "ESCHERICHIA COLI",
    "KLEBSIELLA PNEUMONIAE",
    "STAPHYLOCOCCUS AUREUS",
    "PSEUDOMONAS AERUGINOSA",
    "ACINETOBACTER BAUMANNII",
    "ENTEROCOCCUS FAECIUM",
    "ENTEROCOCCUS FAECALIS",
    "STREPTOCOCCUS PNEUMONIAE",
    "HAEMOPHILUS INFLUENZAE",
    "ENTEROBACTER CLOACAE COMPLEX",
    "ENTEROBACTER CLOACAE",
    "PROTEUS MIRABILIS",
    "SERRATIA MARCESCENS",
    "CITROBACTER FREUNDII",
    "CITROBACTER KOSERI",
    "MORGANELLA MORGANII",
    "STENOTROPHOMONAS MALTOPHILIA",
    "BURKHOLDERIA CEPACIA",
]


def main():
    parser = argparse.ArgumentParser(description="Import ARMD dataset")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "archive" / "armd" / "microbiology_cultures_cohort.csv",
        help="Path to ARMD cohort CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "archive" / "armd" / "raw",
        help="Output directory for raw tables",
    )
    parser.add_argument(
        "--drug-reference",
        type=Path,
        default=PROJECT_ROOT / "data" / "archive" / "drug_reference" / "expanded_drugs.csv",
        help="Expanded drug reference CSV",
    )
    parser.add_argument(
        "--expand-drugs",
        action="store_true",
        default=True,
        help="Try to resolve new drugs via PubChem",
    )
    parser.add_argument(
        "--all-species",
        action="store_true",
        default=False,
        help="Include all organisms, not just target species",
    )
    args = parser.parse_args()

    # Load ARMD cohort
    log.info("Loading ARMD cohort from %s", args.input)
    cohort = pd.read_csv(args.input, low_memory=False)
    log.info("ARMD cohort: %d records", len(cohort))

    # Load or build drug reference
    if args.drug_reference.exists():
        drug_ref = pd.read_csv(args.drug_reference)
        log.info("Loaded drug reference: %d entries", len(drug_ref))
    else:
        # Fallback to merged drugs
        merged_drugs_path = PROJECT_ROOT / "data" / "merged_expanded" / "raw" / "drugs.csv"
        if merged_drugs_path.exists():
            drug_ref = pd.read_csv(merged_drugs_path)
        else:
            drug_ref = pd.read_csv(PROJECT_ROOT / "data" / "merged" / "raw" / "drugs.csv")
        log.info("Loaded fallback drug reference: %d entries", len(drug_ref))

    # Expand drug reference with ARMD-specific drugs
    if args.expand_drugs:
        armd_drug_names = cohort["antibiotic"].dropna().unique()
        # Normalize ARMD names through our mapping
        from amrood.data.armd import normalize_armd_drug_name
        candidate_names = set()
        for name in armd_drug_names:
            normalized = normalize_armd_drug_name(name)
            if normalized:
                candidate_names.add(normalized)

        log.info("Expanding drug reference with %d ARMD candidate names", len(candidate_names))
        drug_ref, summary = build_expanded_drug_reference(
            drug_ref,
            candidate_names,
            request_pause=0.3,
        )
        log.info("Drug reference expansion: %s", json.dumps(summary, indent=2))

        # Save expanded reference
        expanded_dir = args.drug_reference.parent
        expanded_dir.mkdir(parents=True, exist_ok=True)
        drug_ref.to_csv(args.drug_reference, index=False)
        log.info("Saved expanded drug reference: %d entries", len(drug_ref))

    # Import ARMD
    result = import_armd(
        cohort,
        drug_reference=drug_ref,
        allowed_species=None if args.all_species else TARGET_SPECIES,
    )

    # Save
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_raw_tables(result, args.output_dir)

    # Summary
    log.info("=" * 60)
    log.info("ARMD IMPORT COMPLETE")
    for name in ("drugs", "isolates", "pairs", "genome_features"):
        df = result.get(name)
        if df is not None:
            log.info("  %s: %d rows", name, len(df))

    # Detailed stats
    pairs = result["pairs"]
    isolates = result["isolates"]
    if len(pairs) > 0:
        n_r = (pairs["label_bin"] == 1).sum()
        n_s = (pairs["label_bin"] == 0).sum()
        log.info("  Resistant: %d (%.1f%%)", n_r, n_r / len(pairs) * 100)
        log.info("  Susceptible: %d (%.1f%%)", n_s, n_s / len(pairs) * 100)

    if len(isolates) > 0 and "species" in isolates.columns:
        log.info("  Species distribution:")
        for sp, cnt in isolates["species"].value_counts().head(15).items():
            log.info("    %s: %d", sp, cnt)

    if len(isolates) > 0 and "collection_date" in isolates.columns:
        dates = pd.to_datetime(isolates["collection_date"], errors="coerce")
        log.info("  Date range: %s to %s", dates.min(), dates.max())

    log.info("=" * 60)


if __name__ == "__main__":
    main()
