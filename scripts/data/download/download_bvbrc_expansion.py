"""Download additional BV-BRC species (genome-rich) and merge into merged_v2.

Downloads phenotype + specialty gene (genome features) for species not yet
in the merged_v2 dataset, then runs the full merge + process + split pipeline.

Usage:
    python scripts/download_bvbrc_expansion.py [--output-dir data/archive/bvbrc_expansion/raw]
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amrood.data.ncbi_ast import save_raw_tables

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("bvbrc_expansion")

# Import functions from existing download_bvbrc.py
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from download_bvbrc import (
    ANTIBIOTIC_SMILES,
    download_multi_species,
    download_specialty_genes,
    build_genome_feature_matrix,
    normalize_drug_name,
    map_antibiotics_to_smiles,
    is_excluded,
)

# ======================================================================
# New species to download (all have genome data via BV-BRC sp_gene)
# ======================================================================
EXPANSION_SPECIES = {
    # Very large
    1773:   "Mycobacterium abscessus",       # ~212K records
    # Medium
    550:    "Enterobacter hormaechei",        # ~12K records
    548:    "Enterobacter asburiae",          # ~7.6K records
    197:    "Campylobacter jejuni",           # ~5.8K records
    1496:   "Clostridioides difficile",       # ~5.8K records
    615:    "Serratia marcescens",            # ~4.1K records
    # Smaller but valuable
    571:    "Klebsiella oxytoca",             # ~3K records
    623:    "Shigella sonnei",                # ~2.9K records
    546:    "Citrobacter freundii",           # ~2K records
    487:    "Neisseria meningitidis",         # ~1.9K records
    584:    "Proteus mirabilis",              # ~1.8K records
    244366: "Klebsiella variicola",           # ~1.4K records
    158836: "Enterobacter cloacae complex",   # ~1.3K records
    1311:   "Streptococcus agalactiae",       # ~1K records
    666:    "Vibrio cholerae",                # ~1K records
}

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "archive" / "bvbrc_expansion" / "raw"


def build_expansion_tables(
    raw_df: pd.DataFrame,
    smiles_map: dict,
    output_dir: Path,
) -> dict:
    """Build project tables from BV-BRC expansion data.

    Returns dict with drugs, isolates, pairs, genome_features DataFrames.
    """
    import re

    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter to antibiotics with SMILES
    df = raw_df[raw_df["antibiotic"].isin(smiles_map)].copy()
    log.info("Records with SMILES: %d / %d", len(df), len(raw_df))

    # Filter to S/R only
    df = df[df["resistant_phenotype"].isin(["Susceptible", "Resistant"])].copy()
    df["label_bin"] = (df["resistant_phenotype"] == "Resistant").astype(int)
    log.info("After S/R filter: %d records", len(df))

    # Parse MIC
    df["mic"] = pd.to_numeric(
        df.get("measurement_value", pd.Series(dtype=float)), errors="coerce"
    )

    # --- drugs.csv ---
    drug_rows = []
    for name, smi in smiles_map.items():
        if name in df["antibiotic"].values:
            norm = normalize_drug_name(name) or name.lower().strip()
            drug_id = re.sub(r"[^a-z0-9]", "_", norm)
            drug_rows.append({"drug_id": drug_id, "drug_name": name, "smiles": smi})
    drugs = pd.DataFrame(drug_rows).drop_duplicates("drug_id")

    # Map antibiotic name -> drug_id
    name_to_id = {r["drug_name"]: r["drug_id"] for _, r in drugs.iterrows()}
    df["drug_id"] = df["antibiotic"].map(name_to_id)
    df = df.dropna(subset=["drug_id"])

    # --- isolates.csv ---
    isolates = (
        df[["genome_id", "genome_name"]]
        .drop_duplicates("genome_id")
        .rename(columns={"genome_id": "isolate_id"})
    )
    if "species_name" in df.columns:
        species_map = df.drop_duplicates("genome_id").set_index("genome_id")["species_name"]
        isolates["species"] = isolates["isolate_id"].map(species_map)
    else:
        isolates["species"] = isolates["genome_name"].str.extract(
            r"^(\w+\s+\w+)", expand=False
        ).fillna("Unknown")
    isolates["source_dataset"] = "bvbrc_expansion"

    # --- pairs.csv ---
    pairs = df[["genome_id", "drug_id", "label_bin", "mic"]].rename(
        columns={"genome_id": "isolate_id"}
    )
    pairs = pairs.groupby(["isolate_id", "drug_id"]).agg(
        label_bin=("label_bin", lambda x: int(x.mode().iloc[0])),
        mic=("mic", "median"),
    ).reset_index()
    pairs["source_dataset"] = "bvbrc_expansion"

    # --- genome_features.csv ---
    genome_ids = list(isolates["isolate_id"].astype(str).unique())
    log.info("Downloading specialty genes for %d genomes...", len(genome_ids))
    batch_size = 200 if len(genome_ids) > 10000 else 100
    sp_gene_raw = download_specialty_genes(genome_ids, batch_size=batch_size)
    genome_features = build_genome_feature_matrix(sp_gene_raw, genome_ids)

    log.info(
        "Expansion tables: %d drugs, %d isolates, %d pairs, %d genome features",
        len(drugs), len(isolates), len(pairs),
        len(genome_features.columns) - 1,
    )

    tables = {
        "drugs": drugs,
        "isolates": isolates[["isolate_id", "species", "source_dataset"]],
        "pairs": pairs,
        "genome_features": genome_features,
    }

    # Save
    save_raw_tables(tables, output_dir)
    return tables


def main():
    parser = argparse.ArgumentParser(description="Download BV-BRC expansion species")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT,
        help="Output directory for raw tables",
    )
    parser.add_argument(
        "--max-records", type=int, default=500000,
        help="Max records per species",
    )
    parser.add_argument(
        "--skip-species", type=int, nargs="*", default=[],
        help="Taxon IDs to skip",
    )
    args = parser.parse_args()

    species_dict = {
        tid: name for tid, name in EXPANSION_SPECIES.items()
        if tid not in args.skip_species
    }

    log.info("Downloading BV-BRC expansion data for %d species:", len(species_dict))
    for tid, name in species_dict.items():
        log.info("  %d: %s", tid, name)

    # Download all species
    raw_df = download_multi_species(species_dict, args.max_records)

    if raw_df.empty:
        log.error("No data downloaded!")
        return

    # Normalize drug names
    raw_df["antibiotic_original"] = raw_df["antibiotic"]
    normalized = raw_df["antibiotic_original"].apply(normalize_drug_name)
    mask = normalized.notna()
    raw_df = raw_df[mask].copy()
    raw_df["antibiotic"] = normalized[mask].values

    # Filter excluded
    raw_df = raw_df[~raw_df["antibiotic"].apply(is_excluded)].copy()
    log.info("After normalization + exclusion: %d records", len(raw_df))

    # Map antibiotics to SMILES
    unique_drugs = sorted(raw_df["antibiotic"].unique())
    log.info("Unique antibiotics: %d", len(unique_drugs))
    smiles_map = map_antibiotics_to_smiles(unique_drugs)

    # Build and save tables
    tables = build_expansion_tables(raw_df, smiles_map, args.output_dir)

    # Summary
    log.info("=" * 60)
    log.info("BV-BRC EXPANSION DOWNLOAD COMPLETE")
    log.info("=" * 60)
    for name in ("drugs", "isolates", "pairs", "genome_features"):
        df = tables.get(name)
        if df is not None:
            log.info("  %s: %d rows, %d cols", name, len(df), len(df.columns))

    iso = tables["isolates"]
    if "species" in iso.columns:
        log.info("Species distribution:")
        for sp, cnt in iso["species"].value_counts().items():
            log.info("  %s: %d", sp, cnt)


if __name__ == "__main__":
    main()
