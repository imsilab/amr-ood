"""Process Arcadia Science E. coli AMR dataset into project format.

This script converts the Arcadia Science E. coli dataset with real collection years
into the standard project format (drugs.csv, isolates.csv, pairs.csv).

Data source: https://zenodo.org/records/12692732
- 7,000 E. coli strains
- 50 antibiotics
- Collection years: 2001-2017 (4,910 strains with dates)

Usage:
    python scripts/process_arcadia_ecoli_data.py \
        --metadata data/strains_metadata.csv \
        --phenotypes data/phenotype_matrix_08302024.csv \
        --output-dir data/arcadia_temporal/raw
"""

import argparse
import logging
from pathlib import Path
from typing import Dict

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def process_arcadia_data(
    metadata_path: Path,
    phenotypes_path: Path,
    output_dir: Path,
) -> None:
    """Process Arcadia E. coli data into project format.

    Args:
        metadata_path: Path to strains_metadata.csv
        phenotypes_path: Path to phenotype_matrix_08302024.csv
        output_dir: Output directory for processed files
    """
    # Load metadata
    log.info(f"Loading metadata from {metadata_path}")
    metadata = pd.read_csv(metadata_path)
    log.info(f"Loaded {len(metadata):,} strains")

    # Load phenotypes
    log.info(f"Loading phenotypes from {phenotypes_path}")
    phenotypes = pd.read_csv(phenotypes_path)
    log.info(f"Loaded {len(phenotypes):,} strains with phenotype data")

    # Check collection year coverage
    n_with_year = metadata["Collection.Year"].notna().sum()
    year_coverage = n_with_year / len(metadata) * 100
    log.info(f"\nCollection year coverage:")
    log.info(f"  - Strains with Collection.Year: {n_with_year:,}/{len(metadata):,} ({year_coverage:.1f}%)")

    if n_with_year > 0:
        years = metadata["Collection.Year"].dropna()
        log.info(f"  - Year range: {int(years.min())} to {int(years.max())}")
        log.info(f"\nYear distribution:")
        year_counts = years.value_counts().sort_index()
        for year, count in year_counts.items():
            log.info(f"    {int(year)}: {count:,} strains")

    # Filter metadata to only strains with collection year
    metadata_with_year = metadata[metadata["Collection.Year"].notna()].copy()
    log.info(f"\nFiltering to {len(metadata_with_year):,} strains with collection years")

    # Merge metadata with phenotypes
    log.info(f"Merging metadata with phenotypes...")
    merged = phenotypes.merge(
        metadata_with_year[["Genome.Name", "Collection.Year", "Isolation.Country", "SRA.Accession"]],
        on="Genome.Name",
        how="inner",
    )
    log.info(f"  - Merged: {len(merged):,} strains")

    # Get antibiotic columns (skip first two columns: row number and Genome.Name)
    antibiotic_cols = phenotypes.columns[2:].tolist()
    log.info(f"\nFound {len(antibiotic_cols)} antibiotics")

    # Convert wide format to long format (isolate-drug pairs)
    pairs_list = []
    for _, row in merged.iterrows():
        genome_name = row["Genome.Name"]
        for antibiotic in antibiotic_cols:
            phenotype = row[antibiotic]
            if pd.isna(phenotype):
                continue  # Skip missing data
            if phenotype == "Intermediate":
                continue  # Skip intermediate for binary classification

            # Convert to binary label
            if phenotype == "Resistant":
                label = 1
            elif phenotype == "Susceptible":
                label = 0
            else:
                continue  # Skip unexpected values

            pairs_list.append({
                "isolate_id": genome_name,
                "drug_name": antibiotic,
                "label_bin": label,
            })

    pairs_df = pd.DataFrame(pairs_list)
    log.info(f"\nCreated {len(pairs_df):,} isolate-drug pairs")

    # Count data per isolate and drug
    pairs_per_isolate = pairs_df.groupby("isolate_id").size()
    pairs_per_drug = pairs_df.groupby("drug_name").size()

    log.info(f"\nData statistics:")
    log.info(f"  - Pairs per isolate: mean={pairs_per_isolate.mean():.1f}, "
             f"median={pairs_per_isolate.median():.0f}, "
             f"min={pairs_per_isolate.min()}, max={pairs_per_isolate.max()}")
    log.info(f"  - Pairs per drug: mean={pairs_per_drug.mean():.1f}, "
             f"median={pairs_per_drug.median():.0f}, "
             f"min={pairs_per_drug.min()}, max={pairs_per_drug.max()}")

    # Create drugs table
    unique_drugs = pairs_df["drug_name"].unique()
    drugs = pd.DataFrame({
        "drug_id": [f"drug_{i}" for i in range(len(unique_drugs))],
        "drug_name": unique_drugs,
    })
    log.info(f"\nCreated drugs table: {len(drugs)} unique drugs")

    # Create drug name to drug_id mapping
    drug_id_map = dict(zip(drugs["drug_name"], drugs["drug_id"]))

    # Update pairs with drug_id
    pairs_df["drug_id"] = pairs_df["drug_name"].map(drug_id_map)
    pairs_final = pairs_df[["isolate_id", "drug_id", "label_bin"]]

    # Create isolates table
    isolates_df = merged[["Genome.Name", "Collection.Year", "Isolation.Country", "SRA.Accession"]].copy()
    isolates_df = isolates_df.rename(columns={
        "Genome.Name": "isolate_id",
        "Collection.Year": "collection_year",
        "Isolation.Country": "country",
        "SRA.Accession": "sra_accession",
    })
    isolates_df["species"] = "Escherichia coli"
    isolates_df["source_dataset"] = "arcadia_ecoli_7000"

    # Create collection_date from collection_year (use Jan 1 of each year)
    isolates_df["collection_date"] = isolates_df["collection_year"].apply(
        lambda y: f"{int(y)}-01-01" if pd.notna(y) else None
    )

    # Filter to only isolates that appear in pairs
    isolates_in_pairs = set(pairs_final["isolate_id"].unique())
    isolates_final = isolates_df[isolates_df["isolate_id"].isin(isolates_in_pairs)].drop_duplicates(
        subset=["isolate_id"]
    )

    log.info(f"\nCreated isolates table: {len(isolates_final)} isolates")

    # Calculate resistance rate
    resistance_rate = pairs_final["label_bin"].mean() * 100
    log.info(f"\nResistance statistics:")
    log.info(f"  - Overall resistance rate: {resistance_rate:.1f}%")
    log.info(f"  - Susceptible: {(pairs_final['label_bin'] == 0).sum():,} pairs")
    log.info(f"  - Resistant: {(pairs_final['label_bin'] == 1).sum():,} pairs")

    # Top drugs by pair count
    log.info(f"\nTop 10 drugs by pair count:")
    top_drugs = pairs_df["drug_name"].value_counts().head(10)
    for drug, count in top_drugs.items():
        log.info(f"  - {drug}: {count:,} pairs")

    # Save to output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    drugs.to_csv(output_dir / "drugs.csv", index=False)
    isolates_final.to_csv(output_dir / "isolates.csv", index=False)
    pairs_final.to_csv(output_dir / "pairs.csv", index=False)

    log.info(f"\n✅ Successfully saved to {output_dir}/")
    log.info(f"  - drugs.csv: {len(drugs):,} drugs")
    log.info(f"  - isolates.csv: {len(isolates_final):,} isolates")
    log.info(f"  - pairs.csv: {len(pairs_final):,} pairs")

    log.info(f"\n🎯 Next steps:")
    log.info(f"  1. Test temporal split:")
    log.info(f"     python -c \"")
    log.info(f"from amrood.splits import temporal_split")
    log.info(f"from amrood.utils.io import load_table")
    log.info(f"pairs = load_table('{output_dir / 'pairs.csv'}')")
    log.info(f"isolates = load_table('{output_dir / 'isolates.csv'}')")
    log.info(f"split = temporal_split(pairs, isolates, '2010-01-01', '2014-01-01')")
    log.info(f"print(f'Train={{len(split[\\\"train\\\"]):,}}, Val={{len(split[\\\"val\\\"]):,}}, Test={{len(split[\\\"test\\\"]):,}}')")
    log.info(f"     \"")
    log.info(f"  2. Process data (standardize drugs, build genome features if needed)")
    log.info(f"  3. Run temporal experiments with this real temporal data!")


def main():
    parser = argparse.ArgumentParser(
        description="Process Arcadia E. coli AMR dataset"
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/source_metadata/strains_metadata.csv"),
        help="Path to strains_metadata.csv",
    )
    parser.add_argument(
        "--phenotypes",
        type=Path,
        default=Path("data/phenotype_matrix_08302024.csv"),
        help="Path to phenotype_matrix_08302024.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/arcadia_temporal/raw"),
        help="Output directory for processed data",
    )
    args = parser.parse_args()

    if not args.metadata.exists():
        log.error(f"Metadata file not found: {args.metadata}")
        return

    if not args.phenotypes.exists():
        log.error(f"Phenotypes file not found: {args.phenotypes}")
        return

    process_arcadia_data(
        metadata_path=args.metadata,
        phenotypes_path=args.phenotypes,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
