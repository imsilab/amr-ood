"""Download and process NCBI Pathogen Detection AST data with real collection dates.

This script provides:
1. Instructions to download AST data from NCBI web interface
2. Automated processing of downloaded CSV into project format
3. Validation of collection_date coverage

Usage:
    # Step 1: Download from NCBI (follow printed instructions)
    python scripts/download_and_process_ncbi_ast.py --show-instructions

    # Step 2: Process downloaded file
    python scripts/download_and_process_ncbi_ast.py \
        --input downloads/ncbi_ast_data.csv \
        --output-dir data/ncbi_temporal/raw \
        --merge-drugs data/real/processed/drugs_standardized.csv
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def show_download_instructions():
    """Print step-by-step instructions for downloading NCBI AST data."""
    instructions = """
================================================================================
                 NCBI Pathogen Detection AST Data Download
================================================================================

STEP 1: Navigate to NCBI AST Browser
--------------------------------------------------------------------------------
URL: https://www.ncbi.nlm.nih.gov/pathogens/ast/

STEP 2: Apply Filters
--------------------------------------------------------------------------------
Select organisms (ESKAPE+ pathogens):
  [x] Escherichia coli
  [x] Klebsiella pneumoniae
  [x] Staphylococcus aureus
  [x] Pseudomonas aeruginosa
  [x] Acinetobacter baumannii
  [x] Enterococcus faecium
  (Add more as needed)

Resistance phenotype:
  [x] Susceptible
  [x] Resistant
  [ ] Intermediate (optional - exclude for binary classification)

Collection date: (Optional - select date range or leave empty for all data)
  Recommended: Use all available data for maximum temporal span

STEP 3: Select Download Fields
--------------------------------------------------------------------------------
REQUIRED fields (must be included):
  [x] BioSample accession
  [x] Scientific name
  [x] Antibiotic
  [x] Resistance phenotype
  [x] Collection date        <- CRITICAL: Must be included!

Optional but useful:
  [x] MIC (mg/L)
  [x] Isolate (PDT accession)
  [x] Location
  [x] Host

STEP 4: Download
--------------------------------------------------------------------------------
1. Click "Download" button (top right of results table)
2. Select format: CSV (comma-separated values)
3. Save file as: ncbi_ast_data.csv

LIMITATIONS:
  - Web interface limited to ~100,000 rows
  - If you need more data, use Google Cloud BigQuery:
    https://www.ncbi.nlm.nih.gov/pathogens/docs/isolates_gcp/

STEP 5: Process Downloaded File
--------------------------------------------------------------------------------
Run this script:

  python scripts/download_and_process_ncbi_ast.py \\
      --input ncbi_ast_data.csv \\
      --output-dir data/ncbi_temporal/raw \\
      --merge-drugs data/real/processed/drugs_standardized.csv

This will:
  * Validate collection_date presence and coverage
  * Map drug names to SMILES (from existing BV-BRC drugs)
  * Convert to project format (drugs.csv, isolates.csv, pairs.csv)
  * Report temporal statistics (date range, year distribution)

================================================================================

Questions? Check TEMPORAL_DATA_GUIDE.md or contact pd-help@ncbi.nlm.nih.gov
"""
    print(instructions)


def load_drug_mapping(drugs_file: Path) -> Dict[str, str]:
    """Load drug name to SMILES mapping from existing drugs file.

    Args:
        drugs_file: Path to drugs CSV with (drug_name, smiles) columns

    Returns:
        Dictionary mapping lowercase drug names to SMILES
    """
    if not drugs_file.exists():
        log.warning(f"Drug mapping file not found: {drugs_file}")
        return {}

    drugs_df = pd.read_csv(drugs_file)
    if "drug_name" not in drugs_df.columns or "smiles" not in drugs_df.columns:
        log.warning(f"Drug file missing required columns: {list(drugs_df.columns)}")
        return {}

    # Create mapping: lowercase drug name -> SMILES
    mapping = {}
    for _, row in drugs_df.iterrows():
        drug_name = str(row["drug_name"]).lower().strip()
        smiles = str(row["smiles"]).strip()
        if drug_name and smiles and smiles != "nan":
            mapping[drug_name] = smiles

    log.info(f"Loaded SMILES mapping for {len(mapping)} drugs from {drugs_file}")
    return mapping


def process_ncbi_ast_data(
    input_csv: Path,
    output_dir: Path,
    drug_mapping: Optional[Dict[str, str]] = None,
) -> None:
    """Process NCBI AST CSV into project format.

    Args:
        input_csv: Path to downloaded NCBI AST CSV file
        output_dir: Output directory for processed data
        drug_mapping: Optional drug name to SMILES mapping
    """
    log.info(f"Loading NCBI AST data from {input_csv}")
    df = pd.read_csv(input_csv)
    log.info(f"Loaded {len(df):,} rows from NCBI AST file")

    # Validate required columns
    required_cols = ["BioSample accession", "Scientific name", "Antibiotic", "Resistance phenotype"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        log.error(f"Missing required columns: {missing_cols}")
        log.error(f"Available columns: {list(df.columns)}")
        sys.exit(1)

    # Check for collection_date
    date_col_candidates = ["Collection date", "collection_date", "Collection Date"]
    date_col = None
    for col in date_col_candidates:
        if col in df.columns:
            date_col = col
            break

    if date_col is None:
        log.error("❌ No collection_date column found!")
        log.error(f"Available columns: {list(df.columns)}")
        log.error("\nPlease download data again and ensure 'Collection date' field is selected.")
        sys.exit(1)

    # Rename columns to standard format
    col_mapping = {
        "BioSample accession": "biosample",
        "Scientific name": "species",
        "Antibiotic": "drug_name",
        "Resistance phenotype": "phenotype",
        date_col: "collection_date",
    }

    # Add optional columns if present
    if "Isolate (PDT accession)" in df.columns:
        col_mapping["Isolate (PDT accession)"] = "pdt_accession"
    if "MIC (mg/L)" in df.columns:
        col_mapping["MIC (mg/L)"] = "mic"
    if "Location" in df.columns:
        col_mapping["Location"] = "location"
    if "Host" in df.columns:
        col_mapping["Host"] = "host"

    df_renamed = df.rename(columns=col_mapping)

    # Check collection_date coverage
    n_with_date = df_renamed["collection_date"].notna().sum()
    date_coverage = n_with_date / len(df_renamed) * 100

    log.info(f"\n📅 Collection date coverage:")
    log.info(f"  - Rows with collection_date: {n_with_date:,}/{len(df_renamed):,} ({date_coverage:.1f}%)")

    if n_with_date == 0:
        log.error("❌ No collection dates found!")
        log.error("Cannot perform temporal split without collection dates.")
        sys.exit(1)

    # Analyze temporal distribution
    dates_parsed = pd.to_datetime(df_renamed["collection_date"], errors="coerce")
    valid_dates = dates_parsed.notna().sum()

    if valid_dates > 0:
        date_min = dates_parsed.min()
        date_max = dates_parsed.max()
        log.info(f"  - Date range: {date_min.date()} to {date_max.date()}")
        log.info(f"  - Time span: {(date_max - date_min).days / 365.25:.1f} years")

        # Year distribution
        year_counts = dates_parsed.dt.year.value_counts().sort_index()
        log.info(f"\n📊 Date distribution by year:")
        for year, count in year_counts.items():
            log.info(f"    {year}: {count:,} samples")
    else:
        log.warning("⚠️  No valid dates after parsing (all NaT)")

    # Drop rows without collection_date (required for temporal split)
    df_with_dates = df_renamed[df_renamed["collection_date"].notna()].copy()
    log.info(f"\n🔍 Keeping {len(df_with_dates):,} rows with collection dates")

    # Convert phenotype to binary labels
    phenotype_map = {
        "Susceptible": 0,
        "susceptible": 0,
        "S": 0,
        "Resistant": 1,
        "resistant": 1,
        "R": 1,
    }

    df_with_dates["label_bin"] = df_with_dates["phenotype"].map(phenotype_map)
    unmapped_phenotypes = df_with_dates[df_with_dates["label_bin"].isna()]["phenotype"].unique()

    if len(unmapped_phenotypes) > 0:
        log.warning(f"⚠️  Unknown phenotypes (dropping): {list(unmapped_phenotypes)}")
        df_with_dates = df_with_dates[df_with_dates["label_bin"].notna()]

    log.info(f"  - After phenotype mapping: {len(df_with_dates):,} rows")

    # Process drugs and SMILES mapping
    if drug_mapping:
        # Map drug names to SMILES
        df_with_dates["drug_name_lower"] = df_with_dates["drug_name"].str.lower().str.strip()
        df_with_dates["smiles"] = df_with_dates["drug_name_lower"].map(drug_mapping)

        # Report mapping statistics
        n_mapped = df_with_dates["smiles"].notna().sum()
        n_unmapped = df_with_dates["smiles"].isna().sum()
        log.info(f"\n💊 Drug SMILES mapping:")
        log.info(f"  - Mapped: {n_mapped:,} rows ({n_mapped/len(df_with_dates)*100:.1f}%)")
        log.info(f"  - Unmapped: {n_unmapped:,} rows ({n_unmapped/len(df_with_dates)*100:.1f}%)")

        if n_unmapped > 0:
            unmapped_drugs = df_with_dates[df_with_dates["smiles"].isna()]["drug_name"].value_counts()
            log.warning(f"⚠️  Top unmapped drugs:")
            for drug, count in unmapped_drugs.head(10).items():
                log.warning(f"    - {drug}: {count:,} rows")
            log.warning(f"  → Dropping {n_unmapped:,} rows without SMILES")
            df_with_dates = df_with_dates[df_with_dates["smiles"].notna()]
    else:
        log.warning("⚠️  No drug mapping provided - SMILES will be missing")
        df_with_dates["smiles"] = None

    # Create isolates table
    isolate_cols = ["biosample", "species", "collection_date"]
    if "pdt_accession" in df_with_dates.columns:
        isolate_cols.append("pdt_accession")
    if "location" in df_with_dates.columns:
        isolate_cols.append("location")
    if "host" in df_with_dates.columns:
        isolate_cols.append("host")

    isolates = df_with_dates[isolate_cols].drop_duplicates(subset=["biosample"])
    isolates = isolates.rename(columns={"biosample": "isolate_id"})
    isolates["source_dataset"] = "ncbi_pathogen_detection"

    # Create drugs table
    drug_cols = ["drug_name"]
    if "smiles" in df_with_dates.columns:
        drug_cols.append("smiles")

    drugs = df_with_dates[drug_cols].drop_duplicates(subset=["drug_name"])
    drugs.insert(0, "drug_id", [f"drug_{i}" for i in range(len(drugs))])

    # Create drug name -> drug_id mapping
    drug_id_map = dict(zip(drugs["drug_name"], drugs["drug_id"]))

    # Create pairs table
    pairs = df_with_dates[["biosample", "drug_name", "label_bin"]].copy()
    pairs["drug_id"] = pairs["drug_name"].map(drug_id_map)
    pairs = pairs.rename(columns={"biosample": "isolate_id"})
    pairs = pairs[["isolate_id", "drug_id", "label_bin"]]

    if "mic" in df_with_dates.columns:
        pairs["mic"] = df_with_dates["mic"]

    # Save to output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    drugs.to_csv(output_dir / "drugs.csv", index=False)
    isolates.to_csv(output_dir / "isolates.csv", index=False)
    pairs.to_csv(output_dir / "pairs.csv", index=False)

    log.info(f"\n✅ Successfully processed NCBI AST data:")
    log.info(f"  - Drugs: {len(drugs):,} ({output_dir / 'drugs.csv'})")
    log.info(f"  - Isolates: {len(isolates):,} ({output_dir / 'isolates.csv'})")
    log.info(f"  - Pairs: {len(pairs):,} ({output_dir / 'pairs.csv'})")

    # Data summary
    log.info(f"\n📈 Dataset statistics:")
    log.info(f"  - Species: {isolates['species'].nunique()} unique")
    log.info(f"  - Drugs: {len(drugs)} unique")
    log.info(f"  - Resistance rate: {pairs['label_bin'].mean()*100:.1f}%")

    species_counts = isolates["species"].value_counts().head(5)
    log.info(f"  - Top species:")
    for species, count in species_counts.items():
        log.info(f"      {species}: {count:,} isolates")

    log.info(f"\n🎯 Next steps:")
    log.info(f"  1. Process data (standardize, build features):")
    log.info(f"     python scripts/process_real_data.py --input-dir {output_dir}")
    log.info(f"  2. Test temporal split:")
    log.info(f"     python -c \"from amrood.splits import temporal_split; ...")
    log.info(f"  3. Run temporal experiments:")
    log.info(f"     python scripts/run_experiments_v2.py --experiments 20-23")


def main():
    parser = argparse.ArgumentParser(
        description="Download and process NCBI Pathogen Detection AST data"
    )
    parser.add_argument(
        "--show-instructions",
        action="store_true",
        help="Show download instructions and exit",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input NCBI AST CSV file (downloaded from web)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ncbi_temporal/raw"),
        help="Output directory for processed data",
    )
    parser.add_argument(
        "--merge-drugs",
        type=Path,
        help="Existing drugs CSV to merge SMILES from (e.g., data/real/processed/drugs_standardized.csv)",
    )
    args = parser.parse_args()

    if args.show_instructions:
        show_download_instructions()
        return

    if not args.input:
        log.error("❌ --input is required (or use --show-instructions)")
        parser.print_help()
        sys.exit(1)

    if not args.input.exists():
        log.error(f"❌ Input file not found: {args.input}")
        sys.exit(1)

    # Load drug mapping if provided
    drug_mapping = None
    if args.merge_drugs:
        drug_mapping = load_drug_mapping(args.merge_drugs)

    # Process NCBI data
    process_ncbi_ast_data(
        input_csv=args.input,
        output_dir=args.output_dir,
        drug_mapping=drug_mapping,
    )


if __name__ == "__main__":
    main()
