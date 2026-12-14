"""Download and process NCBI Pathogen Detection AST data with temporal information.

This script provides:
1. Manual download instructions from NCBI AST Browser
2. Automated conversion of downloaded CSV to project format
3. Preservation of collection_date for temporal split

Usage:
    # Step 1: Download data manually from NCBI AST Browser
    # Go to https://www.ncbi.nlm.nih.gov/pathogens/ast/
    # Apply filters, click Download button

    # Step 2: Process the downloaded file
    python scripts/download_ncbi_ast.py --input downloaded_ast.csv --output-dir data/temporal/raw

    # Step 3: Merge with existing SMILES reference
    python scripts/download_ncbi_ast.py --input downloaded_ast.csv --output-dir data/temporal/raw --merge-with data/real/processed/drugs_standardized.csv
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from amrood.data.ncbi_ast import import_ncbi_ast, merge_raw_tables
from amrood.utils.io import ensure_dir, load_table, save_table

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ESKAPE+ pathogens for filtering
ESKAPE_PLUS_SPECIES = [
    "Escherichia coli",
    "Klebsiella pneumoniae",
    "Acinetobacter baumannii",
    "Pseudomonas aeruginosa",
    "Enterococcus faecium",
    "Enterococcus faecalis",
    "Staphylococcus aureus",
    "Streptococcus pneumoniae",
    "Neisseria gonorrhoeae",
    "Haemophilus influenzae",
]

DOWNLOAD_INSTRUCTIONS = """
================================================================================
📥 NCBI AST DATA DOWNLOAD INSTRUCTIONS
================================================================================

1. Go to: https://www.ncbi.nlm.nih.gov/pathogens/ast/

2. Apply Filters:
   a) Scientific name: Select ESKAPE+ pathogens
      - Escherichia coli
      - Klebsiella pneumoniae
      - Staphylococcus aureus
      - Pseudomonas aeruginosa
      - Acinetobacter baumannii
      - Enterococcus faecium
      - Enterococcus faecalis
      - Streptococcus pneumoniae
      - Neisseria gonorrhoeae
      - Haemophilus influenzae

   b) Resistance phenotype: Susceptible, Resistant (exclude Intermediate)

   c) Collection date: (optional) Filter by date range for specific period

3. Click "Download" button in table header

4. Select format: CSV (comma-separated)

5. Save file (e.g., "ncbi_ast_eskape_2024.csv")

6. Run this script:
   python scripts/download_ncbi_ast.py --input ncbi_ast_eskape_2024.csv --output-dir data/temporal/raw

================================================================================
⚠️  IMPORTANT NOTES:
- Web download limit: 100,000 rows
- For larger datasets, use Google Cloud BigQuery
- Make sure to include "Collection date" column in the export
- Recommended: Download by species if hitting row limit
================================================================================
"""


def validate_ast_file(df: pd.DataFrame) -> None:
    """Validate that the AST file has required columns."""
    required = ["Scientific name", "Antibiotic", "Resistance phenotype"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        # Try alternative column names
        alt_names = {
            "Scientific name": ["scientific_name", "species", "organism"],
            "Antibiotic": ["antibiotic", "drug", "antimicrobial"],
            "Resistance phenotype": ["phenotype", "resistance_phenotype", "AST phenotype"],
        }
        found = False
        for req in required:
            for alt in alt_names.get(req, []):
                if alt in df.columns:
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"Missing required column: '{req}'. "
                    f"Available columns: {list(df.columns)}"
                )

    # Check for collection date
    date_cols = ["Collection date", "collection_date", "Collection Date"]
    has_date = any(col in df.columns for col in date_cols)
    if not has_date:
        log.warning(
            "⚠️  No collection_date column found! Temporal split will not be possible. "
            "Make sure to include 'Collection date' in the NCBI AST export."
        )
    else:
        date_col = next(col for col in date_cols if col in df.columns)
        n_with_date = df[date_col].notna().sum()
        n_total = len(df)
        log.info(
            f"✓ Collection date found: {n_with_date}/{n_total} rows ({100*n_with_date/n_total:.1f}%) have dates"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Process NCBI AST data for temporal AMR prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=DOWNLOAD_INSTRUCTIONS,
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Path to downloaded NCBI AST CSV file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/temporal/raw"),
        help="Output directory for processed tables (default: data/temporal/raw)",
    )
    parser.add_argument(
        "--merge-with",
        type=Path,
        help="Path to existing drugs table to merge SMILES from (optional)",
    )
    parser.add_argument(
        "--show-instructions",
        action="store_true",
        help="Show download instructions and exit",
    )
    parser.add_argument(
        "--species-filter",
        nargs="+",
        default=None,
        help="Filter to specific species (default: all in file)",
    )
    parser.add_argument(
        "--isolate-prefix",
        default="ncbi",
        help="Prefix for generated isolate_id values (default: ncbi)",
    )
    parser.add_argument(
        "--source-dataset",
        default="ncbi_ast",
        help="source_dataset label written to isolates.csv/pairs.csv",
    )
    args = parser.parse_args()

    if args.show_instructions or not args.input:
        print(DOWNLOAD_INSTRUCTIONS)
        if not args.input:
            log.info("No input file specified. Use --input to process a downloaded AST file.")
        return

    # Validate input
    if not args.input.exists():
        log.error(f"Input file not found: {args.input}")
        log.info("Run with --show-instructions to see download guide")
        return

    # Load AST data
    log.info(f"Loading NCBI AST data from {args.input}")
    try:
        ast_df = pd.read_csv(args.input, low_memory=False)
    except Exception as e:
        log.error(f"Failed to read CSV file: {e}")
        log.info("Make sure the file is a valid CSV export from NCBI AST Browser")
        return

    log.info(f"Loaded {len(ast_df):,} rows, {len(ast_df.columns)} columns")

    # Validate
    validate_ast_file(ast_df)

    # Species filter
    if args.species_filter:
        species_col = "Scientific name" if "Scientific name" in ast_df.columns else "scientific_name"
        before = len(ast_df)
        ast_df = ast_df[ast_df[species_col].isin(args.species_filter)]
        log.info(f"Filtered to {args.species_filter}: {before:,} → {len(ast_df):,} rows")

    # Load existing drugs for SMILES mapping
    existing_drugs = None
    if args.merge_with and args.merge_with.exists():
        log.info(f"Loading existing drugs from {args.merge_with}")
        existing_drugs = load_table(args.merge_with)
        log.info(f"Loaded {len(existing_drugs)} drugs with SMILES")

    # Import and convert
    log.info("Converting NCBI AST format to project tables...")
    tables = import_ncbi_ast(
        ast_df=ast_df,
        existing_drugs=existing_drugs,
        smiles_reference=None,
        isolate_prefix=args.isolate_prefix,
        source_dataset=args.source_dataset,
    )

    drugs = tables["drugs"]
    isolates = tables["isolates"]
    pairs = tables["pairs"]

    log.info(f"Conversion complete:")
    log.info(f"  - Drugs: {len(drugs):,}")
    log.info(f"  - Isolates: {len(isolates):,}")
    log.info(f"  - Pairs: {len(pairs):,}")

    # Check collection_date coverage
    if "collection_date" in isolates.columns:
        n_with_date = isolates["collection_date"].notna().sum()
        pct = 100 * n_with_date / len(isolates)
        log.info(f"  - Isolates with collection_date: {n_with_date:,} ({pct:.1f}%)")

        # Show date range
        dates = pd.to_datetime(isolates["collection_date"], errors="coerce")
        date_min = dates.min()
        date_max = dates.max()
        if pd.notna(date_min) and pd.notna(date_max):
            log.info(f"  - Date range: {date_min.date()} to {date_max.date()}")

    # Save
    ensure_dir(args.output_dir)
    save_table(drugs, args.output_dir / "drugs.csv")
    save_table(isolates, args.output_dir / "isolates.csv")
    save_table(pairs, args.output_dir / "pairs.csv")

    log.info(f"\n✓ Saved to {args.output_dir}/")
    log.info(f"  - drugs.csv")
    log.info(f"  - isolates.csv")
    log.info(f"  - pairs.csv")
    log.info(f"\nNext steps:")
    log.info(f"  1. Download genome features for these isolates (if needed)")
    log.info(f"  2. Run temporal split: python scripts/run_temporal_experiment.py")


if __name__ == "__main__":
    main()
