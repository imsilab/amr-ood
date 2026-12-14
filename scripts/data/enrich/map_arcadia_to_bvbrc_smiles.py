"""Map Arcadia drug names to BV-BRC SMILES and filter dataset.

This script:
1. Loads Arcadia temporal data (49 drugs)
2. Maps drug names to BV-BRC drugs with SMILES
3. Filters to only matched drugs (43 drugs, 45,483 pairs)
4. Saves filtered dataset with SMILES

Usage:
    python scripts/map_arcadia_to_bvbrc_smiles.py \
        --arcadia-dir data/arcadia_temporal/raw \
        --bvbrc-drugs data/real/processed/drugs_standardized.csv \
        --output-dir data/arcadia_temporal/processed
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Map Arcadia drugs to BV-BRC SMILES")
    parser.add_argument(
        "--arcadia-dir",
        type=Path,
        default=Path("data/arcadia_temporal/raw"),
        help="Arcadia raw data directory",
    )
    parser.add_argument(
        "--bvbrc-drugs",
        type=Path,
        default=Path("data/real/processed/drugs_standardized.csv"),
        help="BV-BRC drugs with SMILES",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/arcadia_temporal/processed"),
        help="Output directory",
    )
    args = parser.parse_args()

    # Load data
    log.info(f"Loading Arcadia data from {args.arcadia_dir}")
    arcadia_drugs = pd.read_csv(args.arcadia_dir / "drugs.csv")
    arcadia_isolates = pd.read_csv(args.arcadia_dir / "isolates.csv")
    arcadia_pairs = pd.read_csv(args.arcadia_dir / "pairs.csv")

    log.info(f"Loading BV-BRC drugs from {args.bvbrc_drugs}")
    bvbrc_drugs = pd.read_csv(args.bvbrc_drugs)

    # Create drug name mapping
    drug_id_to_name = dict(zip(arcadia_drugs["drug_id"], arcadia_drugs["drug_name"]))
    arcadia_pairs["drug_name"] = arcadia_pairs["drug_id"].map(drug_id_to_name)

    # Find matched drugs
    bvbrc_names_lower = bvbrc_drugs["drug_name"].str.lower().str.strip()
    arcadia_names_lower = arcadia_drugs["drug_name"].str.lower().str.strip()

    matched_drugs = set(bvbrc_names_lower) & set(arcadia_names_lower)
    unmatched_drugs = set(arcadia_names_lower) - set(bvbrc_names_lower)

    log.info(f"\nDrug matching:")
    log.info(f"  - Arcadia drugs: {len(arcadia_drugs)}")
    log.info(f"  - BV-BRC drugs: {len(bvbrc_drugs)}")
    log.info(f"  - Matched: {len(matched_drugs)} ({len(matched_drugs)/len(arcadia_drugs)*100:.1f}%)")
    log.info(f"  - Unmatched: {len(unmatched_drugs)}")

    if unmatched_drugs:
        log.info(f"\nUnmatched drugs (will be dropped):")
        for drug in sorted(unmatched_drugs):
            count = len(arcadia_pairs[arcadia_pairs["drug_name"].str.lower() == drug])
            log.info(f"  - {drug}: {count:,} pairs")

    # Filter pairs to only matched drugs
    arcadia_pairs["drug_name_lower"] = arcadia_pairs["drug_name"].str.lower().str.strip()
    matched_pairs = arcadia_pairs[arcadia_pairs["drug_name_lower"].isin(matched_drugs)].copy()

    log.info(f"\nPairs filtering:")
    log.info(f"  - Original: {len(arcadia_pairs):,} pairs")
    log.info(f"  - Matched: {len(matched_pairs):,} pairs ({len(matched_pairs)/len(arcadia_pairs)*100:.1f}%)")
    log.info(f"  - Dropped: {len(arcadia_pairs) - len(matched_pairs):,} pairs")

    # Create SMILES mapping from BV-BRC
    bvbrc_drugs["drug_name_lower"] = bvbrc_drugs["drug_name"].str.lower().str.strip()
    smiles_map = dict(zip(bvbrc_drugs["drug_name_lower"], bvbrc_drugs["smiles"]))
    smiles_std_map = dict(zip(bvbrc_drugs["drug_name_lower"], bvbrc_drugs["smiles_std"]))

    # Map SMILES to matched drugs
    matched_pairs["smiles"] = matched_pairs["drug_name_lower"].map(smiles_map)
    matched_pairs["smiles_std"] = matched_pairs["drug_name_lower"].map(smiles_std_map)

    # Check for mapping failures
    missing_smiles = matched_pairs["smiles"].isna().sum()
    if missing_smiles > 0:
        log.warning(f"WARNING: {missing_smiles} pairs missing SMILES after mapping!")

    # Create new drug table with SMILES
    unique_drugs = matched_pairs[["drug_name", "drug_name_lower", "smiles", "smiles_std"]].drop_duplicates()
    unique_drugs = unique_drugs.dropna(subset=["smiles"])
    unique_drugs["drug_id"] = [f"drug_{i}" for i in range(len(unique_drugs))]
    unique_drugs = unique_drugs[["drug_id", "drug_name", "smiles", "smiles_std"]]

    log.info(f"\nNew drug table: {len(unique_drugs)} drugs with SMILES")

    # Update pairs with new drug_id
    drug_name_to_id = dict(zip(unique_drugs["drug_name"], unique_drugs["drug_id"]))
    matched_pairs["drug_id_new"] = matched_pairs["drug_name"].map(drug_name_to_id)

    # Final pairs table
    pairs_final = matched_pairs[["isolate_id", "drug_id_new", "label_bin"]].copy()
    pairs_final = pairs_final.rename(columns={"drug_id_new": "drug_id"})
    pairs_final = pairs_final.dropna()

    # Filter isolates to only those in pairs
    isolates_in_pairs = set(pairs_final["isolate_id"])
    isolates_final = arcadia_isolates[arcadia_isolates["isolate_id"].isin(isolates_in_pairs)].copy()

    log.info(f"\nFinal dataset:")
    log.info(f"  - Drugs: {len(unique_drugs)} (with SMILES)")
    log.info(f"  - Isolates: {len(isolates_final)}")
    log.info(f"  - Pairs: {len(pairs_final)}")

    # Resistance rate
    resistance_rate = pairs_final["label_bin"].mean() * 100
    log.info(f"  - Resistance rate: {resistance_rate:.1f}%")

    # Save
    args.output_dir.mkdir(parents=True, exist_ok=True)
    unique_drugs.to_csv(args.output_dir / "drugs.csv", index=False)
    isolates_final.to_csv(args.output_dir / "isolates.csv", index=False)
    pairs_final.to_csv(args.output_dir / "pairs.csv", index=False)

    log.info(f"\nSaved to {args.output_dir}/")
    log.info(f"  - drugs.csv: {len(unique_drugs)} drugs")
    log.info(f"  - isolates.csv: {len(isolates_final)} isolates")
    log.info(f"  - pairs.csv: {len(pairs_final)} pairs")

    log.info(f"\nReady for temporal experiments!")


if __name__ == "__main__":
    main()
