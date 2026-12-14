"""Build merged_v5 by adding cold-drug expansion to merged_v4.

Adds BV-BRC cold-drug expansion data (14 drugs, ~44k pairs) to merged_v4.
Then re-runs preprocessing and split computation.

Key additions:
  - TB drugs (bedaquiline, clofazimine, delamanid, rifabutin): ~40k new M.tuberculosis pairs
  - New cold drugs: ceftobiprole, ceftaroline, cefiderocol, tedizolid, dalbavancin, etc.
  - Species diversity: S.suis, P.aeruginosa, Enterococcus, Staphylococcus spp.

Usage:
    python scripts/build_merged_v5.py
    python scripts/build_merged_v5.py --skip-reprocess   # only merge raw tables
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from amrood.utils.io import load_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("build_v5")

V4_RAW = PROJECT_ROOT / "data" / "merged_v4" / "raw"
EXPANSION_RAW = PROJECT_ROOT / "data" / "archive" / "cold_drug_expansion" / "raw"
V5_RAW = PROJECT_ROOT / "data" / "merged_v5" / "raw"
V5_PROCESSED = PROJECT_ROOT / "data" / "merged_v5" / "processed"
V5_SPLITS = PROJECT_ROOT / "data" / "merged_v5" / "splits"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build merged_v5 = merged_v4 + cold drug expansion")
    parser.add_argument("--skip-reprocess", action="store_true",
                        help="Only merge raw tables, skip preprocessing/splits")
    args = parser.parse_args()

    V5_RAW.mkdir(parents=True, exist_ok=True)

    # ── Load merged_v4 ───────────────────────────────────────────────
    log.info("Loading merged_v4...")
    v4_drugs = load_table(V4_RAW / "drugs.csv")
    v4_iso = load_table(V4_RAW / "isolates.csv")
    v4_pairs = load_table(V4_RAW / "pairs.csv")

    v4_iso["isolate_id"] = v4_iso["isolate_id"].astype(str)
    v4_pairs["isolate_id"] = v4_pairs["isolate_id"].astype(str)
    v4_pairs["drug_id"] = v4_pairs["drug_id"].astype(str)
    log.info("  v4: %d drugs, %d isolates, %d pairs",
             len(v4_drugs), len(v4_iso), len(v4_pairs))

    # ── Load cold drug expansion ─────────────────────────────────────
    log.info("Loading cold drug expansion...")
    ex_drugs = load_table(EXPANSION_RAW / "drugs.csv")
    ex_iso = load_table(EXPANSION_RAW / "isolates.csv")
    ex_pairs = load_table(EXPANSION_RAW / "pairs.csv")

    ex_iso["isolate_id"] = ex_iso["isolate_id"].astype(str)
    ex_pairs["isolate_id"] = ex_pairs["isolate_id"].astype(str)
    ex_pairs["drug_id"] = ex_pairs["drug_id"].astype(str)
    log.info("  expansion: %d drugs, %d isolates, %d pairs",
             len(ex_drugs), len(ex_iso), len(ex_pairs))

    # ── Merge drugs ──────────────────────────────────────────────────
    new_drug_ids = set(ex_drugs["drug_id"]) - set(v4_drugs["drug_id"])
    if new_drug_ids:
        new_drugs = ex_drugs[ex_drugs["drug_id"].isin(new_drug_ids)]
        drugs = pd.concat([v4_drugs, new_drugs], ignore_index=True).drop_duplicates("drug_id")
        log.info("  New drugs: %s", sorted(new_drug_ids))
    else:
        drugs = v4_drugs.copy()
        log.info("  No new drugs (all already in v4)")

    # Update SMILES for existing drugs if expansion has better ones
    ex_smiles = dict(zip(ex_drugs["drug_id"], ex_drugs["smiles"]))
    for idx, row in drugs.iterrows():
        if pd.isna(row.get("smiles")) and row["drug_id"] in ex_smiles:
            drugs.at[idx, "smiles"] = ex_smiles[row["drug_id"]]
            log.info("  Updated SMILES for %s", row["drug_id"])

    log.info("  Total drugs: %d", len(drugs))

    # ── Merge isolates ───────────────────────────────────────────────
    existing_iso_ids = set(v4_iso["isolate_id"])
    new_iso = ex_iso[~ex_iso["isolate_id"].isin(existing_iso_ids)].copy()
    log.info("  New isolates: %d", len(new_iso))

    shared_iso_cols = sorted(set(v4_iso.columns) & set(new_iso.columns))
    if len(new_iso) > 0:
        iso = pd.concat([v4_iso, new_iso[shared_iso_cols]], ignore_index=True)
    else:
        iso = v4_iso.copy()

    # Fill dates for existing undated isolates
    if "collection_date" in ex_iso.columns:
        ex_dates = (
            ex_iso[ex_iso["collection_date"].notna()]
            [["isolate_id", "collection_date"]]
            .drop_duplicates("isolate_id")
            .rename(columns={"collection_date": "_ex_date"})
        )
        iso["_orig_date"] = pd.to_datetime(iso["collection_date"], errors="coerce")
        iso = iso.merge(ex_dates, on="isolate_id", how="left")
        fill_mask = iso["_orig_date"].isna() & iso["_ex_date"].notna()
        n_filled = int(fill_mask.sum())
        if n_filled > 0:
            iso.loc[fill_mask, "collection_date"] = iso.loc[fill_mask, "_ex_date"]
            log.info("  Filled %d missing dates from expansion metadata", n_filled)
        iso = iso.drop(columns=["_orig_date", "_ex_date"], errors="ignore")

    log.info("  Total isolates: %d", len(iso))

    # ── Merge pairs ──────────────────────────────────────────────────
    valid_drugs = set(drugs["drug_id"])
    ex_pairs = ex_pairs[ex_pairs["drug_id"].isin(valid_drugs)].copy()

    # Efficient dedup using set of (isolate_id, drug_id) tuples
    existing_pair_keys = set(zip(v4_pairs["isolate_id"], v4_pairs["drug_id"]))
    new_pair_mask = ~ex_pairs.apply(
        lambda r: (r["isolate_id"], r["drug_id"]) in existing_pair_keys, axis=1
    )
    new_pairs = ex_pairs[new_pair_mask]
    log.info("  New pairs: %d (filtered from %d expansion pairs)", len(new_pairs), len(ex_pairs))

    shared_pair_cols = sorted(set(v4_pairs.columns) & set(new_pairs.columns))
    if len(new_pairs) > 0:
        pairs = pd.concat([v4_pairs, new_pairs[shared_pair_cols]], ignore_index=True)
    else:
        pairs = v4_pairs.copy()
    pairs = pairs.drop_duplicates(subset=["isolate_id", "drug_id"], keep="first")
    log.info("  Total pairs: %d", len(pairs))

    # ── Merge genome features (streaming — v4 file is ~2GB) ─────────
    v4_gf_path = V4_RAW / "genome_features.csv"
    v5_gf_path = V5_RAW / "genome_features.csv"

    if v4_gf_path.exists():
        log.info("Merging genome features (streaming mode for large file)...")

        # Read header to get column names
        v4_header = pd.read_csv(v4_gf_path, nrows=0)
        feat_cols = [c for c in v4_header.columns if c != "isolate_id"]
        log.info("  v4 genome features: %d feature columns", len(feat_cols))

        # Get existing isolate IDs by reading just the first column
        v4_gf_ids = set(
            pd.read_csv(v4_gf_path, usecols=["isolate_id"], dtype=str)["isolate_id"]
        )
        log.info("  v4 genome feature isolates: %d", len(v4_gf_ids))

        # Copy v4 file as base
        shutil.copy2(v4_gf_path, v5_gf_path)
        log.info("  Copied v4 genome_features.csv to v5")

        # Append zero-feature rows for new isolates
        new_gf_ids = set(iso["isolate_id"]) - v4_gf_ids
        if new_gf_ids:
            zero_row_template = ",".join(["0"] * len(feat_cols))
            with open(v5_gf_path, "a", newline="\n") as f:
                for iso_id in sorted(new_gf_ids):
                    f.write(f"{iso_id},{zero_row_template}\n")
            log.info("  Appended %d zero-feature rows for new isolates", len(new_gf_ids))
        else:
            log.info("  No new genome feature rows needed")
    else:
        log.warning("No v4 genome_features.csv found, skipping")

    # ── Save raw tables ──────────────────────────────────────────────
    drugs.to_csv(V5_RAW / "drugs.csv", index=False)
    iso.to_csv(V5_RAW / "isolates.csv", index=False)
    pairs.to_csv(V5_RAW / "pairs.csv", index=False)
    log.info("Saved merged_v5 raw tables to %s", V5_RAW)

    # ── Summary before reprocessing ──────────────────────────────────
    iso["_d"] = pd.to_datetime(iso["collection_date"], errors="coerce")
    dated = iso["_d"].notna().sum()
    log.info("=" * 60)
    log.info("MERGED_V5 RAW SUMMARY")
    log.info("=" * 60)
    log.info("  Drugs:          %d", len(drugs))
    log.info("  Isolates:       %d", len(iso))
    log.info("  Pairs:          %d", len(pairs))
    log.info("  Dated isolates: %d / %d (%.1f%%)", dated, len(iso), 100 * dated / len(iso))

    log.info("\nSource distribution:")
    if "source_dataset" in iso.columns:
        for src, cnt in iso["source_dataset"].value_counts().items():
            log.info("  %-35s %6d", src, cnt)

    if args.skip_reprocess:
        log.info("Skipping reprocessing (--skip-reprocess)")
        return

    # ── Reprocess ────────────────────────────────────────────────────
    V5_PROCESSED.mkdir(parents=True, exist_ok=True)
    V5_SPLITS.mkdir(parents=True, exist_ok=True)

    log.info("Re-running preprocessing...")
    from run_experiment import prepare_data as _prepare, build_splits as _build_splits
    _prepare(V5_RAW, V5_PROCESSED)

    log.info("Re-building splits...")
    _build_splits(V5_PROCESSED, V5_SPLITS)

    # ── Final summary ────────────────────────────────────────────────
    final_drugs = load_table(V5_PROCESSED / "drugs_standardized.csv")
    final_pairs = load_table(V5_PROCESSED / "pairs_processed.csv")
    log.info("=" * 60)
    log.info("MERGED_V5 PROCESSED SUMMARY")
    log.info("=" * 60)
    log.info("  Standardized drugs: %d", len(final_drugs))
    log.info("  Processed pairs:    %d", len(final_pairs))

    mmp_path = V5_SPLITS / "local_edit_pairs.csv"
    if mmp_path.exists():
        mmp = load_table(mmp_path)
        log.info("  MMP pairs: %d", len(mmp))
        n_mmp_drugs = len(set(mmp["drug_id_a"]) | set(mmp["drug_id_b"]))
        log.info("  MMP drugs: %d", n_mmp_drugs)


if __name__ == "__main__":
    main()
