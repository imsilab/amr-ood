"""Build merged_v6 = merged_v5 + NCBI Pathogen Detection AST.

Adds ~30k isolates, ~386k pairs from NCBI Pathogen Detection FTP metadata.
Fills missing SMILES from PubChem lookup.

Usage:
    python scripts/build_merged_v6.py
    python scripts/build_merged_v6.py --skip-reprocess
"""

from __future__ import annotations

import argparse
import json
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
log = logging.getLogger("build_v6")

V5_RAW = PROJECT_ROOT / "data" / "merged_v5" / "raw"
NCBI_RAW = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "raw"
NCBI_SMILES = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "smiles_lookup.json"
V6_RAW = PROJECT_ROOT / "data" / "merged_v6" / "raw"
V6_PROCESSED = PROJECT_ROOT / "data" / "merged_v6" / "processed"
V6_SPLITS = PROJECT_ROOT / "data" / "merged_v6" / "splits"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build merged_v6 = merged_v5 + NCBI Pathogen AST")
    parser.add_argument("--skip-reprocess", action="store_true",
                        help="Only merge raw tables, skip preprocessing/splits")
    args = parser.parse_args()

    V6_RAW.mkdir(parents=True, exist_ok=True)

    # ── Load merged_v5 ───────────────────────────────────────────────
    log.info("Loading merged_v5...")
    v5_drugs = load_table(V5_RAW / "drugs.csv")
    v5_iso = load_table(V5_RAW / "isolates.csv")
    v5_pairs = load_table(V5_RAW / "pairs.csv")

    v5_iso["isolate_id"] = v5_iso["isolate_id"].astype(str)
    v5_pairs["isolate_id"] = v5_pairs["isolate_id"].astype(str)
    v5_pairs["drug_id"] = v5_pairs["drug_id"].astype(str)
    log.info("  v5: %d drugs, %d isolates, %d pairs",
             len(v5_drugs), len(v5_iso), len(v5_pairs))

    # ── Load NCBI Pathogen Detection AST ──────────────────────────────
    log.info("Loading NCBI Pathogen Detection AST...")
    nc_drugs = load_table(NCBI_RAW / "drugs.csv")
    nc_iso = load_table(NCBI_RAW / "isolates.csv")
    nc_pairs = load_table(NCBI_RAW / "pairs.csv")

    nc_iso["isolate_id"] = nc_iso["isolate_id"].astype(str)
    nc_pairs["isolate_id"] = nc_pairs["isolate_id"].astype(str)
    nc_pairs["drug_id"] = nc_pairs["drug_id"].astype(str)
    log.info("  ncbi: %d drugs, %d isolates, %d pairs",
             len(nc_drugs), len(nc_iso), len(nc_pairs))

    # ── Fill SMILES from PubChem lookup ───────────────────────────────
    if NCBI_SMILES.exists():
        with open(NCBI_SMILES) as f:
            smiles_lookup = json.load(f)
        for idx, row in nc_drugs.iterrows():
            if pd.isna(row.get("smiles")) and row["drug_id"] in smiles_lookup:
                nc_drugs.at[idx, "smiles"] = smiles_lookup[row["drug_id"]]
        n_with = nc_drugs["smiles"].notna().sum()
        log.info("  SMILES after PubChem fill: %d / %d", n_with, len(nc_drugs))

    # ── Merge drugs ──────────────────────────────────────────────────
    existing_drug_ids = set(v5_drugs["drug_id"])
    new_drug_ids = set(nc_drugs["drug_id"]) - existing_drug_ids
    if new_drug_ids:
        new_drugs = nc_drugs[nc_drugs["drug_id"].isin(new_drug_ids)]
        # Keep only columns that exist in v5_drugs
        shared_cols = sorted(set(v5_drugs.columns) & set(new_drugs.columns))
        drugs = pd.concat([v5_drugs, new_drugs[shared_cols]], ignore_index=True)
        drugs = drugs.drop_duplicates("drug_id", keep="first")
        log.info("  New drugs: %d → %s", len(new_drug_ids), sorted(new_drug_ids)[:20])
    else:
        drugs = v5_drugs.copy()
        log.info("  No new drugs")

    # Update SMILES for existing drugs if v5 is missing but NCBI has it
    nc_smiles_map = dict(zip(nc_drugs["drug_id"], nc_drugs["smiles"]))
    n_updated = 0
    for idx, row in drugs.iterrows():
        if pd.isna(row.get("smiles")) and row["drug_id"] in nc_smiles_map:
            smi = nc_smiles_map[row["drug_id"]]
            if pd.notna(smi):
                drugs.at[idx, "smiles"] = smi
                n_updated += 1
    if n_updated:
        log.info("  Updated SMILES for %d existing drugs", n_updated)

    log.info("  Total drugs: %d (%d with SMILES)",
             len(drugs), drugs["smiles"].notna().sum())

    # ── Merge isolates ───────────────────────────────────────────────
    existing_iso_ids = set(v5_iso["isolate_id"])
    new_iso = nc_iso[~nc_iso["isolate_id"].isin(existing_iso_ids)].copy()
    log.info("  New isolates: %d", len(new_iso))

    shared_iso_cols = sorted(set(v5_iso.columns) & set(new_iso.columns))
    if len(new_iso) > 0:
        iso = pd.concat([v5_iso, new_iso[shared_iso_cols]], ignore_index=True)
    else:
        iso = v5_iso.copy()

    # Fill dates for existing undated isolates from NCBI metadata
    if "collection_date" in nc_iso.columns:
        nc_dates = (
            nc_iso[nc_iso["collection_date"].notna() & (nc_iso["collection_date"] != "NULL")]
            [["isolate_id", "collection_date"]]
            .drop_duplicates("isolate_id")
            .rename(columns={"collection_date": "_nc_date"})
        )
        iso["_orig_date"] = pd.to_datetime(iso["collection_date"], errors="coerce")
        iso = iso.merge(nc_dates, on="isolate_id", how="left")
        fill_mask = iso["_orig_date"].isna() & iso["_nc_date"].notna()
        n_filled = int(fill_mask.sum())
        if n_filled > 0:
            iso.loc[fill_mask, "collection_date"] = iso.loc[fill_mask, "_nc_date"]
            log.info("  Filled %d missing dates from NCBI metadata", n_filled)
        iso = iso.drop(columns=["_orig_date", "_nc_date"], errors="ignore")

    log.info("  Total isolates: %d", len(iso))

    # ── Merge pairs ──────────────────────────────────────────────────
    valid_drugs = set(drugs["drug_id"])
    nc_pairs_valid = nc_pairs[nc_pairs["drug_id"].isin(valid_drugs)].copy()

    # Efficient dedup using set of tuples
    existing_pair_keys = set(zip(v5_pairs["isolate_id"], v5_pairs["drug_id"]))
    nc_pair_keys = list(zip(nc_pairs_valid["isolate_id"], nc_pairs_valid["drug_id"]))
    new_mask = [k not in existing_pair_keys for k in nc_pair_keys]
    new_pairs = nc_pairs_valid[new_mask]
    log.info("  New pairs: %d (filtered from %d NCBI pairs)", len(new_pairs), len(nc_pairs_valid))

    shared_pair_cols = sorted(set(v5_pairs.columns) & set(new_pairs.columns))
    if len(new_pairs) > 0:
        pairs = pd.concat([v5_pairs, new_pairs[shared_pair_cols]], ignore_index=True)
    else:
        pairs = v5_pairs.copy()
    pairs = pairs.drop_duplicates(subset=["isolate_id", "drug_id"], keep="first")
    log.info("  Total pairs: %d", len(pairs))

    # ── Merge genome features (streaming) ─────────────────────────────
    v5_gf_path = V5_RAW / "genome_features.csv"
    v6_gf_path = V6_RAW / "genome_features.csv"

    if v5_gf_path.exists():
        log.info("Merging genome features (streaming)...")
        v5_header = pd.read_csv(v5_gf_path, nrows=0)
        feat_cols = [c for c in v5_header.columns if c != "isolate_id"]
        log.info("  v5 genome features: %d feature columns", len(feat_cols))

        v5_gf_ids = set(
            pd.read_csv(v5_gf_path, usecols=["isolate_id"], dtype=str)["isolate_id"]
        )
        log.info("  v5 genome feature isolates: %d", len(v5_gf_ids))

        shutil.copy2(v5_gf_path, v6_gf_path)
        log.info("  Copied v5 genome_features.csv to v6")

        new_gf_ids = set(iso["isolate_id"].astype(str)) - v5_gf_ids
        if new_gf_ids:
            zero_row_template = ",".join(["0"] * len(feat_cols))
            with open(v6_gf_path, "a", newline="\n") as f:
                for iso_id in sorted(new_gf_ids):
                    f.write(f"{iso_id},{zero_row_template}\n")
            log.info("  Appended %d zero-feature rows for new isolates", len(new_gf_ids))
        else:
            log.info("  No new genome feature rows needed")
    else:
        log.warning("No v5 genome_features.csv found, skipping")

    # ── Deduplicate isolates (prefer rows with collection_year) ─────
    n_before = len(iso)
    iso["_has_year"] = iso["collection_year"].notna().astype(int) if "collection_year" in iso.columns else 0
    iso = iso.sort_values(["isolate_id", "_has_year"], ascending=[True, False])
    iso = iso.drop_duplicates("isolate_id", keep="first")
    iso = iso.drop(columns=["_has_year"], errors="ignore")
    if len(iso) < n_before:
        log.info("  Deduped isolates: %d → %d (removed %d duplicates)", n_before, len(iso), n_before - len(iso))

    # ── Save raw tables ──────────────────────────────────────────────
    drugs.to_csv(V6_RAW / "drugs.csv", index=False)
    iso.to_csv(V6_RAW / "isolates.csv", index=False)
    pairs.to_csv(V6_RAW / "pairs.csv", index=False)
    log.info("Saved merged_v6 raw tables to %s", V6_RAW)

    # ── Summary ──────────────────────────────────────────────────────
    iso["_d"] = pd.to_datetime(iso["collection_date"], errors="coerce")
    dated = iso["_d"].notna().sum()

    log.info("=" * 60)
    log.info("MERGED_V6 RAW SUMMARY")
    log.info("=" * 60)
    log.info("  Drugs:          %d (%d with SMILES)", len(drugs), drugs["smiles"].notna().sum())
    log.info("  Isolates:       %d", len(iso))
    log.info("  Pairs:          %d", len(pairs))
    log.info("  Dated isolates: %d / %d (%.1f%%)", dated, len(iso), 100 * dated / len(iso))

    # Temporal split summary
    m = pairs.merge(iso[["isolate_id", "_d"]], left_on="isolate_id",
                    right_on="isolate_id", how="left")
    train = m[m["_d"] < "2012-01-01"]
    val = m[(m["_d"] >= "2012-01-01") & (m["_d"] < "2016-01-01")]
    test = m[m["_d"] >= "2016-01-01"]
    undated = m[m["_d"].isna()]

    train_drugs = set(train["drug_id"])
    test_drugs = set(test["drug_id"])
    cold_drugs = test_drugs - train_drugs

    log.info("\n  Temporal Split (2012/2016):")
    log.info("    Train:   %8d pairs, %3d drugs", len(train), len(train_drugs))
    log.info("    Val:     %8d pairs, %3d drugs", len(val), val["drug_id"].nunique())
    log.info("    Test:    %8d pairs, %3d drugs", len(test), len(test_drugs))
    log.info("    Undated: %8d pairs", len(undated))
    log.info("    Cold drugs: %d", len(cold_drugs))
    for cd in sorted(cold_drugs):
        n = len(test[test["drug_id"] == cd])
        log.info("      %-35s %5d pairs", cd, n)

    if args.skip_reprocess:
        log.info("Skipping reprocessing (--skip-reprocess)")
        return

    # ── Reprocess ────────────────────────────────────────────────────
    V6_PROCESSED.mkdir(parents=True, exist_ok=True)
    V6_SPLITS.mkdir(parents=True, exist_ok=True)

    log.info("Re-running preprocessing...")
    from run_experiment import prepare_data as _prepare, build_splits as _build_splits
    _prepare(V6_RAW, V6_PROCESSED)

    log.info("Re-building splits...")
    _build_splits(V6_PROCESSED, V6_SPLITS)


if __name__ == "__main__":
    main()
