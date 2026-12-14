"""Build final merged_v4 by adding TB expansion to existing merged_v4.

Takes merged_v4 + bvbrc_tb archive and produces the final merged_v4.
Then runs preprocessing and split computation.

Usage:
    python scripts/build_merged_v4_final.py
"""

from __future__ import annotations

import logging
import re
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
log = logging.getLogger("build_v4_final")

V4_DIR = PROJECT_ROOT / "data" / "merged_v4" / "raw"
TB_DIR = PROJECT_ROOT / "data" / "archive" / "bvbrc_tb" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "merged_v4" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "merged_v4" / "splits"


def main() -> None:
    # ── Load existing merged_v4 ─────────────────────────────────────
    log.info("Loading merged_v4...")
    v4_drugs = load_table(V4_DIR / "drugs.csv")
    v4_iso = load_table(V4_DIR / "isolates.csv")
    v4_pairs = load_table(V4_DIR / "pairs.csv")

    v4_iso["isolate_id"] = v4_iso["isolate_id"].astype(str)
    v4_pairs["isolate_id"] = v4_pairs["isolate_id"].astype(str)
    v4_pairs["drug_id"] = v4_pairs["drug_id"].astype(str)

    log.info("  v4: %d drugs, %d isolates, %d pairs", len(v4_drugs), len(v4_iso), len(v4_pairs))

    # ── Load TB expansion ───────────────────────────────────────────
    log.info("Loading TB expansion...")
    tb_drugs = load_table(TB_DIR / "drugs.csv")
    tb_iso = load_table(TB_DIR / "isolates.csv")
    tb_pairs = load_table(TB_DIR / "pairs.csv")

    tb_iso["isolate_id"] = tb_iso["isolate_id"].astype(str)
    tb_pairs["isolate_id"] = tb_pairs["isolate_id"].astype(str)
    tb_pairs["drug_id"] = tb_pairs["drug_id"].astype(str)

    log.info("  TB: %d drugs, %d isolates, %d pairs", len(tb_drugs), len(tb_iso), len(tb_pairs))

    # ── Merge drugs ─────────────────────────────────────────────────
    new_drug_ids = set(tb_drugs["drug_id"]) - set(v4_drugs["drug_id"])
    if new_drug_ids:
        new_drugs = tb_drugs[tb_drugs["drug_id"].isin(new_drug_ids)]
        drugs = pd.concat([v4_drugs, new_drugs], ignore_index=True).drop_duplicates("drug_id")
        log.info("  New drugs from TB: %s", sorted(new_drug_ids))
    else:
        drugs = v4_drugs
        log.info("  No new drugs from TB")

    # ── Merge isolates ──────────────────────────────────────────────
    existing_ids = set(v4_iso["isolate_id"])
    new_iso = tb_iso[~tb_iso["isolate_id"].isin(existing_ids)].copy()
    log.info("  New TB isolates: %d", len(new_iso))

    shared_cols = list(set(v4_iso.columns) & set(new_iso.columns))
    if len(new_iso) > 0:
        iso = pd.concat([v4_iso, new_iso[shared_cols]], ignore_index=True)
    else:
        iso = v4_iso

    # Update dates for existing isolates that were undated
    if "collection_date" in tb_iso.columns:
        tb_dates = tb_iso[tb_iso["collection_date"].notna()][["isolate_id", "collection_date"]].drop_duplicates("isolate_id")
        tb_dates = tb_dates.rename(columns={"collection_date": "tb_date"})

        iso_check = iso[["isolate_id", "collection_date"]].copy()
        iso["_orig_date"] = pd.to_datetime(iso["collection_date"], errors="coerce")
        iso = iso.merge(tb_dates, on="isolate_id", how="left")

        fill_mask = iso["_orig_date"].isna() & iso["tb_date"].notna()
        n_filled = fill_mask.sum()
        if n_filled > 0:
            iso.loc[fill_mask, "collection_date"] = iso.loc[fill_mask, "tb_date"]
            log.info("  Filled %d missing dates from TB metadata", n_filled)

        iso = iso.drop(columns=["_orig_date", "tb_date"], errors="ignore")

    log.info("  Total isolates: %d", len(iso))

    # ── Merge pairs ─────────────────────────────────────────────────
    valid_drugs = set(drugs["drug_id"])
    tb_pairs = tb_pairs[tb_pairs["drug_id"].isin(valid_drugs)]

    # Find truly new pairs
    existing_pair_keys = set(zip(v4_pairs["isolate_id"], v4_pairs["drug_id"]))
    new_pairs = tb_pairs[
        ~tb_pairs.apply(lambda r: (r["isolate_id"], r["drug_id"]) in existing_pair_keys, axis=1)
    ]
    log.info("  New TB pairs: %d", len(new_pairs))

    shared_pair_cols = list(set(v4_pairs.columns) & set(new_pairs.columns))
    if len(new_pairs) > 0:
        pairs = pd.concat([v4_pairs, new_pairs[shared_pair_cols]], ignore_index=True)
    else:
        pairs = v4_pairs
    pairs = pairs.drop_duplicates(subset=["isolate_id", "drug_id"], keep="first")
    log.info("  Total pairs: %d", len(pairs))

    # ── Save ────────────────────────────────────────────────────────
    drugs.to_csv(V4_DIR / "drugs.csv", index=False)
    iso.to_csv(V4_DIR / "isolates.csv", index=False)
    pairs.to_csv(V4_DIR / "pairs.csv", index=False)
    log.info("Saved updated merged_v4 raw tables")

    # ── Reprocess ───────────────────────────────────────────────────
    log.info("Re-running preprocessing...")
    from run_experiment import prepare_data as _prepare, build_splits as _build_splits
    _prepare(V4_DIR, PROCESSED_DIR)

    log.info("Re-building splits...")
    _build_splits(PROCESSED_DIR, SPLITS_DIR)

    # ── Summary ─────────────────────────────────────────────────────
    final_drugs = load_table(PROCESSED_DIR / "drugs_standardized.csv")
    final_pairs = load_table(PROCESSED_DIR / "pairs_processed.csv")
    final_iso = load_table(V4_DIR / "isolates.csv")
    final_iso["_d"] = pd.to_datetime(final_iso["collection_date"], errors="coerce")

    log.info("=" * 60)
    log.info("FINAL MERGED_V4")
    log.info("=" * 60)
    log.info("  Drugs: %d", len(final_drugs))
    log.info("  Isolates: %d", len(final_iso))
    log.info("  Processed pairs: %d", len(final_pairs))
    log.info("  Dated isolates: %d / %d (%.1f%%)",
             final_iso["_d"].notna().sum(), len(final_iso),
             100 * final_iso["_d"].notna().sum() / len(final_iso))

    mmp_path = SPLITS_DIR / "local_edit_pairs.csv"
    if mmp_path.exists():
        mmp = load_table(mmp_path)
        log.info("  MMP pairs: %d", len(mmp))
        n_mmp_drugs = len(set(mmp["drug_id_a"]) | set(mmp["drug_id_b"]))
        log.info("  MMP drugs: %d", n_mmp_drugs)


if __name__ == "__main__":
    main()
