"""Build merged_v4 from merged_v3 + date enrichment + ESKAPE new data.

Takes the fastest path: starts from merged_v3 tables, enriches dates,
and adds only the truly new isolates/pairs from the ESKAPE download.
Then runs preprocessing and split computation.

Usage:
    python scripts/build_merged_v4.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amrood.utils.io import load_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("build_v4")

V3_DIR = PROJECT_ROOT / "data" / "merged_v3" / "raw"
ESKAPE_DIR = PROJECT_ROOT / "data" / "archive" / "bvbrc_eskape" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "merged_v4" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "merged_v4" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "merged_v4" / "splits"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load merged_v3 ──────────────────────────────────────────────
    log.info("Loading merged_v3...")
    v3_drugs = load_table(V3_DIR / "drugs.csv")
    v3_iso = load_table(V3_DIR / "isolates_dated.csv")  # already date-enriched
    v3_pairs = load_table(V3_DIR / "pairs.csv")

    log.info("  v3 drugs: %d, isolates: %d, pairs: %d", len(v3_drugs), len(v3_iso), len(v3_pairs))

    v3_iso["isolate_id"] = v3_iso["isolate_id"].astype(str)
    v3_pairs["isolate_id"] = v3_pairs["isolate_id"].astype(str)
    v3_pairs["drug_id"] = v3_pairs["drug_id"].astype(str)

    # ── Load ESKAPE new data ────────────────────────────────────────
    log.info("Loading ESKAPE data...")
    esk_drugs = load_table(ESKAPE_DIR / "drugs.csv")
    esk_iso = load_table(ESKAPE_DIR / "isolates.csv")
    esk_pairs = load_table(ESKAPE_DIR / "pairs.csv")

    esk_iso["isolate_id"] = esk_iso["isolate_id"].astype(str)
    esk_pairs["isolate_id"] = esk_pairs["isolate_id"].astype(str)
    esk_pairs["drug_id"] = esk_pairs["drug_id"].astype(str)

    log.info("  ESKAPE drugs: %d, isolates: %d, pairs: %d",
             len(esk_drugs), len(esk_iso), len(esk_pairs))

    # Filter to truly new isolates (not already in v3)
    existing_ids = set(v3_iso["isolate_id"])
    new_iso = esk_iso[~esk_iso["isolate_id"].isin(existing_ids)].copy()
    new_pair_mask = ~esk_pairs["isolate_id"].isin(existing_ids)
    new_pairs = esk_pairs[new_pair_mask].copy()
    log.info("  Truly new ESKAPE isolates: %d, pairs: %d", len(new_iso), len(new_pairs))

    # Also add new drug-isolate pairs for existing isolates (new drug tests)
    existing_pair_keys = set(zip(v3_pairs["isolate_id"], v3_pairs["drug_id"]))
    dup_iso_pairs = esk_pairs[esk_pairs["isolate_id"].isin(existing_ids)].copy()
    extra_pairs = dup_iso_pairs[
        ~dup_iso_pairs.apply(lambda r: (r["isolate_id"], r["drug_id"]) in existing_pair_keys, axis=1)
    ]
    log.info("  Extra pairs for existing isolates: %d", len(extra_pairs))
    new_pairs = pd.concat([new_pairs, extra_pairs], ignore_index=True)

    # ── Merge drugs ─────────────────────────────────────────────────
    new_drug_ids = set(esk_drugs["drug_id"]) - set(v3_drugs["drug_id"])
    new_drugs = esk_drugs[esk_drugs["drug_id"].isin(new_drug_ids)]
    drugs = pd.concat([v3_drugs, new_drugs], ignore_index=True).drop_duplicates("drug_id")
    log.info("  New drugs from ESKAPE: %s", sorted(new_drug_ids) if new_drug_ids else "none")

    # ── Merge isolates ──────────────────────────────────────────────
    # Align columns
    shared_cols = list(set(v3_iso.columns) & set(new_iso.columns))
    if new_iso.empty:
        iso = v3_iso
    else:
        iso = pd.concat([v3_iso, new_iso[shared_cols]], ignore_index=True)
    log.info("  Merged isolates: %d", len(iso))

    # ── Merge pairs ─────────────────────────────────────────────────
    # Only keep pairs whose drug is in final drug list
    valid_drugs = set(drugs["drug_id"])
    new_pairs = new_pairs[new_pairs["drug_id"].isin(valid_drugs)]

    shared_pair_cols = list(set(v3_pairs.columns) & set(new_pairs.columns))
    if new_pairs.empty:
        pairs = v3_pairs
    else:
        pairs = pd.concat([v3_pairs, new_pairs[shared_pair_cols]], ignore_index=True)
    pairs = pairs.drop_duplicates(subset=["isolate_id", "drug_id"], keep="first")
    log.info("  Merged pairs: %d", len(pairs))

    # ── Save raw ────────────────────────────────────────────────────
    drugs.to_csv(OUTPUT_DIR / "drugs.csv", index=False)
    iso.to_csv(OUTPUT_DIR / "isolates.csv", index=False)
    pairs.to_csv(OUTPUT_DIR / "pairs.csv", index=False)

    # Genome features: symlink or copy from v3 (ESKAPE has no features yet)
    gf_src = V3_DIR / "genome_features.csv"
    gf_dst = OUTPUT_DIR / "genome_features.csv"
    if gf_src.exists() and not gf_dst.exists():
        import shutil
        log.info("  Copying genome_features.csv from v3 (this may take a moment)...")
        shutil.copy2(gf_src, gf_dst)

    log.info("Raw tables saved to %s", OUTPUT_DIR)

    # ── Preprocess ──────────────────────────────────────────────────
    log.info("Running preprocessing...")
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from run_experiment import prepare_data as _prepare, build_splits as _build_splits
    _prepare(OUTPUT_DIR, PROCESSED_DIR)

    # ── Build splits ────────────────────────────────────────────────
    log.info("Building splits...")
    _build_splits(PROCESSED_DIR, SPLITS_DIR)

    # ── Summary ─────────────────────────────────────────────────────
    final_pairs = load_table(PROCESSED_DIR / "pairs_processed.csv")
    final_drugs = load_table(PROCESSED_DIR / "drugs_standardized.csv")
    final_iso = load_table(OUTPUT_DIR / "isolates.csv")
    final_iso["_d"] = pd.to_datetime(final_iso["collection_date"], errors="coerce")

    log.info("=" * 60)
    log.info("MERGED_V4 COMPLETE")
    log.info("=" * 60)
    log.info("  Drugs: %d", len(final_drugs))
    log.info("  Isolates: %d", len(final_iso))
    log.info("  Processed pairs: %d", len(final_pairs))
    log.info("  Dated isolates: %d / %d (%.1f%%)",
             final_iso["_d"].notna().sum(), len(final_iso),
             100 * final_iso["_d"].notna().sum() / len(final_iso))

    # MMP pairs
    mmp_path = SPLITS_DIR / "local_edit_pairs.csv"
    if mmp_path.exists():
        mmp = load_table(mmp_path)
        log.info("  MMP pairs: %d", len(mmp))
        n_mmp_drugs = len(set(mmp["drug_id_a"]) | set(mmp["drug_id_b"]))
        log.info("  MMP drugs: %d", n_mmp_drugs)


if __name__ == "__main__":
    main()
