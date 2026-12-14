"""Fetch genome features for NCBI Pathogen FTP isolates via BV-BRC.

Pipeline:
  1. Map NCBI BioSample accessions → BV-BRC genome_id (via biosample_accession field)
  2. Download specialty gene annotations from BV-BRC sp_gene API
  3. Build presence/absence matrix aligned to existing 4146-column schema

This is justified because:
  - BV-BRC indexes NCBI GenBank assemblies and computes AMR gene annotations
    using the same pipeline (RASTtk + specialty gene DB) for ALL genomes,
    regardless of whether they were originally submitted to NCBI or BV-BRC.
  - The sp_gene annotations are computed by BV-BRC's annotation pipeline,
    NOT copied from NCBI. So querying sp_gene for NCBI-originated genomes
    gives us the same feature space as BV-BRC-originated genomes.
  - This ensures feature consistency: all isolates share the same annotation
    pipeline, same gene database, same presence/absence definition.

Usage:
    python scripts/fetch_ncbi_genome_features.py
    python scripts/fetch_ncbi_genome_features.py --batch-size 50
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from download_bvbrc import download_specialty_genes, build_genome_feature_matrix

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ncbi_gf")

NCBI_ISO_PATH = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "raw" / "isolates.csv"
V6_GF_PATH = PROJECT_ROOT / "data" / "merged_v6" / "raw" / "genome_features.csv"
MAPPING_CACHE = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "biosample_to_bvbrc.csv"


def map_biosample_to_bvbrc(biosamples: list[str], batch_size: int = 50) -> dict[str, str]:
    """Map NCBI BioSample accessions to BV-BRC genome_ids via API."""
    mapping = {}
    total = len(biosamples)

    for i in range(0, total, batch_size):
        batch = biosamples[i:i + batch_size]
        id_list = ",".join(batch)
        url = (
            f"https://www.bv-brc.org/api/genome/"
            f"?in(biosample_accession,({id_list}))"
            f"&select(genome_id,biosample_accession)"
            f"&limit({batch_size * 2})"
        )
        try:
            r = requests.get(url, headers={"Accept": "application/json"}, timeout=60)
            if r.ok:
                for rec in r.json():
                    bs = rec.get("biosample_accession")
                    gid = rec.get("genome_id")
                    if bs and gid:
                        mapping[bs] = str(gid)
        except Exception as e:
            log.warning("Batch %d failed: %s", i, e)

        if (i // batch_size) % 20 == 0:
            log.info("  Mapping progress: %d / %d (mapped: %d)",
                     min(i + batch_size, total), total, len(mapping))
        time.sleep(0.3)

    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch genome features for NCBI isolates via BV-BRC")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="Batch size for BV-BRC API queries")
    parser.add_argument("--skip-mapping", action="store_true",
                        help="Use cached mapping file")
    args = parser.parse_args()

    # ── Load NCBI isolates ────────────────────────────────────────────
    iso = pd.read_csv(NCBI_ISO_PATH, dtype=str)
    biosamples = iso["isolate_id"].tolist()
    log.info("NCBI isolates: %d", len(biosamples))

    # ── Step 1: Map BioSample → BV-BRC genome_id ─────────────────────
    if args.skip_mapping and MAPPING_CACHE.exists():
        log.info("Loading cached mapping...")
        mapping_df = pd.read_csv(MAPPING_CACHE, dtype=str)
        mapping = dict(zip(mapping_df["biosample"], mapping_df["genome_id"]))
    else:
        log.info("Mapping BioSample → BV-BRC genome_id...")
        mapping = map_biosample_to_bvbrc(biosamples, args.batch_size)

        # Save cache
        mapping_df = pd.DataFrame([
            {"biosample": k, "genome_id": v} for k, v in mapping.items()
        ])
        mapping_df.to_csv(MAPPING_CACHE, index=False)
        log.info("Saved mapping cache: %s", MAPPING_CACHE)

    log.info("Mapped: %d / %d (%.1f%%)", len(mapping), len(biosamples),
             100 * len(mapping) / len(biosamples))

    if not mapping:
        log.error("No mappings found!")
        return

    # ── Step 2: Download specialty genes ──────────────────────────────
    bvbrc_ids = list(mapping.values())
    log.info("Downloading specialty genes for %d BV-BRC genome_ids...", len(bvbrc_ids))
    sp_genes = download_specialty_genes(bvbrc_ids, batch_size=100)
    log.info("Specialty gene records: %d", len(sp_genes))

    if len(sp_genes) == 0:
        log.warning("No specialty genes found!")
        return

    # ── Step 3: Build feature matrix ──────────────────────────────────
    log.info("Building genome feature matrix...")
    gf_matrix = build_genome_feature_matrix(sp_genes, bvbrc_ids)
    log.info("Raw matrix: %d genomes x %d features", *gf_matrix.shape)

    # ── Step 4: Align to existing schema ──────────────────────────────
    # Read existing column schema from v6 genome_features
    existing_header = pd.read_csv(V6_GF_PATH, nrows=0)
    existing_cols = [c for c in existing_header.columns if c != "isolate_id"]
    log.info("Existing schema: %d feature columns", len(existing_cols))

    # Map genome_id back to biosample (isolate_id in our project)
    reverse_map = {v: k for k, v in mapping.items()}
    gf_matrix["isolate_id"] = gf_matrix["isolate_id"].map(reverse_map)
    gf_matrix = gf_matrix.dropna(subset=["isolate_id"])

    # Align columns
    new_cols_in_matrix = set(gf_matrix.columns) - set(existing_cols) - {"isolate_id"}
    missing_cols = set(existing_cols) - set(gf_matrix.columns)

    log.info("  New genes not in schema: %d (will be dropped)", len(new_cols_in_matrix))
    log.info("  Schema genes not in matrix: %d (will be zero-filled)", len(missing_cols))

    # Add missing columns as zeros
    for col in missing_cols:
        gf_matrix[col] = 0

    # Select only schema columns
    aligned = gf_matrix[["isolate_id"] + existing_cols].copy()
    aligned[existing_cols] = aligned[existing_cols].fillna(0).astype(np.int8)

    log.info("Aligned matrix: %d genomes x %d features", len(aligned), len(existing_cols))

    # ── Step 5: Check non-zero rate ───────────────────────────────────
    feat_values = aligned[existing_cols].values
    nonzero_per_row = (feat_values != 0).sum(axis=1)
    n_with_genes = (nonzero_per_row > 0).sum()
    mean_genes = nonzero_per_row[nonzero_per_row > 0].mean() if n_with_genes > 0 else 0
    log.info("  Genomes with >=1 gene: %d / %d (%.1f%%)",
             n_with_genes, len(aligned), 100 * n_with_genes / len(aligned))
    log.info("  Mean genes per genome (non-zero only): %.1f", mean_genes)

    # ── Step 6: Update v6 genome_features.csv ─────────────────────────
    # Replace zero-filled rows with real features
    log.info("Updating v6 genome_features.csv...")

    # Read existing file in chunks, replace matching rows
    updated_ids = set(aligned["isolate_id"])
    temp_path = V6_GF_PATH.parent / "genome_features_tmp.csv"

    # Write header
    with open(temp_path, "w", newline="\n") as f:
        f.write(",".join(["isolate_id"] + existing_cols) + "\n")

    # Stream existing file, skip rows that will be replaced
    n_replaced = 0
    n_kept = 0
    chunk_iter = pd.read_csv(V6_GF_PATH, dtype=str, chunksize=10000)
    for chunk in chunk_iter:
        keep_mask = ~chunk["isolate_id"].isin(updated_ids)
        kept = chunk[keep_mask]
        n_replaced += (~keep_mask).sum()
        n_kept += len(kept)
        kept.to_csv(temp_path, mode="a", header=False, index=False)

    # Append new rows
    aligned.to_csv(temp_path, mode="a", header=False, index=False)
    log.info("  Replaced %d rows, kept %d, added %d new", n_replaced, n_kept, len(aligned))

    # Replace original file
    import shutil
    shutil.move(str(temp_path), str(V6_GF_PATH))
    log.info("Updated %s", V6_GF_PATH)

    # ── Summary ───────────────────────────────────────────────────────
    unmapped = len(biosamples) - len(mapping)
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    log.info("  NCBI isolates:       %d", len(biosamples))
    log.info("  Mapped to BV-BRC:    %d (%.1f%%)", len(mapping), 100 * len(mapping) / len(biosamples))
    log.info("  Unmapped:            %d", unmapped)
    log.info("  With specialty genes: %d", n_with_genes)
    log.info("  Mean genes/genome:   %.1f", mean_genes)


if __name__ == "__main__":
    main()
