"""Fetch AMRFinderPlus gene annotations from NCBI FTP metadata for unmapped isolates.

For NCBI isolates that couldn't be mapped to BV-BRC genome_ids,
extract the AMR_genotypes column from NCBI Pathogen Detection FTP metadata.
These are pre-computed AMRFinderPlus results that NCBI runs on all assemblies.

Maps AMRFinderPlus gene names to BV-BRC specialty gene column names
and fills in the genome_features.csv presence/absence matrix.

Usage:
    python scripts/fetch_ncbi_amrfinder_features.py
"""

from __future__ import annotations

import logging
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("amrfinder_gf")

FTP_BASE = "https://ftp.ncbi.nlm.nih.gov/pathogen/Results"

# Species groups to scan (same as download_ncbi_pathogen_ast.py)
SPECIES_GROUPS = [
    "Staphylococcus_aureus",
    "Klebsiella",
    "Pseudomonas_aeruginosa",
    "Acinetobacter",
    "Enterococcus_faecium",
    "Enterococcus_faecalis",
    "Streptococcus_pneumoniae",
    "Escherichia_coli_Shigella",
    "Salmonella",
    "Campylobacter",
    "Mycobacterium_tuberculosis",
    "Neisseria_gonorrhoeae",
]

NCBI_ISO = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "raw" / "isolates.csv"
MAPPING_CACHE = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "biosample_to_bvbrc.csv"
PDT_CACHE = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "pdt_to_biosample.csv"
V6_ISO_PATH = PROJECT_ROOT / "data" / "merged_v6" / "raw" / "isolates.csv"
V6_GF_PATH = PROJECT_ROOT / "data" / "merged_v6" / "raw" / "genome_features.csv"


def normalize_gene_name(name: str) -> str:
    """Normalize AMRFinderPlus gene name to match BV-BRC specialty gene naming.

    AMRFinderPlus: blaCTX-M-15, aac(6')-Ib-cr5, mecA
    BV-BRC:        bla_ctx_m_15, aac_6__ib_cr5, meca
    """
    # Remove mutation/variant annotations after '='
    if "=" in name:
        name = name.split("=")[0]

    name = name.lower().strip()
    # Replace non-alphanumeric with underscore
    name = re.sub(r"[^a-z0-9]", "_", name)
    # Collapse multiple underscores
    name = re.sub(r"_+", "_", name)
    name = name.strip("_")
    return name


def discover_metadata_file(species_group: str) -> str | None:
    """Find the actual metadata.tsv filename from the FTP directory listing."""
    url = f"{FTP_BASE}/{species_group}/latest_snps/Metadata/"
    try:
        r = requests.get(url, timeout=15)
        if r.ok:
            matches = re.findall(r'href="([^"]+\.metadata\.tsv)"', r.text)
            if matches:
                return matches[0]
    except Exception as e:
        log.warning("Failed to discover metadata for %s: %s", species_group, e)
    return None


def extract_amr_genotypes(species_group: str, target_ids: set[str]) -> dict[str, list[str]]:
    """Stream FTP metadata and extract AMR_genotypes for target biosample IDs.

    Returns: {biosample_id: [gene1, gene2, ...]}
    """
    filename = discover_metadata_file(species_group)
    if not filename:
        return {}

    url = f"{FTP_BASE}/{species_group}/latest_snps/Metadata/{filename}"
    log.info("Streaming %s...", species_group)

    results = {}
    max_retries = 3
    for attempt in range(max_retries):
        try:
            r = requests.get(url, stream=True, timeout=120)
            r.raise_for_status()
        except Exception as e:
            log.error("Failed to connect (attempt %d): %s", attempt + 1, e)
            if attempt < max_retries - 1:
                time.sleep(5)
                continue
            return results

        header = None
        amr_idx = None
        bs_idx = None
        n_lines = 0
        buffer = b""

        try:
            for chunk in r.iter_content(65536):
                buffer += chunk
                while b"\n" in buffer:
                    line_bytes, buffer = buffer.split(b"\n", 1)
                    line = line_bytes.decode("utf-8", errors="ignore")

                    if header is None:
                        header = line.split("\t")
                        col_map = {c: i for i, c in enumerate(header)}
                        amr_idx = col_map.get("AMR_genotypes")
                        bs_idx = col_map.get("biosample_acc")
                        if amr_idx is None or bs_idx is None:
                            log.warning("Missing columns in %s", species_group)
                            r.close()
                            return results
                        continue

                    n_lines += 1
                    cols = line.split("\t")
                    if len(cols) <= max(amr_idx, bs_idx):
                        continue

                    bs = cols[bs_idx]
                    if bs not in target_ids:
                        continue

                    amr = cols[amr_idx].strip('"')
                    if amr in ("NULL", "", "NA"):
                        results[bs] = []
                        continue

                    genes = [g.strip() for g in amr.split(",") if g.strip()]
                    results[bs] = genes
            r.close()
            break  # success
        except Exception as e:
            r.close()
            log.warning("Stream error (attempt %d): %s — got %d results so far", attempt + 1, e, len(results))
            if attempt < max_retries - 1:
                time.sleep(5)
                continue
            break  # return partial results

    n_found = sum(1 for v in results.values() if v)
    log.info("  %s: %dk lines, found %d/%d target isolates (%d with genes)",
             species_group, n_lines // 1000, len(results), len(target_ids), n_found)
    return results


def build_gene_name_mapping(existing_cols: list[str], amrfinder_genes: set[str]) -> dict[str, str]:
    """Build mapping from AMRFinderPlus gene names to BV-BRC column names."""
    # Normalize existing column names for matching
    existing_norm = {}
    for col in existing_cols:
        existing_norm[col] = col  # already normalized

    # Build normalized -> original mapping
    norm_to_col = {}
    for col in existing_cols:
        norm_to_col[col] = col

    # Try to match each AMRFinderPlus gene to an existing column
    mapping = {}
    for gene in amrfinder_genes:
        norm = normalize_gene_name(gene)
        if norm in norm_to_col:
            mapping[gene] = norm_to_col[norm]
        else:
            # Try partial matching: check if norm is a substring of any column
            # or any column is a substring of norm
            candidates = [col for col in existing_cols if norm in col or col in norm]
            if len(candidates) == 1:
                mapping[gene] = candidates[0]

    return mapping


def main() -> None:
    # Load v6 ncbi_ast isolates with zero genome features
    v6_iso = pd.read_csv(V6_ISO_PATH, dtype=str, low_memory=False)
    ncbi_iso = v6_iso[v6_iso["source_dataset"] == "ncbi_ast"]
    log.info("Total ncbi_ast isolates in v6: %d", len(ncbi_iso))

    # Scan for zero-feature rows
    log.info("Scanning for zero-feature ncbi_ast rows...")
    ncbi_ids = set(ncbi_iso["isolate_id"])
    zero_ncbi_ids = set()
    with open(V6_GF_PATH, "r") as f:
        f.readline()  # skip header
        for line in f:
            iso_id = line.split(",", 1)[0]
            if iso_id in ncbi_ids:
                parts = line.strip().split(",")
                if all(v in ("0", "0.0", "", "0.00") for v in parts[1:]):
                    zero_ncbi_ids.add(iso_id)
    log.info("Zero-feature ncbi_ast isolates: %d", len(zero_ncbi_ids))

    # Build ncbi__PDT* → BioSample mapping via PDT→BioSample cache
    pdt_df = pd.read_csv(PDT_CACHE, dtype=str) if PDT_CACHE.exists() else pd.DataFrame()
    pdt_to_bs = dict(zip(pdt_df["pdt"], pdt_df["biosample"])) if len(pdt_df) > 0 else {}

    # ncbi__PDT* → strip prefix → PDT* → BioSample
    isolate_to_bs = {}
    bs_to_isolate = {}
    for iso_id in zero_ncbi_ids:
        pdt = iso_id.replace("ncbi__", "")
        bs = pdt_to_bs.get(pdt)
        if bs:
            isolate_to_bs[iso_id] = bs
            bs_to_isolate[bs] = iso_id

    unmapped_ids = set(bs_to_isolate.keys())  # BioSample IDs to search in FTP
    log.info("Mapped to BioSample: %d / %d", len(unmapped_ids), len(zero_ncbi_ids))

    # Read existing genome feature schema
    existing_header = pd.read_csv(V6_GF_PATH, nrows=0)
    existing_cols = [c for c in existing_header.columns if c != "isolate_id"]
    log.info("Existing feature columns: %d", len(existing_cols))

    # Extract AMR_genotypes from all species FTP metadata
    all_genotypes = {}
    for sp in SPECIES_GROUPS:
        results = extract_amr_genotypes(sp, unmapped_ids)
        all_genotypes.update(results)
        log.info("Running total: %d isolates with genotypes", len(all_genotypes))
        time.sleep(1)

    n_with_genes = sum(1 for v in all_genotypes.values() if v)
    log.info("Total isolates with AMR_genotypes: %d / %d", n_with_genes, len(all_genotypes))

    if not all_genotypes:
        log.error("No genotypes found!")
        return

    # Collect all unique AMRFinderPlus gene names
    all_genes = set()
    for genes in all_genotypes.values():
        all_genes.update(genes)
    log.info("Unique AMRFinderPlus genes: %d", len(all_genes))

    # Build gene name mapping
    gene_mapping = build_gene_name_mapping(existing_cols, all_genes)
    log.info("Mapped AMRFinderPlus genes to BV-BRC columns: %d / %d (%.1f%%)",
             len(gene_mapping), len(all_genes),
             100 * len(gene_mapping) / len(all_genes) if all_genes else 0)

    # Show unmapped genes (for debugging)
    unmapped_genes = all_genes - set(gene_mapping.keys())
    if unmapped_genes:
        log.info("Sample unmapped genes: %s", sorted(unmapped_genes)[:20])

    # Build presence/absence matrix (map BioSample → ncbi__PDT* isolate_id)
    rows = []
    for bs_id, genes in all_genotypes.items():
        iso_id = bs_to_isolate.get(bs_id, bs_id)
        row = {"isolate_id": iso_id}
        for gene in genes:
            col = gene_mapping.get(gene)
            if col:
                row[col] = 1
        rows.append(row)

    matrix = pd.DataFrame(rows)
    # Fill missing columns with 0
    for col in existing_cols:
        if col not in matrix.columns:
            matrix[col] = 0
    matrix = matrix.fillna(0)

    # Select only schema columns
    matrix = matrix[["isolate_id"] + existing_cols].copy()
    matrix[existing_cols] = matrix[existing_cols].astype(np.int8)

    # Stats
    feat_values = matrix[existing_cols].values
    nonzero_per_row = (feat_values != 0).sum(axis=1)
    n_with_features = (nonzero_per_row > 0).sum()
    mean_genes = nonzero_per_row[nonzero_per_row > 0].mean() if n_with_features > 0 else 0
    log.info("Matrix: %d isolates x %d features", len(matrix), len(existing_cols))
    log.info("  With >=1 feature: %d (%.1f%%)", n_with_features, 100 * n_with_features / len(matrix))
    log.info("  Mean features/isolate: %.1f", mean_genes)

    # Update v6 genome_features.csv
    log.info("Updating v6 genome_features.csv...")
    updated_ids = set(matrix["isolate_id"])
    temp_path = V6_GF_PATH.parent / "genome_features_tmp2.csv"

    with open(temp_path, "w", newline="\n") as f:
        f.write(",".join(["isolate_id"] + existing_cols) + "\n")

    n_replaced = 0
    n_kept = 0
    for chunk in pd.read_csv(V6_GF_PATH, dtype=str, chunksize=10000):
        keep_mask = ~chunk["isolate_id"].isin(updated_ids)
        kept = chunk[keep_mask]
        n_replaced += (~keep_mask).sum()
        n_kept += len(kept)
        kept.to_csv(temp_path, mode="a", header=False, index=False)

    matrix.to_csv(temp_path, mode="a", header=False, index=False)
    log.info("  Replaced %d rows, kept %d, added %d", n_replaced, n_kept, len(matrix))

    import shutil
    shutil.move(str(temp_path), str(V6_GF_PATH))
    log.info("Updated %s", V6_GF_PATH)

    # Summary
    still_zero = len(unmapped_ids) - len(all_genotypes)
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    log.info("  Unmapped isolates:         %d", len(unmapped_ids))
    log.info("  Found in FTP metadata:     %d", len(all_genotypes))
    log.info("  With AMR genes:            %d", n_with_genes)
    log.info("  AMRFinder genes mapped:    %d / %d", len(gene_mapping), len(all_genes))
    log.info("  With >=1 feature filled:   %d", n_with_features)
    log.info("  Still zero-filled:         %d", still_zero + (len(all_genotypes) - n_with_features))


if __name__ == "__main__":
    main()
