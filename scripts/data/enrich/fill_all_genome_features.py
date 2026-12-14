"""Fill zero genome features for ALL sources in merged_v6.

Groups:
  1. Direct BV-BRC (genome_id = isolate_id): bvbrc, bvbrc_tb, bvbrc_cold_drug
  2. BioSample mapping: ncbi_ast (PDT→BioSample→BV-BRC), ncbi_pathogen_ftp (BioSample→BV-BRC)
  3. SRA/BioSample mapping: arcadia_ecoli_7000, ebi_amr_portal
  4. No mapping: armd_stanford (clinical lab IDs, no public genome)

Usage:
    python scripts/fill_all_genome_features.py
    python scripts/fill_all_genome_features.py --dry-run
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
log = logging.getLogger("fill_gf")

V6_RAW = PROJECT_ROOT / "data" / "merged_v6" / "raw"
V6_GF_PATH = V6_RAW / "genome_features.csv"
CACHE_DIR = PROJECT_ROOT / "data" / "cache_genome_features"


# ── BV-BRC API helpers ──────────────────────────────────────────────

def query_bvbrc_biosample(biosamples: list[str], batch_size: int = 50) -> dict[str, str]:
    """Map BioSample accessions → BV-BRC genome_ids."""
    mapping = {}
    total = len(biosamples)
    for i in range(0, total, batch_size):
        batch = biosamples[i:i + batch_size]
        id_list = ",".join(batch)
        url = (
            f"https://www.bv-brc.org/api/genome/"
            f"?in(biosample_accession,({id_list}))"
            f"&select(genome_id,biosample_accession)"
            f"&limit({batch_size * 3})"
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
            log.info("  BioSample mapping: %d / %d (mapped: %d)", min(i + batch_size, total), total, len(mapping))
        time.sleep(0.3)
    return mapping


def query_bvbrc_sra(sra_accessions: list[str], batch_size: int = 50) -> dict[str, str]:
    """Map SRA accessions → BV-BRC genome_ids via sra_accession field."""
    mapping = {}
    total = len(sra_accessions)
    for i in range(0, total, batch_size):
        batch = sra_accessions[i:i + batch_size]
        id_list = ",".join(batch)
        url = (
            f"https://www.bv-brc.org/api/genome/"
            f"?in(sra_accession,({id_list}))"
            f"&select(genome_id,sra_accession)"
            f"&limit({batch_size * 3})"
        )
        try:
            r = requests.get(url, headers={"Accept": "application/json"}, timeout=60)
            if r.ok:
                for rec in r.json():
                    sra = rec.get("sra_accession")
                    gid = rec.get("genome_id")
                    if sra and gid:
                        mapping[sra] = str(gid)
        except Exception as e:
            log.warning("SRA batch %d failed: %s", i, e)
        if (i // batch_size) % 20 == 0:
            log.info("  SRA mapping: %d / %d (mapped: %d)", min(i + batch_size, total), total, len(mapping))
        time.sleep(0.3)
    return mapping


def fetch_sp_genes_and_build_matrix(
    genome_ids: list[str],
    id_to_isolate: dict[str, str],
    existing_cols: list[str],
    label: str,
) -> pd.DataFrame | None:
    """Download sp_gene features for genome_ids, return aligned DataFrame keyed by isolate_id."""
    if not genome_ids:
        log.info("[%s] No genome_ids to query.", label)
        return None

    log.info("[%s] Downloading specialty genes for %d genome_ids...", label, len(genome_ids))
    sp_genes = download_specialty_genes(genome_ids, batch_size=100)
    log.info("[%s] Specialty gene records: %d", label, len(sp_genes))

    if len(sp_genes) == 0:
        log.warning("[%s] No specialty genes found.", label)
        return None

    gf_matrix = build_genome_feature_matrix(sp_genes, genome_ids)
    log.info("[%s] Raw matrix: %d x %d", label, *gf_matrix.shape)

    # Map genome_id → isolate_id
    gf_matrix["isolate_id"] = gf_matrix["isolate_id"].map(id_to_isolate)
    gf_matrix = gf_matrix.dropna(subset=["isolate_id"])

    # Align to existing schema
    missing_cols = set(existing_cols) - set(gf_matrix.columns)
    for col in missing_cols:
        gf_matrix[col] = 0

    aligned = gf_matrix[["isolate_id"] + existing_cols].copy()
    aligned[existing_cols] = aligned[existing_cols].fillna(0).astype(np.int8)

    # Stats
    feat_values = aligned[existing_cols].values
    nonzero_per_row = (feat_values != 0).sum(axis=1)
    n_with = (nonzero_per_row > 0).sum()
    mean_genes = nonzero_per_row[nonzero_per_row > 0].mean() if n_with > 0 else 0
    log.info("[%s] Result: %d rows, %d with genes (%.1f%%), mean %.1f genes/genome",
             label, len(aligned), n_with, 100 * n_with / max(len(aligned), 1), mean_genes)

    return aligned


# ── Main ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Fill zero genome features for all sources")
    parser.add_argument("--dry-run", action="store_true", help="Only analyze, don't update file")
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load isolates and identify zero rows ──────────────────────────
    iso = pd.read_csv(V6_RAW / "isolates.csv", dtype=str)
    log.info("Total isolates: %d", len(iso))

    # Read existing column schema
    existing_header = pd.read_csv(V6_GF_PATH, nrows=0)
    existing_cols = [c for c in existing_header.columns if c != "isolate_id"]
    log.info("Feature schema: %d columns", len(existing_cols))

    # Find zero rows — line-by-line to avoid OOM on 2.6GB file
    log.info("Scanning for zero-feature rows (line-by-line)...")
    zero_ids = set()
    n_total = 0
    with open(V6_GF_PATH, "r") as f:
        header = f.readline()  # skip header
        for line in f:
            n_total += 1
            parts = line.strip().split(",")
            isolate_id = parts[0]
            # Check if all feature values are "0" or "0.0" or empty
            if all(v in ("0", "0.0", "", "0.00") for v in parts[1:]):
                zero_ids.add(isolate_id)
            if n_total % 100000 == 0:
                log.info("  Scanned %d rows, %d zero so far...", n_total, len(zero_ids))
    log.info("Zero-feature isolates: %d / %d", len(zero_ids), n_total)

    iso_zero = iso[iso["isolate_id"].isin(zero_ids)]

    all_new_features = []

    # ── Group 1: Direct BV-BRC genome_ids ─────────────────────────────
    for src in ["bvbrc", "bvbrc_tb", "bvbrc_cold_drug"]:
        sub = iso_zero[iso_zero["source_dataset"] == src]
        if len(sub) == 0:
            continue
        genome_ids = sub["isolate_id"].tolist()
        id_map = {gid: gid for gid in genome_ids}  # identity mapping

        cache_file = CACHE_DIR / f"{src}_sp_genes.csv"
        result = fetch_sp_genes_and_build_matrix(genome_ids, id_map, existing_cols, src)
        if result is not None:
            result.to_csv(cache_file, index=False)
            all_new_features.append(result)

    # ── Group 2: NCBI sources (BioSample mapping) ────────────────────

    # ncbi_pathogen_ftp: isolate_id IS BioSample (SAMN*)
    sub_ftp = iso_zero[iso_zero["source_dataset"] == "ncbi_pathogen_ftp"]
    if len(sub_ftp) > 0:
        biosamples = sub_ftp["isolate_id"].tolist()
        cache_map = CACHE_DIR / "ncbi_ftp_biosample_map.csv"
        if cache_map.exists():
            log.info("Loading cached ncbi_ftp BioSample mapping...")
            m = pd.read_csv(cache_map, dtype=str)
            bs_map = dict(zip(m["biosample"], m["genome_id"]))
        else:
            log.info("Mapping ncbi_pathogen_ftp BioSample → BV-BRC...")
            bs_map = query_bvbrc_biosample(biosamples, args.batch_size)
            pd.DataFrame([{"biosample": k, "genome_id": v} for k, v in bs_map.items()]).to_csv(cache_map, index=False)
        log.info("ncbi_pathogen_ftp mapped: %d / %d", len(bs_map), len(biosamples))

        genome_ids = list(bs_map.values())
        id_map = {v: k for k, v in bs_map.items()}  # genome_id → isolate_id (=biosample)
        result = fetch_sp_genes_and_build_matrix(genome_ids, id_map, existing_cols, "ncbi_pathogen_ftp")
        if result is not None:
            result.to_csv(CACHE_DIR / "ncbi_ftp_features.csv", index=False)
            all_new_features.append(result)

    # ncbi_ast: isolate_id = ncbi__PDT*, pd_isolate = PDT*
    sub_ast = iso_zero[iso_zero["source_dataset"] == "ncbi_ast"]
    if len(sub_ast) > 0:
        # PDT → BioSample mapping (may have cache)
        pdt_cache = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "pdt_to_biosample.csv"
        bs_bvbrc_cache = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "biosample_to_bvbrc.csv"

        if pdt_cache.exists() and bs_bvbrc_cache.exists():
            log.info("Loading cached ncbi_ast PDT→BioSample→BV-BRC mapping...")
            pdt_df = pd.read_csv(pdt_cache, dtype=str)
            bs_df = pd.read_csv(bs_bvbrc_cache, dtype=str)
            pdt_to_bs = dict(zip(pdt_df.iloc[:, 0], pdt_df.iloc[:, 1]))
            bs_to_bvbrc = dict(zip(bs_df.iloc[:, 0], bs_df.iloc[:, 1]))
        else:
            log.warning("ncbi_ast mapping caches not found, need to build them")
            pdt_to_bs = {}
            bs_to_bvbrc = {}

        # Build isolate_id → genome_id chain
        id_map_ast = {}
        genome_ids_ast = []
        for _, row in sub_ast.iterrows():
            pdt = row.get("pd_isolate", "")
            if pd.isna(pdt) or not pdt:
                continue
            bs = pdt_to_bs.get(pdt)
            if not bs:
                continue
            gid = bs_to_bvbrc.get(bs)
            if not gid:
                continue
            id_map_ast[gid] = row["isolate_id"]
            genome_ids_ast.append(gid)

        log.info("ncbi_ast: %d isolates → %d mapped to BV-BRC genome_ids", len(sub_ast), len(genome_ids_ast))

        # For unmapped, try direct BioSample query
        unmapped_pdts = [row for _, row in sub_ast.iterrows()
                         if row["isolate_id"] not in set(id_map_ast.values())]
        if unmapped_pdts:
            # Try mapping remaining via BioSample from pdt_to_biosample
            remaining_bs = []
            remaining_bs_to_isolate = {}
            for row in unmapped_pdts:
                pdt = row.get("pd_isolate", "")
                if pd.isna(pdt) or not pdt:
                    continue
                bs = pdt_to_bs.get(pdt)
                if bs and bs not in bs_to_bvbrc:
                    remaining_bs.append(bs)
                    remaining_bs_to_isolate[bs] = row["isolate_id"]

            if remaining_bs:
                log.info("ncbi_ast: querying BV-BRC for %d unmapped BioSamples...", len(remaining_bs))
                new_map = query_bvbrc_biosample(remaining_bs, args.batch_size)
                for bs, gid in new_map.items():
                    iso_id = remaining_bs_to_isolate.get(bs)
                    if iso_id:
                        id_map_ast[gid] = iso_id
                        genome_ids_ast.append(gid)
                # Update cache
                bs_to_bvbrc.update(new_map)
                pd.DataFrame([{"biosample": k, "genome_id": v} for k, v in bs_to_bvbrc.items()]).to_csv(bs_bvbrc_cache, index=False)
                log.info("ncbi_ast: after additional mapping: %d genome_ids", len(genome_ids_ast))

        result = fetch_sp_genes_and_build_matrix(genome_ids_ast, id_map_ast, existing_cols, "ncbi_ast")
        if result is not None:
            result.to_csv(CACHE_DIR / "ncbi_ast_features.csv", index=False)
            all_new_features.append(result)

    # ── Group 3: SRA/BioSample mapping ────────────────────────────────

    # arcadia_ecoli_7000: has sra_accession (ERR*)
    sub_arc = iso_zero[iso_zero["source_dataset"] == "arcadia_ecoli_7000"]
    if len(sub_arc) > 0:
        sra_list = sub_arc["sra_accession"].dropna().tolist()
        sra_to_isolate = dict(zip(sub_arc["sra_accession"].dropna(), sub_arc.loc[sub_arc["sra_accession"].notna(), "isolate_id"]))

        cache_map = CACHE_DIR / "arcadia_sra_map.csv"
        if cache_map.exists():
            log.info("Loading cached Arcadia SRA mapping...")
            m = pd.read_csv(cache_map, dtype=str)
            sra_map = dict(zip(m["sra"], m["genome_id"]))
        else:
            log.info("Mapping Arcadia SRA → BV-BRC...")
            sra_map = query_bvbrc_sra(sra_list, args.batch_size)
            pd.DataFrame([{"sra": k, "genome_id": v} for k, v in sra_map.items()]).to_csv(cache_map, index=False)
        log.info("arcadia mapped: %d / %d", len(sra_map), len(sra_list))

        genome_ids = list(sra_map.values())
        id_map = {gid: sra_to_isolate[sra] for sra, gid in sra_map.items() if sra in sra_to_isolate}
        result = fetch_sp_genes_and_build_matrix(genome_ids, id_map, existing_cols, "arcadia_ecoli_7000")
        if result is not None:
            result.to_csv(CACHE_DIR / "arcadia_features.csv", index=False)
            all_new_features.append(result)

    # ebi_amr_portal: isolate_id = ebi_amr__SAMEA*, has sra_accession (ERS*)
    sub_ebi = iso_zero[iso_zero["source_dataset"] == "ebi_amr_portal"]
    if len(sub_ebi) > 0:
        # Try BioSample first (extract from isolate_id)
        sub_ebi = sub_ebi.copy()
        sub_ebi["biosample"] = sub_ebi["isolate_id"].str.replace("ebi_amr__", "", regex=False)
        biosamples = sub_ebi["biosample"].tolist()
        bs_to_isolate = dict(zip(sub_ebi["biosample"], sub_ebi["isolate_id"]))

        cache_map = CACHE_DIR / "ebi_biosample_map.csv"
        if cache_map.exists():
            log.info("Loading cached EBI BioSample mapping...")
            m = pd.read_csv(cache_map, dtype=str)
            bs_map = dict(zip(m["biosample"], m["genome_id"]))
        else:
            log.info("Mapping EBI BioSample → BV-BRC...")
            bs_map = query_bvbrc_biosample(biosamples, args.batch_size)
            pd.DataFrame([{"biosample": k, "genome_id": v} for k, v in bs_map.items()]).to_csv(cache_map, index=False)
        log.info("ebi mapped via BioSample: %d / %d", len(bs_map), len(biosamples))

        # If low hit rate, also try SRA
        mapped_isolates = {bs_to_isolate[bs] for bs in bs_map if bs in bs_to_isolate}
        unmapped_ebi = sub_ebi[~sub_ebi["isolate_id"].isin(mapped_isolates)]
        if len(unmapped_ebi) > 0 and "sra_accession" in unmapped_ebi.columns:
            sra_list = unmapped_ebi["sra_accession"].dropna().tolist()
            if sra_list:
                sra_to_isolate_ebi = dict(zip(unmapped_ebi["sra_accession"].dropna(), unmapped_ebi.loc[unmapped_ebi["sra_accession"].notna(), "isolate_id"]))
                cache_sra = CACHE_DIR / "ebi_sra_map.csv"
                if cache_sra.exists() and cache_sra.stat().st_size > 10:
                    m = pd.read_csv(cache_sra, dtype=str)
                    sra_map = dict(zip(m["sra"], m["genome_id"]))
                else:
                    log.info("Mapping EBI SRA → BV-BRC for %d remaining...", len(sra_list))
                    sra_map = query_bvbrc_sra(sra_list, args.batch_size)
                    pd.DataFrame([{"sra": k, "genome_id": v} for k, v in sra_map.items()]).to_csv(cache_sra, index=False)
                log.info("ebi mapped via SRA: %d / %d", len(sra_map), len(sra_list))
                # Merge into bs_map
                for sra, gid in sra_map.items():
                    iso_id = sra_to_isolate_ebi.get(sra)
                    if iso_id:
                        # Use a fake biosample key
                        bs_map[f"_sra_{sra}"] = gid
                        bs_to_isolate[f"_sra_{sra}"] = iso_id

        genome_ids = list(bs_map.values())
        id_map = {gid: bs_to_isolate[bs] for bs, gid in bs_map.items() if bs in bs_to_isolate}
        result = fetch_sp_genes_and_build_matrix(genome_ids, id_map, existing_cols, "ebi_amr_portal")
        if result is not None:
            result.to_csv(CACHE_DIR / "ebi_features.csv", index=False)
            all_new_features.append(result)

    # ── Group 4: armd_stanford ────────────────────────────────────────
    sub_armd = iso_zero[iso_zero["source_dataset"] == "armd_stanford"]
    log.info("[armd_stanford] %d zero-feature isolates — clinical lab IDs, no public genome mapping available.", len(sub_armd))

    # ── Merge all new features ────────────────────────────────────────
    if not all_new_features:
        log.info("No new features to merge.")
        return

    new_features = pd.concat(all_new_features, ignore_index=True)
    new_features = new_features.drop_duplicates("isolate_id", keep="first")
    log.info("Total new feature rows: %d", len(new_features))

    # Count non-zero
    feat_vals = new_features[existing_cols].values.astype(float)
    nonzero_per_row = (feat_vals != 0).sum(axis=1)
    n_with = (nonzero_per_row > 0).sum()
    log.info("  Rows with >=1 gene: %d / %d (%.1f%%)", n_with, len(new_features), 100 * n_with / max(len(new_features), 1))

    if args.dry_run:
        log.info("DRY RUN — not updating genome_features.csv")
        return

    # ── Update v6 genome_features.csv (line-by-line to avoid OOM) ─────
    log.info("Updating v6 genome_features.csv (line-by-line)...")
    updated_ids = set(new_features["isolate_id"])
    temp_path = V6_GF_PATH.parent / "genome_features_tmp.csv"

    n_replaced = 0
    n_kept = 0
    with open(V6_GF_PATH, "r") as fin, open(temp_path, "w", newline="\n") as fout:
        header = fin.readline()
        fout.write(header)
        for line in fin:
            isolate_id = line.split(",", 1)[0]
            if isolate_id in updated_ids:
                n_replaced += 1
            else:
                fout.write(line)
                n_kept += 1

    # Append new features
    new_features.to_csv(temp_path, mode="a", header=False, index=False)
    log.info("  Replaced %d rows, kept %d, added new %d", n_replaced, n_kept, len(new_features))

    import shutil
    shutil.move(str(temp_path), str(V6_GF_PATH))
    log.info("Updated %s", V6_GF_PATH)

    # ── Final summary ─────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    for src in ["bvbrc", "bvbrc_tb", "bvbrc_cold_drug", "ncbi_ast", "ncbi_pathogen_ftp", "arcadia_ecoli_7000", "ebi_amr_portal", "armd_stanford"]:
        sub_new = new_features[new_features["isolate_id"].isin(iso[iso["source_dataset"] == src]["isolate_id"])]
        sub_zero = iso_zero[iso_zero["source_dataset"] == src]
        if len(sub_zero) > 0:
            filled = len(sub_new)
            log.info("  %-25s %6d zero → %6d filled (%.1f%%)", src, len(sub_zero), filled, 100 * filled / len(sub_zero))
    remaining_zero = len(zero_ids) - len(new_features)
    log.info("  Total remaining zero: %d (mostly armd_stanford)", remaining_zero)


if __name__ == "__main__":
    main()
