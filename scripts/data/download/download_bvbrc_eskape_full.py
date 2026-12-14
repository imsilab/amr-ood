"""Download BV-BRC AMR data for ESKAPE+ species WITH collection dates.

Targets species that are absent or under-represented in the current
``data/archive/bvbrc/raw`` archive.  Downloads:

1. AMR phenotype records  (genome_amr API)
2. Genome metadata with collection_date  (genome API)
3. Specialty-gene genome features  (sp_gene API)

Usage:
    python scripts/download_bvbrc_eskape_full.py
    python scripts/download_bvbrc_eskape_full.py --skip-genome-features
    python scripts/download_bvbrc_eskape_full.py --species 287 470 1351
"""

from __future__ import annotations

import argparse
import json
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
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from download_bvbrc import (
    ANTIBIOTIC_SMILES,
    DRUG_NAME_CORRECTIONS,
    EXCLUDE_PATTERNS,
    normalize_drug_name,
    is_excluded,
    download_specialty_genes,
    build_genome_feature_matrix,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("bvbrc_eskape")

# ======================================================================
# Species to download — under-represented or missing from current BV-BRC
# ======================================================================
TARGET_SPECIES: dict[int, str] = {
    287:   "Pseudomonas aeruginosa",    # 0 in bvbrc, 11k+ available
    470:   "Acinetobacter baumannii",   # 0 in bvbrc, 25k+ available
    1351:  "Enterococcus faecalis",     # 0 in bvbrc, 3.4k available
    590:   "Salmonella enterica",       # 0 in bvbrc (15k from EBI)
    727:   "Haemophilus influenzae",    # 0 in bvbrc, small
    1280:  "Staphylococcus aureus",     # 4.4k in bvbrc, 25k+ available
    573:   "Klebsiella pneumoniae",     # 5.7k in bvbrc, 25k+ available
}

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "archive" / "bvbrc_eskape" / "raw"


def download_amr_records(
    taxon_id: int,
    max_records: int = 500_000,
    page_size: int = 25_000,
) -> pd.DataFrame:
    """Download AMR phenotype data from BV-BRC for a single taxon."""
    base = "https://www.bv-brc.org/api/genome_amr/"
    fields = (
        "genome_id,genome_name,taxon_id,antibiotic,"
        "resistant_phenotype,measurement,measurement_value,"
        "measurement_unit,laboratory_typing_method"
    )

    all_records: list[dict] = []
    offset = 0

    while offset < max_records:
        query = (
            f"?and(eq(evidence,%22Laboratory%20Method%22),"
            f"eq(taxon_id,{taxon_id}))"
            f"&select({fields})"
            f"&limit({page_size},{offset})"
            f"&http_accept=application/json"
        )
        url = base + query
        log.info("  [amr] offset=%d ...", offset)

        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as e:
                log.warning("  retry %d: %s", attempt + 1, e)
                time.sleep(5 * (attempt + 1))
        else:
            log.error("  giving up at offset=%d", offset)
            break

        if not data:
            break
        all_records.extend(data)
        log.info("  [amr] got %d (total %d)", len(data), len(all_records))

        if len(data) < page_size:
            break
        offset += page_size
        time.sleep(0.3)

    return pd.DataFrame(all_records)


def download_genome_metadata(
    genome_ids: list[str],
    batch_size: int = 200,
) -> pd.DataFrame:
    """Fetch collection_date and other metadata from BV-BRC genome API."""
    base = "https://www.bv-brc.org/api/genome/"
    fields = "genome_id,collection_date,collection_year,host_name,geographic_location,isolation_country"
    all_rows: list[dict] = []

    for i in range(0, len(genome_ids), batch_size):
        batch = genome_ids[i : i + batch_size]
        ids_str = ",".join(batch)
        url = (
            f"{base}?in(genome_id,({ids_str}))"
            f"&select({fields})"
            f"&limit({len(batch)})"
            f"&http_accept=application/json"
        )
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                all_rows.extend(data)
                break
            except Exception as e:
                log.warning("  genome metadata retry %d: %s", attempt + 1, e)
                time.sleep(3 * (attempt + 1))

        if (i // batch_size) % 20 == 0:
            log.info("  [genome] %d / %d genomes", min(i + batch_size, len(genome_ids)), len(genome_ids))
        time.sleep(0.15)

    return pd.DataFrame(all_rows)


def lookup_smiles_pubchem(drug_name: str) -> str | None:
    """Try to get SMILES from PubChem by drug name."""
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{requests.utils.quote(drug_name)}/property/CanonicalSMILES/JSON"
    )
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            props = data.get("PropertyTable", {}).get("Properties", [])
            if props:
                return props[0].get("CanonicalSMILES")
    except Exception:
        pass
    return None


def build_smiles_map(unique_drugs: list[str]) -> dict[str, str]:
    """Map drug names to SMILES, using local dict first, then PubChem."""
    smiles_map: dict[str, str] = {}
    missing: list[str] = []

    for drug in unique_drugs:
        if drug in ANTIBIOTIC_SMILES:
            smiles_map[drug] = ANTIBIOTIC_SMILES[drug]
        else:
            missing.append(drug)

    if missing:
        log.info("Looking up %d drugs on PubChem: %s", len(missing), missing[:20])
        for drug in missing:
            smi = lookup_smiles_pubchem(drug)
            if smi:
                smiles_map[drug] = smi
                log.info("  PubChem found: %s", drug)
            else:
                log.info("  PubChem miss:  %s", drug)
            time.sleep(0.3)

    return smiles_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BV-BRC ESKAPE AMR data with dates")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--species", type=int, nargs="*", default=None,
                        help="Specific taxon IDs to download (default: all TARGET_SPECIES)")
    parser.add_argument("--max-records", type=int, default=500_000)
    parser.add_argument("--skip-genome-features", action="store_true",
                        help="Skip specialty gene download (fast mode)")
    args = parser.parse_args()

    species_dict = TARGET_SPECIES
    if args.species:
        species_dict = {tid: TARGET_SPECIES[tid] for tid in args.species if tid in TARGET_SPECIES}

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Download AMR phenotype records ──────────────────────
    all_amr: list[pd.DataFrame] = []
    for tid, name in species_dict.items():
        log.info("=" * 60)
        log.info("Downloading: %s (taxon=%d)", name, tid)
        log.info("=" * 60)

        cache_file = args.output_dir / f"_cache_amr_{tid}.parquet"
        if cache_file.exists():
            log.info("  Using cached AMR data: %s", cache_file)
            df = pd.read_parquet(cache_file)
        else:
            df = download_amr_records(tid, args.max_records)
            if not df.empty:
                df.to_parquet(cache_file, index=False)

        if df.empty:
            log.warning("  No data for %s", name)
            continue

        df["species_name"] = name
        df["taxon_id_orig"] = tid
        all_amr.append(df)
        log.info("  %s: %d records, %d unique antibiotics",
                 name, len(df), df["antibiotic"].nunique())
        time.sleep(1)

    if not all_amr:
        log.error("No AMR data downloaded!")
        return

    raw_df = pd.concat(all_amr, ignore_index=True)
    log.info("Total AMR records: %d", len(raw_df))

    # ── Step 2: Normalize drug names ────────────────────────────────
    raw_df["antibiotic_original"] = raw_df["antibiotic"]
    normalized = raw_df["antibiotic_original"].apply(normalize_drug_name)
    mask = normalized.notna()
    raw_df = raw_df[mask].copy()
    raw_df["antibiotic"] = normalized[mask].values
    raw_df = raw_df[~raw_df["antibiotic"].apply(is_excluded)].copy()
    log.info("After normalization + exclusion: %d records", len(raw_df))

    # Filter to S/R only
    raw_df = raw_df[raw_df["resistant_phenotype"].isin(["Susceptible", "Resistant"])].copy()
    raw_df["label_bin"] = (raw_df["resistant_phenotype"] == "Resistant").astype(int)
    log.info("After S/R filter: %d records", len(raw_df))

    # ── Step 3: Map antibiotics to SMILES ───────────────────────────
    unique_drugs = sorted(raw_df["antibiotic"].unique())
    log.info("Unique antibiotics after filter: %d", len(unique_drugs))
    smiles_map = build_smiles_map(unique_drugs)
    log.info("Drugs with SMILES: %d / %d", len(smiles_map), len(unique_drugs))

    raw_df = raw_df[raw_df["antibiotic"].isin(smiles_map)].copy()
    log.info("Records with SMILES: %d", len(raw_df))

    # ── Step 4: Download genome metadata (dates) ────────────────────
    genome_ids = sorted(raw_df["genome_id"].astype(str).unique())
    log.info("Fetching genome metadata for %d genomes...", len(genome_ids))

    cache_meta = args.output_dir / "_cache_genome_metadata.parquet"
    if cache_meta.exists():
        log.info("  Using cached genome metadata: %s", cache_meta)
        meta_df = pd.read_parquet(cache_meta)
    else:
        meta_df = download_genome_metadata(genome_ids)
        if not meta_df.empty:
            meta_df.to_parquet(cache_meta, index=False)

    log.info("Genome metadata: %d rows", len(meta_df))
    if not meta_df.empty and "collection_date" in meta_df.columns:
        dated = meta_df["collection_date"].notna().sum()
        log.info("  Genomes with collection_date: %d / %d (%.1f%%)",
                 dated, len(meta_df), 100 * dated / len(meta_df))

    # ── Step 5: Build project tables ────────────────────────────────
    drug_rows = []
    for name, smi in smiles_map.items():
        if name in raw_df["antibiotic"].values:
            drug_id = re.sub(r"[^a-z0-9]", "_", name.lower().strip())
            drug_rows.append({"drug_id": drug_id, "drug_name": name, "smiles": smi})
    drugs_df = pd.DataFrame(drug_rows).drop_duplicates("drug_id")

    name_to_id = {r["drug_name"]: r["drug_id"] for _, r in drugs_df.iterrows()}
    raw_df["drug_id"] = raw_df["antibiotic"].map(name_to_id)
    raw_df = raw_df.dropna(subset=["drug_id"])

    # --- isolates.csv ---
    iso_base = (
        raw_df[["genome_id", "species_name"]]
        .drop_duplicates("genome_id")
        .rename(columns={"genome_id": "isolate_id", "species_name": "species"})
    )
    iso_base["source_dataset"] = "bvbrc_eskape"

    if not meta_df.empty:
        meta_df = meta_df.rename(columns={"genome_id": "isolate_id"})
        meta_df["isolate_id"] = meta_df["isolate_id"].astype(str)
        iso_base["isolate_id"] = iso_base["isolate_id"].astype(str)

        date_cols = [c for c in ["collection_date", "collection_year", "host_name",
                                  "isolation_country"] if c in meta_df.columns]
        iso = iso_base.merge(
            meta_df[["isolate_id"] + date_cols].drop_duplicates("isolate_id"),
            on="isolate_id", how="left",
        )
        if "collection_date" in iso.columns:
            iso["collection_date"] = pd.to_datetime(iso["collection_date"], errors="coerce")
            iso.loc[iso["collection_date"].isna() & iso.get("collection_year", pd.Series()).notna(),
                    "collection_date"] = pd.to_datetime(
                        iso["collection_year"].dropna().astype(int).astype(str) + "-01-01",
                        errors="coerce"
                    )
            iso["collection_date_source"] = "bvbrc_genome_api"
    else:
        iso = iso_base

    # --- pairs.csv ---
    pairs = raw_df[["genome_id", "drug_id", "label_bin"]].rename(
        columns={"genome_id": "isolate_id"}
    )
    mic_col = raw_df.get("measurement_value")
    if mic_col is not None:
        pairs["mic"] = pd.to_numeric(mic_col.values, errors="coerce")
    else:
        pairs["mic"] = np.nan

    pairs = pairs.groupby(["isolate_id", "drug_id"]).agg(
        label_bin=("label_bin", lambda x: int(x.mode().iloc[0])),
        mic=("mic", "median"),
    ).reset_index()
    pairs["source_dataset"] = "bvbrc_eskape"

    # ── Step 6: Genome features (optional) ──────────────────────────
    if not args.skip_genome_features:
        log.info("Downloading specialty genes for %d genomes...", len(genome_ids))
        cache_gf = args.output_dir / "_cache_genome_features.parquet"
        if cache_gf.exists():
            log.info("  Using cached genome features")
            gf = pd.read_parquet(cache_gf)
        else:
            sp_gene_raw = download_specialty_genes(genome_ids, batch_size=200)
            gf = build_genome_feature_matrix(sp_gene_raw, genome_ids)
            gf.to_parquet(cache_gf, index=False)
    else:
        log.info("Skipping genome features (--skip-genome-features)")
        gf = pd.DataFrame({"isolate_id": genome_ids})

    # ── Step 7: Save ────────────────────────────────────────────────
    drugs_df.to_csv(args.output_dir / "drugs.csv", index=False)
    iso.to_csv(args.output_dir / "isolates.csv", index=False)
    pairs.to_csv(args.output_dir / "pairs.csv", index=False)
    gf.to_csv(args.output_dir / "genome_features.csv", index=False)

    # ── Summary ─────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("DOWNLOAD COMPLETE")
    log.info("=" * 60)
    log.info("  Drugs:           %d", len(drugs_df))
    log.info("  Isolates:        %d", len(iso))
    log.info("  Pairs:           %d", len(pairs))
    log.info("  Genome features: %d x %d", len(gf), len(gf.columns))

    if "collection_date" in iso.columns:
        dated = iso["collection_date"].notna().sum()
        log.info("  Dated isolates:  %d / %d (%.1f%%)", dated, len(iso), 100 * dated / len(iso))

    log.info("\nSpecies distribution:")
    for sp, cnt in iso["species"].value_counts().items():
        log.info("  %-35s %6d", sp, cnt)

    log.info("\nDrug list (%d):", len(drugs_df))
    for _, r in drugs_df.sort_values("drug_id").iterrows():
        n_pairs = (pairs["drug_id"] == r["drug_id"]).sum()
        log.info("  %-30s %6d pairs", r["drug_id"], n_pairs)

    new_drugs = set(drugs_df["drug_id"]) - {
        re.sub(r"[^a-z0-9]", "_", d.lower()) for d in ANTIBIOTIC_SMILES
    }
    if new_drugs:
        log.info("\nNEW drugs (not in original SMILES dict): %s", sorted(new_drugs))


if __name__ == "__main__":
    main()
