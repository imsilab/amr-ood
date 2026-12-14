"""Download BV-BRC AMR data targeting cold-drug candidates.

Instead of searching by species (taxon_id), this script searches by
**antibiotic name** across ALL species in BV-BRC.  This maximises the
number of isolates for drugs that are rare in the current dataset —
particularly drugs that only appear after 2012 (temporal cold drugs)
and drugs that are MMP neighbours of cold drugs (to increase cold_edit).

Target drugs (cold or near-cold in merged_v4 with 2012/2016 cutoff):
  cold_edit:     cefalexin, enrofloxacin, omadacycline (only 4 pairs!)
  cold_no_edit:  bedaquiline, cefiderocol, cefpodoxime, clofazimine,
                 dalbavancin, delamanid, marbofloxacin, plazomicin,
                 rifabutin, tedizolid
  potential_cold_edit: eravacycline (tetracycline analog, could get MMP)

Also downloads newer antibiotics that may not be in our dataset yet:
  ceftobiprole, delafloxacin, meropenem_vaborbactam, etc.

Usage:
    python scripts/download_cold_drug_expansion.py
    python scripts/download_cold_drug_expansion.py --skip-genome-features
    python scripts/download_cold_drug_expansion.py --drugs omadacycline tedizolid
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
from download_bvbrc_tb_expansion import EXTRA_SMILES as TB_EXTRA_SMILES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("cold_drug_expansion")

# ======================================================================
# Target drugs — cold or under-represented in merged_v4
# ======================================================================
# BV-BRC antibiotic names (case-insensitive match in API)
TARGET_DRUGS: list[str] = [
    # --- Cold_edit candidates (need more data!) ---
    # "omadacycline",     # 0 in BV-BRC (FDA 2018, too new)
    # "cefalexin",        # 6 in BV-BRC (recorded as cephalexin mostly)
    "enrofloxacin",       # 871 records, MMP of ciprofloxacin
    # --- Cold_no_edit (species diversity needed) ---
    "cefiderocol",        # 270 records
    "dalbavancin",        # 96 records
    "tedizolid",          # 132 records
    # "plazomicin",       # 0 in BV-BRC
    "eravacycline",       # 21 records, tetracycline analog
    "delafloxacin",       # 92 records, fluoroquinolone
    "ceftaroline",        # 275 records, cephalosporin
    "ceftobiprole",       # 705 records, cephalosporin
    "oritavancin",        # 47 records, glycopeptide
    # --- TB drugs: expand beyond M. abscessus ---
    "bedaquiline",        # 10,092 records (will add M. tuberculosis)
    "clofazimine",        # 9,680 records
    "delamanid",          # 9,610 records
    "rifabutin",          # 12,356 records
    # --- Veterinary fluoroquinolones ---
    "marbofloxacin",      # 677 records
]

# Extra SMILES for drugs that might not be in the main dict
EXTRA_SMILES: dict[str, str] = {
    "omadacycline": "CN(C)[C@@H]1[C@@H]2C[C@H]3CC4=CC(=O)C(=C(O)[C@@]4(O)C(=O)C3=C(O)[C@]2(O)C(=O)C(C(N)=O)=C1O)N(C)C",
    "cefalexin": "CC1=C(N2[C@@H](SC1)[C@H](NC(=O)[C@@H](N)c1ccccc1)C2=O)C(O)=O",
    "cefiderocol": "C[C@@]1(C(=O)N[C@H]2C(=O)N3C(C(=O)[O-])=C(C[n+]4cc(CCNC(=O)c5cccc(O)c5O)nn4)CS[C@@H]23)C=C[C@H](O[C@H]2CCCC(O)C2)O1",
    "dalbavancin": "O=C1Cc2cccc(-c3ccc(OC4CC(O)C(O)C(C)O4)cc3)c2C(=O)N[C@@H](C(N[C@H]1C(=O)N[C@@H]1c2cc(O)c(-c3cc4cc(O)cc(OC5OC(CO)C(O)C(O)C5OC5OC(C)C(O)C(N(C)C)C5)c4c(Cl)c3)c2-c2cc3cc(Cl)c2O)c2cccc(c2)Oc2ccc(cc2)[C@@H](NC1=O)C(=O)NCC(N)=O)c1ccc(O)cc1)NC(=O)CCCCCCCCC(C)C",
    "tedizolid": "O=C1OCN1c1ccc(-c2ccc(-c3nn[nH]n3)nc2)cc1F",
    "plazomicin": "NCC[C@@H](O)[C@H]1CC[C@H](OC2O[C@H](CN)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](N)C1O[C@@H]1OC[C@@](C)(O)[C@H](NC(=O)C(O)CCN)[C@@H]1O",
    "eravacycline": r"CN(C)[C@@H]1C(O)=C(C(N)=O)C(=O)[C@@]2(O)C(O)=C3C(=O)c4c(F)ccc(NC5CC5)c4C[C@H]3[C@@H](c3cccc(F)c3)[C@H]12",
    "delafloxacin": "OC(=O)c1cn(-c2ccnc(N3CC(O)C3)c2Cl)c2cc(F)c(N3CCNC(=O)C3)c(F)c2c1=O",
    "ceftobiprole": "CO/N=C(\\C(=O)N[C@@H]1C(=O)N2C(C(=O)[O-])=C(C=3C=CN(C=3)c3nc(N)c(s3)C)CS[C@@H]12)c1nsc(NP(=O)(O)O)n1",
    "oritavancin": "CNC(CC(C)C)C(=O)NC1C(=O)NC(CC(N)=O)C(=O)NC2C(=O)NC3C(=O)NC(C(=O)NC(C(=O)O)c4cc(O)cc(O)c4-c4cc3ccc4O)C(OC3CC(C)(N)C(O)C(C)O3)c3ccc(c(Cl)c3)Oc3cc2cc(c3OC2OC(CO)C(O)C(O)C2OC2CC(C)(NCc3ccc(-c4ccc(Cl)cc4)cc3)C(O)C(C)O2)Oc2ccc(cc2Cl)C1O",
    "lefamulin": "C[C@H]1CC(=O)[C@H]2[C@H](CC/C(=C\\CSCC(=O)NCC3CCCN3)CO)[C@@H](C)[C@H]1[C@@H]2C",
    "marbofloxacin": "CN1CCN(c2c(F)cc3c(=O)c(C(O)=O)cn4c3c2OCN4)CC1",
    "ceftaroline": "CO/N=C(\\C(=O)N[C@@H]1C(=O)N2C(C(=O)[O-])=C(Sc3nc(-c4cc[n+](C)cc4)cs3)CS[C@@H]12)c1nsc(NP(=O)(O)O)n1",
}

# WHO/CLSI MIC breakpoints (mg/L) for drugs lacking S/R phenotype labels.
# Used to convert MIC-only records to binary S/R.
# Sources: WHO 2021 catalogue (TB), CLSI M100 (others)
MIC_BREAKPOINTS: dict[str, float] = {
    "bedaquiline":  0.25,
    "clofazimine":  1.0,
    "delamanid":    0.06,
    "rifabutin":    0.5,
    "cefiderocol":  4.0,
    "ceftaroline":  2.0,
    "ceftobiprole": 4.0,
    "tedizolid":    0.5,
    "dalbavancin":  0.25,
    "eravacycline": 0.5,
    "delafloxacin": 0.25,
    "oritavancin":  0.25,
    "enrofloxacin": 2.0,
    "marbofloxacin": 2.0,
}

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "archive" / "cold_drug_expansion" / "raw"


def download_amr_by_drug(
    drug_name: str,
    max_records: int = 500_000,
    page_size: int = 25_000,
) -> pd.DataFrame:
    """Download AMR records from BV-BRC for a specific antibiotic name."""
    base = "https://www.bv-brc.org/api/genome_amr/"
    fields = (
        "genome_id,genome_name,taxon_id,antibiotic,"
        "resistant_phenotype,measurement,measurement_value,"
        "measurement_unit,laboratory_typing_method,evidence"
    )

    # URL-encode the drug name
    drug_encoded = requests.utils.quote(drug_name)

    all_records: list[dict] = []
    offset = 0

    while offset < max_records:
        query = (
            f"?and(eq(evidence,%22Laboratory%20Method%22),"
            f"eq(antibiotic,%22{drug_encoded}%22))"
            f"&select({fields})"
            f"&limit({page_size},{offset})"
            f"&http_accept=application/json"
        )
        url = base + query
        log.info("  [amr] %s offset=%d ...", drug_name, offset)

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
            log.error("  giving up on %s at offset=%d", drug_name, offset)
            break

        if not data:
            break
        all_records.extend(data)
        log.info("  [amr] %s got %d (total %d)", drug_name, len(data), len(all_records))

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
    fields = "genome_id,collection_date,collection_year,host_name,isolation_country"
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download BV-BRC AMR data for cold-drug candidates"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--drugs", type=str, nargs="*", default=None,
                        help="Specific drug names to download (default: all TARGET_DRUGS)")
    parser.add_argument("--max-records", type=int, default=500_000)
    parser.add_argument("--skip-genome-features", action="store_true",
                        help="Skip specialty gene download (fast mode)")
    args = parser.parse_args()

    drugs_to_download = args.drugs if args.drugs else TARGET_DRUGS
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Download AMR records per drug ─────────────────────────
    all_amr: list[pd.DataFrame] = []
    for drug_name in drugs_to_download:
        log.info("=" * 60)
        log.info("Downloading: %s", drug_name)
        log.info("=" * 60)

        safe_name = re.sub(r"[^a-z0-9]", "_", drug_name.lower().strip())
        cache_file = args.output_dir / f"_cache_amr_{safe_name}.parquet"
        if cache_file.exists():
            log.info("  Using cached: %s", cache_file)
            df = pd.read_parquet(cache_file)
        else:
            df = download_amr_by_drug(drug_name, args.max_records)
            if not df.empty:
                df.to_parquet(cache_file, index=False)

        if df.empty:
            log.warning("  No data for %s", drug_name)
            continue

        all_amr.append(df)
        species_counts = df["genome_name"].str.split().str[:2].str.join(" ").value_counts()
        log.info("  %s: %d records across %d species", drug_name, len(df), len(species_counts))
        log.info("  Top species: %s", dict(species_counts.head(5)))
        time.sleep(1)

    if not all_amr:
        log.error("No AMR data downloaded!")
        return

    raw_df = pd.concat(all_amr, ignore_index=True)
    log.info("Total AMR records: %d", len(raw_df))

    # ── Step 2: Normalize drug names ─────────────────────────────────
    raw_df["antibiotic_original"] = raw_df["antibiotic"]
    normalized = raw_df["antibiotic_original"].apply(normalize_drug_name)
    mask = normalized.notna()
    raw_df = raw_df[mask].copy()
    raw_df["antibiotic"] = normalized[mask].values
    raw_df = raw_df[~raw_df["antibiotic"].apply(is_excluded)].copy()
    log.info("After normalization + exclusion: %d records", len(raw_df))

    # Filter to S/R — use existing labels first, then MIC breakpoint for unlabeled
    has_label = raw_df["resistant_phenotype"].isin(["Susceptible", "Resistant"])
    labeled = raw_df[has_label].copy()
    labeled["label_bin"] = (labeled["resistant_phenotype"] == "Resistant").astype(int)
    log.info("Records with S/R label: %d", len(labeled))

    # Convert MIC-only records using breakpoints
    unlabeled = raw_df[~has_label].copy()
    if len(unlabeled) > 0 and "measurement_value" in unlabeled.columns:
        unlabeled["mic_val"] = pd.to_numeric(unlabeled["measurement_value"], errors="coerce")
        has_mic = unlabeled["mic_val"].notna()
        mic_records = unlabeled[has_mic].copy()

        if len(mic_records) > 0:
            mic_labeled_parts = []
            for drug_name_raw, bp in MIC_BREAKPOINTS.items():
                drug_norm = normalize_drug_name(drug_name_raw)
                if drug_norm is None:
                    continue
                mask = mic_records["antibiotic"] == drug_norm
                sub = mic_records[mask].copy()
                if len(sub) == 0:
                    continue
                sub["label_bin"] = (sub["mic_val"] > bp).astype(int)
                mic_labeled_parts.append(sub)
                n_r = int(sub["label_bin"].sum())
                log.info("  MIC→S/R %s (bp=%.2f): %d records (R=%d, S=%d)",
                         drug_norm, bp, len(sub), n_r, len(sub) - n_r)

            if mic_labeled_parts:
                mic_labeled = pd.concat(mic_labeled_parts, ignore_index=True)
                labeled = pd.concat([labeled, mic_labeled], ignore_index=True)
                log.info("After MIC breakpoint conversion: +%d records", len(mic_labeled))

    raw_df = labeled
    log.info("Total after S/R + MIC conversion: %d records", len(raw_df))

    # ── Step 3: Map antibiotics to SMILES ────────────────────────────
    # Merge main dict + extra dict
    all_smiles = {**ANTIBIOTIC_SMILES, **TB_EXTRA_SMILES, **EXTRA_SMILES}
    unique_drugs = sorted(raw_df["antibiotic"].unique())
    log.info("Unique antibiotics after filter: %d", len(unique_drugs))

    smiles_map: dict[str, str] = {}
    missing: list[str] = []
    for drug in unique_drugs:
        drug_norm = re.sub(r"[^a-z0-9]", "_", drug.lower().strip())
        if drug in all_smiles:
            smiles_map[drug] = all_smiles[drug]
        elif drug_norm in all_smiles:
            smiles_map[drug] = all_smiles[drug_norm]
        else:
            # Try PubChem
            missing.append(drug)

    if missing:
        log.info("Looking up %d drugs on PubChem: %s", len(missing), missing[:20])
        for drug in missing:
            url = (
                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
                f"{requests.utils.quote(drug)}/property/CanonicalSMILES/JSON"
            )
            try:
                resp = requests.get(url, timeout=15)
                if resp.status_code == 200:
                    data = resp.json()
                    props = data.get("PropertyTable", {}).get("Properties", [])
                    if props:
                        smiles_map[drug] = props[0]["CanonicalSMILES"]
                        log.info("  PubChem found: %s", drug)
                        continue
            except Exception:
                pass
            log.info("  PubChem miss: %s", drug)
            time.sleep(0.3)

    log.info("Drugs with SMILES: %d / %d", len(smiles_map), len(unique_drugs))
    raw_df = raw_df[raw_df["antibiotic"].isin(smiles_map)].copy()
    log.info("Records with SMILES: %d", len(raw_df))

    if raw_df.empty:
        log.error("No records remain after SMILES filter!")
        return

    # ── Step 4: Download genome metadata (dates) ─────────────────────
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

    # ── Step 5: Build project tables ─────────────────────────────────
    drug_rows = []
    for name, smi in smiles_map.items():
        if name in raw_df["antibiotic"].values:
            drug_id = re.sub(r"[^a-z0-9]", "_", name.lower().strip())
            drug_rows.append({"drug_id": drug_id, "drug_name": name, "smiles": smi})
    drugs_df = pd.DataFrame(drug_rows).drop_duplicates("drug_id")

    name_to_id = {r["drug_name"]: r["drug_id"] for _, r in drugs_df.iterrows()}
    raw_df["drug_id"] = raw_df["antibiotic"].map(name_to_id)
    raw_df = raw_df.dropna(subset=["drug_id"])

    # Infer species from genome_name
    raw_df["species_inferred"] = (
        raw_df["genome_name"]
        .str.split()
        .str[:2]
        .str.join(" ")
    )

    # --- isolates.csv ---
    iso_base = (
        raw_df[["genome_id", "species_inferred"]]
        .drop_duplicates("genome_id")
        .rename(columns={"genome_id": "isolate_id", "species_inferred": "species"})
    )
    iso_base["source_dataset"] = "bvbrc_cold_drug"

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
            if "collection_year" in iso.columns:
                year_only = iso["collection_date"].isna() & iso["collection_year"].notna()
                iso.loc[year_only, "collection_date"] = pd.to_datetime(
                    iso.loc[year_only, "collection_year"].astype(int).astype(str) + "-01-01",
                    errors="coerce",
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
    pairs["source_dataset"] = "bvbrc_cold_drug"

    # ── Step 6: Genome features (optional) ───────────────────────────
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

    # ── Step 7: Save ─────────────────────────────────────────────────
    drugs_df.to_csv(args.output_dir / "drugs.csv", index=False)
    iso.to_csv(args.output_dir / "isolates.csv", index=False)
    pairs.to_csv(args.output_dir / "pairs.csv", index=False)
    gf.to_csv(args.output_dir / "genome_features.csv", index=False)

    # ── Summary ──────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("COLD DRUG EXPANSION DOWNLOAD COMPLETE")
    log.info("=" * 60)
    log.info("  Drugs:           %d", len(drugs_df))
    log.info("  Isolates:        %d", len(iso))
    log.info("  Pairs:           %d", len(pairs))
    log.info("  Genome features: %d x %d", len(gf), len(gf.columns))

    if "collection_date" in iso.columns:
        dated = iso["collection_date"].notna().sum()
        log.info("  Dated isolates:  %d / %d (%.1f%%)", dated, len(iso), 100 * dated / len(iso))

    log.info("\nPer-drug summary:")
    for _, r in drugs_df.sort_values("drug_id").iterrows():
        drug_pairs = pairs[pairs["drug_id"] == r["drug_id"]]
        n_pairs = len(drug_pairs)
        n_isolates = drug_pairs["isolate_id"].nunique()
        r_rate = drug_pairs["label_bin"].mean() if n_pairs > 0 else 0
        log.info("  %-30s %6d pairs, %5d isolates, R=%.1f%%",
                 r["drug_id"], n_pairs, n_isolates, 100 * r_rate)

    log.info("\nSpecies distribution (top 20):")
    for sp, cnt in iso["species"].value_counts().head(20).items():
        log.info("  %-40s %6d", sp, cnt)

    # Save summary JSON
    summary = {
        "n_drugs": len(drugs_df),
        "n_isolates": len(iso),
        "n_pairs": len(pairs),
        "drugs": sorted(drugs_df["drug_id"].tolist()),
        "per_drug": {
            r["drug_id"]: int((pairs["drug_id"] == r["drug_id"]).sum())
            for _, r in drugs_df.iterrows()
        },
    }
    with open(args.output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
