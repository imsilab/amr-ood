"""Download BV-BRC data for Mycobacterium tuberculosis and other TB-related species.

These species have TB drugs (isoniazid, ethambutol, etc.) that are NOT in the
original ANTIBIOTIC_SMILES dictionary but DO have SMILES in merged_v4.

Also downloads new drug SMILES from PubChem (sulfathiazole, ceftiofur, etc.).

Usage:
    python scripts/download_bvbrc_tb_expansion.py
"""

from __future__ import annotations

import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from download_bvbrc import (
    ANTIBIOTIC_SMILES,
    normalize_drug_name,
    is_excluded,
    download_specialty_genes,
    build_genome_feature_matrix,
)
from download_bvbrc_eskape_full import (
    download_amr_records,
    download_genome_metadata,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("bvbrc_tb")

# Species with significant TB drug data
TB_SPECIES: dict[int, str] = {
    1773:  "Mycobacterium tuberculosis",      # 29k records in BV-BRC
    1733:  "Mycobacterium tuberculosis complex", # 7.3k records
    28901: "Salmonella enterica subsp. enterica", # 16k records (non-TB but new drugs)
    624:   "Shigella",                        # 5.9k records (new drugs)
    90371: "Salmonella enterica subsp. enterica serovar Typhimurium",
    90370: "Salmonella enterica subsp. enterica serovar Typhi",
}

# SMILES for drugs missing from ANTIBIOTIC_SMILES
EXTRA_SMILES: dict[str, str] = {
    "isoniazid": "NNC(=O)c1ccncc1",
    "ethambutol": "CCC(CO)NCCNC(CC)CO",
    "pyrazinamide": "NC(=O)c1cnccn1",
    "ethionamide": "CCc1cc(C(N)=S)ccn1",
    "para-aminosalicylic acid": "Nc1ccc(O)c(C(O)=O)c1",
    "capreomycin": "NC(=O)NC(CCCNC(N)=O)C(=O)NC1CC(O)c2nc(cn2C1C(=O)NC(CCCCN)C(=O)N1CCCC(N)C1C(=O)NC1CCCNC1=O)N",
    "bedaquiline": "COc1nc2ccc(Br)cc2cc1C(c1ccccc1)C(O)C1CC2CCC(C1)N2C",
    "delamanid": "O=[N+]([O-])c1ccc(OCc2ccc(OC(F)(F)F)c(OC(F)(F)F)c2)c2c1[nH]c(=O)n2C1CCCO1",
    "clofazimine": "CC(C)=Nc1ccc(/N=c2\\cc3nc4ccccc4c(Nc4ccc(Cl)cc4)[nH]3cc2Cl)cc1",
    "prothionamide": "CCCc1cc(C(N)=S)ccn1",
    "cycloserine": "NC1CONC1=O",
    "sulfathiazole": "Nc1ccc(S(=O)(=O)Nc2nccs2)cc1",
    "ceftiofur": "CO/N=C(\\C(=O)NC1C2SCC(=C(N2C1=O)C(=O)O)CSc1ncccc1)c1csc(N)n1",
    "rifabutin": "CC1C=CC=C(C(=O)NC2=C(C3=C(C4=C(C(=C3O)C)OC(C4=O)(OC=CC(C(C(C(C(C(C1O)C)O)C)OC(=O)C)C)OC)C)C5=NC6(CCN(CC6)CC(C)C)N=C25)O)C",
    "para_aminosalicylic_acid": "Nc1ccc(O)c(C(O)=O)c1",
}

OUTPUT_DIR = PROJECT_ROOT / "data" / "archive" / "bvbrc_tb" / "raw"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build complete SMILES map
    smiles_map = dict(ANTIBIOTIC_SMILES)
    smiles_map.update(EXTRA_SMILES)

    # Also pull SMILES from existing merged_v4 drugs
    v4_drugs = pd.read_csv(PROJECT_ROOT / "data" / "merged_v4" / "raw" / "drugs.csv")
    for _, row in v4_drugs.iterrows():
        name = row["drug_name"]
        if name not in smiles_map and pd.notna(row["smiles"]):
            smiles_map[name] = row["smiles"]

    log.info("Total SMILES map: %d drugs", len(smiles_map))

    # Download AMR records for TB species
    all_amr: list[pd.DataFrame] = []
    for tid, name in TB_SPECIES.items():
        log.info("=" * 60)
        log.info("Downloading: %s (taxon=%d)", name, tid)

        cache_file = OUTPUT_DIR / f"_cache_amr_{tid}.parquet"
        if cache_file.exists():
            log.info("  Using cached data")
            df = pd.read_parquet(cache_file)
        else:
            df = download_amr_records(tid, max_records=500_000)
            if not df.empty:
                df.to_parquet(cache_file, index=False)

        if df.empty:
            continue

        df["species_name"] = name
        all_amr.append(df)
        log.info("  %s: %d records, %d unique antibiotics",
                 name, len(df), df["antibiotic"].nunique())
        time.sleep(1)

    if not all_amr:
        log.error("No data downloaded!")
        return

    raw_df = pd.concat(all_amr, ignore_index=True)
    log.info("Total raw records: %d", len(raw_df))

    # Normalize and filter
    raw_df["antibiotic_original"] = raw_df["antibiotic"]
    normalized = raw_df["antibiotic_original"].apply(normalize_drug_name)
    mask = normalized.notna()
    raw_df = raw_df[mask].copy()
    raw_df["antibiotic"] = normalized[mask].values
    raw_df = raw_df[~raw_df["antibiotic"].apply(is_excluded)].copy()
    log.info("After normalization: %d", len(raw_df))

    raw_df = raw_df[raw_df["resistant_phenotype"].isin(["Susceptible", "Resistant"])].copy()
    raw_df["label_bin"] = (raw_df["resistant_phenotype"] == "Resistant").astype(int)
    log.info("After S/R filter: %d", len(raw_df))

    # Map to SMILES
    raw_df = raw_df[raw_df["antibiotic"].isin(smiles_map)].copy()
    log.info("Records with SMILES: %d", len(raw_df))

    # Show what drugs we got
    log.info("Unique antibiotics with SMILES: %d", raw_df["antibiotic"].nunique())
    for drug in sorted(raw_df["antibiotic"].unique()):
        n = (raw_df["antibiotic"] == drug).sum()
        new = drug not in ANTIBIOTIC_SMILES
        log.info("  %s%-30s %6d records", "NEW " if new else "    ", drug, n)

    # Genome metadata for dates
    genome_ids = sorted(raw_df["genome_id"].astype(str).unique())
    log.info("Fetching genome metadata for %d genomes...", len(genome_ids))

    cache_meta = OUTPUT_DIR / "_cache_genome_metadata.parquet"
    if cache_meta.exists():
        meta_df = pd.read_parquet(cache_meta)
    else:
        meta_df = download_genome_metadata(genome_ids)
        if not meta_df.empty:
            meta_df.to_parquet(cache_meta, index=False)

    log.info("Genome metadata: %d rows", len(meta_df))
    if not meta_df.empty and "collection_date" in meta_df.columns:
        dated = meta_df["collection_date"].notna().sum()
        log.info("  With dates: %d / %d (%.1f%%)", dated, len(meta_df), 100 * dated / len(meta_df))

    # Build project tables
    drug_rows = []
    for name in sorted(raw_df["antibiotic"].unique()):
        drug_id = re.sub(r"[^a-z0-9]", "_", name.lower().strip())
        drug_rows.append({"drug_id": drug_id, "drug_name": name, "smiles": smiles_map[name]})
    drugs_df = pd.DataFrame(drug_rows).drop_duplicates("drug_id")

    name_to_id = {r["drug_name"]: r["drug_id"] for _, r in drugs_df.iterrows()}
    raw_df["drug_id"] = raw_df["antibiotic"].map(name_to_id)
    raw_df = raw_df.dropna(subset=["drug_id"])

    # Isolates
    iso = (
        raw_df[["genome_id", "species_name"]]
        .drop_duplicates("genome_id")
        .rename(columns={"genome_id": "isolate_id", "species_name": "species"})
    )
    iso["source_dataset"] = "bvbrc_tb"

    if not meta_df.empty:
        meta_df = meta_df.rename(columns={"genome_id": "isolate_id"})
        meta_df["isolate_id"] = meta_df["isolate_id"].astype(str)
        iso["isolate_id"] = iso["isolate_id"].astype(str)

        date_cols = [c for c in ["collection_date", "collection_year"] if c in meta_df.columns]
        if date_cols:
            iso = iso.merge(
                meta_df[["isolate_id"] + date_cols].drop_duplicates("isolate_id"),
                on="isolate_id", how="left",
            )
            iso["collection_date"] = pd.to_datetime(iso.get("collection_date"), errors="coerce")
            if "collection_year" in iso.columns:
                year_mask = iso["collection_date"].isna() & iso["collection_year"].notna()
                iso.loc[year_mask, "collection_date"] = pd.to_datetime(
                    iso.loc[year_mask, "collection_year"].astype(float).astype(int).astype(str) + "-01-01",
                    errors="coerce"
                )

    # Pairs
    pairs = raw_df[["genome_id", "drug_id", "label_bin"]].rename(columns={"genome_id": "isolate_id"})
    pairs["mic"] = pd.to_numeric(raw_df.get("measurement_value", pd.Series(dtype=float)).values, errors="coerce")
    pairs = pairs.groupby(["isolate_id", "drug_id"]).agg(
        label_bin=("label_bin", lambda x: int(x.mode().iloc[0])),
        mic=("mic", "median"),
    ).reset_index()
    pairs["source_dataset"] = "bvbrc_tb"

    # Save
    drugs_df.to_csv(OUTPUT_DIR / "drugs.csv", index=False)
    iso.to_csv(OUTPUT_DIR / "isolates.csv", index=False)
    pairs.to_csv(OUTPUT_DIR / "pairs.csv", index=False)

    # Summary
    log.info("=" * 60)
    log.info("TB EXPANSION COMPLETE")
    log.info("=" * 60)
    log.info("  Drugs:     %d", len(drugs_df))
    log.info("  Isolates:  %d", len(iso))
    log.info("  Pairs:     %d", len(pairs))
    if "collection_date" in iso.columns:
        dated = iso["collection_date"].notna().sum()
        log.info("  Dated:     %d / %d (%.1f%%)", dated, len(iso), 100 * dated / len(iso))

    log.info("\nSpecies:")
    for sp, cnt in iso["species"].value_counts().items():
        log.info("  %-45s %6d", sp, cnt)

    # Drug date ranges
    if "collection_date" in iso.columns:
        iso_dated = iso[iso["collection_date"].notna()]
        m = pairs.merge(iso_dated[["isolate_id", "collection_date"]], on="isolate_id", how="inner")
        log.info("\nDrug temporal coverage:")
        for drug in sorted(drugs_df["drug_id"]):
            sub = m[m["drug_id"] == drug]
            if len(sub) > 0:
                new = drug not in {re.sub(r"[^a-z0-9]", "_", d) for d in ANTIBIOTIC_SMILES}
                log.info("  %s%-30s %6d dated pairs, %s - %s",
                         "NEW " if new else "    ",
                         drug, len(sub),
                         sub["collection_date"].min().strftime("%Y-%m-%d"),
                         sub["collection_date"].max().strftime("%Y-%m-%d"))


if __name__ == "__main__":
    main()
