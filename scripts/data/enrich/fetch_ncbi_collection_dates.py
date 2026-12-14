"""Fetch real collection_date metadata for local NCBI AST isolates from NCBI FTP."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd
import requests


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


SPECIES_TO_GROUP = {
    "Acinetobacter baumannii": "Acinetobacter",
    "Enterococcus faecalis": "Enterococcus_faecalis",
    "Enterococcus faecium": "Enterococcus_faecium",
    "Escherichia coli": "Escherichia_coli_Shigella",
    "Klebsiella pneumoniae": "Klebsiella",
    "Neisseria gonorrhoeae": "Neisseria_gonorrhoeae",
    "Pseudomonas aeruginosa": "Pseudomonas_aeruginosa",
    "Staphylococcus aureus": "Staphylococcus_aureus",
    "Streptococcus pneumoniae": "Streptococcus_pneumoniae",
}

FTP_BASE = "https://ftp.ncbi.nlm.nih.gov/pathogen/Results"
MISSING_TOKENS = {"", "null", "nan", "<na>", "na", "n/a", "none", "missing", "unknown"}


def normalize_collection_date(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if text.lower() in MISSING_TOKENS:
        return pd.NA
    if re.search(r"\d{4}[-/]\d{2}[-/]\d{4}[-/]\d{2}", text) or re.search(r"\d{4}/\d{4}", text):
        return pd.NA
    if re.fullmatch(r"\d{4}$", text):
        return f"{text}-01-01"
    if re.fullmatch(r"\d{4}[-/]\d{2}$", text):
        year, month = text.replace("/", "-").split("-")
        month_i = int(month)
        if 1 <= month_i <= 12:
            return f"{year}-{month_i:02d}-01"
        return pd.NA
    if re.fullmatch(r"\d{4}[-/]\d{2}[-/]\d{2}$", text):
        parsed = pd.to_datetime(text.replace("/", "-"), format="%Y-%m-%d", errors="coerce")
        if pd.notna(parsed):
            return parsed.strftime("%Y-%m-%d")
        return pd.NA

    parsed = pd.to_datetime(text, errors="coerce")
    if pd.notna(parsed):
        return parsed.normalize().strftime("%Y-%m-%d")
    return pd.NA


def discover_metadata_url(session: requests.Session, group_name: str) -> str:
    url = f"{FTP_BASE}/{group_name}/latest_snps/Metadata/"
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    matches = re.findall(r'href="([^"]+\.metadata\.tsv)"', resp.text)
    if not matches:
        raise FileNotFoundError(f"No metadata.tsv found under {url}")
    return f"{url}{matches[0]}"


def fetch_group_collection_dates(
    session: requests.Session,
    group_name: str,
    target_accs: set[str],
    *,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    metadata_url = discover_metadata_url(session, group_name)
    log.info("Scanning %s for %d target_acc values", metadata_url, len(target_accs))

    rows: list[pd.DataFrame] = []
    chunk_iter = pd.read_csv(
        metadata_url,
        sep="\t",
        usecols=["target_acc", "collection_date", "scientific_name"],
        dtype=str,
        chunksize=chunksize,
        low_memory=False,
    )
    for chunk in chunk_iter:
        filtered = chunk[chunk["target_acc"].isin(target_accs)].copy()
        if len(filtered):
            rows.append(filtered)

    if not rows:
        return pd.DataFrame(columns=["target_acc", "collection_date", "scientific_name"])

    result = pd.concat(rows, ignore_index=True)
    result["collection_date"] = result["collection_date"].map(normalize_collection_date)
    result = result.sort_values(["target_acc", "collection_date"], na_position="last")
    result = result.drop_duplicates(subset=["target_acc"], keep="first").reset_index(drop=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real collection_date metadata for NCBI AST isolates")
    parser.add_argument(
        "--isolates-path",
        type=Path,
        default=Path("data/archive/ncbi_ast/isolates.csv"),
        help="Path to NCBI isolates.csv to update in place",
    )
    parser.add_argument(
        "--source-label",
        default="ncbi_ftp_collection_date",
        help="collection_date_source value to write for matched isolates",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=200_000,
        help="Chunk size for remote metadata scans",
    )
    args = parser.parse_args()

    isolates = pd.read_csv(args.isolates_path, low_memory=False)
    if "pd_isolate" not in isolates.columns:
        raise ValueError(f"{args.isolates_path} must contain pd_isolate")

    if "collection_date" not in isolates.columns:
        isolates["collection_date"] = pd.NA
    if "collection_date_source" not in isolates.columns:
        isolates["collection_date_source"] = pd.NA
    normalized_existing = isolates["collection_date"].map(normalize_collection_date)
    invalid_existing = isolates["collection_date"].notna() & normalized_existing.isna()
    isolates["collection_date"] = normalized_existing
    if invalid_existing.any():
        isolates.loc[invalid_existing, "collection_date_source"] = pd.NA

    session = requests.Session()
    session.headers.update({"User-Agent": "amr-struct-ood-ncbi-ftp/1.0"})

    all_updates: list[pd.DataFrame] = []
    species_counts: dict[str, int] = {}
    for species, group_name in SPECIES_TO_GROUP.items():
        species_mask = isolates["species"].astype(str) == species
        if not species_mask.any():
            continue
        targets = set(isolates.loc[species_mask, "pd_isolate"].dropna().astype(str))
        updates = fetch_group_collection_dates(
            session,
            group_name,
            targets,
            chunksize=args.chunksize,
        )
        species_counts[species] = int(updates["collection_date"].notna().sum())
        if len(updates):
            all_updates.append(updates.assign(species=species))
        log.info(
            "  %s: matched %d/%d target_acc values with non-null collection_date",
            species,
            updates["collection_date"].notna().sum(),
            len(targets),
        )

    if not all_updates:
        log.warning("No NCBI collection_date metadata matched any local isolates")
        return

    update_df = pd.concat(all_updates, ignore_index=True)
    update_map = update_df.dropna(subset=["collection_date"]).drop_duplicates("target_acc").set_index("target_acc")

    target_series = isolates["pd_isolate"].astype(str)
    matched_mask = target_series.isin(update_map.index)
    isolates.loc[matched_mask, "collection_date"] = target_series[matched_mask].map(update_map["collection_date"])
    isolates.loc[matched_mask, "collection_date_source"] = args.source_label
    isolates.to_csv(args.isolates_path, index=False)

    n_filled = int(isolates["collection_date"].notna().sum())
    log.info("Updated %s with %d dated isolates", args.isolates_path, n_filled)
    log.info("Per-species filled counts: %s", species_counts)


if __name__ == "__main__":
    main()
