"""Fetch collection dates from BV-BRC genome API for undated isolates.

Queries BV-BRC genome metadata for all isolates from ``bvbrc`` and
``bvbrc_expansion`` sources that currently lack collection_date,
then writes an enriched isolates CSV.

Usage:
    python scripts/fetch_bvbrc_dates_for_undated.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from amrood.utils.io import load_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("bvbrc_dates")


def download_genome_metadata(
    genome_ids: list[str],
    batch_size: int = 200,
) -> pd.DataFrame:
    """Fetch collection_date from BV-BRC genome API."""
    base = "https://www.bv-brc.org/api/genome/"
    fields = "genome_id,collection_date,collection_year,isolation_country,host_name"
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
                log.warning("  retry %d: %s", attempt + 1, e)
                time.sleep(3 * (attempt + 1))

        if (i // batch_size) % 50 == 0:
            done = min(i + batch_size, len(genome_ids))
            log.info("  [genome] %d / %d genomes (got %d so far)", done, len(genome_ids), len(all_rows))
        time.sleep(0.15)

    return pd.DataFrame(all_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch BV-BRC dates for undated isolates")
    parser.add_argument("--isolates-csv", type=Path,
                        default=PROJECT_ROOT / "data" / "merged_v3" / "raw" / "isolates.csv")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "data" / "merged_v3" / "raw" / "isolates_dated.csv")
    parser.add_argument("--cache", type=Path,
                        default=PROJECT_ROOT / "data" / "merged_v3" / "raw" / "_cache_bvbrc_dates.parquet")
    args = parser.parse_args()

    iso = load_table(args.isolates_csv)
    log.info("Total isolates: %d", len(iso))

    iso["_date"] = pd.to_datetime(iso["collection_date"], errors="coerce")
    undated = iso[iso["_date"].isna()].copy()
    log.info("Undated isolates: %d", len(undated))

    bvbrc_sources = {"bvbrc", "bvbrc_expansion", "bvbrc_eskape"}
    bvbrc_undated = undated[undated["source_dataset"].isin(bvbrc_sources)]
    log.info("BV-BRC undated (queryable): %d", len(bvbrc_undated))

    genome_ids = sorted(bvbrc_undated["isolate_id"].astype(str).unique())
    log.info("Unique BV-BRC genome IDs to query: %d", len(genome_ids))

    if args.cache.exists():
        log.info("Using cached genome metadata: %s", args.cache)
        meta = pd.read_parquet(args.cache)
    else:
        meta = download_genome_metadata(genome_ids)
        if not meta.empty:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            meta.to_parquet(args.cache, index=False)
        log.info("Downloaded genome metadata: %d rows", len(meta))

    if meta.empty:
        log.error("No metadata downloaded!")
        return

    meta = meta.rename(columns={"genome_id": "isolate_id"})
    meta["isolate_id"] = meta["isolate_id"].astype(str)
    iso["isolate_id"] = iso["isolate_id"].astype(str)

    # Parse dates from metadata
    meta["api_date"] = pd.to_datetime(meta.get("collection_date"), errors="coerce")
    if "collection_year" in meta.columns:
        year_only = meta["api_date"].isna() & meta["collection_year"].notna()
        meta.loc[year_only, "api_date"] = pd.to_datetime(
            meta.loc[year_only, "collection_year"].astype(int).astype(str) + "-01-01",
            errors="coerce"
        )

    api_dates = meta[meta["api_date"].notna()][["isolate_id", "api_date"]].drop_duplicates("isolate_id")
    log.info("BV-BRC genomes with dates: %d / %d (%.1f%%)",
             len(api_dates), len(genome_ids), 100 * len(api_dates) / max(len(genome_ids), 1))

    # Merge into isolates
    iso = iso.merge(api_dates, on="isolate_id", how="left")
    filled = iso["_date"].isna() & iso["api_date"].notna()
    n_filled = filled.sum()
    iso.loc[filled, "collection_date"] = iso.loc[filled, "api_date"].dt.strftime("%Y-%m-%d")
    if "collection_year" in iso.columns:
        iso.loc[filled, "collection_year"] = iso.loc[filled, "api_date"].dt.year
    if "collection_date_source" in iso.columns:
        iso.loc[filled, "collection_date_source"] = "bvbrc_genome_api"
    else:
        iso["collection_date_source"] = ""
        iso.loc[filled, "collection_date_source"] = "bvbrc_genome_api"

    iso = iso.drop(columns=["_date", "api_date"], errors="ignore")

    # Save
    iso.to_csv(args.output, index=False)
    log.info("Saved enriched isolates to %s", args.output)

    # Summary
    iso["_d2"] = pd.to_datetime(iso["collection_date"], errors="coerce")
    total_dated = iso["_d2"].notna().sum()
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    log.info("  Filled dates:    %d isolates", n_filled)
    log.info("  Total dated:     %d / %d (%.1f%%)", total_dated, len(iso),
             100 * total_dated / len(iso))
    log.info("  Remaining undated: %d", len(iso) - total_dated)

    # Species with new dates
    if n_filled > 0:
        new_dated = iso[filled]
        sp = new_dated["species"].value_counts()
        log.info("\n  New dates by species:")
        for s, c in sp.head(15).items():
            log.info("    %-40s %6d", s, c)


if __name__ == "__main__":
    main()
