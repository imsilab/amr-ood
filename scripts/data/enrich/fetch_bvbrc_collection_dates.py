"""Fetch real BV-BRC collection metadata for existing isolates.

The BV-BRC API exposes `collection_date` and `collection_year` on the genome
endpoint, but its RQL query must be encoded directly in the URL. The earlier
version of this script used regular query parameters, which returns HTTP 400
and silently leaves the dataset undated.

Typical use:
    python scripts/fetch_bvbrc_collection_dates.py \
        --input data/archive/bvbrc/raw/isolates.csv \
        --overwrite
"""

import argparse
import logging
import re
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# BV-BRC API Configuration
BVBRC_API_BASE = "https://www.bv-brc.org/api"
GENOME_ENDPOINT = f"{BVBRC_API_BASE}/genome"
MISSING_TOKENS = {"", "nan", "<na>", "none", "null", "na", "n/a", "missing", "unknown"}


def normalize_identifier(value: object) -> object:
    """Normalize isolate IDs without damaging dotted genome IDs."""
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if not text or text.lower() in {"nan", "<na>", "none"}:
        return pd.NA
    if re.fullmatch(r"[+-]?\d+\.0+", text):
        return text.split(".", maxsplit=1)[0]
    return text


def _normalize_year_value(raw_year: object) -> object:
    if pd.isna(raw_year):
        return pd.NA
    text = str(raw_year).strip().lower()
    if text in MISSING_TOKENS:
        return pd.NA
    try:
        year = int(float(text))
    except ValueError:
        return pd.NA
    if 1800 <= year <= 2100:
        return year
    return pd.NA


def _parse_collection_date_text(text: str) -> object:
    normalized = text.strip().lower().replace(".", "-")
    if normalized in MISSING_TOKENS:
        return pd.NaT

    if re.fullmatch(r"\d{4}$", normalized):
        return pd.Timestamp(year=int(normalized), month=1, day=1)
    if re.fullmatch(r"\d{4}[-/]\d{2}$", normalized):
        year, month = map(int, normalized.replace("/", "-").split("-"))
        if 1 <= month <= 12:
            return pd.Timestamp(year=year, month=month, day=1)
        return pd.NaT
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}$", normalized):
        parsed = pd.to_datetime(normalized, format="%Y-%m-%d", errors="coerce")
        if pd.notna(parsed):
            return parsed
        year, middle, last = map(int, normalized.split("-"))
        if 1 <= last <= 12 and 1 <= middle <= 31:
            return pd.to_datetime(
                f"{year:04d}-{last:02d}-{middle:02d}",
                format="%Y-%m-%d",
                errors="coerce",
            )
        return pd.NaT

    parsed = pd.to_datetime(normalized, errors="coerce")
    if pd.notna(parsed):
        return parsed
    return pd.to_datetime(normalized, errors="coerce", dayfirst=True)


def normalize_collection_fields(raw_date: object, raw_year: object) -> tuple[object, object]:
    """Return normalized collection_date plus its provenance label."""
    if pd.notna(raw_date):
        parsed = _parse_collection_date_text(str(raw_date))
        if pd.notna(parsed):
            return parsed.normalize().strftime("%Y-%m-%d"), "bvbrc_api_collection_date"

    year = _normalize_year_value(raw_year)
    if pd.notna(year):
        return f"{year}-01-01", "bvbrc_api_collection_year"

    return pd.NA, pd.NA


def build_query_url(genome_ids: List[str], fields: List[str]) -> str:
    """Build the BV-BRC genome query using URL-embedded RQL syntax."""
    joined_ids = ",".join(genome_ids)
    joined_fields = ",".join(fields)
    return (
        f"{GENOME_ENDPOINT}/"
        f"?in(genome_id,({joined_ids}))"
        f"&select({joined_fields})"
        f"&limit({len(genome_ids)})"
        "&http_accept=application/json"
    )


def fetch_genome_metadata_batch(
    session: requests.Session,
    genome_ids: List[str],
    fields: Optional[List[str]] = None,
    retry_delay: float = 1.0,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch metadata for a batch of genome IDs from BV-BRC API.

    Args:
        genome_ids: List of genome IDs (e.g., ["562.56783", "562.99772"])
        fields: List of fields to retrieve (default: genome_id, collection_date)
        retry_delay: Delay between retries in seconds
        max_retries: Maximum number of retry attempts

    Returns:
        DataFrame with genome_id and requested fields
    """
    if fields is None:
        fields = [
            "genome_id",
            "collection_date",
            "collection_year",
            "isolation_country",
            "host_name",
        ]

    url = build_query_url(genome_ids, fields)

    for attempt in range(max_retries):
        try:
            response = session.get(url, timeout=60)
            response.raise_for_status()

            data = response.json()
            if not data:
                log.warning(f"No data returned for batch of {len(genome_ids)} genomes")
                return pd.DataFrame(columns=fields)

            df = pd.DataFrame(data)
            return df

        except requests.exceptions.RequestException as e:
            log.warning(f"Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))  # Exponential backoff
            else:
                log.error(f"Failed to fetch batch after {max_retries} attempts")
                return pd.DataFrame(columns=fields)

    return pd.DataFrame(columns=fields)


def fetch_all_collection_dates(
    isolates: pd.DataFrame,
    batch_size: int = 250,
    retry_delay: float = 1.0,
) -> pd.DataFrame:
    """Fetch collection dates for all isolates in the dataset.

    Args:
        isolates: DataFrame with isolate_id column (genome IDs)
        batch_size: Number of genomes to fetch per API call
        retry_delay: Delay between batches in seconds

    Returns:
        DataFrame with isolate_id, collection_date, and other metadata
    """
    genome_ids = [
        value for value in isolates["isolate_id"].map(normalize_identifier).tolist()
        if pd.notna(value)
    ]
    n_genomes = len(genome_ids)
    if n_genomes == 0:
        log.warning("No target genomes provided for BV-BRC metadata fetch")
        return pd.DataFrame(columns=["genome_id", "collection_date", "collection_year"])

    log.info(f"Fetching collection dates for {n_genomes:,} genomes from BV-BRC API")
    log.info(f"Batch size: {batch_size}, estimated batches: {n_genomes // batch_size + 1}")

    all_metadata = []

    with requests.Session() as session:
        for i in tqdm(range(0, n_genomes, batch_size), desc="Fetching batches"):
            batch_ids = genome_ids[i:i + batch_size]

            batch_df = fetch_genome_metadata_batch(
                session=session,
                genome_ids=batch_ids,
                retry_delay=retry_delay,
            )

            if not batch_df.empty:
                all_metadata.append(batch_df)

            if i + batch_size < n_genomes and retry_delay > 0:
                time.sleep(retry_delay)

    if not all_metadata:
        log.error("No metadata fetched from API!")
        return pd.DataFrame(columns=["genome_id", "collection_date", "collection_year"])

    metadata_df = pd.concat(all_metadata, ignore_index=True)
    metadata_df["genome_id"] = metadata_df["genome_id"].map(normalize_identifier)
    metadata_df = metadata_df.drop_duplicates("genome_id").reset_index(drop=True)

    normalized = metadata_df.apply(
        lambda row: normalize_collection_fields(
            row.get("collection_date"),
            row.get("collection_year"),
        ),
        axis=1,
    )
    metadata_df["collection_date"] = normalized.map(lambda item: item[0])
    metadata_df["collection_date_source"] = normalized.map(lambda item: item[1])
    metadata_df["collection_year"] = pd.to_numeric(
        metadata_df.get("collection_year"),
        errors="coerce",
    ).astype("Int64")

    if "isolation_country" in metadata_df.columns and "country" not in metadata_df.columns:
        metadata_df = metadata_df.rename(columns={"isolation_country": "country"})

    log.info(
        "Fetched metadata for %d/%d genomes (%.1f%%)",
        len(metadata_df),
        n_genomes,
        len(metadata_df) / n_genomes * 100,
    )

    return metadata_df


def main():
    parser = argparse.ArgumentParser(
        description="Fetch real collection dates from BV-BRC API"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/archive/bvbrc/raw/isolates.csv"),
        help="Input isolates CSV file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/archive/bvbrc/raw/isolates_with_dates.csv"),
        help="Output isolates CSV with collection dates",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=250,
        help="Number of genomes to fetch per API call (default: 250)",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=0.2,
        help="Delay between batches/retries in seconds (default: 0.2)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite input file instead of creating new output file",
    )
    parser.add_argument(
        "--source-filter",
        default=None,
        help="Optional source_dataset filter when input contains multiple datasets",
    )
    args = parser.parse_args()

    log.info(f"Loading isolates from {args.input}")
    isolates = pd.read_csv(args.input, low_memory=False)
    log.info(f"Loaded {len(isolates):,} isolates")

    if "isolate_id" not in isolates.columns:
        log.error("Input file must have 'isolate_id' column!")
        return

    isolates = isolates.copy()
    isolates["isolate_id"] = isolates["isolate_id"].map(normalize_identifier)

    target_mask = pd.Series(True, index=isolates.index)
    if args.source_filter:
        if "source_dataset" not in isolates.columns:
            raise ValueError("--source-filter requires a 'source_dataset' column in the input file")
        target_mask = isolates["source_dataset"].astype(str).eq(args.source_filter)
        log.info("Applying source filter '%s': %d target isolates", args.source_filter, int(target_mask.sum()))

    target_isolates = isolates.loc[target_mask, ["isolate_id"]].dropna().drop_duplicates()

    metadata = fetch_all_collection_dates(
        isolates=target_isolates,
        batch_size=args.batch_size,
        retry_delay=args.retry_delay,
    )

    metadata = metadata.rename(columns={"genome_id": "isolate_id"})
    merge_cols = [
        "isolate_id",
        "collection_date",
        "collection_year",
        "collection_date_source",
        "country",
        "host_name",
    ]
    metadata = metadata[[col for col in merge_cols if col in metadata.columns]]

    target_with_metadata = target_isolates.merge(
        metadata,
        on="isolate_id",
        how="left",
    )

    for col in ["collection_date", "collection_year", "collection_date_source", "country", "host_name"]:
        if col not in isolates.columns:
            isolates[col] = pd.NA
    isolates["collection_year"] = pd.to_numeric(
        isolates["collection_year"],
        errors="coerce",
    ).astype("Int64")

    target_updates = target_with_metadata.set_index("isolate_id")
    target_index = isolates.index[target_mask]
    isolates.loc[target_index, "collection_date"] = isolates.loc[target_index, "isolate_id"].map(
        target_updates["collection_date"]
    )
    isolates.loc[target_index, "collection_year"] = (
        isolates.loc[target_index, "isolate_id"]
        .map(target_updates["collection_year"])
        .astype("Int64")
    )
    isolates.loc[target_index, "collection_date_source"] = isolates.loc[target_index, "isolate_id"].map(
        target_updates["collection_date_source"]
    )
    if "country" in target_updates.columns:
        isolates.loc[target_index, "country"] = isolates.loc[target_index, "isolate_id"].map(
            target_updates["country"]
        ).combine_first(isolates.loc[target_index, "country"])
    if "host_name" in target_updates.columns:
        isolates.loc[target_index, "host_name"] = isolates.loc[target_index, "isolate_id"].map(
            target_updates["host_name"]
        ).combine_first(isolates.loc[target_index, "host_name"])

    n_with_date = isolates.loc[target_mask, "collection_date"].notna().sum()
    coverage = n_with_date / len(target_isolates) * 100 if len(target_isolates) else 0.0

    log.info(f"\nCollection date coverage:")
    log.info(f"  - Isolates with collection_date: {n_with_date:,}/{len(target_isolates):,} ({coverage:.1f}%)")

    if n_with_date > 0:
        dates_parsed = pd.to_datetime(
            isolates.loc[target_mask, "collection_date"],
            errors="coerce",
        )
        valid_dates = dates_parsed.notna().sum()

        if valid_dates > 0:
            date_min = dates_parsed.min()
            date_max = dates_parsed.max()
            log.info(f"  - Date range: {date_min.date()} to {date_max.date()}")

            year_counts = dates_parsed.dt.year.value_counts().sort_index()
            log.info(f"\nDate distribution by year:")
            for year, count in year_counts.items():
                log.info(f"    {year}: {count:,} isolates")
        else:
            log.warning("  - No valid dates found (all NaT after parsing)")
    else:
        log.warning("No collection dates found in API response!")

    output_path = args.input if args.overwrite else args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    isolates.to_csv(output_path, index=False)

    log.info(f"\nSaved isolates with collection dates to {output_path}")
    log.info(f"  - Columns: {list(isolates.columns)}")
    log.info(f"  - Total isolates: {len(isolates):,}")

    if n_with_date == 0:
        log.warning("\nWARNING: No collection dates were found!")
        log.warning("Possible reasons:")
        log.warning("  1. BV-BRC genomes may not have collection_date metadata")
        log.warning("  2. API endpoint or query format may have changed")
        log.warning("  3. Network issues or rate limiting")


if __name__ == "__main__":
    main()
