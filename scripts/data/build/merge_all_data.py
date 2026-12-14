"""Merge BV-BRC, Arcadia, and NCBI AST data into a unified dataset.

Usage:
    python scripts/merge_all_data.py [--output-dir data/merged/raw]
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amrood.data.ncbi_ast import (
    _make_drug_id,
    load_raw_tables,
    merge_raw_tables,
    save_raw_tables,
)
from amrood.utils.io import load_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("merge_all_data")

# Default data directories (relative to PROJECT_ROOT)
BVBRC_DIR = PROJECT_ROOT / "data" / "archive" / "bvbrc" / "raw"
ARCADIA_DIR = PROJECT_ROOT / "data" / "archive" / "arcadia_ecoli" / "processed"
NCBI_DIR = PROJECT_ROOT / "data" / "archive" / "ncbi_ast"
NCBI_BROWSER_DIR = PROJECT_ROOT / "data" / "archive" / "ncbi_browser_raw"
EBI_DIR = PROJECT_ROOT / "data" / "archive" / "ebi_amr_portal" / "raw_all_species"
ARMD_DIR = PROJECT_ROOT / "data" / "archive" / "armd" / "raw"
BVBRC_EXP_DIR = PROJECT_ROOT / "data" / "archive" / "bvbrc_expansion" / "raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "merged" / "raw"


def ensure_date_columns(isolates: pd.DataFrame, default_source: str | None = None) -> pd.DataFrame:
    """Ensure merged isolates expose consistent temporal metadata columns."""
    isolates = isolates.copy()
    if "collection_date" not in isolates.columns:
        isolates["collection_date"] = pd.NA
    if "collection_year" not in isolates.columns:
        parsed = pd.to_datetime(isolates["collection_date"], errors="coerce")
        isolates["collection_year"] = parsed.dt.year
    if "collection_date_source" not in isolates.columns:
        isolates["collection_date_source"] = pd.NA
    if default_source is not None:
        mask = isolates["collection_date"].notna() & isolates["collection_date_source"].isna()
        isolates.loc[mask, "collection_date_source"] = default_source
    return isolates


def tag_drug_priority(drugs: pd.DataFrame | None, merge_priority: int, merge_source: str) -> pd.DataFrame | None:
    """Attach deterministic source-priority metadata for cross-source drug merges."""
    if drugs is None:
        return None
    tagged = drugs.copy()
    tagged["_merge_priority"] = merge_priority
    tagged["_merge_source"] = merge_source
    return tagged


def load_and_tag_bvbrc(bvbrc_dir: Path) -> dict:
    """Load BV-BRC tables and preserve fetched collection metadata."""
    log.info("Loading BV-BRC data from %s", bvbrc_dir)
    tables = load_raw_tables(bvbrc_dir)

    iso = tables["isolates"]
    if iso is None:
        raise FileNotFoundError(f"No isolates.csv in {bvbrc_dir}")
    if "source_dataset" not in iso.columns:
        iso["source_dataset"] = "bvbrc"
    if "country" not in iso.columns and "isolation_country" in iso.columns:
        iso["country"] = iso["isolation_country"]
    iso = ensure_date_columns(iso)
    tables["isolates"] = iso

    pairs = tables["pairs"]
    if pairs is not None and "source_dataset" not in pairs.columns:
        pairs["source_dataset"] = "bvbrc"
        tables["pairs"] = pairs
    tables["drugs"] = tag_drug_priority(tables.get("drugs"), merge_priority=0, merge_source="bvbrc")

    log.info(
        "  BV-BRC: %d isolates, %d drugs, %d pairs",
        len(iso),
        len(tables["drugs"]) if tables["drugs"] is not None else 0,
        len(pairs) if pairs is not None else 0,
    )
    return tables


def load_and_remap_arcadia(arcadia_dir: Path) -> dict:
    """Load Arcadia processed data and remap drug_0/drug_1 -> actual drug names."""
    log.info("Loading Arcadia data from %s", arcadia_dir)

    drugs = load_table(arcadia_dir / "drugs.csv")
    isolates = load_table(arcadia_dir / "isolates.csv")
    pairs = load_table(arcadia_dir / "pairs.csv")

    if "smiles" not in drugs.columns:
        raise ValueError(
            "Arcadia drugs must have 'smiles' column. Use processed/ directory."
        )

    # Build mapping: drug_0 -> ampicillin (normalized drug_id from drug_name)
    drug_id_remap = {}
    for _, row in drugs.iterrows():
        old_id = str(row["drug_id"])
        name = str(row["drug_name"])
        new_id = _make_drug_id(name)
        drug_id_remap[old_id] = new_id

    log.info("  Remapping %d Arcadia drug IDs (drug_N -> drug_name)", len(drug_id_remap))

    # Remap drugs table
    drugs["drug_id"] = drugs["drug_id"].astype(str).map(drug_id_remap)

    # Remap pairs table
    pairs["drug_id"] = pairs["drug_id"].astype(str).map(drug_id_remap)
    n_before = len(pairs)
    pairs = pairs.dropna(subset=["drug_id"]).copy()
    if len(pairs) < n_before:
        log.warning(
            "Dropped %d Arcadia pairs with unmapped drug_id", n_before - len(pairs)
        )

    # Tag source
    if "source_dataset" not in isolates.columns:
        isolates["source_dataset"] = "arcadia_ecoli_7000"
    isolates = ensure_date_columns(isolates, default_source="arcadia_collection_year")
    if "source_dataset" not in pairs.columns:
        pairs["source_dataset"] = "arcadia_ecoli_7000"

    # Arcadia has no genome features -> empty DataFrame with isolate_id
    genome_features = pd.DataFrame({"isolate_id": isolates["isolate_id"].unique()})

    log.info(
        "  Arcadia: %d isolates, %d drugs, %d pairs, dates: %s ~ %s",
        len(isolates),
        len(drugs),
        len(pairs),
        isolates["collection_date"].min() if "collection_date" in isolates.columns else "N/A",
        isolates["collection_date"].max() if "collection_date" in isolates.columns else "N/A",
    )

    return {
        "drugs": tag_drug_priority(
            drugs[["drug_id", "drug_name", "smiles"]].drop_duplicates("drug_id"),
            merge_priority=1,
            merge_source="arcadia_ecoli_7000",
        ),
        "isolates": isolates,
        "pairs": pairs,
        "genome_features": genome_features,
    }


def load_and_tag_ncbi(ncbi_dir: Path, *, merge_priority: int = 3, merge_source: str = "ncbi_ast") -> dict:
    """Load NCBI tables, handle missing genome_features and collection_date."""
    log.info("Loading NCBI data from %s", ncbi_dir)
    tables = load_raw_tables(ncbi_dir)

    iso = tables.get("isolates")
    if iso is not None:
        if "source_dataset" not in iso.columns:
            iso["source_dataset"] = "ncbi_ast"
        iso = ensure_date_columns(iso)
        tables["isolates"] = iso

    pairs = tables.get("pairs")
    if pairs is not None and "source_dataset" not in pairs.columns:
        pairs["source_dataset"] = "ncbi_ast"
        tables["pairs"] = pairs
    tables["drugs"] = tag_drug_priority(tables.get("drugs"), merge_priority=merge_priority, merge_source=merge_source)

    # If no genome_features file, create empty DataFrame like Arcadia
    if tables.get("genome_features") is None and iso is not None:
        tables["genome_features"] = pd.DataFrame(
            {"isolate_id": iso["isolate_id"].unique()}
        )

    log.info(
        "  NCBI: %d isolates, %d drugs, %d pairs",
        len(iso) if iso is not None else 0,
        len(tables["drugs"]) if tables.get("drugs") is not None else 0,
        len(pairs) if pairs is not None else 0,
    )
    return tables


def load_and_tag_armd(armd_dir: Path) -> dict:
    """Load ARMD (Stanford) raw tables."""
    log.info("Loading ARMD data from %s", armd_dir)
    tables = load_raw_tables(armd_dir)

    iso = tables.get("isolates")
    if iso is None:
        raise FileNotFoundError(f"No isolates.csv in {armd_dir}")
    if "source_dataset" not in iso.columns:
        iso["source_dataset"] = "armd_stanford"
    iso = ensure_date_columns(iso, default_source="armd_jittered_order_time")
    tables["isolates"] = iso

    pairs = tables.get("pairs")
    if pairs is not None and "source_dataset" not in pairs.columns:
        pairs["source_dataset"] = "armd_stanford"
        tables["pairs"] = pairs
    tables["drugs"] = tag_drug_priority(tables.get("drugs"), merge_priority=5, merge_source="armd_stanford")

    if tables.get("genome_features") is None:
        tables["genome_features"] = pd.DataFrame({"isolate_id": iso["isolate_id"].unique()})

    log.info(
        "  ARMD: %d isolates, %d drugs, %d pairs",
        len(iso),
        len(tables["drugs"]) if tables.get("drugs") is not None else 0,
        len(pairs) if pairs is not None else 0,
    )
    return tables


def load_and_tag_bvbrc_expansion(bvbrc_exp_dir: Path) -> dict:
    """Load BV-BRC expansion species raw tables (with genome features)."""
    log.info("Loading BV-BRC expansion data from %s", bvbrc_exp_dir)
    tables = load_raw_tables(bvbrc_exp_dir)

    iso = tables.get("isolates")
    if iso is None:
        raise FileNotFoundError(f"No isolates.csv in {bvbrc_exp_dir}")
    if "source_dataset" not in iso.columns:
        iso["source_dataset"] = "bvbrc_expansion"
    iso = ensure_date_columns(iso)
    tables["isolates"] = iso

    pairs = tables.get("pairs")
    if pairs is not None and "source_dataset" not in pairs.columns:
        pairs["source_dataset"] = "bvbrc_expansion"
        tables["pairs"] = pairs
    tables["drugs"] = tag_drug_priority(tables.get("drugs"), merge_priority=0, merge_source="bvbrc_expansion")

    log.info(
        "  BV-BRC expansion: %d isolates, %d drugs, %d pairs",
        len(iso),
        len(tables["drugs"]) if tables.get("drugs") is not None else 0,
        len(pairs) if pairs is not None else 0,
    )
    return tables


def load_and_tag_ebi(ebi_dir: Path) -> dict:
    """Load EBI AMR Portal raw tables, if present."""
    log.info("Loading EBI AMR Portal data from %s", ebi_dir)
    tables = load_raw_tables(ebi_dir)

    iso = tables.get("isolates")
    if iso is None:
        raise FileNotFoundError(f"No isolates.csv in {ebi_dir}")
    if "source_dataset" not in iso.columns:
        iso["source_dataset"] = "ebi_amr_portal"
    iso = ensure_date_columns(iso, default_source="ebi_amr_portal_collection_year")
    tables["isolates"] = iso

    pairs = tables.get("pairs")
    if pairs is not None and "source_dataset" not in pairs.columns:
        pairs["source_dataset"] = "ebi_amr_portal"
        tables["pairs"] = pairs
    tables["drugs"] = tag_drug_priority(tables.get("drugs"), merge_priority=2, merge_source="ebi_amr_portal")

    if tables.get("genome_features") is None:
        tables["genome_features"] = pd.DataFrame({"isolate_id": iso["isolate_id"].unique()})

    log.info(
        "  EBI: %d isolates, %d drugs, %d pairs",
        len(iso),
        len(tables["drugs"]) if tables.get("drugs") is not None else 0,
        len(pairs) if pairs is not None else 0,
    )
    return tables


def main():
    parser = argparse.ArgumentParser(description="Merge BV-BRC + Arcadia + NCBI data")
    parser.add_argument(
        "--bvbrc-dir", type=Path, default=BVBRC_DIR, help="BV-BRC raw data directory"
    )
    parser.add_argument(
        "--arcadia-dir", type=Path, default=ARCADIA_DIR, help="Arcadia processed directory"
    )
    parser.add_argument(
        "--ncbi-dir", type=Path, default=NCBI_DIR, help="NCBI ready raw directory"
    )
    parser.add_argument(
        "--ncbi-browser-dir",
        type=Path,
        default=NCBI_BROWSER_DIR,
        help="Optional NCBI AST Browser raw directory with real collection dates",
    )
    parser.add_argument(
        "--ebi-dir", type=Path, default=EBI_DIR, help="EBI AMR Portal raw directory"
    )
    parser.add_argument(
        "--armd-dir", type=Path, default=ARMD_DIR, help="ARMD (Stanford) raw directory"
    )
    parser.add_argument(
        "--bvbrc-exp-dir", type=Path, default=BVBRC_EXP_DIR,
        help="BV-BRC expansion species raw directory",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Output directory"
    )
    args = parser.parse_args()

    # Load all sources
    bvbrc = load_and_tag_bvbrc(args.bvbrc_dir)
    arcadia = load_and_remap_arcadia(args.arcadia_dir)
    ncbi = load_and_tag_ncbi(args.ncbi_dir, merge_priority=3, merge_source="ncbi_ast")
    ncbi_browser = (
        load_and_tag_ncbi(args.ncbi_browser_dir, merge_priority=4, merge_source="ncbi_ast_browser")
        if args.ncbi_browser_dir.exists()
        else None
    )
    ebi = load_and_tag_ebi(args.ebi_dir) if args.ebi_dir.exists() else None
    armd = load_and_tag_armd(args.armd_dir) if args.armd_dir.exists() else None
    bvbrc_exp = (
        load_and_tag_bvbrc_expansion(args.bvbrc_exp_dir)
        if args.bvbrc_exp_dir.exists()
        else None
    )

    # Merge step 1: BV-BRC + Arcadia
    log.info("Merging BV-BRC + Arcadia...")
    merged_1 = merge_raw_tables(bvbrc, arcadia)

    # Merge step 2: + NCBI
    log.info("Merging + NCBI...")
    merged_final = merge_raw_tables(merged_1, ncbi)

    if ncbi_browser is not None:
        log.info("Merging + NCBI AST Browser dated subset...")
        merged_final = merge_raw_tables(merged_final, ncbi_browser)

    # Merge step 3: + EBI AMR Portal (optional)
    if ebi is not None:
        log.info("Merging + EBI AMR Portal...")
        merged_final = merge_raw_tables(merged_final, ebi)

    # Merge step 4: + ARMD (optional)
    if armd is not None:
        log.info("Merging + ARMD (Stanford)...")
        merged_final = merge_raw_tables(merged_final, armd)

    # Merge step 5: + BV-BRC expansion species (optional)
    if bvbrc_exp is not None:
        log.info("Merging + BV-BRC expansion species...")
        merged_final = merge_raw_tables(merged_final, bvbrc_exp)

    # Save
    log.info("Saving merged data to %s", args.output_dir)
    save_raw_tables(merged_final, args.output_dir)

    # Summary
    log.info("=" * 60)
    log.info("MERGE COMPLETE")
    for name in ("drugs", "isolates", "pairs", "genome_features"):
        df = merged_final.get(name)
        if df is not None:
            log.info("  %s: %d rows, %d cols", name, len(df), len(df.columns))
        else:
            log.info("  %s: None", name)

    iso = merged_final["isolates"]
    if iso is not None:
        if "collection_date" in iso.columns:
            n_with_date = iso["collection_date"].notna().sum()
            log.info(
                "  Isolates with collection_date: %d / %d (%.1f%%)",
                n_with_date,
                len(iso),
                n_with_date / len(iso) * 100,
            )
        if "source_dataset" in iso.columns:
            log.info("  Source distribution:")
            for src, cnt in iso["source_dataset"].value_counts().items():
                log.info("    %s: %d isolates", src, cnt)
        if {"source_dataset", "collection_date"}.issubset(iso.columns):
            log.info("  Dated isolate distribution:")
            dated_counts = (
                iso.assign(_has_date=iso["collection_date"].notna())
                .groupby("source_dataset")["_has_date"]
                .sum()
            )
            for src, cnt in dated_counts.items():
                log.info("    %s: %d dated isolates", src, cnt)
        if "species" in iso.columns:
            log.info("  Species: %d unique", iso["species"].nunique())


if __name__ == "__main__":
    main()
