"""Merge manually downloaded NCBI AST Browser exports.

This script handles a mix of `.csv` and `.tsv` exports and is intentionally
forgiving of malformed CSV rows produced by browser downloads. It can also
filter to a canonical species allowlist so downstream processing stays focused
on the target AMR organisms.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


TARGET_SPECIES = [
    "Escherichia coli",
    "Klebsiella pneumoniae",
    "Staphylococcus aureus",
    "Pseudomonas aeruginosa",
    "Acinetobacter baumannii",
    "Enterococcus faecium",
    "Enterococcus faecalis",
    "Streptococcus pneumoniae",
    "Neisseria gonorrhoeae",
    "Haemophilus influenzae",
]


KEY_COLUMNS = [
    "#BioSample",
    "Isolate",
    "Scientific name",
    "Antibiotic",
    "Resistance phenotype",
    "Measurement sign",
    "MIC (mg/L)",
]


def read_export(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".tsv":
        df = pd.read_csv(path, sep="\t", low_memory=False)
    else:
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception:
            # Some browser CSV exports contain a small number of malformed lines.
            # Use the Python engine and skip only those bad records.
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
    df["__source_file"] = path.name
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge manual NCBI AST exports")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Paths to NCBI AST export files (.csv/.tsv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Merged output CSV path",
    )
    parser.add_argument(
        "--species",
        nargs="*",
        default=TARGET_SPECIES,
        help="Exact species names to keep. Default: canonical target list.",
    )
    parser.add_argument(
        "--keep-all-species",
        action="store_true",
        help="Disable species filtering and keep every species present in the exports.",
    )
    args = parser.parse_args()

    frames: list[pd.DataFrame] = []
    for input_path in args.inputs:
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Input export not found: {path}")
        df = read_export(path)
        frames.append(df)
        log.info("Loaded %s: %d rows, %d columns", path.name, len(df), len(df.columns))

    merged = pd.concat(frames, ignore_index=True, sort=False)
    log.info("Concatenated rows: %d", len(merged))

    present_keys = [col for col in KEY_COLUMNS if col in merged.columns]
    merged = merged.drop_duplicates(subset=present_keys).reset_index(drop=True)
    log.info("After de-duplication on key columns: %d rows", len(merged))

    if not args.keep_all_species:
        if "Scientific name" not in merged.columns:
            raise ValueError("Merged exports do not contain 'Scientific name'")
        before = len(merged)
        merged = merged[merged["Scientific name"].isin(args.species)].copy()
        log.info("After species filter: %d -> %d rows", before, len(merged))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)

    if "Scientific name" in merged.columns:
        species_counts = merged["Scientific name"].value_counts().to_dict()
    else:
        species_counts = {}
    if "Resistance phenotype" in merged.columns:
        phenotype_counts = merged["Resistance phenotype"].value_counts(dropna=False).to_dict()
    else:
        phenotype_counts = {}

    log.info("Saved merged export to %s", args.output)
    log.info("Unique BioSamples: %d", merged["#BioSample"].nunique() if "#BioSample" in merged.columns else -1)
    log.info("Unique isolates: %d", merged["Isolate"].nunique() if "Isolate" in merged.columns else -1)
    log.info("Species counts: %s", species_counts)
    log.info("Phenotype counts: %s", phenotype_counts)


if __name__ == "__main__":
    main()
