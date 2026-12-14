"""Build a lookup-aware drug reference from base, EBI, and NCBI candidates."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amrood.data.drug_reference import build_expanded_drug_reference
from amrood.utils.io import ensure_dir, load_table, save_table


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def collect_ebi_candidates(
    parquet_path: Path,
    *,
    allowed_species: set[str],
) -> list[str]:
    df = pd.read_parquet(
        parquet_path,
        columns=["species", "antibiotic_name", "resistance_phenotype", "collection_year"],
    )
    filtered = df[
        df["species"].isin(allowed_species)
        & df["resistance_phenotype"].isin(["susceptible", "resistant"])
        & df["collection_year"].notna()
    ].copy()
    return filtered["antibiotic_name"].dropna().astype(str).tolist()


def collect_ncbi_candidates(csv_path: Path) -> list[str]:
    df = pd.read_csv(
        csv_path,
        usecols=["Antibiotic", "Resistance phenotype"],
        low_memory=False,
    )
    filtered = df[df["Resistance phenotype"].isin(["susceptible", "resistant", "Susceptible", "Resistant"])].copy()
    return filtered["Antibiotic"].dropna().astype(str).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an expanded drug reference for AMR imports")
    parser.add_argument(
        "--base-reference",
        type=Path,
        default=Path("data/merged/raw/drugs.csv"),
        help="Base drugs CSV with at least drug_id, drug_name, smiles",
    )
    parser.add_argument(
        "--species-reference",
        type=Path,
        default=Path("data/merged/raw/isolates.csv"),
        help="CSV used to define the allowed species set for EBI candidates",
    )
    parser.add_argument(
        "--ebi-parquet",
        type=Path,
        default=Path("data/archive/ebi_amr_portal/source/phenotype_2025-12.parquet"),
        help="Optional EBI phenotype parquet used to mine additional drug names",
    )
    parser.add_argument(
        "--ncbi-ast",
        type=Path,
        default=Path("data/archive/ncbi_ast_all.csv"),
        help="Optional NCBI AST Browser CSV used to mine additional drug names",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/archive/drug_reference/expanded_drugs.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--baseline-output",
        type=Path,
        default=Path("data/archive/drug_reference/baseline_drugs.csv"),
        help="Snapshot path for the pre-expansion base reference",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=Path("data/archive/drug_reference/expanded_drugs_summary.json"),
        help="Summary JSON path",
    )
    parser.add_argument(
        "--request-pause",
        type=float,
        default=0.15,
        help="Pause between PubChem lookup attempts (seconds)",
    )
    args = parser.parse_args()

    base_reference = load_table(args.base_reference)
    species_ref = load_table(args.species_reference)
    allowed_species = set(species_ref["species"].dropna().astype(str))

    candidates: list[str] = []
    if args.ebi_parquet.exists():
        ebi_candidates = collect_ebi_candidates(args.ebi_parquet, allowed_species=allowed_species)
        log.info("Collected %d EBI candidate names from %s", len(set(ebi_candidates)), args.ebi_parquet)
        candidates.extend(ebi_candidates)
    else:
        log.info("Skipping missing EBI parquet: %s", args.ebi_parquet)

    if args.ncbi_ast.exists():
        ncbi_candidates = collect_ncbi_candidates(args.ncbi_ast)
        log.info("Collected %d NCBI candidate names from %s", len(set(ncbi_candidates)), args.ncbi_ast)
        candidates.extend(ncbi_candidates)
    else:
        log.info("Skipping missing NCBI AST file: %s", args.ncbi_ast)

    expanded_ref, summary = build_expanded_drug_reference(
        base_reference,
        candidates,
        request_pause=args.request_pause,
    )

    ensure_dir(args.output.parent)
    ensure_dir(args.baseline_output.parent)
    ensure_dir(args.summary_path.parent)
    save_table(base_reference, args.baseline_output)
    save_table(expanded_ref, args.output)

    full_summary = {
        "base_reference": str(args.base_reference),
        "baseline_output": str(args.baseline_output),
        "species_reference": str(args.species_reference),
        "ebi_parquet": str(args.ebi_parquet),
        "ncbi_ast": str(args.ncbi_ast),
        **summary,
    }
    args.summary_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    log.info(
        "Saved expanded reference to %s: %d lookup rows / %d canonical drugs",
        args.output,
        len(expanded_ref),
        expanded_ref["drug_id"].nunique(),
    )
    if summary["added_canonical_drugs"]:
        log.info("Added canonical drugs: %s", ", ".join(summary["added_canonical_drugs"]))
    if summary["excluded_lookup_names"]:
        log.info("Excluded lookup names: %s", ", ".join(summary["excluded_lookup_names"]))
    if summary["unresolved_lookup_names"]:
        log.warning("Unresolved lookup names: %s", ", ".join(summary["unresolved_lookup_names"]))


if __name__ == "__main__":
    main()
