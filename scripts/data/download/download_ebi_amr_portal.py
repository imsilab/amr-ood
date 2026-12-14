"""Download and convert an EBI AMR Portal release into raw tables.

Default behavior targets the current benchmark space:
- keep only species already present in the merged dataset,
- keep only antibiotics with existing SMILES mappings,
- keep only real `collection_year` values,
- keep only binary phenotypes (`susceptible` / `resistant`),
- exclude source rows that already flow from PATRIC / NCBI / NDARO.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import sys

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amrood.data.ebi_amr_portal import (
    build_ebi_genome_feature_matrix,
    filter_release_table,
    import_ebi_amr_portal,
)
from amrood.utils.io import ensure_dir, load_table, save_table


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def default_release_url(release: str) -> str:
    return f"https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/{release}/phenotype.parquet"


def default_genotype_url(release: str) -> str:
    return f"https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/{release}/genotype.parquet"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare an EBI AMR Portal phenotype subset")
    parser.add_argument("--release", default="2025-12", help="EBI AMR Portal release tag (default: 2025-12)")
    parser.add_argument("--url", default=None, help="Optional explicit phenotype.parquet URL")
    parser.add_argument("--genotype-url", default=None, help="Optional explicit genotype.parquet URL")
    parser.add_argument(
        "--species-reference",
        type=Path,
        default=Path("data/merged/raw/isolates.csv"),
        help="CSV used to define the allowed species set",
    )
    parser.add_argument(
        "--drug-reference",
        type=Path,
        default=Path("data/merged/raw/drugs.csv"),
        help="CSV with (drug_name, smiles) used for antibiotic filtering",
    )
    parser.add_argument(
        "--baseline-drug-reference",
        type=Path,
        default=Path("data/archive/drug_reference/baseline_drugs.csv"),
        help="Baseline CSV used to decide which excluded-provenance drugs are genuinely novel",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/archive/ebi_amr_portal/raw"),
        help="Output raw-table directory",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/archive/ebi_amr_portal/source"),
        help="Directory for cached release artifacts",
    )
    parser.add_argument(
        "--exclude-database-regex",
        default=r"PATRIC|NCBI_antibiogram|NDARO",
        help="Regex of source databases to exclude from the imported subset",
    )
    parser.add_argument(
        "--all-species",
        action="store_true",
        help="Ignore --species-reference and import all species that pass the phenotype filters",
    )
    parser.add_argument(
        "--min-isolates-per-species",
        type=int,
        default=0,
        help="Drop species with fewer than this many unique phenotype isolates after filtering",
    )
    parser.add_argument(
        "--include-genotype-features",
        action="store_true",
        help="Download genotype.parquet and build binary AMR-gene features for imported isolates",
    )
    parser.add_argument(
        "--cache-parquet",
        action="store_true",
        help="Also save the downloaded phenotype and genotype parquet files locally",
    )
    args = parser.parse_args()

    url = args.url or default_release_url(args.release)
    log.info("Loading EBI AMR Portal phenotype release from %s", url)

    drug_ref = load_table(args.drug_reference)
    baseline_drug_ref = load_table(args.baseline_drug_reference) if args.baseline_drug_reference.exists() else drug_ref
    if args.all_species:
        allowed_species = None
        log.info("Allowed species: all phenotype species that pass the filters")
    else:
        species_ref = load_table(args.species_reference)
        allowed_species = sorted(species_ref["species"].dropna().astype(str).unique())
        log.info("Allowed species from %s: %d", args.species_reference, len(allowed_species))

    phenotype = pd.read_parquet(url)
    log.info("Loaded phenotype release: %d rows, %d cols", len(phenotype), len(phenotype.columns))

    if args.cache_parquet:
        ensure_dir(args.cache_dir)
        cache_path = args.cache_dir / f"phenotype_{args.release}.parquet"
        phenotype.to_parquet(cache_path, index=False)
        log.info("Cached release parquet at %s", cache_path)

    if args.min_isolates_per_species > 0:
        preview = filter_release_table(
            phenotype,
            allowed_species=allowed_species,
            drug_reference=drug_ref,
            baseline_drug_reference=baseline_drug_ref,
            exclude_database_regex=args.exclude_database_regex,
        )
        species_support = (
            preview.groupby("species")["_source_id"]
            .nunique()
            .sort_values(ascending=False)
        )
        supported_species = set(
            species_support[species_support >= args.min_isolates_per_species].index.astype(str)
        )
        if allowed_species is None:
            allowed_species = sorted(supported_species)
        else:
            allowed_species = sorted(set(allowed_species) & supported_species)
        log.info(
            "Species retained after min-isolates filter (%d): %d",
            args.min_isolates_per_species,
            len(allowed_species),
        )

    tables = import_ebi_amr_portal(
        phenotype,
        drug_reference=drug_ref,
        allowed_species=allowed_species,
        baseline_drug_reference=baseline_drug_ref,
        exclude_database_regex=args.exclude_database_regex,
    )

    if args.include_genotype_features:
        genotype_url = args.genotype_url or default_genotype_url(args.release)
        log.info("Loading EBI AMR Portal genotype release from %s", genotype_url)
        genotype = pd.read_parquet(
            genotype_url,
            columns=["BioSample_ID", "assembly_ID", "gene_symbol", "amr_element_symbol"],
        )
        if args.cache_parquet:
            ensure_dir(args.cache_dir)
            genotype_cache_path = args.cache_dir / f"genotype_{args.release}.parquet"
            genotype.to_parquet(genotype_cache_path, index=False)
            log.info("Cached genotype parquet at %s", genotype_cache_path)
        tables["genome_features"] = build_ebi_genome_feature_matrix(
            genotype,
            isolate_ids=tables["isolates"]["isolate_id"].astype(str).tolist(),
        )
        log.info(
            "Built genotype feature matrix: %d isolates, %d features",
            len(tables["genome_features"]),
            max(len(tables["genome_features"].columns) - 1, 0),
        )

    output_dir = ensure_dir(args.output_dir)
    save_table(tables["drugs"], output_dir / "drugs.csv")
    save_table(tables["isolates"], output_dir / "isolates.csv")
    save_table(tables["pairs"], output_dir / "pairs.csv")
    save_table(tables["genome_features"], output_dir / "genome_features.csv")

    summary = {
        "release": args.release,
        "url": url,
        "exclude_database_regex": args.exclude_database_regex,
        "baseline_drug_reference": str(args.baseline_drug_reference),
        "rows_loaded": int(len(phenotype)),
        "drugs": int(len(tables["drugs"])),
        "isolates": int(len(tables["isolates"])),
        "pairs": int(len(tables["pairs"])),
        "genome_feature_isolates": int(len(tables["genome_features"])),
        "genome_feature_columns": int(max(len(tables["genome_features"].columns) - 1, 0)),
        "collection_year_min": int(tables["isolates"]["collection_year"].dropna().min()),
        "collection_year_max": int(tables["isolates"]["collection_year"].dropna().max()),
        "species_counts": tables["isolates"]["species"].value_counts().to_dict(),
        "source_database_counts": tables["pairs"]["source_database"].value_counts().head(20).to_dict(),
    }
    summary_path = output_dir.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Wrote summary to %s", summary_path)


if __name__ == "__main__":
    main()
