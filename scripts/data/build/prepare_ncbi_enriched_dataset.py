"""Convert enriched NCBI AST assets into project raw tables.

Inputs:
- data/ncbi_enriched/ast_binary_subset.csv
- data/ncbi_enriched/drugs_enriched.csv
- data/ncbi_enriched/genomes_enriched.csv
- data/ncbi_enriched/genomes/*.fna.gz

Outputs:
- drugs.csv
- isolates.csv
- pairs.csv
- genome_features.csv
- preparation log

Genome features are intentionally lightweight but usable:
- assembly metadata: sequence length, contig count, GC fraction, N fraction
- normalized 3-mer frequencies over A/C/G/T (64 features)

For isolates without a downloaded assembly, genome feature values are zero-filled.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
from itertools import product
from pathlib import Path

import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


BASES = "ACGT"
KMER3 = ["".join(chars) for chars in product(BASES, repeat=3)]


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def make_drug_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", normalize_name(name)).strip("_")


def parse_numeric_date(text: str) -> str:
    if pd.isna(text):
        return pd.NA
    text = str(text).strip()
    if not text:
        return pd.NA
    if re.fullmatch(r"\d{4}$", text):
        return f"{text}-01-01"
    if re.fullmatch(r"\d{4}-\d{2}$", text):
        return f"{text}-01"
    return text


def load_fasta_sequence(path: Path) -> str:
    parts: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                continue
            parts.append(line.strip().upper())
    return "".join(parts)


def count_kmers(seq: str, k: int = 3) -> dict[str, float]:
    counts = {kmer: 0 for kmer in KMER3}
    total = 0
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        if set(kmer) <= set(BASES):
            counts[kmer] += 1
            total += 1
    if total == 0:
        return {f"kmer3_{kmer}": 0.0 for kmer in KMER3}
    return {f"kmer3_{kmer}": counts[kmer] / total for kmer in KMER3}


def build_genome_features(genomes_df: pd.DataFrame, enriched_dir: Path) -> pd.DataFrame:
    feature_rows: list[dict] = []
    for row in genomes_df.to_dict("records"):
        isolate_id = row["isolate_id"]
        fasta_rel = row.get("genome_fasta_path")
        features = {
            "isolate_id": isolate_id,
            "assembly_present": 0.0,
            "assembly_length": 0.0,
            "assembly_num_contigs": 0.0,
            "assembly_gc_fraction": 0.0,
            "assembly_n_fraction": 0.0,
        }
        features.update({f"kmer3_{kmer}": 0.0 for kmer in KMER3})

        if pd.notna(fasta_rel):
            fasta_path = enriched_dir / str(fasta_rel)
            if fasta_path.exists():
                seq = load_fasta_sequence(fasta_path)
                if seq:
                    seq_len = len(seq)
                    gc = seq.count("G") + seq.count("C")
                    n_count = seq.count("N")
                    contigs = 0
                    with gzip.open(fasta_path, "rt", encoding="utf-8") as fh:
                        for line in fh:
                            if line.startswith(">"):
                                contigs += 1
                    features.update(
                        {
                            "assembly_present": 1.0,
                            "assembly_length": float(seq_len),
                            "assembly_num_contigs": float(contigs),
                            "assembly_gc_fraction": float(gc / seq_len) if seq_len else 0.0,
                            "assembly_n_fraction": float(n_count / seq_len) if seq_len else 0.0,
                        }
                    )
                    features.update(count_kmers(seq, k=3))

        feature_rows.append(features)

    return pd.DataFrame(feature_rows).sort_values("isolate_id").reset_index(drop=True)


def write_log(
    log_path: Path,
    drugs: pd.DataFrame,
    isolates: pd.DataFrame,
    pairs: pd.DataFrame,
    genome_features: pd.DataFrame,
    missing_assemblies: list[str],
    output_dir: Path,
) -> None:
    n_feat = len(genome_features.columns) - 1
    lines = [
        "# NCBI Enriched Dataset Preparation Log",
        "",
        "## Outputs",
        f"- `{(output_dir / 'drugs.csv').as_posix()}`",
        f"- `{(output_dir / 'isolates.csv').as_posix()}`",
        f"- `{(output_dir / 'pairs.csv').as_posix()}`",
        f"- `{(output_dir / 'genome_features.csv').as_posix()}`",
        "",
        "## Summary",
        f"- Drugs: `{len(drugs)}`",
        f"- Isolates: `{len(isolates)}`",
        f"- Pairs: `{len(pairs)}`",
        f"- Genome features per isolate: `{n_feat}`",
        f"- Isolates without assembly-backed features: `{', '.join(missing_assemblies) if missing_assemblies else 'none'}`",
        "",
        "## Feature Design",
        "- Assembly metadata features: length, contig count, GC fraction, N fraction, assembly_present flag",
        "- Sequence composition features: normalized 3-mer frequencies across all A/C/G/T kmers (64 features)",
        "- Missing assemblies are zero-filled so the table remains schema-compatible",
        "",
        "## Preview: isolates.csv",
        "```csv",
        isolates.head(10).to_csv(index=False).strip(),
        "```",
        "",
        "## Preview: genome_features.csv",
        "```csv",
        genome_features.iloc[:5, :12].to_csv(index=False).strip(),
        "```",
        "",
    ]
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare project raw tables from enriched NCBI assets")
    parser.add_argument(
        "--enriched-dir",
        type=Path,
        default=Path("data/ncbi_enriched"),
        help="Directory created by enrich_ncbi_ast_assets.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ncbi_ready/raw"),
        help="Output raw table directory",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("logs/ncbi_ready_preparation_log.md"),
        help="Markdown log path",
    )
    args = parser.parse_args()

    enriched_dir = args.enriched_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    args.log_path.parent.mkdir(parents=True, exist_ok=True)

    ast_df = pd.read_csv(enriched_dir / "ast_binary_subset.csv")
    drugs_enriched = pd.read_csv(enriched_dir / "drugs_enriched.csv")
    genomes_enriched = pd.read_csv(enriched_dir / "genomes_enriched.csv")

    drugs = (
        drugs_enriched.assign(drug_id=drugs_enriched["drug_name"].map(make_drug_id))
        [["drug_id", "drug_name", "smiles", "isomeric_smiles", "inchikey", "cid", "has_3d", "sdf_2d_path", "sdf_3d_path"]]
        .drop_duplicates("drug_id")
        .sort_values("drug_id")
        .reset_index(drop=True)
    )

    ast_df["drug_id"] = ast_df["Antibiotic"].map(make_drug_id)
    ast_df["label_bin"] = ast_df["Resistance phenotype"].map({"susceptible": 0, "resistant": 1})
    ast_df["isolate_id"] = ast_df["BioSample"].map(lambda v: f"ncbi_ast__{v}")
    ast_df["collection_date"] = ast_df["Collection date"].map(parse_numeric_date)

    isolates = (
        ast_df[["isolate_id", "BioSample", "Isolate", "Scientific name", "collection_date", "BioProject"]]
        .drop_duplicates("isolate_id")
        .rename(
            columns={
                "BioSample": "biosample",
                "Isolate": "pd_isolate",
                "Scientific name": "species",
                "BioProject": "bioproject",
            }
        )
        .reset_index(drop=True)
    )
    isolates["source_dataset"] = "ncbi_ast_enriched"

    pairs = (
        ast_df[["isolate_id", "drug_id", "label_bin", "MIC (mg/L)", "Measurement sign", "Antibiotic"]]
        .rename(
            columns={
                "MIC (mg/L)": "mic",
                "Measurement sign": "measurement_sign",
                "Antibiotic": "drug_name",
            }
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )
    pairs["source_dataset"] = "ncbi_ast_enriched"

    genomes_enriched = genomes_enriched.copy()
    genomes_enriched["isolate_id"] = genomes_enriched["biosample"].map(lambda v: f"ncbi_ast__{v}")
    genome_features = build_genome_features(genomes_enriched, enriched_dir)

    missing_assemblies = (
        genome_features.loc[genome_features["assembly_present"] == 0, "isolate_id"]
        .astype(str)
        .tolist()
    )

    drugs.to_csv(output_dir / "drugs.csv", index=False)
    isolates.to_csv(output_dir / "isolates.csv", index=False)
    pairs.to_csv(output_dir / "pairs.csv", index=False)
    genome_features.to_csv(output_dir / "genome_features.csv", index=False)

    write_log(args.log_path, drugs, isolates, pairs, genome_features, missing_assemblies, output_dir)

    summary = {
        "drugs": len(drugs),
        "isolates": len(isolates),
        "pairs": len(pairs),
        "genome_features": len(genome_features.columns) - 1,
        "isolates_missing_assembly": missing_assemblies,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Prepared NCBI dataset: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
