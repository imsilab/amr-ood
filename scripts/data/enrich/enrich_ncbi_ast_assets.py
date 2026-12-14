"""Enrich the downloaded NCBI AST table with drug and genome assets.

This script is intentionally scoped to rows with usable binary labels
(`resistant` / `susceptible`). It downloads:

1. Drug structures from PubChem:
   - canonical/isomeric SMILES
   - InChIKey
   - optional 2D/3D SDF files
2. Genome-linked assets from NCBI E-utilities:
   - BioSample UID
   - linked Assembly accession + metadata
   - linked SRA accession(s)
   - assembly FASTA (.fna.gz) and assembly report when available

Outputs are written under ``data/ncbi_enriched/`` together with a detailed
Markdown log describing what was downloaded and what could not be resolved.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import time
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

import pandas as pd
import requests


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBCHEM_PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

DRUG_ALIASES: dict[str, list[str]] = {
    "amoxicillin-clavulanic acid": [
        "amoxicillin/clavulanic acid",
        "co-amoxiclav",
        "amoxicillin clavulanate",
    ],
    "ampicillin-sulbactam": [
        "ampicillin/sulbactam",
    ],
    "ceftolozane-tazobactam": [
        "ceftolozane/tazobactam",
    ],
    "piperacillin-tazobactam": [
        "piperacillin/tazobactam",
    ],
    "ticarcillin-clavulanic acid": [
        "ticarcillin/clavulanic acid",
    ],
    "trimethoprim-sulfamethoxazole": [
        "trimethoprim/sulfamethoxazole",
        "co-trimoxazole",
    ],
    "cefalotin": [
        "cephalothin",
    ],
    "cefalexin": [
        "cephalexin",
        "cephalexin monohydrate",
    ],
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def requests_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "codex-ncbi-enrichment/1.0"})
    return session


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def candidate_drug_names(name: str) -> list[str]:
    base = normalize_name(name)
    variants = [
        base,
        base.replace("-", " "),
        base.replace("-", "/"),
        base.replace("/", "-"),
        base.replace("/", " / "),
    ]
    variants.extend(DRUG_ALIASES.get(base, []))
    return unique_preserve_order(v for v in variants if v)


def pubchem_property_lookup(session: requests.Session, query_name: str) -> dict | None:
    encoded = requests.utils.quote(query_name)
    url = (
        f"{PUBCHEM_PUG}/compound/name/{encoded}/property/"
        "CanonicalSMILES,IsomericSMILES,InChIKey/JSON"
    )
    resp = session.get(url, timeout=30)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.json()
    props = data["PropertyTable"]["Properties"][0]
    smiles = props.get("CanonicalSMILES") or props.get("ConnectivitySMILES") or props.get("SMILES")
    return {
        "cid": props["CID"],
        "smiles": smiles,
        "isomeric_smiles": props.get("IsomericSMILES"),
        "inchikey": props.get("InChIKey"),
    }


def download_pubchem_sdf(
    session: requests.Session,
    cid: int,
    record_type: str,
    output_path: Path,
) -> bool:
    url = f"{PUBCHEM_PUG}/compound/cid/{cid}/record/SDF/?record_type={record_type}"
    resp = session.get(url, timeout=60)
    if resp.status_code == 404:
        return False
    resp.raise_for_status()
    output_path.write_text(resp.text, encoding="utf-8")
    return True


def enrich_drugs(
    ast_df: pd.DataFrame,
    session: requests.Session,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict]:
    drugs_dir = ensure_dir(output_dir / "drug_structures")
    records: list[dict] = []
    stats = {
        "unique_antibiotics": int(ast_df["Antibiotic"].nunique()),
        "resolved_smiles": 0,
        "resolved_3d": 0,
        "unresolved": [],
    }

    for antibiotic in sorted(ast_df["Antibiotic"].dropna().unique()):
        resolved = None
        alias_used = None
        for candidate in candidate_drug_names(antibiotic):
            try:
                resolved = pubchem_property_lookup(session, candidate)
            except Exception as exc:  # noqa: BLE001
                log.warning("PubChem property lookup failed for %s via %s: %s", antibiotic, candidate, exc)
                resolved = None
            if resolved is not None:
                alias_used = candidate
                break
            time.sleep(0.1)

        row = {
            "drug_name": antibiotic,
            "query_used": alias_used,
            "cid": pd.NA,
            "smiles": pd.NA,
            "isomeric_smiles": pd.NA,
            "inchikey": pd.NA,
            "sdf_2d_path": pd.NA,
            "sdf_3d_path": pd.NA,
            "has_3d": False,
        }

        if resolved is None:
            stats["unresolved"].append(antibiotic)
            records.append(row)
            continue

        cid = resolved["cid"]
        row["cid"] = cid
        row["smiles"] = resolved["smiles"]
        row["isomeric_smiles"] = resolved["isomeric_smiles"]
        row["inchikey"] = resolved["inchikey"]
        stats["resolved_smiles"] += 1

        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", antibiotic)
        sdf_2d = drugs_dir / f"{safe_name}__CID{cid}__2d.sdf"
        sdf_3d = drugs_dir / f"{safe_name}__CID{cid}__3d.sdf"

        try:
            if download_pubchem_sdf(session, cid, "2d", sdf_2d):
                row["sdf_2d_path"] = str(sdf_2d.relative_to(output_dir))
        except Exception as exc:  # noqa: BLE001
            log.warning("2D SDF download failed for %s (CID %s): %s", antibiotic, cid, exc)

        try:
            has_3d = download_pubchem_sdf(session, cid, "3d", sdf_3d)
        except Exception as exc:  # noqa: BLE001
            log.warning("3D SDF download failed for %s (CID %s): %s", antibiotic, cid, exc)
            has_3d = False

        if has_3d:
            row["sdf_3d_path"] = str(sdf_3d.relative_to(output_dir))
            row["has_3d"] = True
            stats["resolved_3d"] += 1

        records.append(row)
        time.sleep(0.15)

    df = pd.DataFrame(records).sort_values("drug_name").reset_index(drop=True)
    df.to_csv(output_dir / "drugs_enriched.csv", index=False)
    return df, stats


def esearch_uid(session: requests.Session, db: str, term: str) -> str | None:
    resp = session.get(
        f"{NCBI_EUTILS}/esearch.fcgi",
        params={"db": db, "term": term, "retmode": "json"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    ids = data["esearchresult"]["idlist"]
    return ids[0] if ids else None


def elink_ids(session: requests.Session, dbfrom: str, db: str, uid: str) -> list[str]:
    resp = session.get(
        f"{NCBI_EUTILS}/elink.fcgi",
        params={"dbfrom": dbfrom, "db": db, "id": uid, "retmode": "json"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    out: list[str] = []
    for linkset in data.get("linksets", []):
        for linkdb in linkset.get("linksetdbs", []):
            out.extend(linkdb.get("links", []))
    return out


def esummary_json(session: requests.Session, db: str, uid: str) -> dict | None:
    resp = session.get(
        f"{NCBI_EUTILS}/esummary.fcgi",
        params={"db": db, "id": uid, "retmode": "json"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    result = data.get("result", {})
    if uid not in result:
        return None
    return result[uid]


def parse_sra_runs(sra_summary: dict | None) -> list[str]:
    if not sra_summary:
        return []
    xml_text = sra_summary.get("runs", "")
    if not xml_text.strip():
        return []
    wrapped = f"<Runs>{xml_text}</Runs>"
    root = ET.fromstring(wrapped)
    return [elem.attrib["acc"] for elem in root.findall(".//Run") if "acc" in elem.attrib]


def ftp_to_https(url: str | None) -> str | None:
    if not url:
        return None
    return url.replace("ftp://", "https://")


def download_binary(session: requests.Session, url: str, output_path: Path) -> None:
    with session.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with output_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)


def enrich_genomes(
    ast_df: pd.DataFrame,
    session: requests.Session,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict]:
    genomes_dir = ensure_dir(output_dir / "genomes")
    records: list[dict] = []
    stats = {
        "unique_biosamples": int(ast_df["BioSample"].nunique()),
        "biosample_uid_resolved": 0,
        "assemblies_found": 0,
        "assemblies_downloaded": 0,
        "assembly_reports_downloaded": 0,
        "sra_links_found": 0,
    }

    isolate_rows = (
        ast_df[["BioSample", "Isolate", "Scientific name", "Collection date", "BioProject"]]
        .drop_duplicates()
        .sort_values(["Scientific name", "BioSample"])
    )

    for row in isolate_rows.to_dict("records"):
        biosample = row["BioSample"]
        biosample_uid = esearch_uid(session, "biosample", f"{biosample}[accn]")
        record = {
            "biosample": biosample,
            "biosample_uid": biosample_uid or pd.NA,
            "isolate": row["Isolate"],
            "scientific_name": row["Scientific name"],
            "collection_date": row["Collection date"],
            "bioproject": row["BioProject"],
            "assembly_uid": pd.NA,
            "assembly_accession": pd.NA,
            "assembly_name": pd.NA,
            "assembly_status": pd.NA,
            "ftp_refseq": pd.NA,
            "ftp_genbank": pd.NA,
            "genome_fasta_path": pd.NA,
            "assembly_report_path": pd.NA,
            "sra_uid": pd.NA,
            "sra_accession": pd.NA,
            "sra_run_accessions": pd.NA,
        }

        if biosample_uid is None:
            records.append(record)
            continue

        stats["biosample_uid_resolved"] += 1

        assembly_uids = elink_ids(session, "biosample", "assembly", biosample_uid)
        sra_uids = elink_ids(session, "biosample", "sra", biosample_uid)

        if sra_uids:
            stats["sra_links_found"] += 1
            sra_uid = sra_uids[0]
            record["sra_uid"] = sra_uid
            sra_summary = esummary_json(session, "sra", sra_uid)
            if sra_summary:
                xml_text = sra_summary.get("expxml", "")
                match = re.search(r'<Sample acc="([^"]+)"', xml_text)
                if match:
                    record["sra_accession"] = match.group(1)
                run_accessions = parse_sra_runs(sra_summary)
                if run_accessions:
                    record["sra_run_accessions"] = ";".join(run_accessions)

        if not assembly_uids:
            records.append(record)
            time.sleep(0.2)
            continue

        stats["assemblies_found"] += 1
        assembly_uid = assembly_uids[0]
        record["assembly_uid"] = assembly_uid
        assembly_summary = esummary_json(session, "assembly", assembly_uid)
        if not assembly_summary:
            records.append(record)
            time.sleep(0.2)
            continue

        assembly_accession = assembly_summary.get("assemblyaccession")
        record["assembly_accession"] = assembly_accession
        record["assembly_name"] = assembly_summary.get("assemblyname")
        record["assembly_status"] = assembly_summary.get("assemblystatus")
        ftp_refseq = ftp_to_https(assembly_summary.get("ftppath_refseq"))
        ftp_genbank = ftp_to_https(assembly_summary.get("ftppath_genbank"))
        record["ftp_refseq"] = ftp_refseq or pd.NA
        record["ftp_genbank"] = ftp_genbank or pd.NA

        ftp_base = ftp_refseq or ftp_genbank
        if ftp_base:
            asm_basename = ftp_base.rstrip("/").split("/")[-1]
            fasta_url = f"{ftp_base}/{asm_basename}_genomic.fna.gz"
            report_url = f"{ftp_base}/{asm_basename}_assembly_report.txt"
            genome_path = genomes_dir / f"{assembly_accession}__genomic.fna.gz"
            report_path = genomes_dir / f"{assembly_accession}__assembly_report.txt"

            try:
                if not genome_path.exists():
                    download_binary(session, fasta_url, genome_path)
                with gzip.open(genome_path, "rt", encoding="utf-8") as fh:
                    fh.read(1)
                record["genome_fasta_path"] = str(genome_path.relative_to(output_dir))
                stats["assemblies_downloaded"] += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("Genome FASTA download failed for %s: %s", assembly_accession, exc)

            try:
                if not report_path.exists():
                    download_binary(session, report_url, report_path)
                record["assembly_report_path"] = str(report_path.relative_to(output_dir))
                stats["assembly_reports_downloaded"] += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("Assembly report download failed for %s: %s", assembly_accession, exc)

        records.append(record)
        time.sleep(0.25)

    df = pd.DataFrame(records).sort_values(["scientific_name", "biosample"]).reset_index(drop=True)
    df.to_csv(output_dir / "genomes_enriched.csv", index=False)
    return df, stats


def write_log(
    log_path: Path,
    ast_df: pd.DataFrame,
    rs_df: pd.DataFrame,
    drug_df: pd.DataFrame,
    genome_df: pd.DataFrame,
    drug_stats: dict,
    genome_stats: dict,
    output_dir: Path,
) -> None:
    date_nonnull = int(rs_df["Collection date"].notna().sum())
    lines = [
        "# NCBI Asset Enrichment Log",
        "",
        "## Scope",
        "- Input AST file: `amrood/data/ncbi_ast_all.csv`",
        "- Input source: NCBI Pathogen Detection AST service (`pathogens-srv`, collection `ast`)",
        "- Filter used for enrichment: only rows with binary labels `resistant` or `susceptible`",
        "- Reason for filter: the training code keeps binary labels and drops `intermediate` / `not defined` rows",
        "",
        "## Input Summary",
        f"- Total AST rows in downloaded file: `{len(ast_df):,}`",
        f"- Binary-label rows used for enrichment: `{len(rs_df):,}`",
        f"- Unique BioSamples in binary subset: `{rs_df['BioSample'].nunique():,}`",
        f"- Unique isolates in binary subset: `{rs_df['Isolate'].nunique():,}`",
        f"- Unique antibiotics in binary subset: `{rs_df['Antibiotic'].nunique():,}`",
        f"- Binary rows with non-null collection date: `{date_nonnull:,}`",
        f"- Species in binary subset: `{', '.join(sorted(rs_df['Scientific name'].dropna().unique()))}`",
        "",
        "## Drug Assets",
        "- Source: PubChem PUG REST",
        f"- Antibiotics attempted: `{drug_stats['unique_antibiotics']}`",
        f"- SMILES resolved: `{drug_stats['resolved_smiles']}`",
        f"- 3D SDF resolved: `{drug_stats['resolved_3d']}`",
        f"- Unresolved drug names: `{', '.join(drug_stats['unresolved']) if drug_stats['unresolved'] else 'none'}`",
        f"- Output table: `{(output_dir / 'drugs_enriched.csv').as_posix()}`",
        f"- Structure directory: `{(output_dir / 'drug_structures').as_posix()}`",
        "",
        "## Genome Assets",
        "- Source: NCBI E-utilities (BioSample, Assembly, SRA)",
        f"- BioSamples attempted: `{genome_stats['unique_biosamples']}`",
        f"- BioSample UIDs resolved: `{genome_stats['biosample_uid_resolved']}`",
        f"- Assembly links found: `{genome_stats['assemblies_found']}`",
        f"- Assembly FASTA files downloaded: `{genome_stats['assemblies_downloaded']}`",
        f"- Assembly reports downloaded: `{genome_stats['assembly_reports_downloaded']}`",
        f"- SRA links found: `{genome_stats['sra_links_found']}`",
        f"- Output table: `{(output_dir / 'genomes_enriched.csv').as_posix()}`",
        f"- Genome directory: `{(output_dir / 'genomes').as_posix()}`",
        "",
        "## Notes",
        "- `3D SDF` is only available when PubChem has a 3D conformer for the resolved CID.",
        "- Combination drugs may resolve to a mixture CID, may resolve only in 2D, or may fail name matching.",
        "- Genome download here means assembly-linked genomic FASTA plus assembly metadata, not derived k-mer/gene features.",
        "- SRA accessions and run accessions are logged when linked from BioSample, but raw FASTQ was not downloaded.",
        "",
        "## Top-Level Outputs",
        f"- `{(output_dir / 'ast_binary_subset.csv').as_posix()}`",
        f"- `{(output_dir / 'drugs_enriched.csv').as_posix()}`",
        f"- `{(output_dir / 'genomes_enriched.csv').as_posix()}`",
        "",
        "## Drug Table Preview",
        "```csv",
        drug_df.head(10).to_csv(index=False).strip(),
        "```",
        "",
        "## Genome Table Preview",
        "```csv",
        genome_df.head(10).to_csv(index=False).strip(),
        "```",
        "",
    ]
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich NCBI AST data with structures and genomes")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/ncbi_ast_all.csv"),
        help="Downloaded NCBI AST CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ncbi_enriched"),
        help="Directory for enriched outputs",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("logs/ncbi_asset_enrichment_log.md"),
        help="Markdown log output",
    )
    args = parser.parse_args()

    ast_path = args.input
    if not ast_path.exists():
        raise FileNotFoundError(f"Input AST file not found: {ast_path}")

    output_dir = ensure_dir(args.output_dir)
    ensure_dir(args.log_path.parent)

    ast_df = pd.read_csv(ast_path)
    rs_df = ast_df[ast_df["Resistance phenotype"].isin(["resistant", "susceptible"])].copy()
    rs_df.to_csv(output_dir / "ast_binary_subset.csv", index=False)

    session = requests_session()
    drug_df, drug_stats = enrich_drugs(rs_df, session, output_dir)
    genome_df, genome_stats = enrich_genomes(rs_df, session, output_dir)
    write_log(args.log_path, ast_df, rs_df, drug_df, genome_df, drug_stats, genome_stats, output_dir)

    summary = {
        "input_rows": len(ast_df),
        "binary_rows": len(rs_df),
        "unique_biosamples": int(rs_df["BioSample"].nunique()),
        "unique_antibiotics": int(rs_df["Antibiotic"].nunique()),
        "drugs_resolved_smiles": drug_stats["resolved_smiles"],
        "drugs_resolved_3d": drug_stats["resolved_3d"],
        "assemblies_downloaded": genome_stats["assemblies_downloaded"],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Finished enrichment: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
