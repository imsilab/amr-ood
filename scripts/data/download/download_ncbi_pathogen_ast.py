"""Download AST phenotype data from NCBI Pathogen Detection FTP metadata.

Streams the large metadata.tsv files for each species group,
parses the AST_phenotypes column (format: "drug1=S,drug2=R,..."),
and outputs project-format raw tables (drugs.csv, isolates.csv, pairs.csv).

Targets cold drug candidates and other drugs useful for expanding
cold_edit / cold_no_edit subgroups.

Usage:
    python scripts/download_ncbi_pathogen_ast.py
    python scripts/download_ncbi_pathogen_ast.py --species Staphylococcus_aureus Klebsiella
    python scripts/download_ncbi_pathogen_ast.py --drugs tedizolid dalbavancin cefiderocol
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from download_bvbrc import ANTIBIOTIC_SMILES, normalize_drug_name

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ncbi_ast_ftp")

# ── Configuration ──────────────────────────────────────────────────────

FTP_BASE = "https://ftp.ncbi.nlm.nih.gov/pathogen/Results"

SPECIES_GROUPS = {
    "Staphylococcus_aureus": "PDG000000073.{ver}.metadata.tsv",
    "Klebsiella": "PDG000000012.{ver}.metadata.tsv",
    "Pseudomonas_aeruginosa": "PDG000000036.{ver}.metadata.tsv",
    "Acinetobacter": "PDG000000010.{ver}.metadata.tsv",
    "Enterococcus_faecium": "PDG000000071.{ver}.metadata.tsv",
    "Enterococcus_faecalis": "PDG000000072.{ver}.metadata.tsv",
    "Streptococcus_pneumoniae": "PDG000000074.{ver}.metadata.tsv",
    "Escherichia_coli_Shigella": "PDG000000004.{ver}.metadata.tsv",
    "Salmonella": "PDG000000002.{ver}.metadata.tsv",
    "Campylobacter": "PDG000000003.{ver}.metadata.tsv",
    "Mycobacterium_tuberculosis": "PDG000000034.{ver}.metadata.tsv",
    "Neisseria_gonorrhoeae": "PDG000000013.{ver}.metadata.tsv",
    "Streptococcus_suis": "PDG000000075.{ver}.metadata.tsv" if False else None,
}
# Remove None entries
SPECIES_GROUPS = {k: v for k, v in SPECIES_GROUPS.items() if v is not None}

# Cold drug candidates + drugs useful for MMP expansion
TARGET_DRUGS = {
    # Current cold drugs in merged_v5
    "cefiderocol", "cefpodoxime", "dalbavancin", "delafloxacin",
    "eravacycline", "omadacycline", "oritavancin", "plazomicin", "tedizolid",
    # Near-cold / MMP expansion candidates
    "ceftaroline", "ceftobiprole", "ceftolozane", "meropenem-vaborbactam",
    "imipenem-relebactam", "cefiderocol",
    # Drugs that might help establish MMP edges to cold drugs
    "cefepime", "ceftriaxone", "cefotaxime",  # cephalosporins near cefiderocol
    "trovafloxacin", "moxifloxacin", "levofloxacin",  # fluoroquinolones near delafloxacin
    "vancomycin", "teicoplanin",  # glycopeptides near dalbavancin/oritavancin
    "doxycycline", "tetracycline", "tigecycline",  # tetracyclines near eravacycline/omadacycline
    "linezolid",  # oxazolidinone near tedizolid
    "gentamicin", "amikacin", "tobramycin",  # aminoglycosides near plazomicin
}

# Additional SMILES for drugs not in the main dictionary
EXTRA_SMILES = {
    "ceftaroline": "C=CC1=C(N2C(=O)[C@@H](NC(=O)/C(=N\\OCC(=O)O)c3nsc(NP(=O)(O)O)n3)[C@H]2SC1)[S+]([O-])c1nc2ccccn2n1",
    "ceftobiprole": "C=CC1=C(N2C(=O)[C@@H](NC(=O)/C(=N\\O)c3nc(N)sc3Cl)[C@H]2SC1)C(=O)[O-]",
    "eravacycline": "CN(C)[C@@H]1C(=O)C(C(N)=O)=C(O)[C@@H]2C(=O)c3c(O)c(F)c(c(O)c3[C@@]2(C)O)c2ccncc2NC1=O",
    "omadacycline": "CN(C)[C@@H]1C(O)=C(C(N)=O)C(=O)[C@@]2(O)C(O)=C3C(=O)c4c(O)cccc4[C@@](C)(NCC(C)(C)C)[C@H]3C[C@H]12",
    "tedizolid": "OC(=O)[C@@H]1CN(c2ccc(-c3ncc(-c4ccc(F)cc4)o3)cc2F)C(=O)O1",
    "plazomicin": "NCCC[NH2+]C[C@@H]1CC[C@@H](OC2O[C@H](CN)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H]1O[C@@H]1OC(CO)[C@H](O)[C@@H]1[NH3+]",
    "delafloxacin": "OC(=O)c1cn(-c2ccc(F)c(NC3CC3)c2Cl)c2cc(F)c(N3CC(O)CC3)c(F)c2c1=O",
    "oritavancin": r"N/A",  # too complex for SMILES
    "dalbavancin": r"N/A",
    "ceftolozane": "CC(=O)OCC1=C(N2C(=O)[C@@H](NC(=O)/C(=N\\OCC(=O)O)c3nsc(N)n3)[C@H]2SC1)C(=O)O",
}

OUTPUT_DIR = PROJECT_ROOT / "data" / "archive" / "ncbi_pathogen_ast" / "raw"


def discover_metadata_file(species_group: str) -> str | None:
    """Find the actual metadata.tsv filename from the FTP directory listing."""
    url = f"{FTP_BASE}/{species_group}/latest_snps/Metadata/"
    try:
        r = requests.get(url, timeout=15)
        if r.ok:
            matches = re.findall(r'href="([^"]+\.metadata\.tsv)"', r.text)
            if matches:
                return matches[0]
    except Exception as e:
        log.warning("Failed to discover metadata for %s: %s", species_group, e)
    return None


def parse_ast_phenotypes(ast_str: str) -> list[tuple[str, str]]:
    """Parse AST_phenotypes string like '"drug1=S,drug2=R"' into [(drug, phenotype)]."""
    ast_str = ast_str.strip('"').strip()
    if not ast_str or ast_str in ("NULL", "NA"):
        return []
    results = []
    for pair in ast_str.split(","):
        if "=" not in pair:
            continue
        drug, phenotype = pair.rsplit("=", 1)
        drug = drug.strip()
        phenotype = phenotype.strip().upper()
        if phenotype in ("S", "R", "I"):
            results.append((drug, phenotype))
    return results


def normalize_ncbi_drug_name(name: str) -> str:
    """Normalize drug names from NCBI format to project format."""
    name = name.lower().strip()
    name = re.sub(r'[/\s]+', '-', name)
    name = re.sub(r'-+', '-', name)
    # Common mappings
    mappings = {
        "trimethoprim-sulfamethoxazole": "trimethoprim_sulfamethoxazole",
        "amoxicillin-clavulanic-acid": "amoxicillin_clavulanic_acid",
        "ampicillin-sulbactam": "ampicillin_sulbactam",
        "piperacillin-tazobactam": "piperacillin_tazobactam",
        "ticarcillin-clavulanic-acid": "ticarcillin_clavulanic_acid",
        "ceftolozane-tazobactam": "ceftolozane_tazobactam",
        "quinupristin-dalfopristin": "quinupristin_dalfopristin",
        "meropenem-vaborbactam": "meropenem_vaborbactam",
        "imipenem-relebactam": "imipenem_relebactam",
        "ceftazidime-avibactam": "ceftazidime_avibactam",
    }
    if name in mappings:
        return mappings[name]
    return name.replace("-", "_")


def stream_species_metadata(species_group: str, target_drugs_lower: set[str]) -> tuple[list, list, list]:
    """Stream metadata.tsv for a species group and extract AST data.

    Returns (isolates, pairs, drugs_found) lists.
    """
    filename = discover_metadata_file(species_group)
    if not filename:
        log.warning("No metadata file found for %s", species_group)
        return [], [], []

    url = f"{FTP_BASE}/{species_group}/latest_snps/Metadata/{filename}"
    log.info("Downloading %s (%s)...", species_group, filename)

    try:
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
    except Exception as e:
        log.error("Failed to download %s: %s", url, e)
        return [], [], []

    isolates = []
    pairs = []
    drugs_found = set()

    n_lines = 0
    n_ast = 0
    n_target_pairs = 0
    header = None
    buffer = b""

    for chunk in r.iter_content(65536):
        buffer += chunk
        while b"\n" in buffer:
            line_bytes, buffer = buffer.split(b"\n", 1)
            line = line_bytes.decode("utf-8", errors="ignore")

            if header is None:
                header = line.split("\t")
                col_idx = {c: i for i, c in enumerate(header)}
                ast_i = col_idx.get("AST_phenotypes")
                date_i = col_idx.get("collection_date")
                species_i = col_idx.get("scientific_name")
                biosample_i = col_idx.get("biosample_acc")
                target_i = col_idx.get("target_acc")
                country_i = col_idx.get("geo_loc_name")
                host_i = col_idx.get("host")
                asm_i = col_idx.get("asm_acc")
                if ast_i is None:
                    log.warning("No AST_phenotypes column in %s", species_group)
                    r.close()
                    return [], [], []
                continue

            n_lines += 1
            cols = line.split("\t")
            if len(cols) <= ast_i:
                continue

            ast_str = cols[ast_i]
            if ast_str in ("NULL", "", "NA"):
                continue

            ast_results = parse_ast_phenotypes(ast_str)
            if not ast_results:
                continue
            n_ast += 1

            # Extract isolate info
            biosample = cols[biosample_i] if biosample_i is not None and biosample_i < len(cols) else None
            target_acc = cols[target_i] if target_i is not None and target_i < len(cols) else None
            isolate_id = biosample or target_acc
            if not isolate_id or isolate_id == "NULL":
                continue

            date = cols[date_i] if date_i is not None and date_i < len(cols) else None
            species = cols[species_i] if species_i is not None and species_i < len(cols) else None
            country = cols[country_i] if country_i is not None and country_i < len(cols) else None
            host = cols[host_i] if host_i is not None and host_i < len(cols) else None
            asm = cols[asm_i] if asm_i is not None and asm_i < len(cols) else None

            if date == "NULL":
                date = None
            if species == "NULL":
                species = None
            if country == "NULL":
                country = None

            iso_added = False
            for drug_raw, phenotype in ast_results:
                drug_norm = normalize_ncbi_drug_name(drug_raw)

                # Keep all drugs (not just targets) for broader coverage
                if phenotype not in ("S", "R"):
                    continue  # skip Intermediate

                label_bin = 1 if phenotype == "R" else 0

                if not iso_added:
                    isolates.append({
                        "isolate_id": isolate_id,
                        "species": species,
                        "collection_date": date,
                        "country": country,
                        "host": host,
                        "assembly_id": asm,
                        "source_dataset": "ncbi_pathogen_ftp",
                    })
                    iso_added = True

                pairs.append({
                    "isolate_id": isolate_id,
                    "drug_id": drug_norm,
                    "label_bin": label_bin,
                    "source_dataset": "ncbi_pathogen_ftp",
                })
                drugs_found.add(drug_norm)

                if drug_norm in target_drugs_lower:
                    n_target_pairs += 1

            # Progress logging
            if n_lines % 100000 == 0:
                log.info("  %s: %dk lines, %d AST rows, %d target pairs",
                         species_group, n_lines // 1000, n_ast, n_target_pairs)

    r.close()
    log.info("  %s: DONE %dk lines, %d AST rows, %d target pairs, %d unique drugs",
             species_group, n_lines // 1000, n_ast, n_target_pairs, len(drugs_found))

    return isolates, pairs, drugs_found


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AST from NCBI Pathogen Detection FTP")
    parser.add_argument("--species", nargs="+", default=None,
                        help="Species groups to download (default: all)")
    parser.add_argument("--drugs", nargs="+", default=None,
                        help="Additional target drugs to filter for")
    parser.add_argument("--all-drugs", action="store_true",
                        help="Keep all drugs, not just targets")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    species_list = args.species if args.species else list(SPECIES_GROUPS.keys())

    target_lower = {normalize_ncbi_drug_name(d) for d in TARGET_DRUGS}
    if args.drugs:
        target_lower |= {normalize_ncbi_drug_name(d) for d in args.drugs}

    log.info("Target drugs: %d", len(target_lower))
    log.info("Species groups: %s", species_list)

    all_isolates = []
    all_pairs = []
    all_drugs = set()

    for sp in species_list:
        if sp not in SPECIES_GROUPS:
            # Try to discover the metadata file directly
            log.info("Discovering metadata for %s...", sp)

        isolates, pairs, drugs_found = stream_species_metadata(sp, target_lower)
        all_isolates.extend(isolates)
        all_pairs.extend(pairs)
        all_drugs |= drugs_found

        log.info("Running total: %d isolates, %d pairs, %d drugs",
                 len(all_isolates), len(all_pairs), len(all_drugs))

        time.sleep(1)  # Be polite to NCBI servers

    if not all_pairs:
        log.error("No AST data found!")
        return

    # Build DataFrames
    iso_df = pd.DataFrame(all_isolates).drop_duplicates("isolate_id", keep="first")
    pairs_df = pd.DataFrame(all_pairs).drop_duplicates(
        subset=["isolate_id", "drug_id"], keep="first"
    )

    # Build drugs table with SMILES
    smiles_map = {**ANTIBIOTIC_SMILES, **{k: v for k, v in EXTRA_SMILES.items() if v != "N/A"}}
    smiles_norm = {normalize_ncbi_drug_name(k): v for k, v in smiles_map.items()}

    drug_rows = []
    for d in sorted(all_drugs):
        smi = smiles_norm.get(d)
        drug_rows.append({"drug_id": d, "drug_name": d, "smiles": smi})
    drugs_df = pd.DataFrame(drug_rows)

    log.info("=" * 60)
    log.info("NCBI PATHOGEN DETECTION AST DOWNLOAD SUMMARY")
    log.info("=" * 60)
    log.info("  Drugs:    %d (%d with SMILES)", len(drugs_df), drugs_df["smiles"].notna().sum())
    log.info("  Isolates: %d", len(iso_df))
    log.info("  Pairs:    %d", len(pairs_df))

    dated = pd.to_datetime(iso_df["collection_date"], errors="coerce").notna().sum()
    log.info("  Dated:    %d / %d (%.1f%%)", dated, len(iso_df), 100 * dated / len(iso_df))

    # Drug distribution
    log.info("\nDrug distribution (top 30):")
    for drug, cnt in pairs_df["drug_id"].value_counts().head(30).items():
        is_target = "*" if drug in target_lower else " "
        n_iso = pairs_df[pairs_df["drug_id"] == drug]["isolate_id"].nunique()
        r_rate = pairs_df[pairs_df["drug_id"] == drug]["label_bin"].astype(int).mean()
        print(f"  {is_target} {drug:40s} {cnt:>8,} pairs  {n_iso:>6,} iso  R={r_rate:.2f}")

    # Target drug coverage
    log.info("\nTarget drug coverage:")
    for d in sorted(target_lower):
        n = len(pairs_df[pairs_df["drug_id"] == d])
        if n > 0:
            log.info("  %-35s %6d pairs", d, n)
        else:
            log.info("  %-35s    NONE", d)

    # Species distribution
    log.info("\nSpecies distribution:")
    for sp, cnt in iso_df["species"].value_counts().head(15).items():
        log.info("  %-40s %6d", sp, cnt)

    # Save
    drugs_df.to_csv(OUTPUT_DIR / "drugs.csv", index=False)
    iso_df.to_csv(OUTPUT_DIR / "isolates.csv", index=False)
    pairs_df.to_csv(OUTPUT_DIR / "pairs.csv", index=False)
    log.info("\nSaved to %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
