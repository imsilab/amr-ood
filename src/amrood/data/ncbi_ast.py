"""Import NCBI Pathogen Detection AST exports into project tables."""

import logging
import re
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd

from .drug_reference import make_drug_id as shared_make_drug_id
from .drug_reference import normalize_name
from ..utils.io import ensure_dir, load_table, save_table

logger = logging.getLogger(__name__)

_COLUMN_ALIASES = {
    "biosample": ["Biosample", "BioSample", "biosample"],
    "pd_isolate": ["Isolate", "isolate", "PDT isolate", "PDT Isolate"],
    "species": ["Scientific name", "scientific_name", "scientific name", "species"],
    "antibiotic": ["Antibiotic", "antibiotic"],
    "phenotype": ["Resistance phenotype", "resistance_phenotype", "phenotype"],
    "mic": ["MIC (mg/L)", "MIC", "mic", "Measurement"],
    "measurement_sign": ["Measurement sign", "measurement_sign"],
    "bioproject": ["BioProject", "bioproject"],
    "collection_date": ["Collection date", "collection_date"],
}

_SUSCEPTIBLE = {"s", "susceptible", "sensitive"}
_RESISTANT = {"r", "resistant"}
_MISSING_DATE_TOKENS = {"", "null", "nan", "<na>", "na", "n/a", "none", "missing", "unknown"}


def _find_column(df: pd.DataFrame, key: str, required: bool = False) -> Optional[str]:
    for alias in _COLUMN_ALIASES[key]:
        if alias in df.columns:
            return alias
    if required:
        raise ValueError(
            f"Required NCBI AST column for '{key}' not found. "
            f"Expected one of: {_COLUMN_ALIASES[key]}. Found: {list(df.columns)}"
        )
    return None


def _normalize_drug_name(name: str) -> str:
    return normalize_name(name)


def _make_drug_id(name: str) -> str:
    return shared_make_drug_id(name)


def _normalize_collection_date(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if text.lower() in _MISSING_DATE_TOKENS:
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


def _parse_label(value: object) -> Optional[int]:
    val = str(value).strip().lower()
    if val in _SUSCEPTIBLE:
        return 0
    if val in _RESISTANT:
        return 1
    return None


def _parse_mic(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    if not text or "/" in text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _build_drug_reference(
    existing_drugs: Optional[pd.DataFrame],
    smiles_reference: Optional[pd.DataFrame],
) -> Dict[str, dict]:
    ref: Dict[str, dict] = {}
    for df in (existing_drugs, smiles_reference):
        if df is None or len(df) == 0:
            continue
        if "drug_name" not in df.columns:
            raise ValueError("Drug reference table must contain 'drug_name'")
        if "smiles" not in df.columns:
            raise ValueError("Drug reference table must contain 'smiles'")
        for _, row in df.iterrows():
            lookup_value = row["lookup_name"] if "lookup_name" in row and pd.notna(row["lookup_name"]) else row["drug_name"]
            norm = _normalize_drug_name(lookup_value)
            ref[norm] = {
                "drug_id": row["drug_id"] if "drug_id" in row and pd.notna(row["drug_id"]) else _make_drug_id(norm),
                "drug_name": row["drug_name"],
                "smiles": row["smiles"],
            }
    return ref


def import_ncbi_ast(
    ast_df: pd.DataFrame,
    existing_drugs: Optional[pd.DataFrame] = None,
    smiles_reference: Optional[pd.DataFrame] = None,
    isolate_prefix: str = "ncbi_ast",
    source_dataset: str = "ncbi_ast",
) -> Dict[str, pd.DataFrame]:
    """Convert an NCBI AST export into project raw tables.

    Supported input is the downloadable table from the Pathogen Detection AST
    Browser. Only `Susceptible` and `Resistant` rows are retained.
    """
    biosample_col = _find_column(ast_df, "biosample")
    isolate_col = _find_column(ast_df, "pd_isolate")
    species_col = _find_column(ast_df, "species", required=True)
    antibiotic_col = _find_column(ast_df, "antibiotic", required=True)
    phenotype_col = _find_column(ast_df, "phenotype", required=True)
    mic_col = _find_column(ast_df, "mic")
    sign_col = _find_column(ast_df, "measurement_sign")
    bioproject_col = _find_column(ast_df, "bioproject")
    collection_date_col = _find_column(ast_df, "collection_date")

    if biosample_col is None and isolate_col is None:
        raise ValueError("NCBI AST input must contain either a BioSample or Isolate column")

    df = ast_df.copy()
    source_col = biosample_col if biosample_col is not None else isolate_col
    source_raw = df[source_col]
    df["_source_isolate"] = source_raw.where(source_raw.notna(), pd.NA)
    df["_source_isolate"] = df["_source_isolate"].astype("string").str.strip()
    df = df[df["_source_isolate"].notna() & (df["_source_isolate"] != "")]
    df["_species"] = df[species_col].astype(str).str.strip()
    df["_drug_norm"] = df[antibiotic_col].map(_normalize_drug_name)
    df["_label_bin"] = df[phenotype_col].map(_parse_label)
    df = df[df["_label_bin"].notna()].copy()
    df["_label_bin"] = df["_label_bin"].astype(int)

    drug_ref = _build_drug_reference(existing_drugs, smiles_reference)
    missing = sorted({name for name in df["_drug_norm"].unique() if name not in drug_ref})
    if missing:
        logger.warning(
            "Dropping %d antibiotic names without SMILES mapping: %s",
            len(missing),
            missing[:10],
        )
        df = df[df["_drug_norm"].isin(drug_ref)].copy()

    df["drug_id"] = df["_drug_norm"].map(lambda name: drug_ref[name]["drug_id"])
    df["drug_name"] = df["_drug_norm"].map(lambda name: drug_ref[name]["drug_name"])
    df["smiles"] = df["_drug_norm"].map(lambda name: drug_ref[name]["smiles"])
    df["isolate_id"] = df["_source_isolate"].map(
        lambda value: f"{isolate_prefix}__{re.sub(r'[^A-Za-z0-9_.-]+', '_', value)}"
    )

    if mic_col is not None:
        df["mic"] = df[mic_col].map(_parse_mic)
        df["mic_raw"] = df[mic_col]
    else:
        df["mic"] = float("nan")
        df["mic_raw"] = pd.NA

    if sign_col is not None:
        df["measurement_sign"] = df[sign_col]
    if bioproject_col is not None:
        df["bioproject"] = df[bioproject_col]
    if collection_date_col is not None:
        df["collection_date"] = df[collection_date_col].map(_normalize_collection_date)
        df["collection_date_source"] = "ncbi_ast_browser_collection_date"
    if biosample_col is not None:
        df["biosample"] = df[biosample_col]
    if isolate_col is not None:
        df["pd_isolate"] = df[isolate_col]

    drugs = (
        df[["drug_id", "drug_name", "smiles"]]
        .drop_duplicates("drug_id")
        .sort_values("drug_id")
        .reset_index(drop=True)
    )
    isolates_cols = ["isolate_id"]
    optional_isolate_cols = ["biosample", "pd_isolate", "bioproject", "collection_date", "collection_date_source"]
    isolates = df[["isolate_id"]].copy()
    isolates["species"] = df["_species"]
    for col in optional_isolate_cols:
        if col in df.columns:
            isolates[col] = df[col]
            isolates_cols.append(col)
    isolates["source_dataset"] = source_dataset
    isolates = isolates.drop_duplicates("isolate_id").reset_index(drop=True)

    pair_cols = ["isolate_id", "drug_id", "_label_bin", "mic", "drug_name", "mic_raw"]
    pairs = df.rename(columns={"_label_bin": "label_bin"})[
        [c if c != "_label_bin" else "label_bin" for c in pair_cols]
    ].copy()
    if "measurement_sign" in df.columns:
        pairs["measurement_sign"] = df["measurement_sign"]
    pairs["source_dataset"] = source_dataset
    pairs = pairs.drop_duplicates().reset_index(drop=True)

    return {
        "drugs": drugs,
        "isolates": isolates,
        "pairs": pairs,
        "genome_features": pd.DataFrame(columns=["isolate_id"]),
    }


def merge_raw_tables(
    base_tables: Dict[str, Optional[pd.DataFrame]],
    extra_tables: Dict[str, Optional[pd.DataFrame]],
) -> Dict[str, Optional[pd.DataFrame]]:
    """Merge two project raw-table dictionaries."""
    merged: Dict[str, Optional[pd.DataFrame]] = {}

    for name in ("drugs", "isolates", "pairs"):
        frames = [df for df in (base_tables.get(name), extra_tables.get(name)) if df is not None]
        if not frames:
            merged[name] = None
            continue
        combo = pd.concat(frames, ignore_index=True, sort=False)
        subset = "drug_id" if name == "drugs" else "isolate_id" if name == "isolates" else None
        if subset is None:
            combo = combo.drop_duplicates().reset_index(drop=True)
        else:
            if name == "drugs" and "_merge_priority" in combo.columns:
                combo = combo.sort_values(
                    by=["drug_id", "_merge_priority"],
                    ascending=[True, True],
                    kind="stable",
                    na_position="last",
                )
            combo = combo.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
        merged[name] = combo

    gf_raw = [
        df for df in (base_tables.get("genome_features"), extra_tables.get("genome_features"))
        if df is not None and len(df.columns) > 0
    ]
    if not gf_raw:
        merged["genome_features"] = None
    else:
        # Separate frames with actual features from isolate-id-only placeholders
        gf_with_features = [df for df in gf_raw if len(df.columns) > 1]
        gf_id_only = [df for df in gf_raw if len(df.columns) <= 1]

        if not gf_with_features:
            # All frames are id-only placeholders
            combo = pd.concat(gf_raw, ignore_index=True, sort=False)
            combo = combo.drop_duplicates("isolate_id").reset_index(drop=True)
        else:
            import numpy as np

            # Merge only feature-bearing frames; id-only frames just add isolate rows
            all_cols = sorted({col for df in gf_with_features for col in df.columns if col != "isolate_id"})

            # Build each frame as int8 numpy array to avoid int64 blowup
            id_parts = []
            data_parts = []
            col_to_idx = {c: i for i, c in enumerate(all_cols)}

            for df in gf_with_features:
                df_feat_cols = [c for c in df.columns if c != "isolate_id"]
                id_parts.append(df["isolate_id"].values)
                block = np.zeros((len(df), len(all_cols)), dtype=np.int8)
                for fc in df_feat_cols:
                    if fc in col_to_idx:
                        block[:, col_to_idx[fc]] = pd.to_numeric(df[fc], errors="coerce").fillna(0).astype(np.int8).values
                data_parts.append(block)

            all_ids = np.concatenate(id_parts)
            all_data = np.vstack(data_parts)

            # Deduplicate by isolate_id (max aggregation)
            unique_ids, inverse = np.unique(all_ids.astype(str), return_inverse=True)
            deduped = np.zeros((len(unique_ids), len(all_cols)), dtype=np.int8)
            np.maximum.at(deduped, inverse, all_data)

            combo = pd.DataFrame(deduped, columns=all_cols)
            combo.insert(0, "isolate_id", unique_ids)
            feature_cols = all_cols

            # Append isolate IDs from id-only frames (zero features)
            if gf_id_only:
                extra_ids = pd.concat(gf_id_only, ignore_index=True)["isolate_id"].unique()
                existing_ids = set(combo["isolate_id"])
                new_ids = [iid for iid in extra_ids if iid not in existing_ids]
                if new_ids:
                    import numpy as np
                    zero_data = np.zeros((len(new_ids), len(feature_cols)), dtype=np.int8)
                    zero_rows = pd.DataFrame(zero_data, columns=feature_cols)
                    zero_rows.insert(0, "isolate_id", new_ids)
                    combo = pd.concat([combo, zero_rows], ignore_index=True)

        merged["genome_features"] = combo

    return merged


def load_raw_tables(raw_dir: Path) -> Dict[str, Optional[pd.DataFrame]]:
    raw_dir = Path(raw_dir)
    tables: Dict[str, Optional[pd.DataFrame]] = {}
    for name in ("drugs", "isolates", "pairs", "genome_features"):
        path = raw_dir / f"{name}.csv"
        tables[name] = load_table(path) if path.exists() else None
    return tables


def save_raw_tables(tables: Dict[str, Optional[pd.DataFrame]], output_dir: Path) -> None:
    output_dir = ensure_dir(output_dir)
    for name in ("drugs", "isolates", "pairs", "genome_features"):
        df = tables.get(name)
        if df is None:
            continue
        if name == "drugs":
            helper_cols = [col for col in df.columns if col.startswith("_merge_")]
            if helper_cols:
                df = df.drop(columns=helper_cols)
        save_table(df, output_dir / f"{name}.csv")


def import_ncbi_ast_file(
    ast_path: Path,
    output_dir: Path,
    existing_drugs_path: Optional[Path] = None,
    smiles_reference_path: Optional[Path] = None,
    merge_with_raw_dir: Optional[Path] = None,
    isolate_prefix: str = "ncbi_ast",
    source_dataset: str = "ncbi_ast",
) -> Dict[str, pd.DataFrame]:
    ast_df = load_table(ast_path)
    existing_drugs = load_table(existing_drugs_path) if existing_drugs_path else None
    smiles_reference = load_table(smiles_reference_path) if smiles_reference_path else None

    imported = import_ncbi_ast(
        ast_df,
        existing_drugs=existing_drugs,
        smiles_reference=smiles_reference,
        isolate_prefix=isolate_prefix,
        source_dataset=source_dataset,
    )

    saved_tables: Dict[str, Optional[pd.DataFrame]] = imported
    if merge_with_raw_dir is not None:
        base = load_raw_tables(merge_with_raw_dir)
        saved_tables = merge_raw_tables(base, imported)

    save_raw_tables(saved_tables, output_dir)
    return {
        "imported": imported,
        "saved": saved_tables,
    }


def unresolved_antibiotics(
    ast_df: pd.DataFrame,
    known_drug_names: Iterable[str],
) -> list[str]:
    antibiotic_col = _find_column(ast_df, "antibiotic", required=True)
    known = {_normalize_drug_name(name) for name in known_drug_names}
    names = {_normalize_drug_name(name) for name in ast_df[antibiotic_col].dropna().unique()}
    return sorted(names - known)
