"""I/O utilities: load/save tables, load YAML configs, directory helpers."""

import logging
import re
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

_IDENTIFIER_COLUMNS = {
    "drug_id",
    "drug_id_a",
    "drug_id_b",
    "isolate_id",
    "biosample",
    "pd_isolate",
    "bioproject",
}


def normalize_identifier_value(value: object) -> object:
    """Normalize identifier-like values to stable strings.

    CSV round-trips can coerce IDs such as ``562`` into floats (``562.0``),
    which then breaks referential joins against string-valued tables. This
    helper trims whitespace, preserves meaningful decimal IDs like
    ``562.145027``, and only strips the synthetic ``.0`` suffix introduced by
    numeric parsing.
    """
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()
    if not text or text.lower() in {"nan", "<na>", "none"}:
        return pd.NA
    if re.fullmatch(r"[+-]?\d+\.0+", text):
        return text.split(".", maxsplit=1)[0]
    return text


def normalize_identifier_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize identifier columns without disturbing numeric feature columns."""
    id_cols = [col for col in df.columns if col in _IDENTIFIER_COLUMNS]
    if not id_cols:
        return df

    out = df.copy()
    for col in id_cols:
        out[col] = out[col].map(normalize_identifier_value)
    return out


# ---------------------------------------------------------------------------
# Table I/O
# ---------------------------------------------------------------------------

def load_table(path: Path, *, dtype_hint: str | None = None) -> pd.DataFrame:
    """Load a CSV or Parquet table.

    Supported extensions: .csv, .csv.gz, .parquet

    Parameters
    ----------
    dtype_hint : optional
        ``"genome_features"`` to load feature columns as int8 (saves ~8x memory).
    """
    path = Path(path)
    suffix = "".join(path.suffixes).lower()

    if suffix in (".csv", ".csv.gz", ".tsv"):
        sep = "\t" if ".tsv" in suffix else ","
        if dtype_hint == "genome_features":
            # Read header first to build dtype map for memory efficiency
            header = pd.read_csv(path, sep=sep, nrows=0)
            dtype_map = {}
            for col in header.columns:
                if col == "isolate_id":
                    dtype_map[col] = "str"
                else:
                    dtype_map[col] = "int8"
            df = pd.read_csv(path, sep=sep, dtype=dtype_map, low_memory=True)
        else:
            df = pd.read_csv(path, sep=sep, low_memory=False)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format '{suffix}' for {path}")

    df = normalize_identifier_columns(df)

    logger.info("Loaded table %s  (%d rows, %d cols)", path.name, len(df), len(df.columns))
    return df


def save_table(df: pd.DataFrame, path: Path, fmt: str = "csv") -> None:
    """Save a DataFrame to CSV or Parquet.

    Args:
        df: DataFrame to save.
        path: Destination path.
        fmt: ``"csv"`` or ``"parquet"``.
    """
    path = Path(path)
    ensure_dir(path.parent)
    temp_path = path.parent / f"{path.name}.tmp"

    if fmt == "csv":
        df.to_csv(temp_path, index=False)
    elif fmt == "parquet":
        df.to_parquet(temp_path, index=False)
    else:
        raise ValueError(f"Unsupported format '{fmt}'")

    last_error: PermissionError | None = None
    for attempt in range(5):
        try:
            temp_path.replace(path)
            last_error = None
            break
        except PermissionError as exc:
            last_error = exc
            if path.exists():
                try:
                    path.unlink()
                except PermissionError:
                    pass
            time.sleep(0.2 * (attempt + 1))
    if last_error is not None:
        raise last_error

    logger.info("Saved table %s  (%d rows, %d cols)", path.name, len(df), len(df.columns))


# ---------------------------------------------------------------------------
# Config I/O
# ---------------------------------------------------------------------------

def load_config(*paths: Path) -> Dict[str, Any]:
    """Load and deep-merge multiple YAML config files.

    Later files override earlier ones at the leaf level.
    """
    merged: Dict[str, Any] = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            logger.warning("Config file not found, skipping: %s", p)
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        merged = _deep_merge(merged, data)
        logger.debug("Loaded config: %s", p)
    return merged


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge *override* into *base* (non-destructive)."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not exist. Returns *path*."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
