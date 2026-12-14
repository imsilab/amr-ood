"""Load raw data tables from disk."""

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ..utils.io import load_table
from ..utils.schema import (
    validate_drugs_table,
    validate_isolates_table,
    validate_pairs_table,
    validate_genome_features,
)

logger = logging.getLogger(__name__)


def _find_file(directory: Path, stem: str) -> Optional[Path]:
    """Return the first matching file for *stem* (.csv, .csv.gz, .parquet)."""
    for ext in (".csv", ".csv.gz", ".parquet"):
        candidate = directory / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def load_raw_data(data_dir: Path, config: dict) -> Dict[str, pd.DataFrame]:
    """Load raw drugs, isolates, pairs, and (optional) genome_features.

    Raises ``FileNotFoundError`` if a required table is missing.
    """
    data_dir = Path(data_dir)
    tables: Dict[str, pd.DataFrame] = {}

    # --- required tables ---
    for name, validator in [
        ("drugs", validate_drugs_table),
        ("isolates", validate_isolates_table),
        ("pairs", validate_pairs_table),
    ]:
        fpath = _find_file(data_dir, name)
        if fpath is None:
            raise FileNotFoundError(
                f"Required table '{name}' not found in {data_dir}. "
                f"Expected one of: {name}.csv, {name}.csv.gz, {name}.parquet"
            )
        tables[name] = validator(load_table(fpath))

    # --- optional tables ---
    gf_path = _find_file(data_dir, "genome_features")
    if gf_path is not None:
        tables["genome_features"] = validate_genome_features(
            load_table(gf_path, dtype_hint="genome_features")
        )
    else:
        logger.warning("genome_features table not found in %s – proceeding without it", data_dir)
        tables["genome_features"] = None  # type: ignore[assignment]

    logger.info("Raw data loaded from %s", data_dir)
    return tables
