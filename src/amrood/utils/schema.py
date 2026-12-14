"""Schema validation for input data tables."""

import logging
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)

# Required column definitions
DRUGS_REQUIRED: List[str] = ["drug_id", "drug_name", "smiles"]
ISOLATES_REQUIRED: List[str] = ["isolate_id", "species"]
PAIRS_REQUIRED: List[str] = ["isolate_id", "drug_id", "label_bin"]
GENOME_FEATURES_REQUIRED: List[str] = ["isolate_id"]


def _check_required(df: pd.DataFrame, required: List[str], table_name: str) -> None:
    """Raise ``ValueError`` if any required column is missing."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{table_name} table is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def _warn_nulls(df: pd.DataFrame, columns: List[str], table_name: str) -> None:
    """Log a warning for any required column that contains null values."""
    for col in columns:
        n_null = int(df[col].isna().sum())
        if n_null > 0:
            logger.warning(
                "%s.%s contains %d null values (%.1f%%)",
                table_name, col, n_null, 100 * n_null / len(df),
            )


def validate_drugs_table(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the drugs table schema."""
    _check_required(df, DRUGS_REQUIRED, "drugs")
    _warn_nulls(df, DRUGS_REQUIRED, "drugs")
    logger.info(
        "drugs table validated: %d rows, columns=%s", len(df), list(df.columns)
    )
    return df


def validate_isolates_table(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the isolates table schema."""
    _check_required(df, ISOLATES_REQUIRED, "isolates")
    _warn_nulls(df, ISOLATES_REQUIRED, "isolates")
    logger.info(
        "isolates table validated: %d rows, columns=%s", len(df), list(df.columns)
    )
    return df


def validate_pairs_table(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the pairs table schema."""
    _check_required(df, PAIRS_REQUIRED, "pairs")
    _warn_nulls(df, PAIRS_REQUIRED, "pairs")
    logger.info(
        "pairs table validated: %d rows, columns=%s", len(df), list(df.columns)
    )
    return df


def validate_genome_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the genome features table schema."""
    _check_required(df, GENOME_FEATURES_REQUIRED, "genome_features")
    _warn_nulls(df, GENOME_FEATURES_REQUIRED, "genome_features")
    n_feat = len(df.columns) - 1  # exclude isolate_id
    logger.info(
        "genome_features table validated: %d rows, %d features", len(df), n_feat,
    )
    return df
