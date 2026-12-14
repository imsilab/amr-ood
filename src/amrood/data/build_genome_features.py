"""Process genome feature tables (long -> wide, filtering)."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def process_genome_features(
    genome_df: pd.DataFrame,
    config: Dict,
) -> pd.DataFrame:
    """Process genome features table.

    * If ``config["format"] == "long"`` (columns: isolate_id, feature_name,
      value), pivot to wide format.
    * If ``"wide"``, use as-is.

    Optional filters controlled by *config*:
    * ``min_prevalence``: drop features present in < *X* fraction of isolates.
    * ``variance_filter``: drop zero-variance features.

    Returns wide-format DataFrame with ``isolate_id`` as first column.
    """
    fmt = config.get("format", "wide")

    if fmt == "long":
        required = {"isolate_id", "feature_name", "value"}
        if not required.issubset(genome_df.columns):
            raise ValueError(
                f"Long-format genome_features requires columns {required}; "
                f"got {set(genome_df.columns)}"
            )
        genome_df = genome_df.pivot_table(
            index="isolate_id", columns="feature_name", values="value", fill_value=0,
        ).reset_index()
        logger.info("Pivoted long -> wide: %d isolates, %d features", len(genome_df), len(genome_df.columns) - 1)

    # Identify feature columns (everything except isolate_id)
    feat_cols = [c for c in genome_df.columns if c != "isolate_id"]

    # Min prevalence filter
    min_prev = config.get("min_prevalence", 0.0)
    if min_prev > 0:
        prevalence = (genome_df[feat_cols] != 0).mean()
        keep = prevalence[prevalence >= min_prev].index.tolist()
        dropped = len(feat_cols) - len(keep)
        feat_cols = keep
        if dropped > 0:
            logger.info("Prevalence filter (>=%.3f): dropped %d features, kept %d", min_prev, dropped, len(keep))

    # Variance filter
    if config.get("variance_filter", False):
        variances = genome_df[feat_cols].var()
        keep = variances[variances > 0].index.tolist()
        dropped = len(feat_cols) - len(keep)
        feat_cols = keep
        if dropped > 0:
            logger.info("Variance filter: dropped %d zero-variance features, kept %d", dropped, len(keep))

    result = genome_df[["isolate_id"] + feat_cols].copy()
    # Fill remaining NaN with 0
    result[feat_cols] = result[feat_cols].fillna(0).astype(np.float32)
    logger.info("Genome features processed: %d isolates, %d features", len(result), len(feat_cols))
    return result
