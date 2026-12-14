"""Cleaning and filtering utilities for the pair dataset."""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def filter_species(
    pairs_df: pd.DataFrame,
    isolates_df: pd.DataFrame,
    species: Optional[str],
) -> pd.DataFrame:
    """Keep only pairs whose isolate belongs to *species*.

    If *species* is ``None``, return all rows unchanged.
    """
    if species is None:
        return pairs_df

    valid_isolates = set(
        isolates_df.loc[isolates_df["species"] == species, "isolate_id"]
    )
    filtered = pairs_df[pairs_df["isolate_id"].isin(valid_isolates)].copy()
    logger.info(
        "Species filter '%s': %d -> %d pairs", species, len(pairs_df), len(filtered)
    )
    return filtered


def filter_single_agent(
    pairs_df: pd.DataFrame,
    drugs_df: pd.DataFrame,
) -> pd.DataFrame:
    """Keep only pairs where the drug has ``is_single_agent == True``.

    If the column does not exist, return all rows unchanged.
    """
    if "is_single_agent" not in drugs_df.columns:
        logger.debug("is_single_agent column not found; skipping filter")
        return pairs_df

    single_ids = set(drugs_df.loc[drugs_df["is_single_agent"] == True, "drug_id"])  # noqa: E712
    filtered = pairs_df[pairs_df["drug_id"].isin(single_ids)].copy()
    logger.info("Single-agent filter: %d -> %d pairs", len(pairs_df), len(filtered))
    return filtered


def merge_duplicates(
    pairs_df: pd.DataFrame,
    binary_strategy: str = "majority",
    mic_strategy: str = "median",
) -> pd.DataFrame:
    """Merge duplicate measurements for the same (isolate_id, drug_id).

    Binary label strategy (``binary_strategy``):
        * ``"majority"``: majority vote; exact S/R ties are dropped.

    MIC strategy (``mic_strategy``):
        * ``"median"``: take the median MIC value.
    """
    group_cols = ["isolate_id", "drug_id"]
    if pairs_df.duplicated(subset=group_cols).sum() == 0:
        logger.info("No duplicate measurements found")
        return pairs_df

    agg: dict = {}
    base_cols = group_cols.copy()

    # binary label
    if "label_bin" in pairs_df.columns:
        if binary_strategy == "majority":
            grouped_labels = (
                pairs_df.groupby(group_cols, sort=False)["label_bin"]
                .agg(label_sum="sum", label_count="count", label_nunique="nunique")
                .reset_index()
            )
            tie_mask = (
                grouped_labels["label_nunique"].gt(1)
                & grouped_labels["label_sum"].mul(2).eq(grouped_labels["label_count"])
            )
            n_ties = int(tie_mask.sum())
            if n_ties:
                logger.warning(
                    "Dropping %d isolate-drug pairs with tied binary labels during duplicate merge",
                    n_ties,
                )
            grouped_labels = grouped_labels.loc[~tie_mask, group_cols + ["label_sum", "label_count"]].copy()
            grouped_labels["label_bin"] = (
                grouped_labels["label_sum"].mul(2).gt(grouped_labels["label_count"])
            ).astype(int)
            label_df = grouped_labels[group_cols + ["label_bin"]]
        else:
            agg["label_bin"] = "first"
            label_df = None
    else:
        label_df = None

    # MIC
    if "mic" in pairs_df.columns:
        if mic_strategy == "median":
            agg["mic"] = "median"
        else:
            agg["mic"] = "first"

    # Other columns: keep first
    for col in pairs_df.columns:
        if col not in group_cols and col not in agg:
            agg[col] = "first"

    n_before = len(pairs_df)
    if agg:
        merged = pairs_df.groupby(group_cols, as_index=False, sort=False).agg(agg)
    else:
        merged = pairs_df[base_cols].drop_duplicates().reset_index(drop=True)

    if label_df is not None:
        keep_cols = [col for col in merged.columns if col != "label_bin"]
        merged = merged[keep_cols].merge(label_df, on=group_cols, how="inner")

    logger.info("Duplicate merge: %d -> %d pairs", n_before, len(merged))
    return merged
