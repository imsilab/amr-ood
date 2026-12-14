"""Build the final isolate-drug pair dataset."""

import logging
from typing import Optional

import pandas as pd

from .clean import filter_species, filter_single_agent, merge_duplicates
from ..utils.io import normalize_identifier_columns

logger = logging.getLogger(__name__)


def build_pair_dataset(
    pairs_df: pd.DataFrame,
    drugs_df: pd.DataFrame,
    isolates_df: pd.DataFrame,
    genome_df: Optional[pd.DataFrame],
    config: dict,
) -> pd.DataFrame:
    """Construct the cleaned, merged pair dataset.

    Steps:
    1. Filter by species (if configured).
    2. Filter single-agent drugs (if configured).
    3. Merge duplicate measurements.
    4. Validate referential integrity.
    5. Attach species column.
    """
    df = normalize_identifier_columns(pairs_df.copy())
    drugs_df = normalize_identifier_columns(drugs_df.copy())
    isolates_df = normalize_identifier_columns(isolates_df.copy())

    # 1. Species filter
    species = config.get("species_filter")
    df = filter_species(df, isolates_df, species)

    # 2. Single-agent filter
    if config.get("single_agent_only", False):
        df = filter_single_agent(df, drugs_df)

    # 3. Merge duplicates
    merge_cfg = config.get("duplicate_merge", {})
    df = merge_duplicates(
        df,
        binary_strategy=merge_cfg.get("binary", "majority"),
        mic_strategy=merge_cfg.get("mic", "median"),
    )

    # 4. Referential integrity
    valid_drugs = set(drugs_df["drug_id"])
    valid_isolates = set(isolates_df["isolate_id"])

    bad_drugs = set(df["drug_id"]) - valid_drugs
    bad_isolates = set(df["isolate_id"]) - valid_isolates

    if bad_drugs:
        logger.warning("Dropping %d pairs with unknown drug_ids: %s", len(bad_drugs), list(bad_drugs)[:5])
        df = df[df["drug_id"].isin(valid_drugs)]
    if bad_isolates:
        logger.warning("Dropping %d pairs with unknown isolate_ids: %s", len(bad_isolates), list(bad_isolates)[:5])
        df = df[df["isolate_id"].isin(valid_isolates)]

    # 5. Attach species for convenience
    if "species" not in df.columns:
        species_map = isolates_df.drop_duplicates("isolate_id").set_index("isolate_id")["species"]
        df["species"] = df["isolate_id"].map(species_map)

    df = df.reset_index(drop=True)

    # Summary
    n_iso = df["isolate_id"].nunique()
    n_drug = df["drug_id"].nunique()
    label_counts = df["label_bin"].value_counts().to_dict()
    logger.info(
        "Pair dataset built: %d pairs, %d isolates, %d drugs, labels=%s",
        len(df), n_iso, n_drug, label_counts,
    )
    return df
