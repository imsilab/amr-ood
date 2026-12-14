"""Edit-type stratified evaluation: per-coarse_edit_family metrics."""

import logging
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_edit_type_stratified_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    test_drug_ids: np.ndarray,
    edit_pairs_df: pd.DataFrame,
    min_samples: int = 5,
) -> pd.DataFrame:
    """Compute AUROC per coarse edit family for test samples.

    Each test drug is mapped to its edit families via *edit_pairs_df*.
    Drugs that appear in multiple families are assigned to their most
    frequent one.

    Parameters
    ----------
    y_true, y_prob : test labels and predicted probabilities.
    test_drug_ids : ``(n_test,)`` drug id per sample.
    edit_pairs_df : local-edit pairs with ``drug_id_a``, ``drug_id_b``,
        ``coarse_edit_family`` columns.
    min_samples : groups with fewer samples are excluded.

    Returns
    -------
    DataFrame with ``edit_family, auroc, auprc, mcc, n_samples, n_pos, n_neg``.
    """
    from .metrics_classification import compute_stratified_metrics

    # Drug → set of families
    drug_families: dict = defaultdict(list)
    for _, row in edit_pairs_df.iterrows():
        fam = row.get("coarse_edit_family", "other_local_edit")
        drug_families[row["drug_id_a"]].append(fam)
        drug_families[row["drug_id_b"]].append(fam)

    # Pick most common family per drug
    drug_primary_family: dict = {}
    for drug, fams in drug_families.items():
        counts: dict = {}
        for f in fams:
            counts[f] = counts.get(f, 0) + 1
        drug_primary_family[drug] = max(counts, key=counts.get)  # type: ignore[arg-type]

    # Assign family label per test sample
    family_labels = np.array([
        drug_primary_family.get(str(d), "no_edit_pair")
        for d in test_drug_ids
    ])

    result = compute_stratified_metrics(
        y_true, y_prob, family_labels, min_samples=min_samples,
    )
    # Rename 'group' column
    if "group" in result.columns:
        result = result.rename(columns={"group": "edit_family"})

    logger.info("edit_type_stratified: %d families with >= %d samples", len(result), min_samples)
    return result
