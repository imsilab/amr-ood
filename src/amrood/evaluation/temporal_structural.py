"""Temporal-structural subgroup analysis.

After a temporal split, classifies test drugs into structural subgroups
(seen/unseen scaffold, cold_edit/cold_no_edit/warm) and computes per-subgroup metrics.

OOD definition (edit subgroups)
--------------------------------
A drug is **cold** if it does NOT appear in the training drug set (i.e. it only
appears in the test period).  A drug is **warm** if it appeared in training too.

  cold_edit      : cold drug that has ≥1 MMP edit-partner in the train set
                   → TRUE local-edit OOD: model must extrapolate from a
                     structurally close analogue it has seen.
  cold_no_edit   : cold drug with NO MMP edit-partner in the train set
                   → pure temporal OOD (no structural anchor).
  warm_edit      : warm drug (seen in train) with ≥1 MMP edit-partner in train
                   → structurally interpolated; NOT OOD.
  warm_no_edit   : warm drug with no edit-partner in train
                   → in-distribution baseline.

The key comparison is **cold_edit vs cold_no_edit**: does having a
structurally similar training drug improve generalisation?
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_temporal_structural_subgroups(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    test_drug_ids: np.ndarray,
    train_drug_ids: np.ndarray,
    scaffolds_df: pd.DataFrame,
    edit_pairs_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Classify test drugs into seen/unseen structural subgroups.

    Subgroups computed
    ------------------
    Scaffold subgroups (unchanged):

    * **seen_scaffold** / **unseen_scaffold** – whether the drug's
      Bemis-Murcko scaffold appeared in training.

    Edit subgroups (redefined – see module docstring):

    * **cold_edit**    – cold drug + ≥1 MMP partner in train  (TRUE local-edit OOD)
    * **cold_no_edit** – cold drug + no MMP partner in train   (pure temporal OOD)
    * **warm_edit**    – warm drug + ≥1 MMP partner in train   (interpolated, not OOD)
    * **warm_no_edit** – warm drug + no MMP partner in train   (in-distribution)

    Returns
    -------
    Dict with per-subgroup metric dictionaries and group-level summary.
    """
    from .metrics_classification import compute_classification_metrics

    # Build scaffold lookup
    drug_scaffold: Dict[str, str] = {}
    for _, row in scaffolds_df.iterrows():
        scaf = row.get("scaffold")
        if isinstance(scaf, str):
            drug_scaffold[row["drug_id"]] = scaf

    train_drugs_set = set(str(d) for d in train_drug_ids)
    train_scaffolds = {drug_scaffold[d] for d in train_drugs_set if d in drug_scaffold}

    # ── Scaffold subgroups ───────────────────────────────────────────
    scaffold_group = np.array([
        "seen_scaffold"
        if drug_scaffold.get(str(d), "__NONE__") in train_scaffolds
        else "unseen_scaffold"
        for d in test_drug_ids
    ])

    result: Dict[str, Any] = {"scaffold_subgroups": {}, "edit_subgroups": {}}

    for label in ("seen_scaffold", "unseen_scaffold"):
        mask = scaffold_group == label
        n = int(mask.sum())
        if n < 5:
            result["scaffold_subgroups"][label] = {"auroc": None, "auprc": None, "n_samples": n}
            continue
        m = compute_classification_metrics(y_true[mask], y_prob[mask])
        result["scaffold_subgroups"][label] = {
            "auroc": m.get("auroc"),
            "auprc": m.get("auprc"),
            "mcc": m.get("mcc"),
            "n_samples": n,
            "n_drugs": len(set(test_drug_ids[mask])),
        }

    # ── Edit subgroups (redefined) ───────────────────────────────────
    if edit_pairs_df is not None and len(edit_pairs_df) > 0:
        # Build edit neighbours per drug
        from collections import defaultdict
        edit_neighbours: dict = defaultdict(set)
        for _, row in edit_pairs_df.iterrows():
            edit_neighbours[str(row["drug_id_a"])].add(str(row["drug_id_b"]))
            edit_neighbours[str(row["drug_id_b"])].add(str(row["drug_id_a"]))

        def _classify(d: str) -> str:
            d = str(d)
            is_warm = d in train_drugs_set
            has_edit = any(nb in train_drugs_set for nb in edit_neighbours.get(d, set()))
            if is_warm:
                return "warm_edit" if has_edit else "warm_no_edit"
            else:
                return "cold_edit" if has_edit else "cold_no_edit"

        edit_group = np.array([_classify(d) for d in test_drug_ids])

        # Ordered so the most important subgroups appear first in output
        for label in ("cold_edit", "cold_no_edit", "warm_edit", "warm_no_edit"):
            mask = edit_group == label
            n = int(mask.sum())
            if n < 5:
                result["edit_subgroups"][label] = {"auroc": None, "auprc": None, "n_samples": n}
                continue
            m = compute_classification_metrics(y_true[mask], y_prob[mask])
            result["edit_subgroups"][label] = {
                "auroc": m.get("auroc"),
                "auprc": m.get("auprc"),
                "mcc": m.get("mcc"),
                "n_samples": n,
                "n_drugs": len(set(test_drug_ids[mask])),
            }

        # Convenience summary: OOD gap = cold_edit AUROC - cold_no_edit AUROC
        cold_edit_auroc = result["edit_subgroups"].get("cold_edit", {}).get("auroc")
        cold_no_edit_auroc = result["edit_subgroups"].get("cold_no_edit", {}).get("auroc")
        if cold_edit_auroc is not None and cold_no_edit_auroc is not None:
            result["cold_edit_ood_gap"] = round(cold_edit_auroc - cold_no_edit_auroc, 4)
        else:
            result["cold_edit_ood_gap"] = None

    logger.info(
        "temporal_structural_subgroups: scaffold=%s, edit=%s",
        {k: v.get("n_samples", 0) for k, v in result["scaffold_subgroups"].items()},
        {k: v.get("n_samples", 0) for k, v in result.get("edit_subgroups", {}).items()},
    )
    return result
