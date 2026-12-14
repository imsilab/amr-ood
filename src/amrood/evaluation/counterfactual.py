"""Counterfactual stability metrics for edit-aware evaluation."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_counterfactual_metrics(
    pred_df: pd.DataFrame,
    edit_pairs: pd.DataFrame,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Counterfactual Flip Rate, Directional Error Rate, Local Sensitivity Score.

    Parameters
    ----------
    pred_df : DataFrame
        Columns: ``isolate_id``, ``drug_id``, ``y_prob``, ``y_true``.
    edit_pairs : DataFrame
        Columns: ``drug_id_a``, ``drug_id_b``.
    """
    if pred_df.empty or edit_pairs.empty:
        return {"cfr": float("nan"), "der": float("nan"), "lss": float("nan")}

    # Lookup
    lookup: Dict = {}
    for _, r in pred_df.iterrows():
        lookup[(r["isolate_id"], r["drug_id"])] = (r["y_prob"], r["y_true"])

    iso_drugs: Dict[str, set] = {}
    for k in lookup:
        iso_drugs.setdefault(k[0], set()).add(k[1])

    cfr_total = cfr_flips = der_total = der_errors = 0
    lss_diffs: list = []

    for _, ep in edit_pairs.iterrows():
        da, db = ep["drug_id_a"], ep["drug_id_b"]
        for iso, drugs in iso_drugs.items():
            if da not in drugs or db not in drugs:
                continue
            pa, ta = lookup[(iso, da)]
            pb, tb = lookup[(iso, db)]

            lss_diffs.append(abs(pa - pb))

            if ta == tb:
                cfr_total += 1
                if (pa >= threshold) != (pb >= threshold):
                    cfr_flips += 1
            else:
                der_total += 1
                p_res = pa if ta > tb else pb
                p_sus = pb if ta > tb else pa
                if p_res < p_sus:
                    der_errors += 1

    return {
        "cfr": cfr_flips / cfr_total if cfr_total else float("nan"),
        "der": der_errors / der_total if der_total else float("nan"),
        "lss": float(np.mean(lss_diffs)) if lss_diffs else float("nan"),
    }
