"""Generate result tables (CSV)."""

import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from ..utils.io import save_table, ensure_dir

logger = logging.getLogger(__name__)


def generate_dataset_stats_table(
    pairs_df: pd.DataFrame,
    drugs_df: pd.DataFrame,
    isolates_df: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    """Dataset statistics summary."""
    stats = {
        "n_pairs": len(pairs_df),
        "n_drugs": drugs_df["drug_id"].nunique(),
        "n_isolates": isolates_df["isolate_id"].nunique(),
        "n_species": isolates_df["species"].nunique() if "species" in isolates_df.columns else 0,
        "label_1_frac": float((pairs_df["label_bin"] == 1).mean()) if "label_bin" in pairs_df.columns else None,
    }
    df = pd.DataFrame([stats])
    save_table(df, output_path)
    return df


def generate_main_results_table(
    all_results: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> pd.DataFrame:
    """Rows = experiments, columns = split×metric."""
    rows = []
    for exp_name, splits_dict in all_results.items():
        row: Dict[str, Any] = {"experiment": exp_name}
        for split_name, metrics in splits_dict.items():
            if isinstance(metrics, dict):
                for mname, mval in metrics.items():
                    row[f"{split_name}/{mname}"] = mval
            else:
                row[split_name] = metrics
        rows.append(row)
    df = pd.DataFrame(rows)
    ensure_dir(output_path.parent)
    save_table(df, output_path)
    return df


def generate_worst_group_table(
    all_results: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> pd.DataFrame:
    """Avg, worst-group, and gap per experiment."""
    rows = []
    for exp, data in all_results.items():
        rob = data.get("robustness", {})
        rows.append({
            "experiment": exp,
            "avg_metric": rob.get("avg_metric"),
            "worst_group_metric": rob.get("worst_group_metric"),
            "group_gap": rob.get("group_gap"),
            "worst_group_id": rob.get("worst_group_id"),
        })
    df = pd.DataFrame(rows)
    ensure_dir(output_path.parent)
    save_table(df, output_path)
    return df


def generate_per_group_table(
    robustness_results: Dict[str, Any],
    output_path: Path,
) -> pd.DataFrame:
    """Per-group metric values."""
    per_group = robustness_results.get("per_group", {})
    df = pd.DataFrame([
        {"group": k, "metric": v} for k, v in per_group.items()
    ])
    ensure_dir(output_path.parent)
    save_table(df, output_path)
    return df
