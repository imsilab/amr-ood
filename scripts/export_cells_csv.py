"""Flatten the merged per-cell results into two CSVs.

The nested per-cell JSON is awkward to inspect. This emits the same content as
flat tables:

    cells.csv     one row per experiment cell, with the selected hyperparameters
                  and every novelty-key subgroup expanded into columns
    per_seed.csv  one row per (cell, seed), carrying that seed's test metrics

Between them they carry every field Appendix D of the supplement says a cell
records: fold sizes, bacterial input dimension, selected hyperparameters,
validation score, per-seed test metrics, the subgroup scores and supports, and
wall-clock training time.

    python scripts/export_cells_csv.py --out results/merged_csv
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("export")

ID_COLS = ["exp_id", "goal", "source_group", "split", "cutoff", "use_genome",
           "loss", "model", "bact_dim"]
SIZE_COLS = ["train_size", "val_size", "test_size", "n_seeds", "train_time_s"]
METRIC_COLS = ["test_auroc", "test_auroc_std", "test_auprc", "test_auprc_std",
               "test_mcc", "test_mcc_std", "val_auroc"]
HP_FIELDS = ["learning_rate", "weight_decay", "dropout", "hidden_size",
             "fusion_hidden", "batch_size", "gnn_hidden", "gnn_layers"]
SUBGROUP_FIELDS = ["auroc", "auroc_std", "auprc", "auprc_std", "mcc", "mcc_std",
                   "pairs", "drugs"]


def flatten(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells, seeds = [], []
    keys: set[str] = set()
    for r in rows:
        keys.update((r.get("subgroups") or {}).keys())
    keys = sorted(keys)

    for r in rows:
        row = {c: r.get(c) for c in ID_COLS + SIZE_COLS + METRIC_COLS}
        for f in HP_FIELDS:
            row[f"hp_{f}"] = (r.get("best_hp") or {}).get(f)
        subs = r.get("subgroups") or {}
        for k in keys:
            s = subs.get(k) or {}
            for f in SUBGROUP_FIELDS:
                row[f"{k}_{f}"] = s.get(f)
        cells.append(row)

        for ps in r.get("per_seed") or []:
            srow = {"exp_id": r.get("exp_id")}
            srow.update({k: v for k, v in ps.items() if k != "subgroups"})
            ssub = ps.get("subgroups") or {}
            for k in keys:
                s = ssub.get(k) or {}
                for f in ("auroc", "auprc", "mcc", "pairs"):
                    srow[f"{k}_{f}"] = s.get(f)
            seeds.append(srow)

    return pd.DataFrame(cells), pd.DataFrame(seeds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default="results/robustness/merged_all")
    ap.add_argument("--out", default="results/merged_csv")
    args = ap.parse_args()

    rows: list[dict] = []
    for goal in ("goal_A", "goal_B"):
        p = Path(args.merged) / goal / "all_results.json"
        if not p.exists():
            log.warning("missing %s", p)
            continue
        part = json.load(open(p))
        log.info("%s: %d cells", goal, len(part))
        rows.extend(part)

    cells, seeds = flatten(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "cells.csv", index=False)
    seeds.to_csv(out / "per_seed.csv", index=False)

    log.info("cells.csv    %d rows x %d cols  (%.1f MB)", len(cells),
             cells.shape[1], (out / "cells.csv").stat().st_size / 1e6)
    log.info("per_seed.csv %d rows x %d cols  (%.1f MB)", len(seeds),
             seeds.shape[1], (out / "per_seed.csv").stat().st_size / 1e6)
    miss = [c for c in ID_COLS + SIZE_COLS if cells[c].isna().all()]
    if miss:
        log.warning("columns empty in every row: %s", miss)


if __name__ == "__main__":
    main()
