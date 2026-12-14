"""Model-free baseline for AMR-OOD.

A single-variable predictor that uses no chemistry, no genotype, and no fitted
model: the training-period resistance rate of the (species, drug) cell, backing
off to a logit-additive combination of the species and drug marginals wherever
that cell is unobserved. It is evaluated on exactly the folds the trained models
are evaluated on, so it establishes how much of each reported score is
attainable from label statistics alone.

    python scripts/model_free_baseline.py --out results/model_free_baseline.json

Notes
-----
* The species vocabulary reproduces the runner's: it is built once over the
  whole isolate table, keeping species with at least SPECIES_MIN_COUNT isolates
  corpus-wide and pooling the rest as OTHER, so the baseline sees the same
  79-way isolate representation the networks see. ``--raw-species`` instead uses
  the unbinned species string, which upper-bounds what a lookup of this form can
  do.
* For a drug absent from training, the (species, drug) cell and the drug
  marginal are both unobserved, so the score reduces to the species marginal.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("baseline")

SPECIES_MIN_COUNT = 100          # matches run_robustness_experiments.py
ALPHA = 10.0                     # Laplace weight toward the coarser level
MIN_CELL = 5                     # (species, drug) observations before the cell is trusted
SEED = 42
CUTOFFS = [2003, 2005, 2008, 2010, 2013]
GENE_SOURCES = ["bvbrc_all", "ncbi", "ebi"]
GROUP = {
    "armd_stanford": "armd", "ebi_amr_portal": "ebi",
    "ncbi_pathogen_ftp": "ncbi", "ncbi_ast": "ncbi",
    "bvbrc": "bvbrc_all", "bvbrc_expansion": "bvbrc_all", "bvbrc_tb": "bvbrc_all",
    "bvbrc_cold_drug": "bvbrc_all", "arcadia_ecoli_7000": "bvbrc_all",
}


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class RateLookup:
    """P(resistant | species, drug) from the training fold only."""

    def __init__(self, alpha: float = ALPHA, min_cell: int = MIN_CELL):
        self.alpha, self.min_cell = alpha, min_cell

    def fit(self, df: pd.DataFrame) -> "RateLookup":
        y = df["label_bin"].to_numpy(float)
        self.p_g = float(y.mean()) if len(y) else 0.5

        g = df.groupby("drug_id")["label_bin"].agg(["sum", "size"])
        self.p_d = ((g["sum"] + self.alpha * self.p_g)
                    / (g["size"] + self.alpha)).to_dict()

        g = df.groupby("species")["label_bin"].agg(["sum", "size"])
        self.p_s = ((g["sum"] + self.alpha * self.p_g)
                    / (g["size"] + self.alpha)).to_dict()

        g = df.groupby(["species", "drug_id"])["label_bin"].agg(["sum", "size"])
        g = g[g["size"] >= self.min_cell]
        prior = np.array([self.p_d.get(d, self.p_g) for _, d in g.index])
        self.p_sd = dict(zip(g.index,
                             (g["sum"].to_numpy() + self.alpha * prior)
                             / (g["size"].to_numpy() + self.alpha)))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        base = _logit(self.p_g)
        out = np.empty(len(df))
        sp = df["species"].to_numpy()
        dr = df["drug_id"].to_numpy()
        for i in range(len(df)):
            cell = self.p_sd.get((sp[i], dr[i]))
            if cell is not None:
                out[i] = cell
            else:
                out[i] = _sigmoid(_logit(self.p_s.get(sp[i], self.p_g))
                                  + _logit(self.p_d.get(dr[i], self.p_g)) - base)
        return out


def score(y, p) -> dict:
    y = np.asarray(y, int)
    if len(y) == 0 or y.min() == y.max():
        return {"auroc": None, "auprc": None, "mcc": None, "pairs": int(len(y))}
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "auprc": round(float(average_precision_score(y, p)), 4),
        "mcc": round(float(matthews_corrcoef(y, (p >= 0.5).astype(int))), 4),
        "pairs": int(len(y)),
        "positive_rate": round(float(y.mean()), 4),
    }


def evaluate(train: pd.DataFrame, test: pd.DataFrame, keys=("drug_id", "scaffold")) -> dict:
    """Fit on train, score test overall and on each novelty key's subgroups."""
    p = RateLookup().fit(train).predict(test)
    out = {"pooled": score(test["label_bin"], p)}
    for k in keys:
        if k not in test.columns:
            continue
        seen_vals = set(train[k].dropna().unique())
        m = test[k].isin(seen_vals).to_numpy()
        name = "drug" if k == "drug_id" else "scaffold"
        out[f"{name}_seen"] = score(test["label_bin"][m], p[m])
        out[f"{name}_unseen"] = score(test["label_bin"][~m], p[~m])
        out[f"{name}_pi_unseen"] = round(float((~m).mean()), 4)
    return out


def matched_random(df: pd.DataFrame, n_train: int, n_test: int, seed: int = SEED):
    """Uniform split reproducing the temporal fold cardinalities."""
    idx = np.random.default_rng(seed).permutation(len(df))
    return df.iloc[idx[:n_train]], df.iloc[idx[n_train:n_train + n_test]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="amr_ood/data/merged_v6/raw")
    ap.add_argument("--out", default="results/model_free_baseline.json")
    ap.add_argument("--raw-species", action="store_true",
                    help="use the unbinned species string instead of the "
                         "runner's >=100-isolate vocabulary")
    ap.add_argument("--skip-structural", action="store_true")
    args = ap.parse_args()

    raw = Path(args.data_dir)
    log.info("loading %s", raw)
    pairs = pd.read_csv(raw / "pairs.csv",
                        usecols=["isolate_id", "drug_id", "label_bin", "source_dataset"],
                        low_memory=False)
    iso = pd.read_csv(raw / "isolates.csv",
                      usecols=["isolate_id", "species", "collection_year"],
                      low_memory=False)
    pairs["group"] = pairs["source_dataset"].map(GROUP)
    pairs = pairs.merge(iso, on="isolate_id", how="left")
    log.info("%d pairs, %d with a year", len(pairs), int(pairs.collection_year.notna().sum()))

    # Species vocabulary: built once over the whole isolate table, exactly as
    # run_robustness_experiments.py does, so every source sees the same 79 way
    # split and the baseline matches the networks' isolate representation.
    if not args.raw_species:
        sp = iso["species"].astype(str).str.lower().str.strip()
        counts = sp.value_counts()
        keep = set(counts[counts >= SPECIES_MIN_COUNT].index)
        log.info("species vocabulary: %d kept (>= %d isolates) + OTHER = %d dims",
                 len(keep), SPECIES_MIN_COUNT, len(keep) + 1)
        norm = pairs["species"].astype(str).str.lower().str.strip()
        pairs["species"] = np.where(norm.isin(keep), norm, "OTHER")

    drugs = pd.read_csv(raw / "drugs.csv")
    sys.path.insert(0, "src")
    from amrood.chemistry.scaffold import compute_scaffolds_table
    scaf = compute_scaffolds_table(drugs)
    scol = "scaffold" if "scaffold" in scaf.columns else scaf.columns[-1]
    pairs = pairs.merge(scaf[["drug_id", scol]].rename(columns={scol: "scaffold"}),
                        on="drug_id", how="left")

    results = {"config": {"alpha": ALPHA, "min_cell": MIN_CELL,
                          "species_vocab": "raw" if args.raw_species
                          else f">= {SPECIES_MIN_COUNT} isolates + OTHER"},
               "temporal": {}, "structural": {}}

    for src in GENE_SOURCES + ["armd"]:
        d = pairs[pairs.group == src].copy()
        dated = d[d.collection_year.notna()].copy()
        dated["collection_year"] = dated.collection_year.astype(int)
        log.info("%s: %d pairs (%d dated), %d species, %d drugs",
                 src, len(d), len(dated), d.species.nunique(), d.drug_id.nunique())

        for tau in CUTOFFS:
            tr = dated[dated.collection_year <= tau]
            te = dated[dated.collection_year >= tau + 2]
            if len(tr) == 0 or len(te) == 0:
                continue
            cell = evaluate(tr, te)
            rtr, rte = matched_random(dated, len(tr), len(te))
            cell["matched_random"] = evaluate(rtr, rte)["pooled"]
            if cell["pooled"]["auroc"] and cell["matched_random"]["auroc"]:
                cell["delta"] = round(cell["matched_random"]["auroc"]
                                      - cell["pooled"]["auroc"], 4)
            cell["train_pairs"], cell["test_pairs"] = len(tr), len(te)
            results["temporal"][f"{src}_cut{tau}"] = cell
            log.info("  tau=%d  pooled %.3f  seen %s  unseen %s  (rand %.3f)",
                     tau, cell["pooled"]["auroc"],
                     cell["drug_seen"]["auroc"], cell["drug_unseen"]["auroc"],
                     cell["matched_random"]["auroc"])

        if args.skip_structural:
            continue
        from amrood.chemistry.mmp import find_local_edit_pairs_extended
        from amrood.splits.cold_drug_split import cold_drug_split
        from amrood.splits.scaffold_split import scaffold_cold_split
        from amrood.splits.local_edit_split import local_edit_cold_split
        d = d.reset_index(drop=True)
        dsrc = drugs[drugs.drug_id.isin(d.drug_id.unique())]
        edges = find_local_edit_pairs_extended(dsrc, compute_scaffolds_table(dsrc),
                                               min_tanimoto=0.4)
        for name, fn in [("cold_drug", lambda: cold_drug_split(d, seed=SEED)),
                         ("scaffold_cold",
                          lambda: scaffold_cold_split(d, compute_scaffolds_table(dsrc),
                                                      seed=SEED)),
                         ("local_edit_cold",
                          lambda: local_edit_cold_split(d, edges, seed=SEED))]:
            try:
                sp = fn()
            except Exception as exc:                      # noqa: BLE001
                log.warning("  %s %s failed: %s", src, name, exc)
                continue
            tr, te = d.loc[sp["train"]], d.loc[sp["test"]]
            cell = evaluate(tr, te)
            cell["train_pairs"], cell["test_pairs"] = len(tr), len(te)
            results["structural"][f"{src}_{name}"] = cell
            log.info("  %-16s pooled %s  (%d/%d pairs)", name,
                     cell["pooled"]["auroc"], len(tr), len(te))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    log.info("wrote %s", out)

    # ---- aggregate the way the paper aggregates -------------------------
    # ARMD is excluded from every temporal figure in the paper, so it must be
    # excluded here too or the column stops being comparable to the ERM ones.
    t = {k: v for k, v in results["temporal"].items() if not k.startswith("armd")}
    def avg(path):
        v = []
        for c in t.values():
            x = c
            for k in path:
                x = x.get(k) if isinstance(x, dict) else None
                if x is None:
                    break
            if isinstance(x, (int, float)):
                v.append(x)
        return round(float(np.mean(v)), 4) if v else None

    print("\n" + "=" * 68)
    print(f"MODEL-FREE BASELINE, mean over {len(t)} source x cutoff cells")
    print("=" * 68)
    for lbl, path in [("pooled temporal", ("pooled", "auroc")),
                      ("  drug seen", ("drug_seen", "auroc")),
                      ("  drug unseen", ("drug_unseen", "auroc")),
                      ("  scaffold seen", ("scaffold_seen", "auroc")),
                      ("  scaffold unseen", ("scaffold_unseen", "auroc")),
                      ("matched random", ("matched_random", "auroc")),
                      ("pooled AUPRC", ("pooled", "auprc"))]:
        print(f"  {lbl:20s} {avg(path)}")
    print(f"  {'temporal Delta':20s} {avg(('delta',))}")
    s = results["structural"]
    if s:
        print("\n  structural (pooled AUROC)")
        for k, v in s.items():
            print(f"    {k:28s} {v['pooled']['auroc']}")


if __name__ == "__main__":
    main()
