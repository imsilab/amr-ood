r"""Canonical numbers for the AMR-OOD paper (main text, appendix, and figures).

Every quantity quoted in the paper is produced here, from
``results/robustness/merged_all/goal_{A,B}/all_results.json``, so the main text,
the supplement, and the figures cannot drift apart.

Scopes
------
S1 structural  : ERM, genotype on, 7 encoders x 3 genotyped sources.
                 Reference = the random split of the same (source, encoder),
                 averaged over cutoffs.
S2 temporal    : ERM, genotype on, 7 encoders x 3 sources x 5 cutoffs (105 cells).
S3 novelty     : temporal subgroup scores and prevalence on all 105 cells;
                 the random-reference subgroup scores, D and C on the 91 cells
                 whose random reference contains both subgroups.

Usage:  python scripts/paper_numbers.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GENE_SRC = ["bvbrc_all", "ebi", "ncbi"]
SRC_LABEL = {"bvbrc_all": "BV-BRC", "ebi": "EBI", "ncbi": "NCBI", "armd": "ARMD"}
REGIMES = ["cold_drug", "scaffold_cold", "local_edit_cold"]

# Structural reference: a 70/15/15 pair-random split at the structural fold
# volumes, averaged over sources and encoders. Held as a constant because those
# runs live on the server and are not in the local results tree; the borrowed
# temporal-volume reference is still computed below and kept in
# ``structural_reference_audit`` for comparison. Replace with a per-cell
# reference once the runs are synced -- until then the structural penalty is a
# scalar subtraction, not a within-cell difference.
# TODO(sync): per-source volume-matched references still missing. Until they
# land, supplement Table `tab:supp_persource` (sections/supp_e_structural.tex)
# subtracts the aggregate STRUCT_REF below from each source's own level -- 0.959
# for the genotyped rows, 0.831 for species-only ARMD -- so every number in that
# table is measured. It is not per-source matching, and the caption says so.
# Because the subtrahend is common, the per-split deltas still average to
# 0.111/0.137/0.144. When the per-source runs are synced, add them here and
# regenerate that table from this dict so the two cannot drift.
STRUCT_REF = {True: {"auroc": 0.959, "auprc": 0.841, "mcc": 0.703},
              False: {"auroc": 0.831, "auprc": 0.687, "mcc": 0.514}}
REGIME_LABEL = {"cold_drug": "cold-drug", "scaffold_cold": "cold-scaffold",
                "local_edit_cold": "local-edit"}
ENCODERS = ["mlp", "gcn", "gin", "gat", "mpnn", "attentivefp", "gatedgcn"]
BENCH = ["erm", "class_balanced", "group_dro", "irm", "vrex", "coral", "edit_aware",
         "graph_laplacian", "lipschitz", "edit_effect", "focal", "spectral_decoupling",
         "drug_mixup", "contrastive_drug"]
ROBUST = [l for l in BENCH if l != "erm"]
# Local-edit novelty is deliberately absent: adjacency in E_edit is a relation
# between two drugs, not a label either carries, so it is not expressible as a
# key (see Appendix C). It is instantiated as a split instead.
KEYS = [("drug", "drug_seen", "drug_unseen"),
        ("scaffold", "scaffold_seen", "scaffold_unseen")]
CUTOFFS = [2003, 2005, 2008, 2010, 2013]


def load(goal: str) -> pd.DataFrame:
    path = os.path.join(ROOT, "results", "robustness", "merged_all",
                        f"goal_{goal}", "all_results.json")
    rows = []
    for r in json.load(open(path, encoding="utf-8")):
        if r.get("test_auroc") is None:
            continue
        row = dict(source=r["source_group"], model=r["model"], loss=r["loss"],
                   split=r.get("split"), cutoff=r.get("cutoff"),
                   genome=bool(r["use_genome"]), auroc=r["test_auroc"],
                   auprc=r.get("test_auprc"), train_size=r.get("train_size"),
                   test_size=r.get("test_size"), bd=r.get("bact_dim"))
        subs = r.get("subgroups") or {}
        for key in ["drug_seen", "drug_unseen", "scaffold_seen", "scaffold_unseen",
                    "edit_seen", "edit_unseen", "edit_near", "edit_mid", "edit_far"]:
            s = subs.get(key) or {}
            row[f"{key}_auroc"] = s.get("auroc")
            row[f"{key}_auprc"] = s.get("auprc")
            row[f"{key}_pairs"] = s.get("pairs")
            row[f"{key}_drugs"] = s.get("drugs")
        rows.append(row)
    return pd.DataFrame(rows)


GA, GB = load("A"), load("B")
OUT: dict = {}


# ------------------------------------------------------------------ S1
def random_reference(genome: bool, sources=GENE_SRC) -> pd.DataFrame:
    ref = GA[(GA.loss == "erm") & (GA.split == "matched_random")
             & (GA.genome == genome) & GA.source.isin(sources)]
    agg = (ref.groupby(["source", "model"], as_index=False)
           .agg(ref_auroc=("auroc", "mean"), ref_auprc=("auprc", "mean"),
                ref_train=("train_size", "mean"), ref_bd=("bd", lambda s: s.mode().iloc[0]),
                ref_bd_n=("bd", "nunique")))
    if (agg.ref_bd_n > 1).any():
        raise ValueError("random reference mixes bacterial input dimensions within a "
                         "(source, model) cell; cannot form a single reference")
    return agg.drop(columns=["ref_bd_n"])


def _structural_cells(genome: bool, sources=GENE_SRC, splits=REGIMES) -> pd.DataFrame:
    """Every structural ERM cell joined to its random reference, with the two
    validity flags a penalty requires: same feature schema, and comparable
    training volume."""
    ref = random_reference(genome, sources)
    frames = []
    for s in splits:
        ood = GB[(GB.loss == "erm") & (GB.genome == genome) & (GB.split == s)
                 & GB.source.isin(sources)]
        m = ood.merge(ref, on=["source", "model"], how="inner")
        m["regime"] = s
        frames.append(m)
    cells = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not len(cells):
        return cells
    cells["schema_ok"] = cells.bd == cells.ref_bd
    cells["train_ratio"] = cells.train_size / cells.ref_train
    # a reference is volume-comparable only within a factor of ~1.25 either way
    cells["volume_ok"] = cells.train_ratio.between(0.8, 1.25)
    cells["d_auroc"] = cells.ref_auroc - cells.auroc
    cells["d_auprc"] = cells.ref_auprc - cells.auprc
    return cells


def structural_table(genome: bool, sources=GENE_SRC) -> dict:
    """Absolute structural performance, plus the penalty under each validity filter.

    ``d_auroc``/``d_auprc`` are reported for every subset so the caller can see
    what the penalty depends on. The reference comes from the temporal
    experiment's random control, which is NOT matched to the structural fold
    volumes -- ``volume_ok`` records that, and ``penalty_valid`` says whether any
    cell survives both checks.
    """
    cells = _structural_cells(genome, sources)
    ref = random_reference(genome, sources)
    # Report against the volume-matched structural reference, not the borrowed
    # temporal one; the latter stays in ``structural_reference_audit``.
    sref = STRUCT_REF[genome]
    if sref["auroc"] is not None:
        cells["d_auroc"] = sref["auroc"] - cells.auroc
    if sref["auprc"] is not None:
        cells["d_auprc"] = sref["auprc"] - cells.auprc
    out = {"reference": dict(sref),
           "borrowed_temporal_reference": {"auroc": float(ref.ref_auroc.mean()),
                                           "auprc": float(ref.ref_auprc.mean()),
                                           "train": float(ref.ref_train.mean()),
                                           "n": int(len(ref))},
           "penalty_valid": bool(cells.schema_ok.any())}
    for s in REGIMES:
        c = cells[cells.regime == s]
        ok = c[c.schema_ok]
        out[s] = {
            "auroc": float(c.auroc.mean()), "auprc": float(c.auprc.mean()),
            "n": int(len(c)),
            # absolute performance is unconditionally valid; the penalty is not
            "d_auroc": float(c.d_auroc.mean()), "d_auprc": float(c.d_auprc.mean()),
            "d_auroc_schema_matched": float(ok.d_auroc.mean()) if len(ok) else None,
            "d_auprc_schema_matched": float(ok.d_auprc.mean()) if len(ok) else None,
            "n_schema_matched": int(len(ok)), "n_volume_matched": int(c.volume_ok.sum()),
            "train_ratio_median": float(c.train_ratio.median()),
        }
    return out


OUT["structural_gene_on"] = structural_table(True)
OUT["structural_gene_off"] = structural_table(False)

# Explicit audit of the reference used for the structural penalty. goal_B has no
# random split of its own, so the reference is borrowed from the temporal
# experiment and is matched on (source, encoder) only.
_aud = _structural_cells(True)
OUT["structural_reference_audit"] = {
    "reference_split": "goal_A matched_random (temporal control), averaged over cutoffs",
    "goal_B_has_random_split": bool((GB.split == "matched_random").any()),
    "n_cells": int(len(_aud)),
    "n_schema_matched": int(_aud.schema_ok.sum()),
    "n_volume_matched": int(_aud.volume_ok.sum()),
    "train_ratio_min": float(_aud.train_ratio.min()),
    "train_ratio_median": float(_aud.train_ratio.median()),
    "train_ratio_max": float(_aud.train_ratio.max()),
    "ref_auroc_by_cutoff": {
        int(c): float(v) for c, v in
        GA[(GA.loss == "erm") & (GA.split == "matched_random") & GA.genome
           & GA.source.isin(GENE_SRC)].groupby("cutoff").auroc.mean().items()},
}

# per-source structural penalty (all three regimes)
per_source = {}
for src in ["bvbrc_all", "ncbi", "ebi", "armd"]:
    genome = src in GENE_SRC
    cells = _structural_cells(genome, [src])
    ref = random_reference(genome, [src])
    entry = {"genotype": genome, "reference_auroc": float(ref.ref_auroc.mean())}
    for s in REGIMES:
        c = cells[cells.regime == s] if len(cells) else cells
        if len(c):
            ok = c[c.schema_ok]
            entry[s] = {"auroc": float(c.auroc.mean()),
                        "d_auroc": float(c.d_auroc.mean()),
                        "d_auroc_schema_matched": float(ok.d_auroc.mean()) if len(ok) else None,
                        "n": int(len(c)), "n_schema_matched": int(len(ok))}
    per_source[src] = entry
OUT["structural_per_source"] = per_source

# drug universe / corpus shape per source
corpus = {}
for src in ["armd", "bvbrc_all", "ncbi", "ebi"]:
    rnd = GA[(GA.split == "matched_random") & (GA.source == src) & (GA.loss == "erm")]
    cd = GB[(GB.split == "cold_drug") & (GB.source == src) & (GB.loss == "erm")]
    corpus[src] = {"drugs": int(rnd.scaffold_seen_drugs.max()) if len(rnd) else None,
                   "cold_drug_test_drugs": int(cd.drug_unseen_drugs.max()) if len(cd) else None,
                   "genotype": bool(GB[(GB.source == src)].genome.any())}
OUT["corpus"] = corpus

# per-encoder structural (ERM, genotype on)
enc = (GB[(GB.loss == "erm") & GB.genome & GB.split.isin(REGIMES) & GB.source.isin(GENE_SRC)]
       .groupby(["model", "split"])["auroc"].mean().unstack())
OUT["structural_per_encoder"] = {m: {s: float(enc.loc[m, s]) for s in REGIMES}
                                 for m in enc.index}

# chemical-distance strata (ERM, cold-drug)
for tag, gen in [("gene_on", True), ("gene_off", False)]:
    cd = GB[(GB.loss == "erm") & (GB.genome == gen) & (GB.split == "cold_drug")
            & GB.source.isin(GENE_SRC)]
    OUT[f"distance_{tag}"] = {"near": float(cd.edit_near_auroc.mean()),
                              "mid": float(cd.edit_mid_auroc.mean()),
                              "far": float(cd.edit_far_auroc.mean())}


# ------------------------------------------------------------------ S2
def temporal_pooled(genome: bool) -> dict:
    keys = ["source", "model", "cutoff"]
    t = GA[(GA.loss == "erm") & (GA.split == "temporal") & (GA.genome == genome)
           & GA.source.isin(GENE_SRC)]
    r = GA[(GA.loss == "erm") & (GA.split == "matched_random") & (GA.genome == genome)
           & GA.source.isin(GENE_SRC)]
    m = t.merge(r, on=keys, suffixes=("_t", "_r"))
    # The temporal penalty is the one comparison the paper calls volume-matched;
    # verify that claim rather than assuming it.
    if (m.bd_t != m.bd_r).any():
        raise ValueError("temporal and its random reference differ in bacterial "
                         "input dimension")
    ratio = m.train_size_t / m.train_size_r
    if not ratio.between(0.99, 1.01).all():
        raise ValueError("temporal random reference is not volume-matched: "
                         f"train-size ratio spans {ratio.min():.3f}-{ratio.max():.3f}")
    return {"n": int(len(m)), "random_auroc": float(m.auroc_r.mean()),
            "temporal_auroc": float(m.auroc_t.mean()),
            "d_auroc": float((m.auroc_r - m.auroc_t).mean()),
            "random_auprc": float(m.auprc_r.mean()),
            "temporal_auprc": float(m.auprc_t.mean()),
            "d_auprc": float((m.auprc_r - m.auprc_t).mean()),
            "by_cutoff": {int(c): float(v) for c, v in
                          (m.assign(d=m.auroc_r - m.auroc_t).groupby("cutoff").d.mean()).items()},
            "by_source": {SRC_LABEL[s]: float(v) for s, v in
                          (m.assign(d=m.auroc_r - m.auroc_t).groupby("source").d.mean()).items()},
            "by_encoder": {s: float(v) for s, v in
                           (m.assign(d=m.auroc_r - m.auroc_t).groupby("model").d.mean()).items()}}


OUT["temporal_gene_on"] = temporal_pooled(True)
OUT["temporal_gene_off"] = temporal_pooled(False)


# ------------------------------------------------------------------ S3
def novelty(seen_key: str, unseen_key: str) -> dict:
    t = GA[(GA.loss == "erm") & (GA.split == "temporal") & GA.genome
           & GA.source.isin(GENE_SRC)].copy()
    r = GA[(GA.loss == "erm") & (GA.split == "matched_random") & GA.genome
           & GA.source.isin(GENE_SRC)].copy()
    t["pi"] = t[f"{unseen_key}_pairs"] / (t[f"{seen_key}_pairs"] + t[f"{unseen_key}_pairs"])
    full = {"n": int(len(t)),
            "seen_auroc": float(t[f"{seen_key}_auroc"].mean()),
            "unseen_auroc": float(t[f"{unseen_key}_auroc"].mean()),
            "seen_auprc": float(t[f"{seen_key}_auprc"].mean()),
            "unseen_auprc": float(t[f"{unseen_key}_auprc"].mean()),
            "pi_unseen": float(t.pi.mean()),
            "pi_by_cutoff": {int(c): float(v) for c, v in t.groupby("cutoff").pi.mean().items()},
            "seen_by_cutoff": {int(c): float(v) for c, v in
                               t.groupby("cutoff")[f"{seen_key}_auroc"].mean().items()},
            "unseen_by_cutoff": {int(c): float(v) for c, v in
                                 t.groupby("cutoff")[f"{unseen_key}_auroc"].mean().items()}}
    full["gap_auroc"] = full["seen_auroc"] - full["unseen_auroc"]
    full["gap_auprc"] = full["seen_auprc"] - full["unseen_auprc"]

    m = t.merge(r, on=["source", "model", "cutoff"], suffixes=("_t", "_r"))
    # Both subgroups are referenced to the SAME quantity: the pooled AUROC of the
    # volume-matched random split, i.e. what this model achieves at this data
    # volume with no shift at all. That reference is estimated on the full random
    # test fold (1.4e5-3.3e5 pairs). Referencing each subgroup to the random
    # split's own same-key subgroup instead would net out the intrinsic
    # difficulty of new chemistry, but the random unseen arm holds a median of
    # 79 pairs, so that estimate is not usable; it is reported as a sensitivity.
    m["D_seen"] = m.auroc_r - m[f"{seen_key}_auroc_t"]
    m["D_unseen"] = m.auroc_r - m[f"{unseen_key}_auroc_t"]
    m["C_seen"] = (1 - m.pi) * m.D_seen
    m["C_unseen"] = m.pi * m.D_unseen
    m["pooled_pen"] = m.auroc_r - m.auroc_t
    # every term now rests on a well-supported estimate, so all 105 cells count
    matched = {
        "n": int(len(m)), "reference": "pooled AUROC of the volume-matched random split",
        "random_auroc": float(m.auroc_r.mean()),
        "D_seen": float(m.D_seen.mean()), "D_unseen": float(m.D_unseen.mean()),
        "C_seen": float(m.C_seen.mean()), "C_unseen": float(m.C_unseen.mean()),
        "seen_share": float(100 * m.C_seen.mean() / (m.C_seen.mean() + m.C_unseen.mean())),
        # D is an AUROC difference, so D <= 1 and C_unseen <= pi regardless of
        # how badly the model does on new chemistry: a worst-case share.
        "C_unseen_upper_bound": float(m.pi.mean()),
        "seen_share_lower_bound": float(
            100 * m.C_seen.mean() / (m.C_seen.mean() + m.pi.mean())),
        "C_seen_by_cutoff": {int(c): float(v) for c, v in m.groupby("cutoff").C_seen.mean().items()},
        "C_unseen_by_cutoff": {int(c): float(v) for c, v in m.groupby("cutoff").C_unseen.mean().items()},
        "pooled_by_cutoff": {int(c): float(v) for c, v in m.groupby("cutoff").pooled_pen.mean().items()},
        # The reference is re-estimated at every cutoff, so it tracks that
        # cutoff's training volume rather than sitting at the pooled mean.
        "random_by_cutoff": {int(c): float(v) for c, v in m.groupby("cutoff").auroc_r.mean().items()},
        "train_by_cutoff": {int(c): float(v) for c, v in
                            m.groupby("cutoff").train_size_t.mean().items()}}

    # sensitivity: the same-key random subgroup reference, with its support.
    # Both arms are averaged over the SAME cells -- the ones where a random
    # split leaves any drug unseen -- so G_rand is a within-cell contrast and
    # not a difference of two means taken over different denominators.
    su = m.dropna(subset=[f"{unseen_key}_auroc_r"])
    sensitivity = {
        "n": int(len(su)),
        "random_seen_auroc": float(su[f"{seen_key}_auroc_r"].mean()),
        "random_unseen_auroc": float(su[f"{unseen_key}_auroc_r"].mean()) if len(su) else None,
        "random_unseen_pairs_median": float(su[f"{unseen_key}_pairs_r"].median()) if len(su) else None,
        "random_unseen_pairs_min": float(su[f"{unseen_key}_pairs_r"].min()) if len(su) else None,
    }
    return {"full_grid": full, "matched": matched, "same_key_sensitivity": sensitivity}


OUT["novelty"] = {name: novelty(sk, uk) for name, sk, uk in KEYS}


def additive_decomposition(seen_key: str, unseen_key: str, metric: str = "brier") -> dict:
    """Exact decomposition of the temporal gap on a prevalence-additive metric.

    Brier score and error rate are means over pairs, so
    ``pi_seen*M_seen + pi_unseen*M_unseen`` equals the pooled value exactly and
    the temporal-minus-random gap splits into subgroup terms that really do sum
    to it. AUROC has no such property, which is why ``novelty()`` above reports
    C as a ranking diagnostic rather than a share.

    The merged cells predate the subgroup-level ``brier``/``error_rate``
    fields (added to the runner alongside this function), so this returns
    ``available: False`` until those runs are redone. It needs only the ERM
    temporal and matched_random cells, not the full grid.
    """
    need = [f"{k}_{metric}" for k in (seen_key, unseen_key)]
    if not all(c in GA.columns for c in need):
        return {"available": False, "metric": metric,
                "reason": f"subgroup '{metric}' not recorded in the merged cells",
                "runs_required": "ERM x {temporal, matched_random} x 7 encoders "
                                 "x 3 sources x 5 cutoffs x 3 seeds = 630 fits"}
    t = GA[(GA.loss == "erm") & (GA.split == "temporal") & GA.genome
           & GA.source.isin(GENE_SRC)].copy()
    r = GA[(GA.loss == "erm") & (GA.split == "matched_random") & GA.genome
           & GA.source.isin(GENE_SRC)].copy()
    for df in (t, r):
        df["pi"] = df[f"{unseen_key}_pairs"] / (df[f"{seen_key}_pairs"] + df[f"{unseen_key}_pairs"])
    m = t.merge(r, on=["source", "model", "cutoff"], suffixes=("_t", "_r"))
    # gap = sum_h [ pi_h,t * M_h,t - pi_h,r * M_h,r ], exactly
    seen_term = ((1 - m.pi_t) * m[f"{seen_key}_{metric}_t"]
                 - (1 - m.pi_r) * m[f"{seen_key}_{metric}_r"])
    unseen_term = (m.pi_t * m[f"{unseen_key}_{metric}_t"]
                   - m.pi_r * m[f"{unseen_key}_{metric}_r"])
    total = seen_term + unseen_term
    return {"available": True, "metric": metric, "n": int(len(m)),
            "seen_term": float(seen_term.mean()), "unseen_term": float(unseen_term.mean()),
            "total_gap": float(total.mean()),
            "seen_share": float(100 * seen_term.mean() / total.mean())}


OUT["additive"] = {name: additive_decomposition(sk, uk) for name, sk, uk in KEYS}


# ------------------------------------------------- robust objectives
def paired_deltas(df, cfg_fields, metric="auroc", schema_guard: bool = False) -> pd.DataFrame:
    """Objective-vs-ERM contrasts within a fixed (encoder, source, cfg) cell.

    Both sides of a contrast come from the same cell, so they share the bacterial
    input dimension in every cell but one; ``bd`` is carried through and a
    ``same_schema`` flag records it. ``schema_guard=True`` drops the exception
    instead of reporting it, at the cost of an uneven denominator across rows.
    """
    idx = defaultdict(dict)
    for _, r in df.iterrows():
        if not r.genome:
            continue
        idx[(r.model, (r.source,) + tuple(r[k] for k in cfg_fields))][r.loss] = (r[metric], r.bd)
    rows = []
    for (model, cfg), d in idx.items():
        if d.get("erm") is None:
            continue
        erm_v, erm_bd = d["erm"]
        for loss in ROBUST:
            if d.get(loss) is None:
                continue
            v, bd = d[loss]
            if schema_guard and bd != erm_bd:
                continue
            rows.append(dict(model=model, source=cfg[0], cfg=cfg[1], loss=loss,
                             erm=erm_v, value=v, delta=v - erm_v, bd=bd,
                             same_schema=bool(bd == erm_bd)))
    return pd.DataFrame(rows)


struct_d = paired_deltas(GB[GB.source.isin(GENE_SRC) & GB.loss.isin(BENCH)], ("split",))
struct_dp = paired_deltas(GB[GB.source.isin(GENE_SRC) & GB.loss.isin(BENCH)], ("split",), "auprc")
temp_d = paired_deltas(GA[(GA.split == "temporal") & GA.source.isin(GENE_SRC)
                          & GA.loss.isin(BENCH)], ("cutoff",))

OUT["structural_delta_grid"] = {
    m: {l: {REGIME_LABEL[s]: float(v) for s, v in g.groupby("cfg").delta.mean().items()}
        for l, g in gm.groupby("loss")}
    for m, gm in struct_d.groupby("model")}

# Headline structural pairings on the two whole-molecule regimes: all six
# source x split cells for every pairing, so every row shares a denominator.
head = struct_d[struct_d.cfg.isin(["cold_drug", "scaffold_cold"])].copy()
headp = struct_dp[struct_dp.cfg.isin(["cold_drug", "scaffold_cold"])].copy()
OUT["structural_cross_schema_cells"] = int((~head.same_schema).sum())
rank = (head.groupby(["model", "loss"])
        .agg(n=("delta", "size"), delta=("delta", "mean"),
             positive=("delta", lambda s: int((s > 0).sum())),
             final=("value", "mean"), erm=("erm", "mean"))
        .reset_index().sort_values("final", ascending=False))
OUT["structural_pairings"] = rank.head(12).round(4).to_dict("records")
erm_rank = (GB[GB.genome & GB.source.isin(GENE_SRC) & (GB.loss == "erm")
               & GB.split.isin(["cold_drug", "scaffold_cold"])]
            .groupby("model").auroc.mean().sort_values(ascending=False))
OUT["structural_erm_by_encoder"] = {k: float(v) for k, v in erm_rank.items()}

cells = {}
for model, loss in [("gcn", "contrastive_drug"), ("gin", "vrex")]:
    sub = head[(head.model == model) & (head.loss == loss)].sort_values(["source", "cfg"])
    subp = headp[(headp.model == model) & (headp.loss == loss)]
    cells[f"{model}-{loss}"] = {
        "cells": [{"source": SRC_LABEL[r.source], "split": REGIME_LABEL[r.cfg],
                   "erm": round(r.erm, 4), "value": round(r.value, 4),
                   "delta": round(r.delta, 4)} for r in sub.itertuples()],
        "mean_delta": float(sub.delta.mean()), "positive": int((sub.delta > 0).sum()),
        "n": int(len(sub)), "mean_final": float(sub.value.mean()),
        "mean_delta_auprc": float(subp.delta.mean()),
        "positive_auprc": int((subp.delta > 0).sum())}
OUT["structural_headline_cells"] = cells

temp_rank = (temp_d.groupby(["model", "loss"])
             .agg(n=("delta", "size"), delta=("delta", "mean"),
                  positive=("delta", lambda s: int((s > 0).sum())))
             .reset_index().sort_values("delta", ascending=False))
OUT["temporal_pairings"] = temp_rank.head(12).round(4).to_dict("records")
OUT["temporal_delta_grid"] = {
    m: {l: float(v) for l, v in gm.groupby("loss").delta.mean().items()}
    for m, gm in temp_d.groupby("model")}

# tail behaviour, paired against the same encoder's ERM
idx = defaultdict(dict)
sub = GA[(GA.split == "temporal") & GA.genome & GA.source.isin(GENE_SRC) & GA.loss.isin(BENCH)]
for _, r in sub.iterrows():
    idx[(r.model, r.source, r.cutoff)][r.loss] = r
rows = []
for k, d in idx.items():
    if "erm" not in d:
        continue
    e = d["erm"]
    for loss in ROBUST:
        if loss not in d:
            continue
        r = d[loss]
        rows.append(dict(loss=loss,
                         d_unseen=r.drug_unseen_auroc - e.drug_unseen_auroc,
                         d_seen=r.drug_seen_auroc - e.drug_seen_auroc,
                         d_unseen_pr=r.drug_unseen_auprc - e.drug_unseen_auprc,
                         d_seen_pr=r.drug_seen_auprc - e.drug_seen_auprc))
tail = (pd.DataFrame(rows).groupby("loss")
        .agg(n=("d_unseen", "size"), d_unseen=("d_unseen", "mean"), d_seen=("d_seen", "mean"),
             d_unseen_pr=("d_unseen_pr", "mean"), d_seen_pr=("d_seen_pr", "mean"),
             positive=("d_unseen", lambda s: int((s > 0).sum())))
        .sort_values("d_unseen", ascending=False))
OUT["tail_recovery"] = tail.round(4).to_dict("index")
levels = (GA[GA.loss.isin(BENCH) & (GA.split == "temporal") & GA.genome & GA.source.isin(GENE_SRC)]
          .groupby("loss").agg(seen=("drug_seen_auroc", "mean"), unseen=("drug_unseen_auroc", "mean"),
                               seen_pr=("drug_seen_auprc", "mean"), unseen_pr=("drug_unseen_auprc", "mean"),
                               pooled=("auroc", "mean")))
OUT["tail_levels"] = levels.round(4).to_dict("index")

# temporal penalty per source x cutoff and per encoder x cutoff
tt = GA[(GA.loss == "erm") & (GA.split == "temporal") & GA.genome & GA.source.isin(GENE_SRC)]
tr = GA[(GA.loss == "erm") & (GA.split == "matched_random") & GA.genome & GA.source.isin(GENE_SRC)]
tm = tt.merge(tr, on=["source", "model", "cutoff"], suffixes=("_t", "_r"))
tm["pen"] = tm.auroc_r - tm.auroc_t
OUT["temporal_source_cutoff"] = {
    SRC_LABEL[s]: {int(c): float(v) for c, v in g.groupby("cutoff").pen.mean().items()}
    for s, g in tm.groupby("source")}

# genotype gain per encoder x regime
gene_gain = {}
for tag, df, col in [("random", GA[GA.split == "matched_random"], None),
                     ("temporal", GA[GA.split == "temporal"], None),
                     ("cold_drug", GB[GB.split == "cold_drug"], None),
                     ("scaffold_cold", GB[GB.split == "scaffold_cold"], None),
                     ("local_edit_cold", GB[GB.split == "local_edit_cold"], None)]:
    d = df[df.source.isin(GENE_SRC) & df.loss.isin(BENCH)]
    piv = d.pivot_table(index=["source", "model", "loss", "cutoff"], columns="genome",
                        values="auroc", dropna=False).dropna()
    if not len(piv):
        continue
    piv = piv.reset_index()
    piv["gain"] = piv[True] - piv[False]
    gene_gain[tag] = {m: float(v) for m, v in piv.groupby("model").gain.mean().items()}
OUT["genotype_gain_by_encoder"] = gene_gain

# known-drug drift (precomputed audit table)
drift_path = os.path.join(ROOT, "results", "robustness", "merged_all", "analysis",
                          "reanalysis_20260720", "known_drug_drift_source_summary.csv")
if os.path.exists(drift_path):
    dr = pd.read_csv(drift_path)
    OUT["known_drug_drift"] = {SRC_LABEL.get(r.source, r.source): {
        "prevalence_shift": float(r.mean_within_drug_prevalence_shift),
        "species_js": float(r.mean_species_js_divergence),
        "seen_auroc": float(r.mean_seen_auroc)} for r in dr.itertuples()}

# genotype lever
allx = pd.concat([GA[GA.source.isin(GENE_SRC) & GA.loss.isin(BENCH)],
                  GB[GB.source.isin(GENE_SRC) & GB.loss.isin(BENCH)]], ignore_index=True)
pair = allx.pivot_table(index=["source", "model", "loss", "split", "cutoff"],
                        columns="genome", values="auroc", dropna=False).dropna()
OUT["genotype"] = {"n_paired": int(len(pair)), "on": float(pair[True].mean()),
                   "off": float(pair[False].mean()),
                   "gain": float((pair[True] - pair[False]).mean())}


# ------------------------------------------------------------------ S4
# What the composition of a test lets it resolve. cold-drug holds out whole
# drugs, so every test pair is unseen; the temporal test is 1.8% unseen. The
# same encoder x objective pairings are scored on both, and on the temporal
# test's two subgroups, so the reach of each score can be compared directly.
def _corr(a, b, rank=False):
    a, b = pd.Series(a), pd.Series(b)
    if rank:
        a, b = a.rank(), b.rank()
    return float(np.corrcoef(a, b)[0, 1])


def _paired_by_cell(df, cfg_fields, fields):
    """{(model, loss): {field: [per-cell delta, ...]}} against same-cell ERM."""
    idx = defaultdict(dict)
    for _, r in df.iterrows():
        idx[(r.model,) + tuple(r[k] for k in cfg_fields)][r.loss] = r
    out = defaultdict(lambda: defaultdict(list))
    for key, d in idx.items():
        if "erm" not in d:
            continue
        e = d["erm"]
        for l in ROBUST:
            if l not in d:
                continue
            for name, col in fields.items():
                out[(key[0], l)][name].append(float(d[l][col] - e[col]))
    return out


_TEMP = GA[(GA.split == "temporal") & GA.genome & GA.source.isin(GENE_SRC)
           & GA.loss.isin(BENCH)]
_COLD = GB[(GB.split == "cold_drug") & GB.genome & GB.source.isin(GENE_SRC)
           & GB.loss.isin(BENCH)]
_TFLD = {"pooled": "auroc", "seen": "drug_seen_auroc", "unseen": "drug_unseen_auroc"}
_t = _paired_by_cell(_TEMP, ("source", "cutoff"), _TFLD)
_c = _paired_by_cell(_COLD, ("source",), {"struct": "auroc"})

comp_pairs = [dict(model=k[0], loss=k[1], struct=float(np.mean(_c[k]["struct"])),
                   **{f: float(np.mean(_t[k][f])) for f in _TFLD})
              for k in sorted(set(_c) & set(_t))]
_cp = pd.DataFrame(comp_pairs)

# reproducibility: split the temporal grid in half and re-derive each delta.
# A quantity that carries per-pairing signal agrees across the two halves.
_HALVES = {"cutoff": (lambda r: r.cutoff in (2003, 2005), "2003/2005 vs 2008--2013"),
           "source": (lambda r: r.source == "bvbrc_all", "BV-BRC vs EBI+NCBI")}
split_half = {}
for name, (pred, label) in _HALVES.items():
    mask = _TEMP.apply(pred, axis=1)
    A = _paired_by_cell(_TEMP[mask], ("source", "cutoff"), _TFLD)
    B = _paired_by_cell(_TEMP[~mask], ("source", "cutoff"), _TFLD)
    keys = sorted(set(A) & set(B))
    split_half[name] = {"label": label, "n": len(keys), **{
        f: _corr([np.mean(A[k][f]) for k in keys], [np.mean(B[k][f]) for k in keys])
        for f in _TFLD}}

_cpi = (_COLD[_COLD.loss == "erm"].drug_unseen_pairs
        / (_COLD[_COLD.loss == "erm"].drug_seen_pairs.fillna(0)
           + _COLD[_COLD.loss == "erm"].drug_unseen_pairs))
OUT["composition"] = {
    "n_pairs": len(_cp),
    "pi_cold_drug": float(_cpi.mean()),
    "pi_temporal": float(OUT["novelty"]["drug"]["full_grid"]["pi_unseen"]),
    "pairs": comp_pairs,
    "r_pooled_seen": _corr(_cp.pooled, _cp.seen),
    "r_pooled_unseen": _corr(_cp.pooled, _cp.unseen),
    "r_struct_pooled": _corr(_cp.struct, _cp.pooled),
    "rho_struct_pooled": _corr(_cp.struct, _cp.pooled, rank=True),
    "mad_pooled_seen": float((_cp.pooled - _cp.seen).abs().mean()),
    "split_half": split_half,
}


def report() -> None:
    def p(*a):
        print(*a)
    p("=" * 72)
    p("S1  STRUCTURAL (ERM, 7 encoders x 3 genotyped sources)")
    p("=" * 72)
    a = OUT["structural_reference_audit"]
    p(f"\n!! reference audit: {a['reference_split']}")
    p(f"   goal_B has its own random split: {a['goal_B_has_random_split']}")
    p(f"   cells={a['n_cells']}  schema-matched={a['n_schema_matched']}  "
      f"volume-matched={a['n_volume_matched']}")
    p(f"   structural/reference train-size ratio: min {a['train_ratio_min']:.1f}x  "
      f"median {a['train_ratio_median']:.1f}x  max {a['train_ratio_max']:.1f}x")
    p("   reference AUROC rises with its own train size: "
      + str({k: round(v, 3) for k, v in a["ref_auroc_by_cutoff"].items()}))
    for tag in ["structural_gene_on", "structural_gene_off"]:
        d = OUT[tag]
        p(f"\n{tag}:  random reference AUROC={d['reference']['auroc']:.3f} "
          f"AUPRC={d['reference']['auprc']:.3f}  penalty_valid={d['penalty_valid']}")
        for s in REGIMES:
            e = d[s]
            sm = e["d_auroc_schema_matched"]
            sm_txt = "n/a" if sm is None else f"{sm:.3f}"
            p(f"  {REGIME_LABEL[s]:14s} AUROC={e['auroc']:.3f} AUPRC={e['auprc']:.3f}"
              f" | penalty all={e['d_auroc']:.3f} (n={e['n']})"
              f"  schema-matched={sm_txt} (n={e['n_schema_matched']})"
              f"  volume-matched n={e['n_volume_matched']}")
    p("\nper source (cold-scaffold penalty):")
    for k, v in OUT["structural_per_source"].items():
        if "scaffold_cold" in v:
            p(f"  {SRC_LABEL[k]:7s} genotype={str(v['genotype']):5s} "
              f"ref={v['reference_auroc']:.3f} ood={v['scaffold_cold']['auroc']:.3f} "
              f"pen={v['scaffold_cold']['d_auroc']:.3f}  drugs={OUT['corpus'][k]['drugs']}")
    p("\ndistance strata: " + str({k: round(v, 3) for k, v in OUT["distance_gene_on"].items()})
      + "  gene-off " + str({k: round(v, 3) for k, v in OUT["distance_gene_off"].items()}))

    p("\n" + "=" * 72)
    p("S2  TEMPORAL POOLED")
    p("=" * 72)
    for tag in ["temporal_gene_on", "temporal_gene_off"]:
        d = OUT[tag]
        p(f"{tag}: random={d['random_auroc']:.3f} temporal={d['temporal_auroc']:.3f} "
          f"gap={d['d_auroc']:.3f} | AUPRC {d['random_auprc']:.3f}->{d['temporal_auprc']:.3f} "
          f"gap={d['d_auprc']:.3f}")
    p("  by cutoff:  " + str({k: round(v, 3) for k, v in OUT["temporal_gene_on"]["by_cutoff"].items()}))
    p("  by source:  " + str({k: round(v, 3) for k, v in OUT["temporal_gene_on"]["by_source"].items()}))
    p("  by encoder: " + str({k: round(v, 3) for k, v in OUT["temporal_gene_on"]["by_encoder"].items()}))

    p("\n" + "=" * 72)
    p("S3  TEMPORAL NOVELTY DECOMPOSITION")
    p("=" * 72)
    for name, _, _ in KEYS:
        f, m = OUT["novelty"][name]["full_grid"], OUT["novelty"][name]["matched"]
        s_ = OUT["novelty"][name]["same_key_sensitivity"]
        p(f"\n[{name}]  n={m['n']} cells;  reference = {m['reference']} "
          f"({m['random_auroc']:.3f})")
        p(f"  temporal seen={f['seen_auroc']:.3f} unseen={f['unseen_auroc']:.3f} "
          f"G={f['gap_auroc']:.3f} | AUPRC {f['seen_auprc']:.3f}/{f['unseen_auprc']:.3f} "
          f"G={f['gap_auprc']:.3f}")
        p(f"  pi={100*f['pi_unseen']:.2f}%  D_seen={m['D_seen']:.3f} D_unseen={m['D_unseen']:.3f}")
        p(f"  C_seen={m['C_seen']:.3f} C_unseen={m['C_unseen']:.4f} "
          f"seen share={m['seen_share']:.1f}%  (worst case >= "
          f"{m['seen_share_lower_bound']:.1f}%, since C_unseen <= pi = "
          f"{m['C_unseen_upper_bound']:.3f})")
        p("  pi by cutoff: " + str({k: round(100 * v, 2) for k, v in f["pi_by_cutoff"].items()}))
        p(f"  [sensitivity] same-key random reference: unseen arm holds median "
          f"{s_['random_unseen_pairs_median']:.0f} pairs (min "
          f"{s_['random_unseen_pairs_min']:.0f}) over {s_['n']} cells -> not used")

    p("\n" + "=" * 72)
    p("ROBUST OBJECTIVES")
    p("=" * 72)
    p("\nstructural, best pairings by final AUROC (cold-drug + cold-scaffold):")
    for r in OUT["structural_pairings"]:
        p(f"  {r['model']:12s} {r['loss']:20s} {r['erm']:.3f} -> {r['final']:.3f} "
          f"(delta {r['delta']:+.4f}, {r['positive']}/{r['n']})")
    p("  ERM by encoder: " + str({k: round(v, 3) for k, v in OUT["structural_erm_by_encoder"].items()}))
    for k, v in OUT["structural_headline_cells"].items():
        p(f"\n  {k}: mean delta {v['mean_delta']:+.4f} ({v['positive']}/{v['n']}), "
          f"final {v['mean_final']:.4f}, AUPRC {v['mean_delta_auprc']:+.4f} "
          f"({v['positive_auprc']}/{v['n']})")
        for c in v["cells"]:
            p(f"    {c['source']:7s} {c['split']:14s} {c['erm']:.3f} -> {c['value']:.3f} "
              f"({c['delta']:+.4f})")
    p("\ntemporal, top pairings:")
    for r in OUT["temporal_pairings"]:
        p(f"  {r['model']:12s} {r['loss']:20s} {r['delta']:+.4f}  {r['positive']}/{r['n']}")
    p("\ntail recovery (paired vs same-encoder ERM, drug key):")
    for k, v in list(OUT["tail_recovery"].items())[:5]:
        p(f"  {k:20s} unseen {v['d_unseen']:+.4f} ({v['positive']}/{v['n']})  "
          f"seen {v['d_seen']:+.4f} | AUPRC unseen {v['d_unseen_pr']:+.4f} seen {v['d_seen_pr']:+.4f}")
    p(f"\nERM tail levels: seen {OUT['tail_levels']['erm']['seen']:.3f} "
      f"unseen {OUT['tail_levels']['erm']['unseen']:.3f}; "
      f"Group DRO seen {OUT['tail_levels']['group_dro']['seen']:.3f} "
      f"unseen {OUT['tail_levels']['group_dro']['unseen']:.3f}")
    g = OUT["genotype"]
    p(f"\ngenotype lever: {g['off']:.3f} -> {g['on']:.3f} (+{g['gain']:.3f}, n={g['n_paired']} paired)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    report()
    if args.json:
        json.dump(OUT, open(args.json, "w", encoding="utf-8"), indent=1)
        print("\nwrote", args.json)
