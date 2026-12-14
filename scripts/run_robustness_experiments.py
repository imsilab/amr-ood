"""Goal-based robustness experiment suite.

Replaces the track-based structure with goal-oriented experiments:

Goal A — Temporal Robustness:
    Does robust learning reduce temporal shift?
    Source x genome x loss x model x cutoff.
    Each temporal run also computes a pair_random baseline for gap measurement.
    Subgroups: drug_seen/unseen, scaffold_seen/unseen within temporal test.

Goal B — Structural OOD:
    Does robust learning improve generalisation to unseen drugs/scaffolds?
    Source x genome x loss x model x structural splits
    (pair_random, cold_drug, scaffold_cold, local_edit_cold).

Usage:
    # All Goal A experiments for one source
    python scripts/run_robustness_experiments.py --data-dir data/merged_v6/raw --goal A --source bvbrc_all

    # Goal B with specific loss
    python scripts/run_robustness_experiments.py --data-dir data/merged_v6/raw --goal B --loss irm

    # Dry run to count experiments
    python scripts/run_robustness_experiments.py --data-dir data/merged_v6/raw --goal A --dry-run

    # Run everything
    python scripts/run_robustness_experiments.py --data-dir data/merged_v6/raw
"""

from __future__ import annotations

import argparse
import errno
import json
import logging
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

log = logging.getLogger("robustness_experiments")
log.setLevel(logging.INFO)
_console = logging.StreamHandler()
_console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
log.addHandler(_console)

# ── Constants ─────────────────────────────────────────────────────────

SOURCE_GROUPS = {
    "bvbrc_all": ["bvbrc", "bvbrc_expansion", "bvbrc_tb", "bvbrc_cold_drug", "arcadia_ecoli_7000"],
    "ebi": ["ebi_amr_portal"],
    "ncbi": ["ncbi_ast", "ncbi_pathogen_ftp"],
    "armd": ["armd_stanford"],
}

CUTOFFS = [2003, 2005, 2008, 2010, 2013]

# 79 species indicators + this many AMR genes = 583 bacterial dims.
EXPECTED_GENOME_DIM = 504

# All supported losses
ALL_LOSSES = [
    # Baselines
    "erm", "class_balanced",
    # Group-robust (scaffold environments)
    "group_dro", "irm", "vrex", "coral",
    # Structure-aware (MMP / Tanimoto pairs)
    "edit_aware", "graph_laplacian", "lipschitz", "edit_effect",
    # Hard-example / regularisation
    "focal", "spectral_decoupling",
    # Embedding-level
    "drug_mixup", "contrastive_drug",
    # Anticipatory Label-shift Correction (per-drug future-prior recalibration)
    "alc", "alc_la",
    # TDR hybrid: recency weighting (recoverable density-shift recovery)
    "recency",
]

# ALC losses: train like ERM (+ optional logit adjustment), correct at eval
# time via per-drug future-prior posterior recalibration.
ALC_LOSSES = {"alc", "alc_la"}
# ALC extrapolation knobs (overridable from CLI for ablations)
ALC_DEFAULTS = {
    "mode": "holdover",      # holdover | linear | ewma | none | em | bbse
    "shrink": 0.5,           # blend toward conservative holdover prior
    "n_bins": 4,
    "alpha": 1.0,            # Laplace smoothing
    "min_cell_samples": 50,
    "min_bin_samples": 20,
    # BBSE / Saerens-EM (transductive test-prior estimation) knobs
    "em_max_iter": 200,
    "em_tol": 1e-6,
    "em_shrink": 0.0,        # blend EM estimate toward pi_train(g)
    "em_min_group_n": 30,    # below this, fall back to train prior (no EM)
}
# Modes that estimate the *test* prior from unlabeled test predictions
# (transductive label-shift) instead of extrapolating the train timeline.
ALC_EM_MODES = {"em", "bbse"}

# TDR hybrid: recency weighting (temporal-split only) + eval-time OOD
# selective-prediction scoring. Knobs overridable from CLI for ablations.
RECENCY_LOSSES = {"recency"}
RECENCY_DEFAULTS = {
    "tau": 5.0,          # decay constant (years); larger -> flatter -> higher ESS
    "beta": 1.0,         # temperature exponent (1=full recency, 0=ERM)
    "clip": None,        # optional upper bound pre-normalization
    "ess_floor": 0.3,    # ESS-floor guardrail (warn below)
}
# Eval-time OOD selective-prediction config (applies to ALL losses on temporal
# splits when genome is available — abstention is orthogonal to the train loss).
OOD_DEFAULTS = {
    "coverage": 0.8,             # target coverage for AUROC@coverage / threshold
    "threshold_mode": "train_p95",  # train_p95 | train_p99 | coverage
    "coverages": (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
    "save_per_sample": True,     # persist per-sample preds/labels/OOD sidecar
}

MODELS = ["mlp", "gcn", "gin", "gat", "mpnn", "attentivefp", "gatedgcn"]
# pair_random is the in-distribution control for the structural regimes: it uses
# the same 70/15/15 proportions and therefore the same training volume, so a
# structural penalty is a like-for-like contrast. Goal A's matched_random is
# sized to the temporal folds instead and is NOT a valid reference here.
STRUCTURAL_SPLITS = ["pair_random", "cold_drug", "scaffold_cold", "local_edit_cold"]
SKIP_GENOME_GROUPS = {"armd"}
# armd_stanford has no year metadata → temporal splits always produce train=0
SKIP_TEMPORAL_GROUPS = {"armd"}
SEEDS = [42, 123, 456]

# Which losses need scaffold environment IDs
ENV_LOSSES = {"group_dro", "irm", "vrex", "coral"}
# Which losses need edit pair datasets
EDIT_LOSSES = {"edit_aware", "edit_effect"}
# Which losses need drug similarity datasets
SIM_LOSSES = {"graph_laplacian", "lipschitz"}


def _confusion_at(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Confusion counts and threshold metrics at a fixed operating point.

    AUROC/AUPRC/MCC are all we used to store, and none of them determines the
    2x2 table: MCC fixes one equation in the two free parameters that remain
    once prevalence is known, so PPV cannot be recovered after the fact. The
    counts below are the sufficient statistic, so any threshold metric can be
    computed later without a rerun.
    """
    import numpy as np

    y_true = np.asarray(y_true).astype(int)
    y_hat = (np.asarray(y_prob) >= threshold).astype(int)
    tp = int(((y_hat == 1) & (y_true == 1)).sum())
    fp = int(((y_hat == 1) & (y_true == 0)).sum())
    fn = int(((y_hat == 0) & (y_true == 1)).sum())
    tn = int(((y_hat == 0) & (y_true == 0)).sum())
    return {
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "threshold": threshold},
        "ppv": float(tp / (tp + fp)) if (tp + fp) else None,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
    }


def _candidate_data_dirs(data_dir: str | Path) -> list[Path]:
    """Return plausible raw-data directories for local and server layouts."""
    raw = Path(data_dir).expanduser()
    if raw.is_absolute():
        return [raw]

    candidates = [
        Path.cwd() / raw,
        PROJECT_ROOT / raw,
        PROJECT_ROOT / "amr_ood" / raw,
    ]

    parts = raw.parts
    if parts and parts[0] == "amr_ood":
        stripped = Path(*parts[1:]) if len(parts) > 1 else Path()
        candidates.extend([
            PROJECT_ROOT / stripped,
            Path.cwd() / stripped,
        ])

    seen: set[Path] = set()
    unique = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            unique.append(resolved)
            seen.add(resolved)
    return unique


def resolve_raw_dir(data_dir: str | Path) -> Path:
    """Resolve and validate the raw data directory before launching a sweep."""
    required = ("pairs.csv", "drugs.csv", "isolates.csv")
    candidates = _candidate_data_dirs(data_dir)
    for candidate in candidates:
        if all((candidate / name).exists() for name in required):
            return candidate

    checked = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not find a valid raw data directory. "
        f"Required files: {', '.join(required)}.\n"
        f"Checked:\n  - {checked}"
    )


def has_min_free_space(path: Path, min_free_gb: float) -> tuple[bool, float]:
    """Check available disk space for the result directory."""
    if min_free_gb <= 0:
        return True, float("inf")
    path.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(path).free / (1024 ** 3)
    return free_gb >= min_free_gb, free_gb


# ======================================================================
# Experiment List Builder
# ======================================================================

def build_experiments(
    goal: str | None = None,
    source_filter: str | None = None,
    cutoff_filter: int | None = None,
    loss_filter: str | None = None,
    model_filter: str | None = None,
    split_filter: str | None = None,
    genome_filter: str | None = None,
    goal_a_split: str | None = None,
) -> list[dict]:
    """Generate goal-based experiment matrix."""
    experiments = []
    losses = [loss_filter] if loss_filter else ALL_LOSSES
    if model_filter:
        models = model_filter if isinstance(model_filter, list) else [model_filter]
    else:
        models = MODELS

    def _genome_options(grp_name):
        if genome_filter == "on":
            return [True] if grp_name not in SKIP_GENOME_GROUPS else []
        if genome_filter == "off":
            return [False]
        opts = [False]
        if grp_name not in SKIP_GENOME_GROUPS:
            opts.append(True)
        return opts

    # Goal A: Temporal Robustness (temporal + matched random for gap measurement)
    # Outer loop: model → all other factors (mlp first, then gin, gat, mpnn)
    if goal is None or goal == "A":
        cutoffs = [cutoff_filter] if cutoff_filter else CUTOFFS
        for model in models:
            for grp_name, grp_sources in SOURCE_GROUPS.items():
                if source_filter and grp_name != source_filter:
                    continue
                if grp_name in SKIP_TEMPORAL_GROUPS:
                    continue
                for cutoff in cutoffs:
                    for loss in losses:
                        for use_genome in _genome_options(grp_name):
                            g_str = "genome" if use_genome else "noGenome"
                            # Temporal split
                            if goal_a_split in (None, "temporal", "both"):
                                experiments.append({
                                    "id": f"temporal_{grp_name}_{g_str}_{loss}_{model}_cut{cutoff}",
                                    "goal": "A",
                                    "source_group": grp_name,
                                    "sources": grp_sources,
                                    "cutoff": cutoff,
                                    "use_genome": use_genome,
                                    "loss": loss,
                                    "model": model,
                                    "split": "temporal",
                                })
                            # Matched random split (same train/val/test sizes as temporal)
                            if goal_a_split in (None, "matched_random", "both"):
                                experiments.append({
                                    "id": f"matched_random_{grp_name}_{g_str}_{loss}_{model}_cut{cutoff}",
                                    "goal": "A",
                                    "source_group": grp_name,
                                    "sources": grp_sources,
                                    "cutoff": cutoff,
                                    "use_genome": use_genome,
                                    "loss": loss,
                                    "model": model,
                                    "split": "matched_random",
                                })

    # Goal B: Structural OOD
    # Outer loop: model → all other factors
    if goal is None or goal == "B":
        structural_splits = [split_filter] if split_filter else STRUCTURAL_SPLITS
        source_list = list(SOURCE_GROUPS.items())
        if source_filter:
            source_list = [(source_filter, SOURCE_GROUPS[source_filter])]

        for model in models:
            for grp_name, grp_sources in source_list:
                for split_type in structural_splits:
                    for loss in losses:
                        for use_genome in _genome_options(grp_name):
                            g_str = "genome" if use_genome else "noGenome"
                            experiments.append({
                                "id": f"ood_{split_type}_{grp_name}_{g_str}_{loss}_{model}",
                                "goal": "B",
                                "source_group": grp_name,
                                "sources": grp_sources,
                                "cutoff": None,
                                "use_genome": use_genome,
                                "loss": loss,
                                "model": model,
                                "split": split_type,
                            })

    return experiments


# ======================================================================
# Temporal Split
# ======================================================================
def build_temporal_split(
    pairs: pd.DataFrame,
    isolates: pd.DataFrame,
    cutoff: int,
) -> dict[str, np.ndarray]:
    """Build temporal split: train<=cutoff, val==cutoff+1, test>=cutoff+2.

    This is Eq. (8) of the paper: the one-year validation band keeps the
    training and test periods strictly separated in time.
    """
    iso_year = isolates[["isolate_id", "collection_year"]].copy()
    iso_year["isolate_id"] = iso_year["isolate_id"].astype(str)
    iso_year["year"] = pd.to_numeric(iso_year["collection_year"], errors="coerce")

    merged = pairs.reset_index(drop=True).copy()
    merged["isolate_id"] = merged["isolate_id"].astype(str)
    merged = merged.merge(iso_year[["isolate_id", "year"]], on="isolate_id", how="left")

    train_mask = merged["year"] <= cutoff
    val_mask = merged["year"] == cutoff + 1
    test_mask = merged["year"] >= cutoff + 2

    return {
        "train": np.where(train_mask)[0],
        "val": np.where(val_mask)[0],
        "test": np.where(test_mask)[0],
    }


# ======================================================================
# Subgroup Masks
# ======================================================================
def compute_subgroup_masks(
    pairs: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    drug_scaffold: dict[str, str],
    drug_fps: dict,
) -> dict[str, np.ndarray]:
    """Compute seen/unseen subgroup masks within test set.

    Edit subgroups use multi-tier Tanimoto similarity:
      - edit_near  (max_sim > 0.7): close structural analog in train
      - edit_mid   (0.4 < max_sim <= 0.7): moderate similarity
      - edit_far   (max_sim <= 0.4): truly novel structure
      - edit_seen  = edit_near  (backward compat)
      - edit_unseen = edit_mid + edit_far  (relaxed from old threshold 0.6)
    """
    from rdkit.Chem import DataStructs

    train_drugs = set(pairs.iloc[train_idx]["drug_id"].astype(str).unique())
    test_pairs = pairs.iloc[test_idx]
    test_drug_ids = test_pairs["drug_id"].astype(str)

    # Drug seen/unseen
    drug_seen_mask = test_drug_ids.isin(train_drugs).values
    drug_unseen_mask = ~drug_seen_mask

    # Scaffold seen/unseen
    train_scaffolds = {drug_scaffold.get(d) for d in train_drugs if d in drug_scaffold} - {None}
    test_scaffolds = test_drug_ids.map(drug_scaffold)
    scaffold_seen_mask = test_scaffolds.isin(train_scaffolds).values
    scaffold_unseen_mask = test_scaffolds.notna().values & ~scaffold_seen_mask

    # Edit similarity tiers (max Tanimoto to nearest train drug)
    test_unique_drugs = test_drug_ids.unique()
    train_drugs_with_fp = [td for td in train_drugs if td in drug_fps]
    drug_max_sim = {}
    for d in test_unique_drugs:
        if d not in drug_fps:
            drug_max_sim[d] = 0.0
            continue
        fp_d = drug_fps[d]
        max_sim = 0.0
        for td in train_drugs_with_fp:
            sim = DataStructs.TanimotoSimilarity(fp_d, drug_fps[td])
            if sim > max_sim:
                max_sim = sim
        drug_max_sim[d] = max_sim

    test_max_sim = test_drug_ids.map(drug_max_sim).fillna(0.0).values

    # Multi-tier masks
    edit_near_mask = test_max_sim > 0.7
    edit_mid_mask = (test_max_sim > 0.4) & (test_max_sim <= 0.7)
    edit_far_mask = test_max_sim <= 0.4

    # Binary (backward compat): seen = near, unseen = mid + far
    edit_seen_mask = edit_near_mask
    edit_unseen_mask = ~edit_near_mask

    return {
        "drug_seen": test_idx[drug_seen_mask],
        "drug_unseen": test_idx[drug_unseen_mask],
        "scaffold_seen": test_idx[scaffold_seen_mask],
        "scaffold_unseen": test_idx[scaffold_unseen_mask],
        "edit_seen": test_idx[edit_seen_mask],
        "edit_unseen": test_idx[edit_unseen_mask],
        "edit_near": test_idx[edit_near_mask],
        "edit_mid": test_idx[edit_mid_mask],
        "edit_far": test_idx[edit_far_mask],
    }


# ======================================================================
# Single Experiment Runner
# ======================================================================
def run_single_experiment(
    exp: dict,
    raw_dir: Path,
    results_base: Path,
    epochs: int = 50,
    batch_size: int = 256,
    dry_run: bool = False,
    preset_hp: dict | None = None,
    hp_trials: int = 0,
    save_models: bool = False,
    alc_cfg: dict | None = None,
    recency_cfg: dict | None = None,
    ood_cfg: dict | None = None,
) -> dict | None:
    """Run one experiment: build model, train, evaluate on all subgroups."""
    warnings.filterwarnings("ignore")
    import torch
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    from amrood.utils.io import load_table
    from amrood.utils.seed import set_global_seed
    from amrood.chemistry.fingerprints import compute_fingerprint_matrix
    from amrood.models.mlp_fusion import MLPFusionModel
    from amrood.training.dataset import AMRDataset
    from amrood.training.trainer import Trainer
    from amrood.evaluation.metrics_classification import compute_classification_metrics

    set_global_seed(42)

    exp_id = exp["id"]
    model_type = exp["model"]
    loss_type = exp["loss"]
    exp_dir = results_base / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 70)
    log.info("%s", exp_id)
    log.info("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────
    pairs = load_table(raw_dir / "pairs.csv")
    drugs = load_table(raw_dir / "drugs.csv")
    isolates = load_table(raw_dir / "isolates.csv")

    pairs["isolate_id"] = pairs["isolate_id"].astype(str)
    isolates["isolate_id"] = isolates["isolate_id"].astype(str)

    # Filter by source group
    if exp["sources"]:
        source_isolates = set(
            isolates[isolates["source_dataset"].isin(exp["sources"])]["isolate_id"]
        )
        pairs = pairs[pairs["isolate_id"].isin(source_isolates)].reset_index(drop=True)
        log.info("Source filter %s: %d pairs", exp["source_group"], len(pairs))

    pairs["label_bin"] = pd.to_numeric(pairs["label_bin"], errors="coerce")
    pair_drugs = set(pairs["drug_id"].unique())
    drugs = drugs[drugs["drug_id"].isin(pair_drugs) & drugs["smiles"].notna()].copy()

    n_pairs = len(pairs)
    n_drugs = pairs["drug_id"].nunique()
    n_iso = pairs["isolate_id"].nunique()
    log.info("Data: %d pairs, %d drugs, %d isolates", n_pairs, n_drugs, n_iso)

    if n_pairs < 500:
        log.warning("Too few pairs (%d), skipping.", n_pairs)
        return None

    # ── Fingerprints ──────────────────────────────────────────────────
    drug_ids, fp_matrix = compute_fingerprint_matrix(drugs, radius=2, n_bits=2048)
    fp_map = dict(zip(drug_ids, range(len(drug_ids))))
    drug_dim = fp_matrix.shape[1]

    # ── Species one-hot encoding ─────────────────────────────────────
    SPECIES_MIN_COUNT = 100
    iso_species = isolates.set_index("isolate_id")["species"].str.lower().str.strip()
    species_counts = iso_species.value_counts()
    top_species = sorted(species_counts[species_counts >= SPECIES_MIN_COUNT].index.tolist())
    species_to_idx = {sp: i for i, sp in enumerate(top_species)}
    OTHER_IDX = len(top_species)
    species_dim = len(top_species) + 1

    def _species_onehot(isolate_id):
        sp = iso_species.get(isolate_id, "")
        idx = species_to_idx.get(sp, OTHER_IDX)
        vec = np.zeros(species_dim, dtype=np.float32)
        vec[idx] = 1.0
        return vec

    # ── Genome features ───────────────────────────────────────────────
    genome_feat_map = {}
    genome_dim = 0

    if exp["use_genome"]:
        # Genotype input: the processed AMR-gene block only.
        gf_path = raw_dir.parent / "processed" / "genome_features_processed.csv"
        if not gf_path.exists():
            raise FileNotFoundError(
                f"Genotype-enabled runs require {gf_path} "
                f"({EXPECTED_GENOME_DIM} genes). Rebuild it with "
                "scripts/data/build/build_merged_v6.py."
            )

        if gf_path.exists():
            log.info("Loading genome features from %s ...", gf_path.name)
            pair_isolates = set(pairs["isolate_id"].unique())
            feat_cols = None
            for chunk in pd.read_csv(gf_path, chunksize=50000, low_memory=False):
                chunk["isolate_id"] = chunk["isolate_id"].astype(str)
                if feat_cols is None:
                    feat_cols = [c for c in chunk.columns if c != "isolate_id"]
                    genome_dim = len(feat_cols)
                    if genome_dim != EXPECTED_GENOME_DIM:
                        raise ValueError(
                            f"{gf_path.name} carries {genome_dim} gene columns, "
                            f"expected {EXPECTED_GENOME_DIM}."
                        )
                chunk = chunk[chunk["isolate_id"].isin(pair_isolates)]
                for _, row in chunk.iterrows():
                    genome_feat_map[str(row["isolate_id"])] = row[feat_cols].values.astype(np.float32)
            log.info("Genome features: %d isolates, %d dims", len(genome_feat_map), genome_dim)

    bact_dim = species_dim + genome_dim

    # ── Scaffold & fingerprint maps ──────────────────────────────────
    drug_scaffold = {}
    drug_fps = {}
    for _, row in drugs.iterrows():
        smiles = row.get("smiles")
        if pd.isna(smiles):
            continue
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            continue
        try:
            drug_scaffold[row["drug_id"]] = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
        except Exception:
            pass
        drug_fps[row["drug_id"]] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    # ── Build split ──────────────────────────────────────────────────
    split_type = exp.get("split", "temporal")

    if split_type == "temporal":
        split = build_temporal_split(pairs, isolates, exp["cutoff"])
    elif split_type == "matched_random":
        # Build temporal split first, then random with same train/val/test sizes
        temporal_split = build_temporal_split(pairs, isolates, exp["cutoff"])
        n_train = len(temporal_split["train"])
        n_val = len(temporal_split["val"])
        n_test = len(temporal_split["test"])
        rng = np.random.RandomState(42)
        all_idx = rng.permutation(len(pairs))[:n_train + n_val + n_test]
        split = {
            "train": all_idx[:n_train],
            "val": all_idx[n_train:n_train + n_val],
            "test": all_idx[n_train + n_val:],
        }
    elif split_type == "pair_random":
        from amrood.splits.random_split import pair_random_split
        split = pair_random_split(pairs, seed=42)
    elif split_type == "cold_drug":
        from amrood.splits.cold_drug_split import cold_drug_split
        split = cold_drug_split(pairs, seed=42)
    elif split_type == "scaffold_cold":
        from amrood.splits.scaffold_split import scaffold_cold_split
        from amrood.chemistry.scaffold import compute_scaffolds_table
        scaffolds_df = compute_scaffolds_table(drugs)
        split = scaffold_cold_split(pairs, scaffolds_df, seed=42)
    elif split_type == "local_edit_cold":
        from amrood.splits.local_edit_split import local_edit_cold_split
        from amrood.chemistry.mmp import find_local_edit_pairs_extended
        from amrood.chemistry.scaffold import compute_scaffolds_table
        scaffolds_df = compute_scaffolds_table(drugs)
        edit_pairs_df = find_local_edit_pairs_extended(drugs, scaffolds_df, min_tanimoto=0.4)
        split = local_edit_cold_split(pairs, edit_pairs_df, seed=42)
    else:
        log.error("Unknown split type: %s", split_type)
        return None

    train_idx, val_idx, test_idx = split["train"], split["val"], split["test"]
    log.info("Split (%s): train=%d, val=%d, test=%d",
             split_type, len(train_idx), len(val_idx), len(test_idx))

    if len(train_idx) < 100 or len(test_idx) < 100:
        log.warning("Split too small, skipping.")
        return None

    # ── Subgroup masks ───────────────────────────────────────────────
    subgroups = compute_subgroup_masks(
        pairs, train_idx, test_idx, drug_scaffold, drug_fps
    )

    if dry_run:
        log.info("DRY RUN — skipping training.")
        return {"exp_id": exp_id, "status": "dry_run",
                "train": len(train_idx), "val": len(val_idx), "test": len(test_idx)}

    # ── Build feature arrays ─────────────────────────────────────────
    def _build_arrays(indices):
        sub = pairs.iloc[indices]
        drug_list, bact_list, labels, sids, kept = [], [], [], [], []
        for pair_idx, (_, row) in zip(indices, sub.iterrows()):
            di = fp_map.get(row["drug_id"])
            if di is None:
                continue
            drug_list.append(fp_matrix[di])
            labels.append(float(row["label_bin"]))
            sids.append((str(row["isolate_id"]), str(row["drug_id"])))
            kept.append(pair_idx)
            iso_id = str(row["isolate_id"])
            sp_vec = _species_onehot(iso_id)
            if genome_dim > 0 and iso_id in genome_feat_map:
                bact_list.append(np.concatenate([sp_vec, genome_feat_map[iso_id]]))
            elif genome_dim > 0:
                bact_list.append(np.concatenate([sp_vec, np.zeros(genome_dim, dtype=np.float32)]))
            else:
                bact_list.append(sp_vec)
        return (
            np.array(bact_list, dtype=np.float32),
            np.array(drug_list, dtype=np.float32),
            np.array(labels, dtype=np.float32),
            sids,
            np.array(kept),
        )

    bact_tr, drug_tr, y_tr, sids_tr, _ = _build_arrays(train_idx)
    bact_val, drug_val, y_val, sids_val, _ = _build_arrays(val_idx)
    bact_te, drug_te, y_te, sids_te, kept_test_idx = _build_arrays(test_idx)

    log.info("Arrays: train=%d, val=%d, test=%d, bact_dim=%d",
             len(y_tr), len(y_val), len(y_te), bact_dim)

    if len(y_tr) < 100 or len(y_te) < 50:
        log.warning("Too few samples after filtering, skipping.")
        return None

    # Per-isolate collection year (shared by ALC and recency weighting).
    iso_year_map = pd.to_numeric(
        isolates.set_index("isolate_id")["collection_year"], errors="coerce",
    )
    train_years = np.array(
        [iso_year_map.get(s[0], np.nan) for s in sids_tr], dtype=float,
    )

    # ── Recency weighting setup (TDR hybrid; temporal split only) ─────
    # Recency is a monotone-in-year prior — only meaningful when train/test are
    # ordered by time. On non-temporal splits it degenerates to ERM (skip).
    recency_setup = None  # (years, cutoff, tau, beta, clip, ess_floor) or None
    if loss_type in RECENCY_LOSSES:
        if split_type == "temporal":
            rc = {**RECENCY_DEFAULTS, **(recency_cfg or {})}
            n_yr = int(np.sum(~np.isnan(train_years)))
            log.info("Recency weighting: temporal cutoff=%s, tau=%.1f, beta=%.2f, "
                     "clip=%s, train years available=%d/%d",
                     exp["cutoff"], rc["tau"], rc["beta"], rc["clip"],
                     n_yr, len(train_years))
            recency_setup = (train_years, float(exp["cutoff"]), rc)
        else:
            log.info("Recency (%s): non-temporal split '%s' → behaves as ERM (no weighting).",
                     loss_type, split_type)

    # ── ALC: build per-drug future-prior table (temporal split only) ──
    # Conditioning group = drug_id (antibiotic). Diagnosis showed the *global*
    # prevalence shift is ~0 but per-drug conditional shift is large (~0.10
    # weighted), so ALC operates per drug. For non-temporal splits there is no
    # future horizon to extrapolate to → ALC degenerates to ERM (no recal).
    alc_table = None
    alc_test_groups = None      # drug_id per *kept* test row (aligned with y_te)
    alc_train_groups = None     # drug_id per train row (for alc_la logit adj)
    if loss_type in {"alc", "alc_la"}:
        if split_type == "temporal":
            ac = dict(alc_cfg or {})
            train_drug_ids = [s[1] for s in sids_tr]
            train_df_alc = pd.DataFrame({
                "label": y_tr.astype(float),
                "year": train_years,
                "drug_id": train_drug_ids,
            })
            # Future horizon: midpoint of temporal test window (cutoff+2 .. )
            target_year = float(exp["cutoff"]) + 4.0
            from amrood.training.alc import build_alc_prior_table
            alc_mode = ac.get("mode", "holdover")
            # BBSE/EM estimates the test prior at eval time from unlabeled test
            # predictions, so the build-time extrapolation is irrelevant — build
            # with the conservative holdover prior just to obtain pi_train(g) and
            # the hierarchical fallbacks; pi_future(g) is replaced by the EM
            # estimate after prediction (see recalibration block below).
            build_mode = "holdover" if alc_mode in ALC_EM_MODES else alc_mode
            alc_table = build_alc_prior_table(
                train_df_alc,
                label_col="label", year_col="year", group_col="drug_id",
                n_bins=ac.get("n_bins", 4),
                target_year=target_year,
                mode=build_mode,
                shrink=ac.get("shrink", 0.5),
                alpha=ac.get("alpha", 1.0),
                min_cell_samples=ac.get("min_cell_samples", 50),
                min_bin_samples=ac.get("min_bin_samples", 20),
            )
            alc_table.meta["requested_mode"] = alc_mode
            alc_test_groups = [s[1] for s in sids_te]
            alc_train_groups = train_drug_ids
        else:
            log.info("ALC (%s): non-temporal split '%s' → behaves as ERM (no recalibration).",
                     loss_type, split_type)

    # ── Pre-compute model-independent structures ─────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # GNN drug graphs
    drug_graph_bank = None
    drug_id_list = None
    drug_tr_idx = None
    drug_val_idx = None
    drug_te_idx = None

    if model_type != "mlp":
        from amrood.models.mol_graph import build_drug_graph_bank, get_feature_dims
        from amrood.models.graph_fusion import GNNFusionModel

        drug_graph_bank = build_drug_graph_bank(drugs)
        drug_id_list = sorted(drug_graph_bank.keys())
        node_feat_dim, edge_feat_dim = get_feature_dims()
        log.info("Drug graphs: %d drugs", len(drug_graph_bank))

        drug_id_to_idx = {did: i for i, did in enumerate(drug_id_list)}
        drug_tr_idx = np.array([drug_id_to_idx.get(s[1], 0) for s in sids_tr], dtype=np.int64)
        drug_val_idx = np.array([drug_id_to_idx.get(s[1], 0) for s in sids_val], dtype=np.int64)
        drug_te_idx = np.array([drug_id_to_idx.get(s[1], 0) for s in sids_te], dtype=np.int64)

    # Scaffold environment IDs for env-based losses
    group_ids_tr = None
    n_scaffold_groups = 0
    if loss_type in ENV_LOSSES:
        scaffold_list = [drug_scaffold.get(sid[1], "unknown") for sid in sids_tr]
        unique_scaffolds = sorted(set(scaffold_list))
        s2idx = {s: i for i, s in enumerate(unique_scaffolds)}
        group_ids_tr = np.array([s2idx[s] for s in scaffold_list], dtype=np.int64)
        n_scaffold_groups = len(unique_scaffolds)

    # Edit pairs for edit-aware losses
    edit_pairs_df_for_loss = None
    if loss_type in EDIT_LOSSES:
        from amrood.chemistry.mmp import find_local_edit_pairs
        from amrood.chemistry.scaffold import compute_scaffolds_table
        scaffolds_df_for_edit = compute_scaffolds_table(drugs)
        edit_pairs_df_for_loss = find_local_edit_pairs(drugs, scaffolds_df_for_edit)

    # ── Inner train function ─────────────────────────────────────────
    def _create_and_train(hp: dict, run_epochs: int | None = None, save_dir=None, seed: int = 42):
        set_global_seed(seed)
        _dp = hp["dropout"]
        _lr = hp["learning_rate"]
        _wd = hp["weight_decay"]
        _hs = hp["hidden_size"]
        _fh = hp["fusion_hidden"]
        _bs = hp["batch_size"]
        _ep = run_epochs or epochs

        if model_type == "mlp":
            bact_hidden = [_hs, _hs // 2] if bact_dim > 1 else [_hs // 4, _hs // 8]
            mcfg = {
                "bacteria_encoder": {"hidden_dims": bact_hidden, "dropout": _dp},
                "drug_encoder": {"hidden_dims": [_hs, _hs // 2], "dropout": _dp},
                "fusion": {"method": "concat_product", "hidden_dims": [_fh, _fh // 2], "dropout": _dp},
            }
            _model = MLPFusionModel(bact_dim, drug_dim, mcfg)
        else:
            _gh = hp.get("gnn_hidden", 128)
            _gl = hp.get("gnn_layers", 3)
            mcfg = {
                "bacteria_encoder": {"hidden_dims": [_hs, _hs // 2], "dropout": _dp},
                "gnn_type": model_type,
                "gnn_hidden": _gh,
                "gnn_layers": _gl,
                "gnn_out_dim": _gh,
                "fusion": {"method": "concat_product", "hidden_dims": [_fh, _fh // 2], "dropout": _dp},
            }
            _model = GNNFusionModel(bact_dim, drug_graph_bank, drug_id_list, mcfg)

        _tcfg = {
            "epochs": _ep,
            "batch_size": _bs if model_type == "mlp" else min(_bs, 128),
            "learning_rate": _lr,
            "weight_decay": _wd,
            "task": "classification",
            "loss": {"type": loss_type},
            "early_stopping": {"patience": 10, "mode": "max"},
            "scheduler": {"type": "cosine"},
        }

        _trainer = Trainer(_model, _tcfg, device=device)

        # ── Loss-specific setup ──────────────────────────────────────
        _drug_tr = drug_tr_idx if model_type != "mlp" else None
        _drug_val = drug_val_idx if model_type != "mlp" else None

        _train_ds = AMRDataset(bact_tr, drug_tr, y_tr, drug_indices=_drug_tr)

        if loss_type == "class_balanced":
            _trainer.setup_class_weights(y_tr)

        if loss_type in ENV_LOSSES and group_ids_tr is not None:
            _train_ds.group_ids = torch.as_tensor(group_ids_tr, dtype=torch.long)
            if loss_type == "group_dro":
                _trainer.setup_group_dro(n_groups=n_scaffold_groups, eta=0.1)

        if loss_type in EDIT_LOSSES and edit_pairs_df_for_loss is not None:
            from amrood.training.dataset import EditPairDataset
            edit_ds = EditPairDataset(sids_tr, y_tr, edit_pairs_df_for_loss)
            _trainer.setup_edit_regularization(edit_ds)

        if loss_type in SIM_LOSSES:
            from amrood.training.dataset import DrugSimilarityPairDataset
            sim_ds = DrugSimilarityPairDataset(sids_tr, y_tr, fp_matrix, fp_map)
            _trainer.setup_graph_laplacian(sim_ds)

        if loss_type in {"alc", "alc_la"} and alc_table is not None:
            _trainer.setup_alc(alc_table, train_groups=alc_train_groups)

        if recency_setup is not None:
            _ry, _cut, _rc = recency_setup
            _trainer.setup_recency(
                _ry, cutoff=_cut, tau=_rc["tau"], beta=_rc["beta"],
                clip=_rc["clip"], ess_floor=_rc["ess_floor"],
            )

        _val_ds = AMRDataset(bact_val, drug_val, y_val, drug_indices=_drug_val)

        t0 = time.time()
        summary = _trainer.train(_train_ds, _val_ds, save_dir=save_dir)
        _train_time = time.time() - t0

        return _trainer, summary["best_val_metric"], _train_time

    # ── Default hyperparameters ──────────────────────────────────────
    default_hp = {
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "dropout": 0.3,
        "hidden_size": 256,
        "fusion_hidden": 128,
        "batch_size": 256,
    }
    if model_type != "mlp":
        default_hp["gnn_hidden"] = 128
        default_hp["gnn_layers"] = 3

    best_hp = preset_hp if preset_hp else default_hp

    # ── Optuna HP tuning (if requested and no preset) ────────────────
    if hp_trials > 0 and preset_hp is None:
        try:
            import optuna
        except ImportError:
            log.error("optuna is required for HP tuning: pip install optuna")
            raise

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        tune_epochs = min(epochs, 30)

        model_logger = logging.getLogger("amrood.models")
        prev_level = model_logger.level
        model_logger.setLevel(logging.WARNING)

        def objective(trial):
            hp = {
                "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
                "dropout": trial.suggest_float("dropout", 0.1, 0.5),
                "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256, 512]),
                "fusion_hidden": trial.suggest_categorical("fusion_hidden", [32, 64, 128]),
                "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
            }
            if model_type != "mlp":
                hp["gnn_hidden"] = trial.suggest_categorical("gnn_hidden", [64, 128, 256])
                hp["gnn_layers"] = trial.suggest_int("gnn_layers", 2, 4)

            _, val_auroc, _ = _create_and_train(hp, run_epochs=tune_epochs)
            return val_auroc

        log.info("HP tuning: %d trials (tune_epochs=%d) ...", hp_trials, tune_epochs)
        study = optuna.create_study(direction="maximize")
        study.enqueue_trial(default_hp)
        study.optimize(objective, n_trials=hp_trials, show_progress_bar=True)

        model_logger.setLevel(prev_level)

        best_hp = {**default_hp, **study.best_params}
        log.info("Best HP (val_auroc=%.4f): %s", study.best_value, study.best_params)

        hp_results = {
            "best_params": study.best_params,
            "best_val_auroc": study.best_value,
            "n_trials": hp_trials,
            "tune_epochs": tune_epochs,
            "all_trials": [
                {"number": t.number, "params": t.params, "value": t.value}
                for t in study.trials
            ],
        }
        with open(exp_dir / "hp_tuning.json", "w") as f:
            json.dump(hp_results, f, indent=2, default=str)

        # HP tuning only — skip multi-seed evaluation
        return {"exp_id": exp_id, "best_hp": best_hp, "status": "hp_tune_only",
                "best_val_auroc": study.best_value}

    # ── Multi-seed training + evaluation ─────────────────────────────
    log.info("Training %s/%s on %s (epochs=%d, seeds=%s) ...",
             model_type, loss_type, device, epochs, SEEDS)

    test_ds = AMRDataset(
        bact_te, drug_te, y_te,
        drug_indices=drug_te_idx if model_type != "mlp" else None,
    )
    test_idx_set = {idx: i for i, idx in enumerate(kept_test_idx)}

    # ── Eval-time OOD score (genome nearest-train Jaccard) ────────────
    # Model-independent → compute once. Drives selective-prediction metrics for
    # EVERY loss on temporal splits when genome features are available; the
    # abstention is orthogonal to the training objective (TDR hybrid).
    oc = {**OOD_DEFAULTS, **(ood_cfg or {})}
    ood_scores = None
    ood_meta = {"available": False}
    if genome_dim > 0 and split_type == "temporal" and genome_feat_map:
        from amrood.evaluation.ood_score import compute_genome_ood_from_vectors
        train_iso_u = list(dict.fromkeys(s[0] for s in sids_tr))
        Gtr = np.array(
            [genome_feat_map[i] for i in train_iso_u if i in genome_feat_map],
            dtype=np.float32,
        )
        test_iso_genomes = {
            s[0]: genome_feat_map[s[0]] for s in sids_te if s[0] in genome_feat_map
        }
        test_sample_isolates = [s[0] for s in sids_te]
        if len(Gtr) and test_iso_genomes:
            ood_scores, ood_meta = compute_genome_ood_from_vectors(
                Gtr, test_iso_genomes, test_sample_isolates,
                threshold_mode=oc["threshold_mode"],
                target_coverage=oc["coverage"],
            )
            log.info("OOD score: thr=%.4f (%s), abstain@thr=%.3f, "
                     "n_with_genome=%d/%d, train_self_p95=%.4f",
                     ood_meta.get("threshold") or float("nan"),
                     ood_meta.get("threshold_mode"),
                     ood_meta.get("abstain_frac_at_threshold") or float("nan"),
                     ood_meta.get("n_with_genome", 0), len(test_sample_isolates),
                     ood_meta.get("train_self_p95") or float("nan"))

    seed_results = []
    for seed in SEEDS:
        seed_dir = exp_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        train_save_dir = str(seed_dir) if save_models else None
        trainer, val_auroc, train_time = _create_and_train(
            best_hp, save_dir=train_save_dir, seed=seed,
        )
        log.info("  seed=%d: val_auroc=%.4f, train_time=%.1fs", seed, val_auroc, train_time)

        y_pred = trainer.predict(test_ds)
        metrics = compute_classification_metrics(y_te, y_pred)
        conf = _confusion_at(y_te, y_pred)
        from amrood.evaluation.calibration import compute_calibration_metrics
        cal = compute_calibration_metrics(y_te, y_pred)

        seed_res = {
            "seed": seed,
            "val_auroc": val_auroc,
            "test_auroc": metrics.get("auroc"),
            "test_auprc": metrics.get("auprc"),
            "test_mcc": metrics.get("mcc"),
            "test_ece": cal.get("ece"),
            "test_brier": cal.get("brier"),
            # The 2x2 table is the sufficient statistic for every
            # threshold metric (PPV, NPV, sensitivity, specificity).
            # Storing only derived scalars makes PPV unrecoverable later.
            "test_confusion": conf["confusion"],
            "test_ppv": conf["ppv"],
            "test_sensitivity": conf["sensitivity"],
            "train_time_s": round(train_time, 1),
            "subgroups": {},
        }

        # Recency weighting meta (ESS etc.), recorded for the recency loss.
        if getattr(trainer, "recency_meta", None) is not None:
            seed_res["recency"] = trainer.recency_meta

        # ── Selective prediction (OOD abstention) metrics ─────────────────
        # Rank test by genome OOD score; abstain on most-OOD first; report
        # coverage-risk curve, AUROC@coverage, risk-coverage AUC. Applied to
        # every loss when an OOD score is available (orthogonal to training).
        if ood_scores is not None:
            from amrood.evaluation.metrics_classification import selective_metrics
            sel = selective_metrics(
                y_te, y_pred, ood_scores,
                coverages=oc["coverages"], risk="error",
            )
            sel_auroc = selective_metrics(
                y_te, y_pred, ood_scores,
                coverages=oc["coverages"], risk="auroc",
            )
            cov_key = f"{float(oc['coverage']):.2f}"
            seed_res["selective"] = {
                "ood_meta": ood_meta,
                "coverages": list(oc["coverages"]),
                "auroc_at_coverage": sel["auroc_at_coverage"],
                "risk_at_coverage": sel["risk_at_coverage"],
                "risk_coverage_auc_error": sel["risk_coverage_auc"],
                "risk_coverage_auc_auroc": sel_auroc["risk_coverage_auc"],
                "auroc_at_target": sel["auroc_at_coverage"].get(cov_key),
                "error_at_target": sel["risk_at_coverage"].get(cov_key),
                "curve": sel["curve"],
            }

        # ── Per-sample sidecar (predictions, labels, OOD score) ───────────
        # Persist per-sample test outputs so selective metrics can be recomputed
        # post-hoc without re-inference (label-shift lesson). Optional flag.
        if oc.get("save_per_sample", True):
            ps = {
                "isolate_id": [s[0] for s in sids_te],
                "drug_id": [s[1] for s in sids_te],
                "y_true": [float(v) for v in y_te],
                "y_prob": [float(v) for v in y_pred],
            }
            if ood_scores is not None:
                ps["ood_score"] = [
                    (float(v) if not np.isnan(v) else None) for v in ood_scores
                ]
            with open(seed_dir / "per_sample.json", "w") as f:
                json.dump(ps, f)

        # ── ALC eval-time recalibration (primary metrics: AUPRC/ECE/Brier) ──
        # AUROC is a ranking metric and is (near-)invariant to per-drug monotone
        # rescaling, so we expect AUPRC/ECE/Brier to move and pooled AUROC to be
        # tracked only for non-degradation.
        if loss_type in {"alc", "alc_la"} and alc_table is not None and alc_test_groups is not None:
            from amrood.training.alc import recalibrate_probs
            _ac = dict(alc_cfg or {})
            _requested_mode = alc_table.meta.get("requested_mode", _ac.get("mode", "holdover"))
            recal_table = alc_table
            if _requested_mode in ALC_EM_MODES:
                # Transductive: estimate the *test* prior per drug from the
                # unlabeled test predictions (y_te NOT used), then recalibrate
                # with the same logit shift. Replaces train-extrapolation.
                from amrood.training.alc import estimate_test_prior_table
                recal_table = estimate_test_prior_table(
                    y_pred, alc_test_groups, alc_table,
                    mode=_requested_mode,
                    max_iter=_ac.get("em_max_iter", 200),
                    tol=_ac.get("em_tol", 1e-6),
                    shrink=_ac.get("em_shrink", 0.0),
                    min_group_n=_ac.get("em_min_group_n", 30),
                )
            y_pred_alc = recalibrate_probs(
                y_pred, alc_test_groups, recal_table,
                model_removed_train_prior=(loss_type == "alc_la"),
            )
            m_alc = compute_classification_metrics(y_te, y_pred_alc)
            cal_alc = compute_calibration_metrics(y_te, y_pred_alc)
            seed_res["alc"] = {
                "test_auroc": m_alc.get("auroc"),
                "test_auprc": m_alc.get("auprc"),
                "test_mcc": m_alc.get("mcc"),
                "test_ece": cal_alc.get("ece"),
                "test_brier": cal_alc.get("brier"),
            }
            if _requested_mode in ALC_EM_MODES:
                # Persist the estimated test prior per drug + the *actual* test
                # prevalence per drug so prior-recovery (wMAE) can be evaluated
                # offline (feasibility gate 3a). y_te used ONLY for this audit,
                # never for the EM estimate or the recalibration.
                import collections as _collections
                grp_pos = _collections.defaultdict(float)
                grp_n = _collections.defaultdict(int)
                for _g, _y in zip(alc_test_groups, y_te):
                    grp_pos[_g] += float(_y)
                    grp_n[_g] += 1
                em_audit = {}
                for _g in recal_table.pi_future:
                    n = grp_n.get(_g, 0)
                    em_audit[str(_g)] = {
                        "pi_train": round(float(recal_table.train_prior(_g)), 5),
                        "pi_test_hat": round(float(recal_table.future_prior(_g)), 5),
                        "pi_test_actual": round(grp_pos[_g] / n, 5) if n > 0 else None,
                        "test_n": n,
                    }
                seed_res["alc_em_audit"] = em_audit
                seed_res["alc"]["em_meta"] = recal_table.meta.get("prior_source"), \
                    recal_table.meta.get("em_mean_iters")
            log.info("  ALC recal: AUPRC %.4f→%.4f, ECE %.4f→%.4f, Brier %.4f→%.4f, AUROC %.4f→%.4f",
                     metrics.get("auprc") or 0, m_alc.get("auprc") or 0,
                     cal.get("ece") or 0, cal_alc.get("ece") or 0,
                     cal.get("brier") or 0, cal_alc.get("brier") or 0,
                     metrics.get("auroc") or 0, m_alc.get("auroc") or 0)
            # Subgroup metrics below intentionally use the RAW predictions so
            # they remain comparable to all other losses (ALC effect is reported
            # in the dedicated "alc" block above).

        # Subgroup evaluation per seed
        for sg_name, sg_pair_idx in subgroups.items():
            if len(sg_pair_idx) == 0:
                seed_res["subgroups"][sg_name] = {"pairs": 0, "auroc": None}
                continue
            sg_positions = [test_idx_set[idx] for idx in sg_pair_idx if idx in test_idx_set]
            if len(sg_positions) < 10:
                seed_res["subgroups"][sg_name] = {"pairs": len(sg_positions), "auroc": None}
                continue
            sg_y = y_te[sg_positions]
            sg_pred = y_pred[sg_positions]
            if len(np.unique(sg_y)) < 2:
                seed_res["subgroups"][sg_name] = {"pairs": len(sg_positions), "auroc": None}
                continue
            sg_metrics = compute_classification_metrics(sg_y, sg_pred)
            # Brier and error rate are means over pairs, so the prevalence-
            # weighted sum of the subgroups equals the pooled value exactly.
            # AUROC is rank-based and has no such property, so an additive
            # decomposition of the temporal gap must be built on these.
            sg_brier = float(np.mean((sg_pred - sg_y) ** 2))
            sg_err = float(np.mean((sg_pred >= 0.5).astype(int) != sg_y))
            sg_conf = _confusion_at(sg_y, sg_pred)
            seed_res["subgroups"][sg_name] = {
                "pairs": len(sg_positions),
                "drugs": int(pairs.iloc[sg_pair_idx]["drug_id"].nunique()),
                "auroc": sg_metrics.get("auroc"),
                "auprc": sg_metrics.get("auprc"),
                "mcc": sg_metrics.get("mcc"),
                "brier": sg_brier,
                "error_rate": sg_err,
                "positive_rate": float(np.mean(sg_y)),
                "confusion": sg_conf["confusion"],
                "ppv": sg_conf["ppv"],
                "sensitivity": sg_conf["sensitivity"],
            }

        with open(seed_dir / "results.json", "w") as f:
            json.dump(seed_res, f, indent=2, default=str)
        seed_results.append(seed_res)

    # ── Aggregate across seeds ───────────────────────────────────────
    def _agg(key):
        vals = [r[key] for r in seed_results if r.get(key) is not None]
        if not vals:
            return None, None
        return float(np.mean(vals)), float(np.std(vals))

    auroc_mean, auroc_std = _agg("test_auroc")
    auprc_mean, auprc_std = _agg("test_auprc")
    mcc_mean, mcc_std = _agg("test_mcc")
    ece_mean, ece_std = _agg("test_ece")
    brier_mean, brier_std = _agg("test_brier")
    train_time_mean, _ = _agg("train_time_s")

    def _agg_nested(block_key, metric_key):
        vals = [r[block_key][metric_key] for r in seed_results
                if r.get(block_key, {}).get(metric_key) is not None]
        if not vals:
            return None, None
        return float(np.mean(vals)), float(np.std(vals))

    log.info("AUROC=%.4f+/-%.4f, AUPRC=%.4f+/-%.4f, MCC=%.4f+/-%.4f",
             auroc_mean or 0, auroc_std or 0, auprc_mean or 0, auprc_std or 0,
             mcc_mean or 0, mcc_std or 0)

    results = {
        "exp_id": exp_id,
        "goal": exp["goal"],
        "source_group": exp["source_group"],
        "split": split_type,
        "cutoff": exp["cutoff"],
        "use_genome": exp["use_genome"],
        "loss": loss_type,
        "model": model_type,
        "bact_dim": bact_dim,
        "train_size": len(y_tr),
        "val_size": len(y_val),
        "test_size": len(y_te),
        "train_time_s": round(train_time_mean, 1) if train_time_mean else None,
        "n_seeds": len(SEEDS),
        "test_auroc": round(auroc_mean, 4) if auroc_mean else None,
        "test_auroc_std": round(auroc_std, 4) if auroc_std else None,
        "test_auprc": round(auprc_mean, 4) if auprc_mean else None,
        "test_auprc_std": round(auprc_std, 4) if auprc_std else None,
        "test_mcc": round(mcc_mean, 4) if mcc_mean else None,
        "test_mcc_std": round(mcc_std, 4) if mcc_std else None,
        "test_ece": round(ece_mean, 4) if ece_mean is not None else None,
        "test_ece_std": round(ece_std, 4) if ece_std is not None else None,
        "test_brier": round(brier_mean, 4) if brier_mean is not None else None,
        "test_brier_std": round(brier_std, 4) if brier_std is not None else None,
        "best_hp": best_hp,
        "subgroups": {},
        "per_seed": seed_results,
    }

    # ── ALC-corrected aggregate metrics (primary: AUPRC/ECE/Brier) ────
    if loss_type in {"alc", "alc_la"} and alc_table is not None and alc_test_groups is not None:
        alc_block = {}
        for mk in ("test_auroc", "test_auprc", "test_mcc", "test_ece", "test_brier"):
            m, s = _agg_nested("alc", mk)
            alc_block[mk] = round(m, 4) if m is not None else None
            alc_block[f"{mk}_std"] = round(s, 4) if s is not None else None
        alc_block["prior_table"] = alc_table.as_dict()
        results["alc"] = alc_block
        log.info("ALC aggregate: AUPRC %s→%s, ECE %s→%s, Brier %s→%s, AUROC %s→%s",
                 results["test_auprc"], alc_block["test_auprc"],
                 results["test_ece"], alc_block["test_ece"],
                 results["test_brier"], alc_block["test_brier"],
                 results["test_auroc"], alc_block["test_auroc"])

    # ── Selective-prediction aggregate (across seeds) ─────────────────
    if any(r.get("selective") for r in seed_results):
        sel_vals = [r["selective"] for r in seed_results if r.get("selective")]
        cov_key = f"{float(oc['coverage']):.2f}"

        def _agg_floats(getter):
            vs = [getter(s) for s in sel_vals]
            vs = [float(v) for v in vs if v is not None and not (isinstance(v, float) and np.isnan(v))]
            if not vs:
                return None, None
            return round(float(np.mean(vs)), 4), round(float(np.std(vs)), 4)

        at_m, at_s = _agg_floats(lambda s: s["auroc_at_coverage"].get(cov_key))
        full_m, full_s = _agg_floats(lambda s: s["auroc_at_coverage"].get("1.00"))
        rca_m, rca_s = _agg_floats(lambda s: s.get("risk_coverage_auc_auroc"))
        results["selective"] = {
            "coverage_target": float(oc["coverage"]),
            "auroc_at_full_coverage": full_m,
            "auroc_at_full_coverage_std": full_s,
            "auroc_at_target_coverage": at_m,
            "auroc_at_target_coverage_std": at_s,
            "risk_coverage_auc_auroc": rca_m,
            "risk_coverage_auc_auroc_std": rca_s,
            "ood_meta": sel_vals[0].get("ood_meta"),
        }
        log.info("Selective: AUROC@1.0=%s → AUROC@%.0f%%cov=%s, risk-cov-AUC=%s",
                 full_m, 100 * float(oc["coverage"]), at_m, rca_m)

    # Aggregate subgroup metrics
    all_sg_names = set()
    for sr in seed_results:
        all_sg_names.update(sr.get("subgroups", {}).keys())

    ADDITIVE_SG_METRICS = ("brier", "error_rate", "positive_rate",
                           "ppv", "sensitivity")
    for sg_name in sorted(all_sg_names):
        sg_aurocs, sg_auprcs, sg_mccs = [], [], []
        sg_extra = {k: [] for k in ADDITIVE_SG_METRICS}
        sg_pairs = 0
        sg_drugs = 0
        for sr in seed_results:
            sg = sr.get("subgroups", {}).get(sg_name, {})
            if sg.get("auroc") is not None:
                sg_aurocs.append(sg["auroc"])
            if sg.get("auprc") is not None:
                sg_auprcs.append(sg["auprc"])
            if sg.get("mcc") is not None:
                sg_mccs.append(sg["mcc"])
            for k in ADDITIVE_SG_METRICS:
                if sg.get(k) is not None:
                    sg_extra[k].append(sg[k])
            sg_pairs = max(sg_pairs, sg.get("pairs", 0))
            sg_drugs = max(sg_drugs, sg.get("drugs", 0))

        sg_agg = {"pairs": sg_pairs, "drugs": sg_drugs}
        for name, vals in ([("auroc", sg_aurocs), ("auprc", sg_auprcs), ("mcc", sg_mccs)]
                           + [(k, sg_extra[k]) for k in ADDITIVE_SG_METRICS]):
            if vals:
                sg_agg[name] = round(float(np.mean(vals)), 4)
                sg_agg[f"{name}_std"] = round(float(np.std(vals)), 4)
            else:
                sg_agg[name] = None
                sg_agg[f"{name}_std"] = None
        results["subgroups"][sg_name] = sg_agg

    with open(exp_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results


# ======================================================================
# Main
# ======================================================================
def main():
    parser = argparse.ArgumentParser(description="Goal-based robustness experiments")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--goal", type=str, choices=["A", "B"], default=None,
                        help="A=temporal robustness, B=structural OOD")
    parser.add_argument("--source", type=str, default=None,
                        choices=list(SOURCE_GROUPS.keys()))
    parser.add_argument("--cutoff", type=int, default=None)
    parser.add_argument("--loss", type=str, default=None, choices=ALL_LOSSES)
    parser.add_argument("--model", type=str, nargs="+", default=None,
                        choices=MODELS, help="One or more model types (e.g. --model gcn attentivefp gatedgcn)")
    parser.add_argument("--split", type=str, default=None, choices=STRUCTURAL_SPLITS)
    parser.add_argument("--goal-a-split", type=str, default=None,
                        choices=["temporal", "matched_random", "both"],
                        help="Goal A split selector. 'temporal' skips matched_random "
                             "(default None = both, preserving legacy behavior).")
    parser.add_argument("--genome", type=str, default=None, choices=["on", "off"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-models", action="store_true",
                        help="Save best_model.pt checkpoints. Disabled by default to reduce disk usage.")
    parser.add_argument("--min-free-gb", type=float, default=5.0,
                        help="Stop before running if the results filesystem has less free space (default: 5 GB; 0 disables)")
    parser.add_argument("--hp-trials", type=int, default=0,
                        help="Number of Optuna HP tuning trials per (model x loss) pair (0=no tuning)")
    parser.add_argument("--hp-tune-cutoff", type=int, default=2008,
                        help="Temporal cutoff year used for HP tuning (default: 2008)")
    parser.add_argument("--hp-tune-source", type=str, default=None,
                        choices=list(SOURCE_GROUPS.keys()),
                        help="Source group for HP tuning (default: ALL sources)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Explicit seed list (e.g. --seeds 42 123 456)")
    parser.add_argument("--n-seeds", type=int, default=None, choices=[1, 2, 3, 4, 5],
                        help="Number of seeds to use (1=fast test, 3=default)")
    # ── ALC (Anticipatory Label-shift Correction) knobs ──────────────
    parser.add_argument("--alc-mode", type=str, default=ALC_DEFAULTS["mode"],
                        choices=["holdover", "linear", "ewma", "none", "em", "bbse"],
                        help="ALC prior mode. holdover/linear/ewma/none extrapolate "
                             "the train timeline; em/bbse estimate the test prior "
                             "transductively from unlabeled test predictions "
                             "(Saerens-EM / BBSE). Default: holdover")
    parser.add_argument("--alc-shrink", type=float, default=ALC_DEFAULTS["shrink"],
                        help="Blend extrapolation toward conservative holdover prior [0,1]")
    parser.add_argument("--alc-n-bins", type=int, default=ALC_DEFAULTS["n_bins"],
                        help="Number of year bins for ALC prior estimation")
    parser.add_argument("--alc-alpha", type=float, default=ALC_DEFAULTS["alpha"],
                        help="Laplace smoothing for ALC prevalence")
    parser.add_argument("--alc-min-cell", type=int, default=ALC_DEFAULTS["min_cell_samples"],
                        help="Min pooled train samples to keep a per-drug prior")
    parser.add_argument("--alc-min-bin", type=int, default=ALC_DEFAULTS["min_bin_samples"],
                        help="Min per-bin samples before backing off to class/global prior")
    parser.add_argument("--alc-em-max-iter", type=int, default=ALC_DEFAULTS["em_max_iter"],
                        help="Max Saerens-EM iterations for BBSE/EM test-prior estimation")
    parser.add_argument("--alc-em-tol", type=float, default=ALC_DEFAULTS["em_tol"],
                        help="EM convergence tolerance on per-group prior delta")
    parser.add_argument("--alc-em-shrink", type=float, default=ALC_DEFAULTS["em_shrink"],
                        help="Blend EM test-prior estimate toward pi_train(g) [0,1]")
    parser.add_argument("--alc-em-min-group-n", type=int, default=ALC_DEFAULTS["em_min_group_n"],
                        help="Below this many test samples a group falls back to pi_train (no EM)")
    # ── Recency weighting (TDR hybrid; temporal split only) ──────────
    parser.add_argument("--recency-tau", type=float, default=RECENCY_DEFAULTS["tau"],
                        help="Recency decay constant in years (larger -> flatter -> higher ESS)")
    parser.add_argument("--recency-beta", type=float, default=RECENCY_DEFAULTS["beta"],
                        help="Recency temperature exponent (1=full recency, 0=ERM)")
    parser.add_argument("--recency-snw", dest="recency_snw", action="store_true", default=True,
                        help="Self-normalize recency weights to mean 1 (default on)")
    parser.add_argument("--recency-clip", type=float, default=None,
                        help="Optional upper bound on recency weights pre-normalization")
    parser.add_argument("--recency-ess-floor", type=float, default=RECENCY_DEFAULTS["ess_floor"],
                        help="ESS-floor guardrail; warn when ESS fraction drops below this")
    # ── OOD selective-prediction (eval-time abstention) ──────────────
    parser.add_argument("--ood-coverage", type=float, default=OOD_DEFAULTS["coverage"],
                        help="Target coverage for AUROC@coverage / coverage-mode threshold")
    parser.add_argument("--ood-threshold-mode", type=str, default=OOD_DEFAULTS["threshold_mode"],
                        choices=["train_p95", "train_p99", "coverage"],
                        help="Abstention threshold from train-self quantile or test coverage")
    parser.add_argument("--no-save-per-sample", dest="save_per_sample",
                        action="store_false", default=True,
                        help="Disable per-sample prediction sidecar (saves disk)")
    args = parser.parse_args()

    alc_cfg = {
        "mode": args.alc_mode,
        "shrink": args.alc_shrink,
        "n_bins": args.alc_n_bins,
        "alpha": args.alc_alpha,
        "min_cell_samples": args.alc_min_cell,
        "min_bin_samples": args.alc_min_bin,
        "em_max_iter": args.alc_em_max_iter,
        "em_tol": args.alc_em_tol,
        "em_shrink": args.alc_em_shrink,
        "em_min_group_n": args.alc_em_min_group_n,
    }

    recency_cfg = {
        "tau": args.recency_tau,
        "beta": args.recency_beta,
        "clip": args.recency_clip,
        "ess_floor": args.recency_ess_floor,
    }
    ood_cfg = {
        "coverage": args.ood_coverage,
        "threshold_mode": args.ood_threshold_mode,
        "coverages": OOD_DEFAULTS["coverages"],
        "save_per_sample": args.save_per_sample,
    }

    global SEEDS
    if args.seeds is not None:
        SEEDS = args.seeds
    elif args.n_seeds is not None:
        SEEDS = [42, 123, 456, 789, 1024][:args.n_seeds]
    log.info("Seeds: %s", SEEDS)

    # ── Dependency check ────────────────────────────────────────────
    _missing = []
    for _mod in ("rdkit", "torch"):
        try:
            __import__(_mod)
        except ImportError:
            _missing.append(_mod)
    if _missing:
        raise ImportError(
            f"Missing required packages: {', '.join(_missing)}. "
            "Activate the correct conda/venv environment before running."
        )

    raw_dir = resolve_raw_dir(args.data_dir)
    log.info("Resolved data dir: %s", raw_dir)
    if args.results_dir:
        robustness_root = Path(args.results_dir)
    elif args.run_name:
        robustness_root = PROJECT_ROOT / "results" / args.run_name
    else:
        robustness_root = PROJECT_ROOT / "results" / "robustness"
    robustness_root.mkdir(parents=True, exist_ok=True)

    # Goal별 하위 폴더 분리 (all_results.json 충돌 방지)
    if args.goal:
        results_base = robustness_root / f"goal_{args.goal}"
    else:
        results_base = robustness_root / "all"
    results_base.mkdir(parents=True, exist_ok=True)

    space_ok, free_gb = has_min_free_space(results_base, args.min_free_gb)
    if not space_ok:
        raise RuntimeError(
            f"Insufficient free disk space for results: {free_gb:.2f} GB available "
            f"under {results_base}, requires at least {args.min_free_gb:.2f} GB. "
            "Free space or lower --min-free-gb before resuming."
        )

    # ── File logger (timestamped, one file per run) ─────────────────
    _ts = time.strftime("%Y%m%d_%H%M%S")
    log_file = results_base / f"experiment_log_{_ts}.txt"
    _fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_fh)
    log.info("Log file: %s", log_file)
    log.info("Command: %s", " ".join(sys.argv))

    experiments = build_experiments(
        goal=args.goal,
        source_filter=args.source,
        cutoff_filter=args.cutoff,
        loss_filter=args.loss,
        model_filter=args.model,
        split_filter=args.split,
        genome_filter=args.genome,
        goal_a_split=args.goal_a_split,
    )

    log.info("Total experiments: %d", len(experiments))
    log.info("Goals: %s", sorted(set(e["goal"] for e in experiments)))
    log.info("Models: %s", sorted(set(e["model"] for e in experiments)))
    log.info("Losses: %s", sorted(set(e["loss"] for e in experiments)))
    log.info("Sources: %s", sorted(set(e["source_group"] for e in experiments)))

    # ── Load previously completed results (resume support) ───────────
    all_results_path = results_base / "all_results.json"
    all_results = []
    completed_ids = set()
    if all_results_path.exists():
        with open(all_results_path, "r") as f:
            all_results = json.load(f)
        completed_ids = {r["exp_id"] for r in all_results if r.get("test_auroc") is not None}
        log.info("Resuming: %d already completed.", len(completed_ids))

    remaining = [e for e in experiments if e["id"] not in completed_ids]
    log.info("Remaining: %d / %d", len(remaining), len(experiments))

    if args.dry_run:
        for e in remaining[:20]:
            log.info("  %s", e["id"])
        if len(remaining) > 20:
            log.info("  ... and %d more", len(remaining) - 20)
        return

    # ── Load pre-tuned HPs (shared across goals) ────────────────────
    tuned_hp_path = robustness_root / "tuned_hp.json"
    tuned_hp = {}
    if tuned_hp_path.exists():
        with open(tuned_hp_path, "r") as f:
            tuned_hp = json.load(f)
        log.info("Loaded %d pre-tuned HP configs", len(tuned_hp))

    # ── HP tuning phase: tune per (model x loss) ─────────────────────
    if args.hp_trials > 0:
        models_in_exps = sorted(set(e["model"] for e in experiments))
        losses_in_exps = sorted(set(e["loss"] for e in experiments))
        pairs_to_tune = [
            (m, l) for m in models_in_exps for l in losses_in_exps
            if f"{m}__{l}" not in tuned_hp
        ]

        if pairs_to_tune:
            tune_source = args.hp_tune_source
            tune_sources = SOURCE_GROUPS[tune_source] if tune_source else None
            log.info("=" * 60)
            log.info("HP TUNING PHASE: %d (model x loss) pairs, %d trials each",
                     len(pairs_to_tune), args.hp_trials)
            log.info("Tuning on temporal split, cutoff=%d, source=%s",
                     args.hp_tune_cutoff, tune_source or "ALL")
            log.info("=" * 60)

            from tqdm import tqdm
            tune_bar = tqdm(pairs_to_tune, desc="HP Tuning", unit="pair")
            for model_name, loss_name in tune_bar:
                tune_bar.set_postfix_str(f"{model_name}/{loss_name}")
                hp_key = f"{model_name}__{loss_name}"

                tune_exp = {
                    "id": f"hp_tune_{hp_key}",
                    "goal": "A",
                    "source_group": tune_source or "ALL",
                    "sources": tune_sources,
                    "cutoff": args.hp_tune_cutoff,
                    "use_genome": False,
                    "loss": loss_name,
                    "model": model_name,
                    "split": "temporal",
                }
                tune_result = run_single_experiment(
                    tune_exp, raw_dir, robustness_root,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    hp_trials=args.hp_trials,
                    save_models=args.save_models,
                    alc_cfg=alc_cfg,
                    recency_cfg=recency_cfg,
                    ood_cfg=ood_cfg,
                )
                if tune_result and "best_hp" in tune_result:
                    tuned_hp[hp_key] = {
                        **tune_result["best_hp"],
                        "_tuning_meta": {
                            "source": tune_source or "ALL",
                            "cutoff": args.hp_tune_cutoff,
                            "split": "temporal",
                            "trials": args.hp_trials,
                            "tune_epochs": min(args.epochs, 30),
                            "tuned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        },
                    }
                    log.info("Tuned %s: %s", hp_key, tune_result["best_hp"])

                with open(tuned_hp_path, "w") as f:
                    json.dump(tuned_hp, f, indent=2)

            log.info("HP tuning complete. Results saved to %s", tuned_hp_path)
        else:
            log.info("All (model x loss) pairs already tuned, skipping HP tuning phase.")

    from tqdm import tqdm
    n_done, n_fail, n_skip = 0, 0, 0
    exp_bar = tqdm(remaining, desc="Experiments", unit="exp")
    for exp in exp_bar:
        exp_bar.set_postfix_str(
            f"{exp['goal']}/{exp['model']}/{exp['loss']}/{exp['source_group']}"
        )

        space_ok, free_gb = has_min_free_space(results_base, args.min_free_gb)
        if not space_ok:
            log.error("STOPPING — free disk space %.2f GB is below --min-free-gb %.2f GB",
                      free_gb, args.min_free_gb)
            break

        hp_key = f"{exp['model']}__{exp['loss']}"
        preset_hp = tuned_hp.get(hp_key)
        if preset_hp:
            preset_hp = {k: v for k, v in preset_hp.items() if k != "_tuning_meta"}

        exp_t0 = time.time()
        try:
            result = run_single_experiment(
                exp, raw_dir, results_base,
                epochs=args.epochs,
                batch_size=args.batch_size,
                preset_hp=preset_hp,
                hp_trials=0,
                save_models=args.save_models,
                alc_cfg=alc_cfg,
                recency_cfg=recency_cfg,
                ood_cfg=ood_cfg,
            )
        except Exception as exc:
            n_fail += 1
            elapsed = time.time() - exp_t0
            log.error("FAIL [%d/%d] %s — %s: %s (%.0fs)",
                       n_done + n_fail + n_skip, len(remaining),
                       exp["id"], type(exc).__name__, exc, elapsed)
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                log.error("STOPPING — filesystem is out of space; free space and rerun to resume")
                break
            continue

        elapsed = time.time() - exp_t0
        if result:
            auroc = result.get("test_auroc", 0)
            if auroc:
                exp_bar.set_postfix(auroc=f"{auroc:.4f}")
            all_results.append(result)
            n_done += 1
            log.info("DONE [%d/%d] %s — AUROC=%.4f, seeds=%d, time=%.0fs",
                     n_done + n_skip + n_fail, len(remaining),
                     exp["id"], auroc or 0, len(SEEDS), elapsed)
        else:
            n_skip += 1
            log.info("SKIP [%d/%d] %s — returned None (%.0fs)",
                     n_done + n_skip + n_fail, len(remaining),
                     exp["id"], elapsed)

        with open(all_results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)

    log.info("=" * 60)
    log.info("FINISHED — done=%d, skipped=%d, failed=%d, total=%d",
             n_done, n_skip, n_fail, len(remaining))
    log.info("Results: %s", results_base)


if __name__ == "__main__":
    main()
