"""Run the full AMR OOD experiment pipeline on real data.

Usage:
    python scripts/run_experiment.py [--data-dir data/real/raw] [--output-dir results/real_experiment]

Pipeline:
    1. prepare-data   → standardize SMILES, build pair dataset
    2. build-splits   → S0 (random), S1 (cold_drug), S2 (scaffold), S3 (local_edit)
    3. train          → MLP Fusion model with ERM / class_balanced / group_dro / edit_aware
    4. evaluate       → classification metrics on test set
    5. results table  → performance collapse summary
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("experiment")


# ======================================================================
# Phase 1: Prepare Data
# ======================================================================
def prepare_data(raw_dir: Path, processed_dir: Path) -> None:
    """Standardize drugs, build pair dataset, and process genome features."""
    log.info("=" * 60)
    log.info("PHASE 1: PREPARE DATA")
    log.info("=" * 60)

    from amrood.utils.io import load_table, save_table, ensure_dir
    from amrood.data.load import load_raw_data
    from amrood.data.standardize_drugs import standardize_drugs_table
    from amrood.data.pair_dataset import build_pair_dataset
    from amrood.data.build_genome_features import process_genome_features

    ensure_dir(processed_dir)
    cfg = {"single_agent_only": False, "species_filter": None}

    tables = load_raw_data(raw_dir, cfg)
    log.info("Loaded: %d drugs, %d isolates, %d pairs",
             len(tables["drugs"]), len(tables["isolates"]), len(tables["pairs"]))

    drugs_std, failures = standardize_drugs_table(tables["drugs"])
    save_table(drugs_std, processed_dir / "drugs_standardized.csv")
    if len(failures) > 0:
        save_table(failures, processed_dir / "drug_standardization_failures.csv")
        log.warning("%d drugs failed standardization", len(failures))
    log.info("Standardized %d drugs", len(drugs_std))

    pairs = build_pair_dataset(tables["pairs"], drugs_std, tables["isolates"], None, cfg)
    save_table(pairs, processed_dir / "pairs_processed.csv")
    log.info("Pair dataset: %d pairs", len(pairs))

    # Process genome features if available
    if tables.get("genome_features") is not None:
        gf_config = {"format": "wide", "min_prevalence": 0.01, "variance_filter": True}
        genome_feat = process_genome_features(tables["genome_features"], gf_config)
        save_table(genome_feat, processed_dir / "genome_features_processed.csv")
        n_feat = len(genome_feat.columns) - 1
        log.info("Genome features processed: %d isolates, %d features", len(genome_feat), n_feat)
    else:
        log.warning("No genome features available — bacteria features will be zeros")

    return drugs_std, pairs


# ======================================================================
# Phase 2: Build Splits
# ======================================================================
def build_splits(processed_dir: Path, splits_dir: Path) -> dict:
    """Compute scaffolds, find local-edit pairs, build all splits."""
    log.info("=" * 60)
    log.info("PHASE 2: BUILD SPLITS")
    log.info("=" * 60)

    from amrood.utils.io import load_table, save_table, ensure_dir
    from amrood.utils.seed import set_global_seed
    from amrood.chemistry.scaffold import compute_scaffolds_table
    from amrood.chemistry.mmp import find_local_edit_pairs

    set_global_seed(42)
    ensure_dir(splits_dir)

    pairs = load_table(processed_dir / "pairs_processed.csv")
    drugs = load_table(processed_dir / "drugs_standardized.csv")

    # Scaffolds
    log.info("Computing scaffolds...")
    scaffolds = compute_scaffolds_table(drugs)
    save_table(scaffolds, splits_dir / "scaffolds.csv")
    n_unique_scaffolds = scaffolds["scaffold"].nunique()
    log.info("Scaffolds: %d unique scaffolds from %d drugs", n_unique_scaffolds, len(scaffolds))

    # Local-edit pairs
    log.info("Finding local-edit pairs (MMP detection)...")
    t0 = time.time()
    edit_pairs = find_local_edit_pairs(drugs, scaffolds)
    elapsed = time.time() - t0
    save_table(edit_pairs, splits_dir / "local_edit_pairs.csv")
    log.info("Local-edit pairs: %d pairs found in %.1fs", len(edit_pairs), elapsed)

    if len(edit_pairs) > 0:
        family_counts = edit_pairs["coarse_edit_family"].value_counts()
        log.info("Edit family distribution:")
        for fam, cnt in family_counts.items():
            log.info("  %-40s %d", fam, cnt)

        n_fine = edit_pairs["fine_edit_token"].nunique()
        log.info("Unique fine_edit_tokens: %d", n_fine)

    # Build each split
    tf, vf, seed = 0.7, 0.15, 42
    all_splits = {}

    # S0: pair_random
    from amrood.splits.random_split import pair_random_split
    s0 = pair_random_split(pairs, seed, tf, vf)
    _save_split(s0, splits_dir / "pair_random", "pair_random", seed)
    all_splits["pair_random"] = s0
    log.info("S0 pair_random: train=%d val=%d test=%d",
             len(s0["train"]), len(s0["val"]), len(s0["test"]))

    # S1: cold_drug
    from amrood.splits.cold_drug_split import cold_drug_split
    s1 = cold_drug_split(pairs, seed, tf, vf)
    _save_split(s1, splits_dir / "cold_drug", "cold_drug", seed)
    all_splits["cold_drug"] = s1
    log.info("S1 cold_drug: train=%d val=%d test=%d",
             len(s1["train"]), len(s1["val"]), len(s1["test"]))

    # S2: scaffold_cold
    from amrood.splits.scaffold_split import scaffold_cold_split
    s2 = scaffold_cold_split(pairs, scaffolds, seed, tf, vf)
    _save_split(s2, splits_dir / "scaffold_cold", "scaffold_cold", seed)
    all_splits["scaffold_cold"] = s2
    log.info("S2 scaffold_cold: train=%d val=%d test=%d",
             len(s2["train"]), len(s2["val"]), len(s2["test"]))

    # S3: local_edit_cold
    if len(edit_pairs) > 0:
        from amrood.splits.local_edit_split import local_edit_cold_split, check_leakage
        s3 = local_edit_cold_split(pairs, edit_pairs, seed, tf, vf,
                                    min_samples=5, fallback_to_family=True)
        _save_split(s3, splits_dir / "local_edit_cold", "local_edit_cold", seed)
        leak = check_leakage(s3, pairs, edit_pairs)
        (splits_dir / "local_edit_cold" / "leakage_report.json").write_text(
            json.dumps(leak, indent=2))
        all_splits["local_edit_cold"] = s3
        log.info("S3 local_edit_cold: train=%d val=%d test=%d (leaked=%d)",
                 len(s3["train"]), len(s3["val"]), len(s3["test"]), leak.get("n_leaked", 0))
    else:
        log.warning("No edit pairs found; skipping local_edit_cold split")

    return all_splits


def _save_split(split: dict, sdir: Path, name: str, seed: int):
    sdir.mkdir(parents=True, exist_ok=True)
    for part, idx in split.items():
        np.save(sdir / f"{part}_indices.npy", idx)
    meta = {"strategy": name, "seed": seed,
            "train_size": len(split["train"]),
            "val_size": len(split["val"]),
            "test_size": len(split["test"])}
    (sdir / "metadata.json").write_text(json.dumps(meta, indent=2))


# ======================================================================
# Phase 3 & 4: Train + Evaluate
# ======================================================================
def train_and_evaluate(
    processed_dir: Path,
    splits_dir: Path,
    output_dir: Path,
    split_name: str,
    loss_type: str,
    epochs: int = 50,
    batch_size: int = 256,
) -> dict:
    """Train on a given split with a given loss type and evaluate on test."""
    import torch
    from amrood.utils.io import load_table
    from amrood.utils.seed import set_global_seed
    from amrood.chemistry.fingerprints import compute_fingerprint_matrix
    from amrood.models.mlp_fusion import MLPFusionModel
    from amrood.training.dataset import AMRDataset, EditPairDataset
    from amrood.training.trainer import Trainer
    from amrood.evaluation.metrics_classification import (
        compute_classification_metrics,
        compute_stratified_metrics,
    )

    set_global_seed(42)
    run_name = f"{split_name}__{loss_type}"
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    log.info("-" * 50)
    log.info("TRAIN: split=%s  loss=%s", split_name, loss_type)
    log.info("-" * 50)

    # Load data
    pairs = load_table(processed_dir / "pairs_processed.csv")
    drugs = load_table(processed_dir / "drugs_standardized.csv")

    # Fingerprints
    drug_ids, fp_matrix = compute_fingerprint_matrix(drugs, radius=2, n_bits=2048)
    fp_map = dict(zip(drug_ids, range(len(drug_ids))))
    drug_dim = fp_matrix.shape[1]

    # Load genome features if available
    genome_feat_path = processed_dir / "genome_features_processed.csv"
    genome_feat_map = {}
    bact_dim = 1  # fallback

    if genome_feat_path.exists():
        genome_feat_df = load_table(genome_feat_path)
        feat_cols = [c for c in genome_feat_df.columns if c != "isolate_id"]
        bact_dim = len(feat_cols)
        for _, row in genome_feat_df.iterrows():
            genome_feat_map[str(row["isolate_id"])] = row[feat_cols].values.astype(np.float32)
        log.info("Loaded genome features: %d isolates, %d features", len(genome_feat_map), bact_dim)
    else:
        log.warning("No genome features found; using dummy zeros (bact_dim=1)")

    # Build feature arrays
    def _build_arrays(indices):
        sub = pairs.iloc[indices]
        drug_list, bact_list, labels, sids = [], [], [], []
        for _, row in sub.iterrows():
            di = fp_map.get(row["drug_id"])
            if di is None:
                continue
            drug_list.append(fp_matrix[di])
            labels.append(float(row["label_bin"]))
            sids.append((str(row["isolate_id"]), str(row["drug_id"])))
            # Genome features: real or dummy
            iso_id = str(row["isolate_id"])
            if iso_id in genome_feat_map:
                bact_list.append(genome_feat_map[iso_id])
            else:
                bact_list.append(np.zeros(bact_dim, dtype=np.float32))
        bact_arr = np.array(bact_list, dtype=np.float32)
        return (bact_arr, np.array(drug_list, dtype=np.float32),
                np.array(labels, dtype=np.float32), sids)

    # Load split
    sdir = splits_dir / split_name
    train_idx = np.load(sdir / "train_indices.npy")
    val_idx = np.load(sdir / "val_indices.npy")
    test_idx = np.load(sdir / "test_indices.npy")

    bact_tr, drug_tr, y_tr, sids_tr = _build_arrays(train_idx)
    bact_va, drug_va, y_va, sids_va = _build_arrays(val_idx)
    bact_te, drug_te, y_te, sids_te = _build_arrays(test_idx)

    train_ds = AMRDataset(bact_tr, drug_tr, y_tr, sample_ids=sids_tr)
    val_ds = AMRDataset(bact_va, drug_va, y_va, sample_ids=sids_va)
    test_ds = AMRDataset(bact_te, drug_te, y_te, sample_ids=sids_te)

    # Model config — scale bacteria encoder to match feature dim
    bact_hidden = [256, 128] if bact_dim > 1 else [64, 32]
    mcfg = {
        "bacteria_encoder": {"hidden_dims": bact_hidden, "dropout": 0.3},
        "drug_encoder": {"hidden_dims": [256, 128], "dropout": 0.3},
        "fusion": {"method": "concat_product", "hidden_dims": [128, 64], "dropout": 0.3},
    }
    model = MLPFusionModel(bact_dim, drug_dim, mcfg)
    log.info("Model: bact_dim=%d, drug_dim=%d, bact_encoder=%s", bact_dim, drug_dim, bact_hidden)

    tcfg = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "task": "classification",
        "loss": {"type": loss_type},
        "early_stopping": {"patience": 10, "mode": "max"},
        "scheduler": {"type": "cosine"},
    }

    trainer = Trainer(model, tcfg, device="auto")

    # Loss-specific setup
    if loss_type in ("class_balanced", "group_dro_edit_aware"):
        trainer.setup_class_weights(y_tr)

    if loss_type in ("group_dro", "group_dro_edit_aware"):
        scaffolds_path = splits_dir / "scaffolds.csv"
        if scaffolds_path.exists():
            scaffolds = load_table(scaffolds_path)
            drug_scaffold = dict(zip(scaffolds["drug_id"], scaffolds["scaffold"].fillna("unknown")))
            scaffold_list = [drug_scaffold.get(sid[1], "unknown") for sid in sids_tr]
            unique_scaffolds = sorted(set(scaffold_list))
            s2idx = {s: i for i, s in enumerate(unique_scaffolds)}
            group_ids = np.array([s2idx[s] for s in scaffold_list], dtype=np.int64)
            train_ds.group_ids = torch.as_tensor(group_ids, dtype=torch.long)
            trainer.setup_group_dro(n_groups=len(unique_scaffolds), eta=0.1)
            log.info("Group DRO: %d scaffold groups", len(unique_scaffolds))

    if loss_type in ("edit_aware", "group_dro_edit_aware"):
        edit_path = splits_dir / "local_edit_pairs.csv"
        if edit_path.exists():
            edit_pairs = load_table(edit_path)
            if len(edit_pairs) > 0:
                epd = EditPairDataset(sids_tr, y_tr, edit_pairs)
                trainer.setup_edit_regularization(epd)
                log.info("Edit reg: %d same, %d diff pairs",
                         len(epd.same_pairs), len(epd.diff_pairs))
            else:
                log.warning("No edit pairs; edit_aware degraded to ERM")

    # Train
    t0 = time.time()
    summary = trainer.train(train_ds, val_ds, save_dir=run_dir)
    train_time = time.time() - t0
    log.info("Training done in %.1fs (best_val=%.4f, epochs=%d)",
             train_time, summary.get("best_val_metric", 0), summary.get("epochs_trained", 0))

    # Evaluate on test set
    preds = trainer.predict(test_ds)
    metrics = compute_classification_metrics(y_te, preds)

    result = {
        "split": split_name,
        "loss_type": loss_type,
        "train_size": len(y_tr),
        "val_size": len(y_va),
        "test_size": len(y_te),
        "best_val_metric": summary.get("best_val_metric", 0),
        "train_time_s": round(train_time, 1),
        "epochs": summary.get("epochs_trained", 0),
        **{k: round(v, 4) if not np.isnan(v) else None for k, v in metrics.items()},
    }

    # Save test results JSON
    with open(run_dir / "test_results.json", "w") as f:
        json.dump(result, f, indent=2)

    # Save test predictions CSV
    test_sub = pairs.iloc[test_idx]
    pred_df = pd.DataFrame({
        "isolate_id": test_sub["isolate_id"].values,
        "drug_id": test_sub["drug_id"].values,
        "species": test_sub["species"].values if "species" in test_sub.columns else "unknown",
        "y_true": y_te,
        "y_prob": preds,
        "y_pred": (preds >= 0.5).astype(int),
    })
    pred_df.to_csv(run_dir / "test_predictions.csv", index=False)

    # Per-drug stratified metrics
    drug_labels = np.array([sid[1] for sid in sids_te])
    per_drug = compute_stratified_metrics(y_te, preds, drug_labels)
    per_drug.to_csv(run_dir / "per_drug_metrics.csv", index=False)
    log.info("Per-drug metrics: %d groups (%d with valid AUROC)",
             len(per_drug), per_drug["auroc"].notna().sum())

    # Per-species stratified metrics (if species column exists)
    if "species" in test_sub.columns:
        species_labels = test_sub["species"].values
        per_species = compute_stratified_metrics(y_te, preds, species_labels)
        per_species.to_csv(run_dir / "per_species_metrics.csv", index=False)
        log.info("Per-species metrics: %d groups", len(per_species))

    log.info("Test AUROC=%.4f  AUPRC=%.4f  MCC=%.4f",
             metrics.get("auroc", 0), metrics.get("auprc", 0), metrics.get("mcc", 0))

    return result


# ======================================================================
# Phase 5: Results Table
# ======================================================================
def print_dataset_info(raw_dir: Path, processed_dir: Path, splits_dir: Path) -> str:
    """Print and return dataset information summary."""
    from amrood.utils.io import load_table

    drugs = load_table(raw_dir / "drugs.csv")
    isolates = load_table(raw_dir / "isolates.csv")
    pairs = load_table(raw_dir / "pairs.csv")

    lines = [
        "",
        "=" * 90,
        "DATASET INFORMATION",
        "=" * 90,
        "",
        "  Source:      BV-BRC (Bacterial and Viral Bioinformatics Resource Center)",
        "  API:         https://www.bv-brc.org/api/genome_amr/",
        f"  Species:     {isolates['species'].nunique()} species ({', '.join(sorted(isolates['species'].unique())[:5])}{'...' if isolates['species'].nunique() > 5 else ''})",
        "  Evidence:    Laboratory Method (SIR phenotype)",
        "  SMILES:      PubChem PUG-REST API + hardcoded dictionary fallback",
        "",
        f"  Drugs:       {len(drugs)} (raw)",
        f"  Isolates:    {len(isolates)}",
        f"  Pairs:       {len(pairs)}",
    ]

    # Label distribution
    if "label_bin" in pairs.columns:
        n_r = int(pairs["label_bin"].sum())
        n_s = len(pairs) - n_r
        lines.append(f"  Labels:      Resistant={n_r} ({100*n_r/len(pairs):.1f}%), "
                      f"Susceptible={n_s} ({100*n_s/len(pairs):.1f}%)")

    # Processed data info
    proc_pairs_path = processed_dir / "pairs_processed.csv"
    if proc_pairs_path.exists():
        proc_pairs = load_table(proc_pairs_path)
        lines.append(f"  Pairs (std): {len(proc_pairs)} (after SMILES standardization)")

    drugs_std_path = processed_dir / "drugs_standardized.csv"
    if drugs_std_path.exists():
        drugs_std = load_table(drugs_std_path)
        lines.append(f"  Drugs (std): {len(drugs_std)} (after standardization)")

    # Scaffold / MMP info
    scaffolds_path = splits_dir / "scaffolds.csv"
    if scaffolds_path.exists():
        scaffolds = load_table(scaffolds_path)
        lines.append(f"  Scaffolds:   {scaffolds['scaffold'].nunique()} unique")

    edit_path = splits_dir / "local_edit_pairs.csv"
    if edit_path.exists():
        edit_pairs = load_table(edit_path)
        lines.append(f"  MMP pairs:   {len(edit_pairs)} local-edit pairs, "
                      f"{edit_pairs['fine_edit_token'].nunique()} fine tokens, "
                      f"{edit_pairs['coarse_edit_family'].nunique()} coarse families")

    # Drug list
    lines.extend(["", "  Drug list:"])
    for _, row in drugs.iterrows():
        lines.append(f"    - {row['drug_name']}")

    lines.extend([
        "",
        "  Reference:",
        "    Olson RD, et al. Introducing the Bacterial and Viral Bioinformatics",
        "    Resource Center (BV-BRC). Nucleic Acids Res. 2023;51(D1):D1",
        "    https://www.bv-brc.org/",
        "=" * 90,
    ])

    text = "\n".join(lines)
    print(text)
    return text


def print_results_table(results: list[dict]) -> pd.DataFrame:
    """Print and return a summary table of all experiment results."""
    print("\n" + "=" * 90)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 90)

    df = pd.DataFrame(results)
    cols = ["split", "loss_type", "auroc", "auprc", "mcc", "balanced_accuracy", "macro_f1",
            "train_size", "test_size", "epochs", "train_time_s"]
    cols = [c for c in cols if c in df.columns]
    df = df[cols]

    # Format for display
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Performance collapse summary
    erm_results = [r for r in results if r["loss_type"] == "erm"]
    if len(erm_results) > 1:
        print("\n" + "-" * 60)
        print("PERFORMANCE COLLAPSE (ERM only):")
        print("-" * 60)
        split_order = ["pair_random", "cold_drug", "scaffold_cold", "local_edit_cold"]
        for sname in split_order:
            r = next((x for x in erm_results if x["split"] == sname), None)
            if r:
                auroc = r.get("auroc", 0) or 0
                bar = "#" * int(auroc * 40)
                print(f"  {sname:20s}  AUROC={auroc:.4f}  {bar}")

    # S3 comparison
    s3_results = [r for r in results if r["split"] == "local_edit_cold"]
    if len(s3_results) > 1:
        print("\n" + "-" * 60)
        print("S3 (local_edit_cold) - LOSS TYPE COMPARISON:")
        print("-" * 60)
        for r in s3_results:
            auroc = r.get("auroc", 0) or 0
            bar = "#" * int(auroc * 40)
            print(f"  {r['loss_type']:25s}  AUROC={auroc:.4f}  {bar}")

    print("=" * 90)
    return df


def save_results_with_dataset_info(df: pd.DataFrame, output_path: Path,
                                    raw_dir: Path) -> None:
    """Save results CSV with dataset metadata header comment."""
    from amrood.utils.io import load_table

    drugs = load_table(raw_dir / "drugs.csv")
    isolates = load_table(raw_dir / "isolates.csv")
    pairs = load_table(raw_dir / "pairs.csv")

    n_species = isolates["species"].nunique()
    species_list = ", ".join(sorted(isolates["species"].unique()))
    header_lines = [
        f"# Dataset: BV-BRC AMR Phenotype Data ({n_species} species)",
        "# Source: https://www.bv-brc.org/api/genome_amr/",
        f"# Species: {species_list}",
        "# Evidence: Laboratory Method",
        "# SMILES source: PubChem PUG-REST API + hardcoded dictionary",
        f"# Raw data: {len(drugs)} drugs, {len(isolates)} isolates, {len(pairs)} pairs",
        f"# Reference: Olson RD et al. BV-BRC. Nucleic Acids Res. 2023;51(D1):D1",
        "#",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        for line in header_lines:
            f.write(line + "\n")
        df.to_csv(f, index=False)


# ======================================================================
# Main
# ======================================================================
def main():
    parser = argparse.ArgumentParser(description="Run AMR OOD experiments")
    parser.add_argument("--data-dir", type=Path, default=Path("data/real/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/real_experiment"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download if data already exists")
    parser.add_argument("--force-reprocess", action="store_true",
                        help="Force re-processing even if outputs exist")
    args = parser.parse_args()

    processed_dir = args.data_dir.parent / "processed"
    splits_dir = args.data_dir.parent / "splits"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 0: Check if data exists, else download
    if not args.skip_download and not (args.data_dir / "drugs.csv").exists():
        log.info("No data found. Running download script...")
        import subprocess
        subprocess.run([
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "download_bvbrc.py"),
            "--output-dir", str(args.data_dir),
        ], check=True)

    if not (args.data_dir / "drugs.csv").exists():
        log.error("Data not found at %s. Run download_bvbrc.py first.", args.data_dir)
        return

    # Phase 1: Prepare data
    if args.force_reprocess or not (processed_dir / "pairs_processed.csv").exists():
        prepare_data(args.data_dir, processed_dir)
    else:
        log.info("Processed data already exists, skipping preparation")

    # Phase 2: Build splits
    if args.force_reprocess or not (splits_dir / "pair_random").exists():
        all_splits = build_splits(processed_dir, splits_dir)
    else:
        log.info("Splits already exist, skipping split generation")

    # Phase 3+4: Train and evaluate
    experiments = [
        # Performance collapse: S0→S1→S2→S3 with ERM
        ("pair_random", "erm"),
        ("cold_drug", "erm"),
        ("scaffold_cold", "erm"),
    ]

    # Check if S3 split exists
    if (splits_dir / "local_edit_cold").exists():
        experiments.extend([
            ("local_edit_cold", "erm"),
            # Robust training comparison on S3
            ("local_edit_cold", "class_balanced"),
            ("local_edit_cold", "group_dro"),
            ("local_edit_cold", "edit_aware"),
        ])

    results = []
    for split_name, loss_type in experiments:
        run_dir = args.output_dir / f"{split_name}__{loss_type}"
        result_file = run_dir / "test_results.json"

        # Skip if already done
        if result_file.exists():
            log.info("Skipping %s/%s (already done)", split_name, loss_type)
            result = json.loads(result_file.read_text())
            results.append(result)
            continue

        try:
            result = train_and_evaluate(
                processed_dir, splits_dir, args.output_dir,
                split_name, loss_type,
                epochs=args.epochs,
                batch_size=args.batch_size,
            )
            results.append(result)
        except Exception as e:
            log.error("FAILED: %s/%s — %s", split_name, loss_type, e)
            import traceback
            traceback.print_exc()

    # Phase 5: Results
    if results:
        # Print dataset info first
        dataset_text = print_dataset_info(args.data_dir, processed_dir, splits_dir)
        (args.output_dir / "dataset_info.txt").write_text(dataset_text, encoding="utf-8")

        df = print_results_table(results)
        save_results_with_dataset_info(df, args.output_dir / "results_summary.csv",
                                        args.data_dir)
        log.info("Results saved to %s", args.output_dir / "results_summary.csv")

        # Save edit pair stats
        edit_path = splits_dir / "local_edit_pairs.csv"
        if edit_path.exists():
            from amrood.utils.io import load_table
            edit_pairs = load_table(edit_path)
            stats_lines = [
                f"Total local-edit pairs: {len(edit_pairs)}",
                f"Unique fine_edit_tokens: {edit_pairs['fine_edit_token'].nunique()}",
                f"Unique coarse_edit_families: {edit_pairs['coarse_edit_family'].nunique()}",
                "",
                "Coarse edit family distribution:",
            ]
            for fam, cnt in edit_pairs["coarse_edit_family"].value_counts().items():
                stats_lines.append(f"  {fam:45s} {cnt:5d}")
            stats_lines.extend(["", "Top 20 fine edit tokens:"])
            for tok, cnt in edit_pairs["fine_edit_token"].value_counts().head(20).items():
                stats_lines.append(f"  {tok:45s} {cnt:5d}")

            stats_text = "\n".join(stats_lines)
            (args.output_dir / "local_edit_pairs_stats.txt").write_text(stats_text)
            print("\n" + stats_text)


if __name__ == "__main__":
    main()
