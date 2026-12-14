"""CLI entry point for the AMR OOD benchmark."""

import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import typer

app = typer.Typer(
    name="amr-ood",
    help="AMR Structure-Aware OOD Generalization Benchmark",
    add_completion=False,
)


# ======================================================================
# import-ncbi-ast
# ======================================================================
@app.command()
def import_ncbi_ast(
    ast_path: Path = typer.Option(..., help="NCBI AST Browser export (.csv/.tsv/.parquet)"),
    output_dir: Path = typer.Option(Path("data/raw_ncbi"), help="Output directory"),
    existing_drugs_path: Optional[Path] = typer.Option(
        None,
        help="Existing drugs.csv used to resolve drug_id/smiles",
    ),
    smiles_reference_path: Optional[Path] = typer.Option(
        None,
        help="Optional CSV/Parquet with columns drug_name, smiles[, drug_id]",
    ),
    merge_with_raw_dir: Optional[Path] = typer.Option(
        None,
        help="If set, merge imported NCBI tables into an existing raw-data directory",
    ),
    isolate_prefix: str = typer.Option("ncbi_ast", help="Prefix for imported isolate_id values"),
) -> None:
    """Import NCBI AST Browser exports into project raw tables."""
    from .utils.logging import setup_logging
    setup_logging()
    from .data.ncbi_ast import import_ncbi_ast_file

    result = import_ncbi_ast_file(
        ast_path=ast_path,
        output_dir=output_dir,
        existing_drugs_path=existing_drugs_path,
        smiles_reference_path=smiles_reference_path,
        merge_with_raw_dir=merge_with_raw_dir,
        isolate_prefix=isolate_prefix,
    )
    saved = result["saved"]
    typer.echo(
        "Imported NCBI AST data: "
        f"{len(saved['drugs'])} drugs, "
        f"{len(saved['isolates'])} isolates, "
        f"{len(saved['pairs'])} pairs -> {output_dir}"
    )


# ======================================================================
# make-toy-data
# ======================================================================
@app.command()
def make_toy_data(
    output_dir: Path = typer.Option(Path("data/raw"), help="Output directory"),
    n_isolates: int = typer.Option(50, help="Number of isolates"),
    n_drugs: int = typer.Option(10, help="Number of drugs"),
    n_genome_features: int = typer.Option(100, help="Number of genome features"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Generate synthetic toy data for testing."""
    from .utils.logging import setup_logging
    setup_logging()
    from .data.toy_data import generate_toy_data
    generate_toy_data(output_dir, n_isolates, n_drugs, n_genome_features, seed)
    typer.echo(f"Toy data generated in {output_dir}")


# ======================================================================
# prepare-data
# ======================================================================
@app.command()
def prepare_data(
    config: List[Path] = typer.Option([Path("configs/data.yaml")], help="Config files"),
    data_dir: Path = typer.Option(Path("data/raw"), help="Raw data directory"),
    output_dir: Path = typer.Option(Path("data/processed"), help="Output directory"),
) -> None:
    """Load, validate, standardize, and process data."""
    from .utils.logging import setup_logging
    from .utils.io import load_config, save_table, ensure_dir
    setup_logging()
    log = logging.getLogger(__name__)

    cfg = load_config(*config).get("data", {})
    ensure_dir(output_dir)

    from .data.load import load_raw_data
    tables = load_raw_data(data_dir, cfg)

    from .data.standardize_drugs import standardize_drugs_table
    drugs_std, failures = standardize_drugs_table(tables["drugs"])
    save_table(drugs_std, output_dir / "drugs_standardized.csv")
    if len(failures) > 0:
        save_table(failures, output_dir / "drug_standardization_failures.csv")

    genome_df = tables.get("genome_features")
    if genome_df is not None:
        from .data.build_genome_features import process_genome_features
        genome_df = process_genome_features(genome_df, cfg.get("genome_features", {}))
        save_table(genome_df, output_dir / "genome_features_processed.csv")

    from .data.pair_dataset import build_pair_dataset
    pairs = build_pair_dataset(tables["pairs"], drugs_std, tables["isolates"], genome_df, cfg)
    save_table(pairs, output_dir / "pairs_processed.csv")

    log.info("Data preparation complete")
    typer.echo(f"Processed data saved to {output_dir}")


# ======================================================================
# build-splits
# ======================================================================
@app.command()
def build_splits(
    config: List[Path] = typer.Option(
        [Path("configs/data.yaml"), Path("configs/splits.yaml")], help="Config files"),
    data_dir: Path = typer.Option(Path("data/processed"), help="Processed data directory"),
    output_dir: Path = typer.Option(Path("data/splits"), help="Output directory"),
) -> None:
    """Build train/val/test splits."""
    from .utils.logging import setup_logging
    from .utils.io import load_config, load_table, save_table, ensure_dir
    from .utils.seed import set_global_seed
    setup_logging()
    log = logging.getLogger(__name__)

    cfg = load_config(*config)
    scfg = cfg.get("splits", {})
    seed = scfg.get("seed", 42)
    set_global_seed(seed)
    ensure_dir(output_dir)

    pairs = load_table(data_dir / "pairs_processed.csv")
    drugs = load_table(data_dir / "drugs_standardized.csv")
    tf = scfg.get("train_frac", 0.7)
    vf = scfg.get("val_frac", 0.15)

    from .chemistry.scaffold import compute_scaffolds_table
    scaffolds = compute_scaffolds_table(drugs)
    save_table(scaffolds, output_dir / "scaffolds.csv")

    from .chemistry.mmp import find_local_edit_pairs, find_local_edit_pairs_extended
    edit_pairs = find_local_edit_pairs(drugs, scaffolds)
    save_table(edit_pairs, output_dir / "local_edit_pairs.csv")

    # Extended MMP pairs (scaffold + Tanimoto-based)
    min_tanimoto = scfg.get("local_edit", {}).get("min_tanimoto", 0.4)
    edit_pairs_ext = find_local_edit_pairs_extended(drugs, scaffolds, min_tanimoto=min_tanimoto)
    save_table(edit_pairs_ext, output_dir / "local_edit_pairs_extended.csv")

    strategies = scfg.get("strategies", ["pair_random"])
    for strat in strategies:
        log.info("Building split: %s", strat)
        sdir = ensure_dir(output_dir / strat)
        split_meta_extra = {}

        if strat == "pair_random":
            from .splits.random_split import pair_random_split
            split = pair_random_split(pairs, seed, tf, vf)
        elif strat == "cold_drug":
            from .splits.cold_drug_split import cold_drug_split
            split = cold_drug_split(pairs, seed, tf, vf)
        elif strat == "scaffold_cold":
            from .splits.scaffold_split import scaffold_cold_split
            split = scaffold_cold_split(pairs, scaffolds, seed, tf, vf)
        elif strat == "local_edit_cold":
            from .splits.local_edit_split import local_edit_cold_split
            ms = scfg.get("local_edit", {}).get("min_samples_per_token", 5)
            fb = scfg.get("local_edit", {}).get("fallback_to_family", True)
            split = local_edit_cold_split(pairs, edit_pairs, seed, tf, vf, ms, fb)
        elif strat == "local_edit_cold_extended":
            from .splits.local_edit_split import local_edit_cold_split
            ms = scfg.get("local_edit", {}).get("min_samples_per_token", 5)
            fb = scfg.get("local_edit", {}).get("fallback_to_family", True)
            split = local_edit_cold_split(pairs, edit_pairs_ext, seed, tf, vf, ms, fb)
        elif strat == "fp_cluster_cold":
            from .splits.fp_cluster_split import fp_cluster_cold_split
            n_cl = scfg.get("fp_cluster", {}).get("n_clusters", None)
            use_umap = scfg.get("fp_cluster", {}).get("use_umap", True)
            split = fp_cluster_cold_split(
                pairs, drugs, seed=seed, train_frac=tf, val_frac=vf,
                n_clusters=n_cl, use_umap=use_umap,
            )
            split_meta_extra = split.pop("_metadata", {})
        else:
            log.warning("Unknown strategy: %s", strat)
            continue

        for part, idx in split.items():
            if part.startswith("_"):
                continue
            np.save(sdir / f"{part}_indices.npy", idx)
        meta = {"strategy": strat, "seed": seed,
                "train_size": len(split["train"]),
                "val_size": len(split["val"]),
                "test_size": len(split["test"])}
        meta.update(split_meta_extra)
        (sdir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

        if strat in ("local_edit_cold", "local_edit_cold_extended"):
            from .splits.local_edit_split import check_leakage
            ep = edit_pairs_ext if strat == "local_edit_cold_extended" else edit_pairs
            leak = check_leakage(split, pairs, ep)
            (sdir / "leakage_report.json").write_text(json.dumps(leak, indent=2))

    typer.echo(f"Splits generated in {output_dir}")


# ======================================================================
# train
# ======================================================================
@app.command()
def train(
    config: List[Path] = typer.Option(
        [Path("configs/data.yaml"), Path("configs/model.yaml"), Path("configs/train.yaml")],
        help="Config files"),
    split_name: str = typer.Option("pair_random", help="Split strategy name"),
    split_dir: Path = typer.Option(Path("data/splits"), help="Splits directory"),
    data_dir: Path = typer.Option(Path("data/processed"), help="Processed data directory"),
    output_dir: Path = typer.Option(Path("results/checkpoints"), help="Output directory"),
    seed: Optional[int] = typer.Option(None, help="Override seed"),
) -> None:
    """Train a model."""
    from .utils.logging import setup_logging
    from .utils.io import load_config, load_table, ensure_dir
    from .utils.seed import set_global_seed
    setup_logging()
    log = logging.getLogger(__name__)

    cfg = load_config(*config)
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("training", {})
    _seed = seed if seed is not None else tcfg.get("seed", 42)
    set_global_seed(_seed)

    ensure_dir(output_dir)

    # Load data
    pairs = load_table(data_dir / "pairs_processed.csv")
    drugs = load_table(data_dir / "drugs_standardized.csv")

    # Load genome features
    gf_path = data_dir / "genome_features_processed.csv"
    genome_df = load_table(gf_path) if gf_path.exists() else None

    # Fingerprints
    from .chemistry.fingerprints import compute_fingerprint_matrix
    fp_cfg = mcfg.get("drug_encoder", {}).get("fingerprint", {})
    drug_ids, fp_matrix = compute_fingerprint_matrix(
        drugs, radius=fp_cfg.get("radius", 2), n_bits=fp_cfg.get("n_bits", 2048))
    fp_map = dict(zip(drug_ids, range(len(drug_ids))))

    # Genome feature map
    if genome_df is not None:
        feat_cols = [c for c in genome_df.columns if c != "isolate_id"]
        gf_vals = genome_df[feat_cols].values.astype(np.float32)
        gf_map = dict(zip(genome_df["isolate_id"], range(len(genome_df))))
        bact_dim = len(feat_cols)
    else:
        gf_vals = None
        gf_map = {}
        bact_dim = 0

    drug_dim = fp_matrix.shape[1] if len(fp_matrix) > 0 else 0

    # Build feature arrays
    def _build_arrays(indices):
        sub = pairs.iloc[indices]
        bact_list, drug_list, labels, sids = [], [], [], []
        for _, row in sub.iterrows():
            di = fp_map.get(row["drug_id"])
            gi = gf_map.get(row["isolate_id"])
            if di is None:
                continue
            drug_list.append(fp_matrix[di])
            bact_list.append(gf_vals[gi] if gi is not None and gf_vals is not None else np.zeros(max(bact_dim, 1), dtype=np.float32))
            labels.append(float(row["label_bin"]))
            sids.append((row["isolate_id"], row["drug_id"]))
        if bact_dim == 0:
            bact_arr = np.zeros((len(labels), 1), dtype=np.float32)
        else:
            bact_arr = np.array(bact_list, dtype=np.float32)
        return bact_arr, np.array(drug_list, dtype=np.float32), np.array(labels, dtype=np.float32), sids

    # Load split indices
    sdir = split_dir / split_name
    train_idx = np.load(sdir / "train_indices.npy")
    val_idx = np.load(sdir / "val_indices.npy")

    bact_tr, drug_tr, y_tr, sids_tr = _build_arrays(train_idx)
    bact_va, drug_va, y_va, sids_va = _build_arrays(val_idx)

    from .training.dataset import AMRDataset
    train_ds = AMRDataset(bact_tr, drug_tr, y_tr, sample_ids=sids_tr)
    val_ds = AMRDataset(bact_va, drug_va, y_va, sample_ids=sids_va)

    actual_bact_dim = bact_tr.shape[1]
    actual_drug_dim = drug_tr.shape[1]

    # Model
    model_type = mcfg.get("type", "mlp_fusion")
    if model_type == "baselines":
        from .models.baselines import BaselineModel
        feat_mode = "concat" if actual_bact_dim > 1 else "drug_only"
        bl = BaselineModel(model_type="logistic_regression", feature_mode=feat_mode)
        bl.fit(bact_tr if actual_bact_dim > 1 else None, drug_tr, y_tr.astype(int))
        preds_val = bl.predict_proba(bact_va if actual_bact_dim > 1 else None, drug_va)
        from .evaluation.evaluate import run_evaluation
        eval_cfg = {"task": "classification", "calibration": {"enabled": True, "n_bins": 10}}
        res = run_evaluation(y_va, preds_val, eval_cfg, output_dir=output_dir)
        log.info("Baseline results: %s", res.get("classification", {}))
        typer.echo("Baseline training complete")
        return

    from .models.mlp_fusion import MLPFusionModel
    model = MLPFusionModel(actual_bact_dim, actual_drug_dim, mcfg)

    from .training.trainer import Trainer
    tcfg["task"] = mcfg.get("task", "classification")
    trainer = Trainer(model, tcfg, device=tcfg.get("device", "auto"))

    loss_type = tcfg.get("loss", {}).get("type", "erm")
    if loss_type in ("class_balanced", "group_dro_edit_aware"):
        trainer.setup_class_weights(y_tr)

    # Group DRO setup
    if loss_type in ("group_dro", "group_dro_edit_aware"):
        dro_cfg = tcfg.get("loss", {}).get("group_dro", {})
        group_by = dro_cfg.get("group_by", "scaffold_family")
        eta = dro_cfg.get("eta", 0.1)

        # Assign group IDs based on scaffold family
        scaffolds_path = split_dir / "scaffolds.csv"
        if scaffolds_path.exists():
            scaffolds = load_table(scaffolds_path)
            drug_scaffold = dict(zip(scaffolds["drug_id"], scaffolds["scaffold"].fillna("unknown")))
            scaffold_list = [drug_scaffold.get(sid[1], "unknown") for sid in sids_tr]
            unique_scaffolds = sorted(set(scaffold_list))
            s2idx = {s: i for i, s in enumerate(unique_scaffolds)}
            group_ids_tr = np.array([s2idx[s] for s in scaffold_list], dtype=np.int64)
            train_ds.group_ids = torch.as_tensor(group_ids_tr, dtype=torch.long)
            trainer.setup_group_dro(n_groups=len(unique_scaffolds), eta=eta)
            log.info("Group DRO: %d groups (%s)", len(unique_scaffolds), group_by)
        else:
            log.warning("No scaffolds.csv found; falling back to ERM")

    # Edit-aware regularisation setup
    if loss_type in ("edit_aware", "group_dro_edit_aware"):
        edit_path = split_dir / "local_edit_pairs.csv"
        if edit_path.exists():
            edit_pairs = load_table(edit_path)
            from .training.dataset import EditPairDataset
            epd = EditPairDataset(sids_tr, y_tr, edit_pairs)
            trainer.setup_edit_regularization(epd)
            log.info("Edit regularisation: %d same, %d diff pairs", len(epd.same_pairs), len(epd.diff_pairs))
        else:
            log.warning("No local_edit_pairs.csv found; skipping edit regularisation")

    # Save model config for evaluate
    import torch
    model_cfg_save = {"bact_dim": actual_bact_dim, "drug_dim": actual_drug_dim, "model": mcfg}
    with open(output_dir / "model_config.json", "w") as f:
        json.dump(model_cfg_save, f, indent=2)

    summary = trainer.train(train_ds, val_ds, save_dir=output_dir)
    log.info("Training done: %s", {k: v for k, v in summary.items() if k != "history"})
    typer.echo(f"Training complete. Best val metric: {summary.get('best_val_metric', 'N/A'):.4f}")


# ======================================================================
# evaluate
# ======================================================================
@app.command()
def evaluate(
    config: List[Path] = typer.Option([Path("configs/eval.yaml")], help="Config files"),
    model_path: Path = typer.Option(..., help="Path to saved model"),
    split_name: str = typer.Option("pair_random", help="Split strategy"),
    split_dir: Path = typer.Option(Path("data/splits"), help="Splits directory"),
    data_dir: Path = typer.Option(Path("data/processed"), help="Processed data directory"),
    output_dir: Path = typer.Option(Path("results/evaluation"), help="Output directory"),
) -> None:
    """Evaluate a trained model."""
    from .utils.logging import setup_logging
    from .utils.io import load_config, load_table, ensure_dir
    setup_logging()
    log = logging.getLogger(__name__)

    cfg = load_config(*config).get("evaluation", {})
    ensure_dir(output_dir)

    pairs = load_table(data_dir / "pairs_processed.csv")
    drugs = load_table(data_dir / "drugs_standardized.csv")

    from .chemistry.fingerprints import compute_fingerprint_matrix
    drug_ids, fp_matrix = compute_fingerprint_matrix(drugs)
    fp_map = dict(zip(drug_ids, range(len(drug_ids))))

    gf_path = data_dir / "genome_features_processed.csv"
    if gf_path.exists():
        genome_df = load_table(gf_path)
        feat_cols = [c for c in genome_df.columns if c != "isolate_id"]
        gf_vals = genome_df[feat_cols].values.astype(np.float32)
        gf_map = dict(zip(genome_df["isolate_id"], range(len(genome_df))))
        bact_dim = len(feat_cols)
    else:
        gf_vals, gf_map, bact_dim = None, {}, 0

    test_idx = np.load(split_dir / split_name / "test_indices.npy")
    sub = pairs.iloc[test_idx]

    bact_list, drug_list, labels = [], [], []
    for _, row in sub.iterrows():
        di = fp_map.get(row["drug_id"])
        gi = gf_map.get(row["isolate_id"])
        if di is None:
            continue
        drug_list.append(fp_matrix[di])
        bact_list.append(gf_vals[gi] if gi is not None and gf_vals is not None else np.zeros(max(bact_dim, 1), dtype=np.float32))
        labels.append(float(row["label_bin"]))

    actual_bact_dim = bact_list[0].shape[0] if bact_list else 1
    actual_drug_dim = fp_matrix.shape[1]

    import torch
    from .models.mlp_fusion import MLPFusionModel
    from .training.dataset import AMRDataset
    from .training.trainer import Trainer

    model = MLPFusionModel(actual_bact_dim, actual_drug_dim, {})
    model.load_state_dict(torch.load(model_path, map_location="cpu"))

    test_ds = AMRDataset(
        np.array(bact_list, dtype=np.float32),
        np.array(drug_list, dtype=np.float32),
        np.array(labels, dtype=np.float32),
    )
    trainer = Trainer(model, {"task": "classification", "batch_size": 256}, device="cpu")
    preds = trainer.predict(test_ds)

    from .evaluation.evaluate import run_evaluation
    results = run_evaluation(np.array(labels), preds, cfg, output_dir=output_dir)
    log.info("Evaluation results: %s", results.get("classification", {}))
    typer.echo("Evaluation complete")


# ======================================================================
# analyze
# ======================================================================
@app.command()
def analyze(
    results_dir: Path = typer.Option(Path("results"), help="Results directory"),
    output_dir: Path = typer.Option(Path("results/analysis"), help="Output directory"),
) -> None:
    """Generate tables and figures from results."""
    from .utils.logging import setup_logging
    from .utils.io import ensure_dir
    setup_logging()

    ensure_dir(output_dir)
    eval_path = results_dir / "evaluation" / "evaluation_results.json"
    if eval_path.exists():
        results = json.loads(eval_path.read_text())
        cls = results.get("classification", {})
        if cls:
            from .analysis.figures import plot_performance_collapse
            plot_performance_collapse(
                {"result": cls.get("auroc", 0)}, "AUROC",
                output_dir / "performance_collapse.png")
        cal = results.get("calibration", {})
        if cal and cal.get("bins"):
            from .analysis.figures import plot_calibration
            plot_calibration(cal["bins"], output_dir / "calibration_plot.png")

    typer.echo(f"Analysis saved to {output_dir}")


# ======================================================================
# make-report
# ======================================================================
@app.command()
def make_report(
    results_dir: Path = typer.Option(Path("results"), help="Results directory"),
    output_dir: Path = typer.Option(Path("results/reports"), help="Output directory"),
) -> None:
    """Generate final markdown report."""
    from .utils.logging import setup_logging
    from .utils.io import ensure_dir
    setup_logging()
    ensure_dir(output_dir)

    eval_path = results_dir / "evaluation" / "evaluation_results.json"
    results = json.loads(eval_path.read_text()) if eval_path.exists() else {}

    from .reporting.export_results import export_markdown_report
    path = export_markdown_report(results, {}, output_dir)
    typer.echo(f"Report saved to {path}")


if __name__ == "__main__":
    app()
