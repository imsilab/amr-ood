"""Generate result figures (matplotlib only, NO seaborn)."""

import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..utils.io import ensure_dir

logger = logging.getLogger(__name__)


def plot_performance_collapse(
    results_by_split: Dict[str, float],
    metric_name: str,
    output_path: Path,
) -> None:
    """Bar chart showing metric collapse across split strategies."""
    ensure_dir(output_path.parent)
    splits = list(results_by_split.keys())
    vals = list(results_by_split.values())
    colors = plt.cm.RdYlGn(np.linspace(0.8, 0.2, len(splits)))  # type: ignore[attr-defined]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(splits, vals, color=colors, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel(metric_name)
    ax.set_title(f"Performance Collapse: {metric_name}")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", output_path)


def plot_worst_group_heatmap(
    per_group_metrics: Dict[str, Dict[str, float]],
    output_path: Path,
) -> None:
    """Heatmap of per-group metrics across experiments."""
    ensure_dir(output_path.parent)
    exps = list(per_group_metrics.keys())
    if not exps:
        return
    all_groups = sorted({g for m in per_group_metrics.values() for g in m})
    matrix = np.full((len(all_groups), len(exps)), np.nan)
    for j, exp in enumerate(exps):
        for i, g in enumerate(all_groups):
            matrix[i, j] = per_group_metrics[exp].get(g, np.nan)

    fig, ax = plt.subplots(figsize=(max(6, len(exps) * 1.5), max(4, len(all_groups) * 0.5)))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(exps)))
    ax.set_xticklabels(exps, rotation=45, ha="right")
    ax.set_yticks(range(len(all_groups)))
    ax.set_yticklabels(all_groups)
    for i in range(len(all_groups)):
        for j in range(len(exps)):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title("Per-Group Metric Heatmap")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", output_path)


def plot_calibration(bins: List[Dict[str, Any]], output_path: Path) -> None:
    """Reliability diagram with bar chart overlay."""
    ensure_dir(output_path.parent)
    valid = [b for b in bins if b["count"] > 0]
    if not valid:
        return
    confs = [b["avg_confidence"] for b in valid]
    accs = [b["avg_accuracy"] for b in valid]
    counts = [b["count"] for b in valid]
    widths = [b["bin_upper"] - b["bin_lower"] for b in valid]
    lefts = [b["bin_lower"] for b in valid]

    fig, ax1 = plt.subplots(figsize=(6, 5))
    ax1.bar(lefts, counts, width=widths, alpha=0.3, color="steelblue", edgecolor="steelblue", label="Count")
    ax1.set_ylabel("Count", color="steelblue")

    ax2 = ax1.twinx()
    ax2.plot(confs, accs, "ro-", label="Calibration")
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
    ax2.set_ylabel("Accuracy")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.legend(loc="upper left")
    ax1.set_xlabel("Confidence")
    ax1.set_title("Calibration Reliability Diagram")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", output_path)


def plot_robustness_recovery(
    results_by_method: Dict[str, Dict[str, float]],
    output_path: Path,
) -> None:
    """Grouped bar chart: avg vs worst-group across training methods."""
    ensure_dir(output_path.parent)
    methods = list(results_by_method.keys())
    avgs = [results_by_method[m].get("avg_metric", 0) for m in methods]
    worsts = [results_by_method[m].get("worst_group_metric", 0) for m in methods]

    x = np.arange(len(methods))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, avgs, w, label="Avg", color="steelblue")
    ax.bar(x + w / 2, worsts, w, label="Worst-group", color="salmon")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15)
    ax.set_ylabel("Metric")
    ax.set_title("Robustness Recovery")
    ax.legend()
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", output_path)
