"""Export results as markdown reports."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from ..utils.io import ensure_dir

logger = logging.getLogger(__name__)


def _md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def export_markdown_report(
    results: Dict[str, Any],
    config: dict,
    output_dir: Path,
) -> Path:
    """Generate a comprehensive markdown summary report."""
    output_dir = ensure_dir(Path(output_dir))
    path = output_dir / "report.md"

    lines = [
        f"# AMR OOD Benchmark Report",
        f"",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
    ]

    # Classification
    cls = results.get("classification", {})
    if cls:
        lines += ["## Classification Metrics", ""]
        for k, v in cls.items():
            lines.append(f"- **{k}**: {v:.4f}" if isinstance(v, float) else f"- **{k}**: {v}")
        lines.append("")

    # Robustness
    rob = results.get("robustness", {})
    if rob:
        lines += ["## Robustness", ""]
        lines.append(f"- Avg metric: {rob.get('avg_metric', 'N/A')}")
        lines.append(f"- Worst-group metric: {rob.get('worst_group_metric', 'N/A')}")
        lines.append(f"- Group gap: {rob.get('group_gap', 'N/A')}")
        lines.append(f"- Worst group: {rob.get('worst_group_id', 'N/A')}")
        lines.append("")

    # Calibration
    cal = results.get("calibration", {})
    if cal:
        lines += ["## Calibration", ""]
        lines.append(f"- ECE: {cal.get('ece', 'N/A')}")
        lines.append(f"- Brier: {cal.get('brier', 'N/A')}")
        lines.append("")

    # Counterfactual
    cf = results.get("counterfactual", {})
    if cf:
        lines += ["## Counterfactual Stability", ""]
        lines.append(f"- CFR: {cf.get('cfr', 'N/A')}")
        lines.append(f"- DER: {cf.get('der', 'N/A')}")
        lines.append(f"- LSS: {cf.get('lss', 'N/A')}")
        lines.append("")

    # Config
    lines += ["## Configuration", "", "```yaml"]
    lines.append(json.dumps(config, indent=2, default=str))
    lines += ["```", ""]

    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Markdown report saved to %s", path)
    return path


def export_split_leakage_report(
    leakage_results: Dict[str, Any],
    output_dir: Path,
) -> Path:
    output_dir = ensure_dir(Path(output_dir))
    path = output_dir / "leakage_report.md"
    lines = ["# Split Leakage Report", ""]
    for split_name, info in leakage_results.items():
        lines.append(f"## {split_name}")
        lines.append(f"- Leaked tokens: {info.get('n_leaked', 0)}")
        lines.append(f"- Summary: {info.get('summary', '')}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Leakage report saved to %s", path)
    return path


def export_training_summary(
    training_history: Dict[str, Any],
    output_dir: Path,
) -> Path:
    output_dir = ensure_dir(Path(output_dir))
    path = output_dir / "training_summary.md"
    lines = ["# Training Summary", ""]
    for k, v in training_history.items():
        if k != "history":
            lines.append(f"- **{k}**: {v}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Training summary saved to %s", path)
    return path
