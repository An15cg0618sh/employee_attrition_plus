"""Aggregate reporting helpers for documentation and downloadable summaries."""

from __future__ import annotations

from datetime import datetime, timezone

from src.config import RESPONSIBLE_AI_NOTICE
from src.model_training import TrainedModelBundle


def generate_model_summary_markdown(bundles: list[TrainedModelBundle]) -> str:
    """Generate an aggregate Markdown summary of available trained models."""
    lines = [
        "# Employee Attrition Model Summary Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"> **Responsible AI Notice:** {RESPONSIBLE_AI_NOTICE}",
        "",
    ]
    if not bundles:
        lines.append("No trained models are currently loaded.")
        return "\n".join(lines)

    lines.append(
        "| Model | Version | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train Rows | Test Rows |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in bundles:
        m = b.metrics
        roc = f"{m.roc_auc:.4f}" if m.roc_auc is not None else "N/A"
        pr = f"{m.pr_auc:.4f}" if m.pr_auc is not None else "N/A"
        lines.append(
            f"| {b.model_name} | {b.version_tag} | {m.accuracy:.4f} | {m.precision:.4f} | "
            f"{m.recall:.4f} | {m.f1:.4f} | {roc} | {pr} | {b.train_size} | {b.test_size} |"
        )
    return "\n".join(lines)
