"""Compare baseline and RLHF metrics and write a Markdown report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def compare_models(
    baseline_metrics_path: str | Path = "outputs/evaluation/baseline_metrics.csv",
    rlhf_metrics_path: str | Path = "outputs/evaluation/rlhf_metrics.csv",
    output_path: str | Path = "outputs/evaluation/comparison_report.md",
) -> dict[str, Any]:
    """Load metric CSVs, compute differences, and write a comparison report.

    Positive differences favour RLHF for all metrics except repetition_rate,
    where a negative difference is better.
    """
    baseline = pd.read_csv(baseline_metrics_path).iloc[0]
    rlhf = pd.read_csv(rlhf_metrics_path).iloc[0]

    rows = []
    for column in baseline.index:
        if column not in rlhf.index:
            continue
        baseline_value, rlhf_value = baseline[column], rlhf[column]
        if pd.isna(baseline_value) or pd.isna(rlhf_value):
            difference = None
        else:
            difference = float(rlhf_value) - float(baseline_value)
        rows.append({
            "metric": column,
            "baseline": baseline_value,
            "rlhf": rlhf_value,
            "difference_rlhf_minus_baseline": difference,
        })

    comparison = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Baseline vs RLHF comparison",
        "",
        "Positive differences favour RLHF for all metrics except",
        "`repetition_rate`, where a negative difference is better.",
        "",
        comparison.to_markdown(index=False),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "comparison": comparison.to_dict(orient="records"),
        "output_path": str(output_path),
    }
