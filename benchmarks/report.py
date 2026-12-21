"""Benchmark report formatter."""
from __future__ import annotations


def format_report(results: list[dict]) -> str:
    """Format benchmark results as a markdown table."""
    lines = [
        "## Benchmark Results",
        "",
        "| Use Case | Expected Hit Rate | Actual Hit Rate | Hits | Misses | Total |",
        "|----------|------------------|-----------------|------|--------|-------|",
    ]
    for r in results:
        hit_pct = f"{r['hit_rate']:.1%}"
        lines.append(
            f"| {r['use_case']} | {r['expected']} | {hit_pct} "
            f"| {r['hits']} | {r['misses']} | {r['total']} |"
        )
    lines.append("")
    lines.append(
        "_Embedder: BAAI/bge-small-en-v1.5 (the default). Prompts are synthetic; "
        "measure on your own traffic before tuning thresholds._"
    )
    return "\n".join(lines)
