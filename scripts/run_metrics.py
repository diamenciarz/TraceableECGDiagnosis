#!/usr/bin/env python3
"""Compare graph-building run folders (metrics only, no section text)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from graph_building.paths import RUN_DIR
from graph_building.run_metrics import compute_run_metrics, format_comparison_table


def _resolve_run(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_dir():
        return candidate.resolve()
    under_runs = (RUN_DIR / path).resolve()
    if under_runs.is_dir():
        return under_runs
    raise FileNotFoundError(f"Run folder not found: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print steerability metrics for one or more graph-building runs.",
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run folder paths or names under data/graph_building/runs/",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full metrics as JSON instead of a comparison table.",
    )
    args = parser.parse_args(argv)

    metrics: list[dict] = []
    for item in args.runs:
        run_dir = _resolve_run(item)
        metrics.append(compute_run_metrics(run_dir))

    if args.json:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    else:
        print(format_comparison_table(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
