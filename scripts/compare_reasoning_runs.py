#!/usr/bin/env python3
"""Compare two diagnosis-reasoning run folders (STA-126 / E1).

Prints turns, wall time, unsupported exclusions, report-ledger mismatches,
and check rejections. Counts only — no report text, quotes, or patient fields.

After Stan's two V5 runs (039c and a window with real beats), pass those run
directories, and optionally a third folder that holds the old V4
``*_reasoning.jsonl``.

Examples:

    python scripts/compare_reasoning_runs.py path/to/v5_039c path/to/v5_beats
    python scripts/compare_reasoning_runs.py --json path/to/v5_039c path/to/old_039c
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from reasoning.compare_runs import compute_reasoning_run_metrics, format_comparison_table
from reasoning.paths import REASONING_RUNS_ROOT
from reasoning.worker_log import format_worker_cost_report, load_worker_index, workers_present


def _resolve_run(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_dir():
        return candidate.resolve()
    under = (REASONING_RUNS_ROOT / path).resolve()
    if under.is_dir():
        return under
    raise FileNotFoundError(f"Run folder not found: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print E1 comparison metrics for one or more reasoning run folders.",
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run folder paths, or names under data/generated/reasoning_runs/",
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
        metrics.append(compute_reasoning_run_metrics(run_dir))

    if args.json:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    else:
        print(format_comparison_table(metrics))
        for item in args.runs:
            run_dir = _resolve_run(item)
            if workers_present(run_dir):
                report = format_worker_cost_report(load_worker_index(run_dir))
                if report:
                    print(f"\n[{run_dir.name}]{report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
