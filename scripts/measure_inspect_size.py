#!/usr/bin/env python3
"""Print old vs new default inspect_diagnosis sizes and activated-qualifier counts.

Loads case/state from disk. No LLM, no network.

    python scripts/measure_inspect_size.py RUN_DIR [DX ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from reasoning.case_reads import candidate_ids  # noqa: E402
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState  # noqa: E402
from tests.reasoning.legacy_inspect_diagnosis import count_inspect_sizes  # noqa: E402


def _load_case_and_ledger(run_dir: Path) -> tuple[dict, dict]:
    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    snapshot = state.read()
    case = snapshot.payload(CASE_STORE)
    ledger = snapshot.payload(LEDGER_STORE)
    if not isinstance(case, dict):
        raise SystemExit(f"No case store in {run_dir}")
    return case, ledger if isinstance(ledger, dict) else {}


def _print_table(rows: list[tuple]) -> None:
    name_w = max((len(str(row[0])) for row in rows), default=9)
    name_w = max(name_w, len("diagnosis"), len("TOTAL"))
    header = (
        f"{'diagnosis':<{name_w}}  {'old':>6}  {'new':>6}  {'delta':>7}  {'activated':>9}"
    )
    print(header)
    print("-" * len(header))
    total_old = total_new = total_activated = 0
    for row in rows:
        name, old, new, *rest = row
        activated = int(rest[0]) if rest else 0
        total_old += old
        total_new += new
        total_activated += activated
        print(
            f"{name:<{name_w}}  {old:6d}  {new:6d}  {new - old:7d}  {activated:9d}"
        )
    print("-" * len(header))
    print(
        f"{'TOTAL':<{name_w}}  {total_old:6d}  {total_new:6d}  "
        f"{total_new - total_old:7d}  {total_activated:9d}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print old vs new default inspect_diagnosis sizes and activated-qualifier counts.",
    )
    parser.add_argument("run_dir", help="Saved reasoning run directory")
    parser.add_argument(
        "diagnoses",
        nargs="*",
        help="Diagnosis ids (default: every candidate on the case)",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"Run folder not found: {run_dir}")

    case, ledger = _load_case_and_ledger(run_dir)
    names = [str(item).strip() for item in args.diagnoses if str(item).strip()]
    if not names:
        names = candidate_ids(case)
    if not names:
        raise SystemExit(f"No candidates in {run_dir}")

    _print_table(count_inspect_sizes(case, names, ledger=ledger))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
