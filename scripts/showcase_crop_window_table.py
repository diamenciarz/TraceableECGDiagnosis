"""Report: each showcase crop against the same seconds inside its parent record.

Not a test and not a claim of equivalence. A crop has no delineation padding at its
edges, so beats and some rule statuses differ from the in-file window. This script
prints that difference with the production ``evaluate_signal_against_graph``
(no model, ``patient_values={}``, exact mode, no reasoning, no cache).

    python scripts/showcase_crop_window_table.py --kb run_20261201_160701/Graph.graphml
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

os.environ.pop("OPENROUTER_API_KEY", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app.config import settings  # noqa: E402
from app.signal_service import evaluate_signal_against_graph  # noqa: E402
from ecgpipeline.demo_showcase import CROPS, TWIN_SUFFIX  # noqa: E402


def _run(kb: str, signal_id: str, start: int | None = None, end: int | None = None) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return evaluate_signal_against_graph(
            graph_relative_path=kb,
            signal_id=signal_id,
            graph_root=settings.graph_root_resolved,
            signal_root=settings.signal_root_resolved,
            uploaded_root=settings.uploaded_signal_root_resolved,
            reasoning_agent=False,
            accept_session=False,
            patient_values={},
            patient_values_mode="exact",
            window_start_sample=start,
            window_end_sample=end,
            app_reasoning_cache=False,
            persist_reasoning=False,
        )


def _active(result: dict) -> set[str]:
    return {row["name"] for row in result["diagnosis_math_ranking"] if row["active"]}


def build_rows(kb: str) -> list[dict]:
    rows = []
    for spec in CROPS:
        crop = _run(kb, f"dataset:demo/{spec.crop_id}")
        again = _run(kb, f"dataset:demo/{spec.crop_id}")
        twin = _run(kb, f"dataset:demo/{spec.crop_id}{TWIN_SUFFIX}")
        window = _run(kb, f"dataset:demo/{spec.parent}", spec.start_sample, spec.end_sample)
        row = {
            "scenario": spec.scenario,
            "crop": spec.crop_id,
            "beats_crop": crop["heartbeat_count"],
            "beats_window": window["heartbeat_count"],
            "active_crop": len(_active(crop)),
            "active_window": len(_active(window)),
            "only_crop": sorted(_active(crop) - _active(window)),
            "only_window": sorted(_active(window) - _active(crop)),
            "crop_repeatable": _active(crop) == _active(again),
            "twin_same_as_crop": _active(twin) == _active(crop),
            "n_diagnoses": len(crop["diagnosis_math_ranking"]),
        }
        if spec.start_sample == 0:
            default = _run(kb, f"dataset:demo/{spec.parent}")  # what the harness gives the parent today
            row["beats_parent_default"] = default["heartbeat_count"]
            row["only_crop_vs_default"] = sorted(_active(crop) - _active(default))
            row["only_default_vs_crop"] = sorted(_active(default) - _active(crop))
        rows.append(row)
    return rows


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "| Scenario | Crop | Beats crop / in-file window | Active crop / window | Active ONLY in the crop | Active ONLY in the in-file window |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        only_crop = ", ".join(f"`{x}`" for x in r["only_crop"]) or "none"
        only_window = ", ".join(f"`{x}`" for x in r["only_window"]) or "none"
        lines.append(
            f"| {r['scenario']} | `{r['crop']}` | {r['beats_crop']} / {r['beats_window']} | "
            f"{r['active_crop']} / {r['active_window']} | {only_crop} | {only_window} |"
        )
    lines.append("")
    for r in rows:
        extra = ""
        if "beats_parent_default" in r:
            extra = (
                f"; parent default window (what the harness gives today) {r['beats_parent_default']} beats, "
                f"only crop: {r['only_crop_vs_default'] or 'none'}, only default: {r['only_default_vs_crop'] or 'none'}"
            )
        lines.append(
            f"- {r['crop']}: repeatable={r['crop_repeatable']}, twin same active set={r['twin_same_as_crop']}, "
            f"{r['n_diagnoses']} diagnoses{extra}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kb", required=True, help="Graph path relative to the graph root")
    parser.add_argument("--json", default="", help="Also write the rows to this file")
    args = parser.parse_args()
    rows = build_rows(args.kb)
    print(render_markdown(rows))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
