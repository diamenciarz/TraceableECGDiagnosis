"""STA-256: a saved fixture case renders a stable report JSON.

Golden regenerated for V8 after the V3-V7 deletion. Synthetic harness
fixtures only; no model runs, network LLM calls, or KB builds.
"""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.harness import beats_window_fixture, seed_zero_beat_run
from reasoning.report_render import assemble_report_document
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    discard_reasoning_run_state,
)
from reasoning.turn_loop import load_package_config

GOLDEN = Path(__file__).resolve().parent / "goldens" / "sta256_v8_report.json"
SRC_ROOT = Path(__file__).resolve().parents[2] / "src"


def _render_saved_case(run_dir: Path, agent_name: str) -> dict:
    state, fixture = seed_zero_beat_run(run_dir, fixture=beats_window_fixture())
    try:
        snapshot = state.read()
        document = assemble_report_document(
            case=snapshot.payload(CASE_STORE),
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=snapshot.payload(EVIDENCE_STORE),
            report_store=snapshot.payload(REPORT_STORE),
            graph=fixture.graph,
            config=load_package_config(agent_name),
            run_dir=state.run_dir,
        )
        return json.loads(json.dumps(document, ensure_ascii=False, sort_keys=True))
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_saved_v8_case_report_json_matches_snapshot(tmp_path: Path) -> None:
    document = _render_saved_case(tmp_path / "v8", "V8")
    if not GOLDEN.is_file():
        GOLDEN.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert document == expected


def test_app_report_and_timeline_modules_are_gone() -> None:
    assert not (SRC_ROOT / "app" / "reasoning_report.py").exists()
    assert not (SRC_ROOT / "app" / "diagnosis_timeline.py").exists()
    assert (SRC_ROOT / "reasoning" / "report_model.py").is_file()
    assert (SRC_ROOT / "reasoning" / "diagnosis_timeline.py").is_file()
    offenders: list[str] = []
    for path in SRC_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "app.reasoning_report" in text or "app.diagnosis_timeline" in text:
            offenders.append(path.relative_to(SRC_ROOT).as_posix())
    assert offenders == []
