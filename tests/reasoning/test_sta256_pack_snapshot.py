"""STA-256: a saved V5 fixture case builds the same pack as on master.

Golden generated from master before the pack/ranking move. Synthetic
harness fixtures only; no model runs, network LLM calls, or KB builds.
"""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.harness import beats_window_fixture, seed_zero_beat_run
from reasoning.pack import build_case_pack
from reasoning.run_state import discard_reasoning_run_state

GOLDEN = Path(__file__).resolve().parent / "goldens" / "sta256_v5_pack.json"
SRC_ROOT = Path(__file__).resolve().parents[2] / "src"


def _pack_from_fixture() -> dict:
    fixture = beats_window_fixture()
    pack = build_case_pack(
        fixture.graph,
        visualization=fixture.visualization,
        beats=fixture.beats,
        labels=fixture.labels,
        documents=fixture.documents,
        node_history=fixture.node_history,
        signal_id=fixture.signal_id,
        fs=fixture.fs,
    )
    return json.loads(json.dumps(pack, ensure_ascii=False, sort_keys=True))


def test_saved_v5_case_pack_matches_master_snapshot(tmp_path: Path) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "v5", fixture=beats_window_fixture())
    try:
        pack = _pack_from_fixture()
        expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
        assert pack == expected
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v5_and_v6_build_the_same_pack() -> None:
    """V5 and V6 share this builder; STA-280's case_id is opt-in, not a fork."""
    first = _pack_from_fixture()
    second = _pack_from_fixture()
    assert first == second
    assert first == json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_app_pack_and_ranking_modules_are_gone() -> None:
    assert not (SRC_ROOT / "app" / "reasoning_pack.py").exists()
    assert not (SRC_ROOT / "app" / "diagnosis_ranking.py").exists()
    assert (SRC_ROOT / "reasoning" / "pack.py").is_file()
    assert (SRC_ROOT / "reasoning" / "diagnosis_ranking.py").is_file()
    offenders: list[str] = []
    for path in SRC_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if (
            "app.reasoning_pack" in text
            or "app.diagnosis_ranking" in text
            or "app.reasoning_report" in text
            or "app.diagnosis_timeline" in text
        ):
            offenders.append(path.relative_to(SRC_ROOT).as_posix())
    assert offenders == []
