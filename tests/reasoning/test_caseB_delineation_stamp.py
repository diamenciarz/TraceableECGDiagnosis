"""Case B item 5c: the seed writes the full delineation stamp; report, long-signal tools and overlay read it.

Real seed on the real demo record 077c-t243 (real NeuroKit delineator, offline), real
``collect_measurement_rows``, real long-signal lead tools. No model is needed to seed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO = REPO_ROOT / "data" / "datasets" / "demo"
RECORD = "077c-t243"
SIGNAL_ID = f"dataset:demo/{RECORD}"
GRAPH_SRC = REPO_ROOT / "data" / "graph_building" / "runs" / "run_20261028_175641" / "Graph.graphml"
STRATEGY = "NeurokitDwt"


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    import mapping.paths as mapping_paths
    import ecgpipeline.paths as paths
    import symptom_detection.delineation_cache as delin
    import symptom_detection.rule_cache as rule_cache
    from app.app_bind import bind_app_layer

    datasets = tmp_path / "datasets"
    record = datasets / "demo" / "records" / RECORD
    record.mkdir(parents=True)
    for name in ("signal.npy", "label.json", "context.txt"):
        shutil.copyfile(DEMO / "records" / RECORD / name, record / name)
    shutil.copyfile(DEMO / "dataset.json", datasets / "demo" / "dataset.json")
    (datasets / "demo" / "records.csv").write_text(f"record_id\n{RECORD}\n", encoding="utf-8")
    graph_root = tmp_path / "graphs"
    (graph_root / "kb").mkdir(parents=True)
    shutil.copyfile(GRAPH_SRC, graph_root / "kb" / "Graph.graphml")

    monkeypatch.setattr(paths, "DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr(delin, "CACHE_DIR", tmp_path / "delin-cache")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", tmp_path / "reasoning_runs")
    delin.clear_cache()
    rule_cache.clear_rule_cache()
    bind_app_layer()
    yield {"tmp": tmp_path, "graph_root": graph_root, "datasets": datasets}
    delin.clear_cache()
    rule_cache.clear_rule_cache()


def _seed(world: dict[str, Any], run_name: str = "run", **overrides: Any):
    from reasoning.seed import seed_reasoning_run

    run_dir = world["tmp"] / run_name
    kwargs: dict[str, Any] = dict(
        graph_path="kb/Graph.graphml",
        graph_run_key="kb",
        recording_id=SIGNAL_ID,
        signal_id=SIGNAL_ID,
        agent_name="V8",
        graph_root=world["graph_root"],
        signal_root=world["tmp"] / "signals",
        uploaded_root=world["tmp"] / "uploaded",
        delineation_strategy=STRATEGY,
    )
    kwargs.update(overrides)
    return seed_reasoning_run(run_dir, **kwargs), run_dir


def _case(state) -> dict[str, Any]:
    from reasoning.run_state import CASE_STORE

    return state.read().payload(CASE_STORE)


def test_seed_writes_full_stamp_and_recorded_delineation_has_the_beats(world):
    from reasoning.run_scope import load_run_scope
    from symptom_detection.delineation_cache import NotRecorded, recorded_delineation, recorded_identity

    state, run_dir = _seed(world)
    case = _case(state)
    assert case["beat_index"]["count"] == 11
    assert case["evaluability"]["delineation_status"] == "ok"

    scope = load_run_scope(run_dir)
    stamp = scope["delineation_stamp"]
    assert stamp["signal_id"] == SIGNAL_ID
    assert stamp["delineation_strategy"] == STRATEGY
    assert len(stamp["delineator_identity_digest"]) == 64
    assert case["delineation_stamp"] == stamp

    assert not isinstance(recorded_identity(case), NotRecorded)
    entry = recorded_delineation(case)
    assert not isinstance(entry, NotRecorded)
    assert len(entry.beats) == 11
    # The run scope alone resolves the same entry (what the long-signal tools and overlay read).
    assert len(recorded_delineation(scope).beats) == 11


def test_case_facts_the_lead_receives_name_the_beats(world):
    from reasoning.ledger_view import render_case_facts

    state, _run_dir = _seed(world)
    facts = render_case_facts(_case(state), None)
    assert "Analysable beats in window: 11" in facts
    assert "11 analysable beats in the window" in facts


def test_report_measurements_are_computed_not_not_recorded(world):
    from reasoning.report_measurements import collect_measurement_rows

    state, _run_dir = _seed(world)
    rows = collect_measurement_rows(_case(state))
    by_id = {row["id"]: row for row in rows}
    assert by_id
    assert all("not recorded" not in str(row["display"]) for row in rows)
    rate = by_id["rate"]
    assert rate["status"] != "not_computed"
    assert rate["value"] is not None
    # A rate taken over 11 beats in a 10 s window is about 66 bpm, not an ordinal count.
    assert 50 < float(rate["value"]) < 90


def test_stamp_missing_with_beats_on_the_case_is_an_error_not_not_recorded(world, caplog):
    from reasoning.report_measurements import STAMP_MISSING_TEXT, collect_measurement_rows

    state, _run_dir = _seed(world)
    case = _case(state)
    case.pop("delineation_stamp")
    with caplog.at_level("ERROR"):
        rows = collect_measurement_rows(case)
    shown = {str(row["display"]) for row in rows}
    assert len(shown) == 1
    text = shown.pop()
    assert text.startswith(STAMP_MISSING_TEXT) and "11 beats" in text
    assert "not recorded" not in text
    assert any("no delineation stamp" in record.getMessage() for record in caplog.records)


def test_stamp_present_but_cache_entry_gone_names_signal_strategy_digest(world):
    import symptom_detection.delineation_cache as delin
    from reasoning.report_measurements import collect_measurement_rows

    state, _run_dir = _seed(world)
    case = _case(state)
    stamp = case["delineation_stamp"]
    delin.clear_cache()
    shutil.rmtree(delin.CACHE_DIR, ignore_errors=True)
    rows = collect_measurement_rows(case)
    shown = {str(row["display"]) for row in rows}
    assert len(shown) == 1
    text = shown.pop()
    assert text.startswith("delineation not recorded")
    assert SIGNAL_ID in text and STRATEGY in text and stamp["delineator_identity_digest"] in text


def test_record_without_delineation_still_says_not_recorded(world):
    from reasoning.report_measurements import collect_measurement_rows

    case = {"signal_id": SIGNAL_ID, "beat_index": {"count": 0}, "evaluability": {"delineation_status": "ok"}}
    rows = collect_measurement_rows(case)
    assert {row["display"] for row in rows} == {"delineation not recorded"}


def test_long_signal_caches_and_overlay_identity_resolve_on_the_seeded_case(world):
    from reasoning.long_signal import _caches_for
    from symptom_detection.delineation_cache import NotRecorded, recorded_identity

    state, _run_dir = _seed(world)
    caches = _caches_for(state)
    assert caches["delineation"] is not None
    assert len(caches["delineation"].beats) == 11
    case = _case(state)
    identity = recorded_identity(case)
    assert not isinstance(identity, NotRecorded)
    assert identity[0] == SIGNAL_ID and identity[1] == STRATEGY


def test_long_signal_lead_tool_returns_feature_points_on_the_seeded_run(world):
    from reasoning.long_signal import make_long_signal_tools

    state, _run_dir = _seed(world)
    tools = {tool.name: tool for tool in make_long_signal_tools(state)}
    out = json.loads(tools["feature_series"].invoke({"feature_id": "ST_deviation_J_point", "lead": "V2"}))
    assert out["n"] > 0
    assert out["bins"]
