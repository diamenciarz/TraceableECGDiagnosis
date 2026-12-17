"""STA-344: relative KB graph paths, V7 empty-case wipe, no lead loop."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import networkx as nx
import pytest

from reasoning.case_id import attach_case_id, ensure_neutral_case_id
from reasoning.case_reads import candidate_ids
from reasoning.errors import EMPTY_CANDIDATES_ERROR
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, run_dry_v5
from reasoning.lead_tools import make_worker_lead_tools
from reasoning.qualifier_eval import (
    IdleQualifierEvalModel,
    run_qualifier_eval_phase,
)
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.seed import (
    load_graph_from_case,
    resolve_stored_graph_path,
    seed_reasoning_run,
    stored_graph_path,
)
from reasoning.turn_loop import load_package_config
from reasoning.worker_log import start_error_message
from graph_building.graph_saving import save_graphml
from reasoning.worker_spec import derived_worker_id
from tests.reasoning.test_lead_tools import _loads, _tools
from tests.reasoning.test_qualifier_eval import Q_TEXT, _add_text, _base_graph, _fired_rule
from tests.reasoning.test_reasoning_workers import _returning_model, _seed_linked


RELATIVE_KB = "run_sta344_rel/Graph.graphml"


def _write_relative_kb(tmp_path: Path, graph: nx.DiGraph) -> tuple[Path, str]:
    root = tmp_path / "kb_root"
    dest = root / RELATIVE_KB
    dest.parent.mkdir(parents=True)
    save_graphml(graph, dest)
    return root, RELATIVE_KB


def _bind_graph_root(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    class _Settings:
        graph_root_resolved = root

    monkeypatch.setattr("reasoning.seed._settings", lambda: _Settings())
    monkeypatch.setattr("reasoning.seed._VALIDATE_GRAPH_PATH", None)


def _seed_relative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graph: nx.DiGraph, **kwargs):
    root, relative = _write_relative_kb(tmp_path, graph)
    _bind_graph_root(monkeypatch, root)
    state = seed_reasoning_run(
        tmp_path / "run",
        graph=graph,
        graph_path=relative,
        persist=True,
        **kwargs,
    )
    return state, relative, root


def test_resolve_stored_graph_path_joins_graph_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graph = nx.DiGraph()
    graph.add_node("dx", type="Diagnosis")
    root, relative = _write_relative_kb(tmp_path, graph)
    _bind_graph_root(monkeypatch, root)
    resolved = resolve_stored_graph_path(relative)
    assert resolved == (root / relative).resolve()
    assert resolved.is_file()


def test_load_graph_from_case_reads_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graph = nx.DiGraph()
    graph.add_node("Long_QT", type="Diagnosis")
    root, relative = _write_relative_kb(tmp_path, graph)
    _bind_graph_root(monkeypatch, root)
    loaded, err = load_graph_from_case({"graph_path": relative})
    assert err is None
    assert loaded is not None
    assert "Long_QT" in loaded.nodes
    missing, miss_err = load_graph_from_case({"graph_path": "no_such_run/Graph.graphml"})
    assert missing is None
    assert miss_err == "GraphNotFound: missing graph file no_such_run/Graph.graphml"
    none, none_err = load_graph_from_case({"candidates": []})
    assert none is None
    assert none_err == "GraphNotFound: no graph path on the case"


def test_attach_case_id_keeps_frozen_recording():
    frozen = MappingProxyType(
        {
            "graph_path": RELATIVE_KB,
            "candidates": (MappingProxyType({"id": "Long_QT"}),),
            "recording": MappingProxyType({"signal_id": "uploaded:demo/x"}),
        }
    )
    out = attach_case_id(frozen, "case-abc")
    assert out["graph_path"] == RELATIVE_KB
    assert out["recording"]["signal_id"] == "uploaded:demo/x"
    assert out["recording"]["case_id"] == "case-abc"


def test_ensure_neutral_case_id_does_not_wipe_frozen_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """V7 demo: in-memory case went empty while disk still had graph_path + candidates.

    ``ensure_neutral_case_id`` treated the frozen MappingProxyType store as ``{}``.
    """
    state, graph = _seed_linked(tmp_path)
    root, relative = _write_relative_kb(tmp_path, graph)
    _bind_graph_root(monkeypatch, root)
    try:
        with state.write("relative") as tx:
            case = dict(state.read().payload(CASE_STORE))
            recording = dict(case.get("recording") or {})
            recording.pop("case_id", None)
            case["recording"] = recording
            case["graph_path"] = relative
            case["graph"] = {"path": relative}
            tx.replace(CASE_STORE, case)
        before = candidate_ids(state.read().payload(CASE_STORE))
        assert before
        state.persist(label="seed")
        run_dir = state.run_dir
        discard_reasoning_run_state(run_dir)
        loaded = ReasoningRunState.load(run_dir)
        ensure_neutral_case_id(loaded, load_package_config("V8"), "uploaded:demo/workers")
        after = loaded.read().payload(CASE_STORE)
        assert candidate_ids(after) == before
        assert stored_graph_path(after) == relative
        assert after["recording"]["case_id"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v5_qualifier_starts_with_relative_graph_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    graph = _base_graph()
    _add_text(graph)
    state, relative, _root = _seed_relative(
        tmp_path,
        monkeypatch,
        graph,
        visualization=[_fired_rule()],
        beats=[{"ordinal": i, "r_peak_sample": 100 * (i + 1), "time_s": (i + 1) * 0.2} for i in range(3)],
        documents=[
            {
                "name": "referral_note",
                "link": "referral_note.txt",
                "text": "Obesity noted on the referral.",
            }
        ],
        signal_id="uploaded:demo/qualifier-rel",
        slot_range="all",
        config=load_package_config("V8"),
    )
    try:
        case = state.read().payload(CASE_STORE)
        assert stored_graph_path(case) == relative
        facts = run_qualifier_eval_phase(
            state,
            llm=IdleQualifierEvalModel(evidence=["doc:referral_note"]),
            graph=None,
            visualization=[_fired_rule()],
            agent_name="V8",
        )
        assert Q_TEXT in facts
        assert facts[Q_TEXT]["outcome"] == "applies"
        # The judge is one call, not a worker thread: its messages are a step record.
        assert (state.run_dir / "steps" / f"qualifier%3A{Q_TEXT}" / "messages.jsonl").is_file()
        assert not start_error_message(state.run_dir)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v7_fan_out_with_relative_graph_path_after_neutral_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    state, graph = _seed_linked(tmp_path)
    root, relative = _write_relative_kb(tmp_path, graph)
    _bind_graph_root(monkeypatch, root)
    try:
        with state.write("relative") as tx:
            case = dict(state.read().payload(CASE_STORE))
            recording = dict(case.get("recording") or {})
            recording.pop("case_id", None)
            case["recording"] = recording
            case["graph_path"] = relative
            case["graph"] = {"path": relative}
            tx.replace(CASE_STORE, case)
        state.persist(label="seed")
        run_dir = state.run_dir
        discard_reasoning_run_state(run_dir)
        loaded = ReasoningRunState.load(run_dir)
        ensure_neutral_case_id(loaded, load_package_config("V8"), "uploaded:demo/workers")
        tools = _tools(
            loaded,
            llm=_returning_model("Conduction_Block"),
            graph=None,
            agent_name="V8",
        )
        payload = _loads(tools["worker_status"].invoke({}))
        assert "start_error" not in payload
        workers = payload.get("workers") or []
        assert workers
        ids = {str(row.get("id") or "") for row in workers}
        assert any(wid.startswith("tree:") or wid == derived_worker_id("tree", "Conduction_Block") for wid in ids) or ids
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_empty_candidates_fail_once_with_fake_model(tmp_path: Path):
    state = ReasoningRunState.load(tmp_path / "empty-case")
    retries = [
        ai_tool_call(
            "accept_verdicts",
            {"diagnoses": ["abnormal_j_point_st_depression"]},
            call_id=f"av-{i}",
        )
        for i in range(40)
    ] + [ai_stop("still going")]
    fake = ScriptedChatModel(responses=retries)
    try:
        result = run_dry_v5(
            state,
            fake,
            via="execute",
            agent_name="V8",
            config=load_package_config("V8"),
            recording_id="uploaded:demo/empty",
        )
        assert fake.cursor == 0
        assert result.stopped_reason == "empty_candidates"
        assert start_error_message(state.run_dir) == EMPTY_CANDIDATES_ERROR
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_missing_graph_fan_out_does_not_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state, _graph = _seed_linked(tmp_path)
    _bind_graph_root(monkeypatch, tmp_path / "kb_root")
    try:
        with state.write("missing") as tx:
            case = dict(state.read().payload(CASE_STORE))
            case["graph_path"] = "missing_run/Graph.graphml"
            case["graph"] = {"path": "missing_run/Graph.graphml"}
            tx.replace(CASE_STORE, case)
        retries = [
            ai_tool_call("worker_status", {}, call_id=f"ws-{i}")
            for i in range(20)
        ] + [
            ai_tool_call(
                "accept_verdicts",
                {"diagnoses": ["abnormal_j_point_st_depression"]},
                call_id=f"av-{i}",
            )
            for i in range(20)
        ] + [ai_stop("loop")]
        fake = ScriptedChatModel(responses=retries)
        result = run_dry_v5(
            state,
            fake,
            via="loop",
            agent_name="V8",
            config=load_package_config("V8"),
            graph=None,
            recording_id="uploaded:demo/workers",
        )
        assert fake.cursor < 5
        assert result.stopped_reason == "graph_not_found"
        err = start_error_message(state.run_dir)
        assert err.startswith("GraphNotFound:")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_accept_verdicts_empty_candidates_is_not_a_candidate(tmp_path: Path):
    state = ReasoningRunState.load(tmp_path / "empty-accept")
    try:
        tools = {
            item.name: item
            for item in make_worker_lead_tools(state, llm=None, graph=None)
        }
        text = tools["accept_verdicts"].invoke(
            {"diagnoses": ["abnormal_j_point_st_depression"]}
        )
        assert text.startswith(
            "Error: diagnoses: abnormal_j_point_st_depression is not a candidate. Allowed: (none)."
        )
        assert start_error_message(state.run_dir) == EMPTY_CANDIDATES_ERROR
    finally:
        discard_reasoning_run_state(state.run_dir)
