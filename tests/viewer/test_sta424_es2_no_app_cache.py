"""STA-424: es2 neither reads nor writes the app reasoning cache.

Real wiring: the real ``evaluate_signal_against_graph``, the real
``compute_rules`` / ``compute_reasoning`` / ``_run_v5_reasoning`` starts, and
the real ``submit_report`` sidecar gate. Only the paid reasoning driver
(``_execute_run``) is stubbed.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest

from app import reasoning_cache as reason_mod
from app.reasoning_cache import (
    REASONING_CACHE_BUMPS,
    REASONING_CACHE_VERSION,
    clear_reasoning_cache,
    load_exact_entry,
    reasoning_cache_identity,
    save_reasoning_cache,
)
from app.signal_service import evaluate_signal_against_graph
from evaluation.setup import ENGINE_REVISIONS
from reasoning.report_tools import write_report
from reasoning.run_scope import load_run_scope, stamp_run_origin
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.cache_input_versions import kb_dir
from tests.reasoning.test_checks import _case, _closed_ledger, _loads, _plant_rows, _state_with_case
from tests.viewer.sta414_helpers import _firing_graph, _isolate_caches, _write_recording

STRATEGY = "FakeStrategy"


# --- AC1: planted app entry, real compute_rules --------------------------------------


def _tree(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


class _Delineator:
    def delineate(self, payload):
        beat = HeartbeatRecord(0, BeatBoundary(48, 52), {"II": {"R_peaks": 50}})
        return payload, [beat]


@pytest.fixture
def evaluated_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs, n_samples = 100, 1000
    signal_id = _write_recording(tmp_path / "uploaded", dataset="sta424", name="rec", fs=fs, n_samples=n_samples)
    graph_rel = _firing_graph(tmp_path / "graphs", name="sta424.graphml").name
    monkeypatch.setattr("app.signal_service.get_delineator", lambda _s=None: (_Delineator(), STRATEGY))
    monkeypatch.setattr("app.signal_service.rule_patient", lambda *_a, **_k: ("", {}))

    def evaluate(*, app_reasoning_cache: bool) -> dict[str, Any]:
        return evaluate_signal_against_graph(
            graph_relative_path=graph_rel,
            signal_id=signal_id,
            graph_root=tmp_path / "graphs",
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            delineation_strategy=STRATEGY,
            window_start_sample=0,
            window_end_sample=fs * 10,
            app_reasoning_cache=app_reasoning_cache,
        )

    return tmp_path, signal_id, graph_rel, evaluate


def _plant_corrected_app_entry(signal_id: str, graph_rel: str) -> None:
    """A saved app entry that is corrected and applied="reasoning", on the exact key."""
    agent, _strategy = reasoning_cache_identity()
    entry = load_exact_entry(signal_id, graph_rel, agent_version=agent, strategy=STRATEGY)
    assert entry is not None, "the app path must have saved its math snapshot"
    math = dict(entry.math_values)
    corrected = dict(math)
    corrected["ranking"] = [{"name": "Other", "score": 1.0, "active": True}]
    entry.corrected_values = corrected
    entry.applied = "reasoning"
    save_reasoning_cache(signal_id, kb_dir(graph_rel), entry)
    clear_reasoning_cache()


def test_compute_rules_ignores_a_planted_app_entry_and_leaves_the_cache_tree_alone(evaluated_world) -> None:
    tmp_path, signal_id, graph_rel, evaluate = evaluated_world
    evaluate(app_reasoning_cache=True)
    _plant_corrected_app_entry(signal_id, graph_rel)
    served = evaluate(app_reasoning_cache=True)
    assert served["diagnosis_applied"] == "reasoning"  # the plant is real and the app path serves it
    clear_reasoning_cache()
    root = tmp_path / "sta414-cache" / "reasoning"
    before = _tree(root)
    assert before

    math_only = evaluate(app_reasoning_cache=False)
    assert math_only["diagnosis_applied"] == "math"
    assert math_only["reasoning_log"] is None
    assert math_only["corrections_available"] is False
    assert math_only["diagnosis_ranking"] == math_only["diagnosis_math_ranking"]
    assert [row["name"] for row in math_only["diagnosis_ranking"]] == ["Dx"]
    assert _tree(root) == before


def test_real_compute_rules_gets_math_only_over_a_planted_app_entry(evaluated_world, monkeypatch) -> None:
    tmp_path, signal_id, graph_rel, evaluate = evaluated_world
    monkeypatch.setattr("app.evaluation_job.runtime_delineation_strategy", lambda name: name)
    from app.evaluation_job import compute_rules

    evaluate(app_reasoning_cache=True)
    _plant_corrected_app_entry(signal_id, graph_rel)
    root = tmp_path / "sta414-cache" / "reasoning"
    before = _tree(root)
    result = compute_rules(
        kb=graph_rel,
        signal_id=signal_id,
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        strategy=STRATEGY,
        mapping_artifact={"status": "complete", "rules_projection": {"values": {}}, "digest": "d"},
    )
    assert result["diagnosis_applied"] == "math"
    assert result["reasoning_log"] is None
    assert result["corrections_available"] is False
    assert _tree(root) == before


def test_the_app_callers_pass_true_and_es2_passes_false() -> None:
    import ast

    from app import case_session, evaluation_job
    from app.routes import signals as signal_routes
    from ecgpipeline import cli_app

    def flags(module) -> list[object]:
        tree = ast.parse(inspect.getsource(module))
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "evaluate_signal_against_graph":
                found.append({kw.arg: kw.value for kw in node.keywords}["app_reasoning_cache"].value)
        return found

    assert flags(case_session) == [True]
    assert flags(signal_routes) == [True]
    assert flags(cli_app) == [True]
    assert flags(evaluation_job) == [False]


def test_the_flag_has_no_default() -> None:
    from app.signal_service import _evaluate_signal_against_graph_unlocked

    parameter = inspect.signature(_evaluate_signal_against_graph_unlocked).parameters["app_reasoning_cache"]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_omitting_the_flag_is_a_type_error(evaluated_world) -> None:
    tmp_path, signal_id, graph_rel, _evaluate = evaluated_world
    with pytest.raises(TypeError, match="app_reasoning_cache"):
        evaluate_signal_against_graph(
            graph_relative_path=graph_rel,
            signal_id=signal_id,
            graph_root=tmp_path / "graphs",
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            delineation_strategy=STRATEGY,
        )


# --- AC2 / AC4: every run start stamps an origin --------------------------------------


def _stub_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.reasoning_service._execute_run", lambda *_a, **_k: None)
    monkeypatch.setattr("app.reasoning_service._stamp_run_kb_hash", lambda *_a, **_k: None)
    monkeypatch.setattr("app.evaluation_service._v5_result_payload", lambda _run_dir: {"status": "done"})


def _es2_reasoning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> Path:
    from app.evaluation_job import compute_reasoning
    from reasoning.seed import WindowInputs
    import networkx as nx

    _stub_driver(monkeypatch)
    graph = nx.DiGraph()
    graph.add_node("Dx", type="Diagnosis")
    monkeypatch.setattr(
        "reasoning.seed.load_window_inputs",
        lambda **_k: WindowInputs(
            graph=graph, beats=[], documents=[], signal_id="uploaded:d/r", graph_path="g/Graph.graphml",
            graph_file=tmp_path / "Graph.graphml", slot_range="all",
        ),
    )
    work = tmp_path / "es2-work"
    compute_reasoning(
        kb="g/Graph.graphml",
        signal_id="uploaded:d/r",
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        strategy=None,
        agent_name=overrides.pop("agent_name", "V10"),
        reasoning_work=str(work),
    )
    return work


def test_es2_compute_reasoning_stamps_origin_evaluation(tmp_path: Path, monkeypatch) -> None:
    work = _es2_reasoning(tmp_path, monkeypatch)
    assert load_run_scope(work)["origin"] == "evaluation"


def test_rules_only_raises_in_compute_reasoning(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="turn-loop"):
        _es2_reasoning(tmp_path, monkeypatch, agent_name="rules_only")


def test_a_missing_or_bad_origin_raises(tmp_path: Path) -> None:
    from app.evaluation_service import _run_v5_reasoning

    kwargs = dict(
        graph_relative_path="g/Graph.graphml", signal_id="uploaded:d/r", graph_root=tmp_path,
        signal_root=tmp_path, uploaded_root=tmp_path, run_dir=tmp_path / "run",
    )
    with pytest.raises(TypeError):
        _run_v5_reasoning(**kwargs)
    for bad in ("", "cli", None):
        with pytest.raises(ValueError):
            _run_v5_reasoning(origin=bad, **kwargs)
    for bad in ("", "cli", None):
        with pytest.raises(ValueError):
            stamp_run_origin(tmp_path, bad)


def test_every_app_start_stamps_app_and_overrides_a_copied_scope(tmp_path: Path, monkeypatch) -> None:
    from app import reasoning_service

    stamped: list[tuple[str, str]] = []
    real = reasoning_service.stamp_run_origin

    def recording(run_dir, origin):
        stamped.append((Path(run_dir).name, origin))
        return real(run_dir, origin)

    monkeypatch.setattr(reasoning_service, "stamp_run_origin", recording)
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(reasoning_service, "REASONING_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(reasoning_service, "_live", lambda: None)
    monkeypatch.setattr(reasoning_service, "_seed_run_case", lambda *_a, **_k: None)
    monkeypatch.setattr(reasoning_service, "_install_click_case", lambda *_a, **_k: None)
    monkeypatch.setattr(reasoning_service, "_spawn_run", lambda *_a, **_k: None)
    monkeypatch.setattr(reasoning_service, "_stamp_run_kb_hash", lambda *_a, **_k: None)
    monkeypatch.setattr(reasoning_service, "_record_run_inputs", lambda *_a, **_k: None)
    monkeypatch.setattr(reasoning_service, "_graph_parts_for_run", lambda path: ("run", path))
    monkeypatch.setattr(reasoning_service, "_signal_parts", lambda _sid: ("uploaded", "d", "r"))
    monkeypatch.setattr(reasoning_service, "reasoning_run_dir", lambda *parts: (tmp_path / "runs").joinpath(*parts[:3], parts[3] if len(parts) > 3 else "x"))
    monkeypatch.setattr(reasoning_service, "resolve_case_session_reasoning_agent", lambda agent: agent or "V10")

    reasoning_service.start_click_time_reasoning_run(
        graph_path="g/Graph.graphml", signal_id="uploaded:d/r", case={}, scope={"origin": "evaluation"}, session_key="k",
    )
    reasoning_service.start_reasoning_run(
        agent="V10", graph_run_key="run", kind="uploaded", dataset="d", name="r", recording_id="uploaded:d/r",
        graph_path="g/Graph.graphml",
    )
    assert [origin for _name, origin in stamped] == ["app", "app"]
    for name, _origin in stamped:
        scope = load_run_scope(next((tmp_path / "runs").rglob(name)))
        assert scope["origin"] == "app"


# --- AC5: the sidecar gate fails closed ----------------------------------------------


def _submit(tmp_path: Path, name: str, *, origin: str | None, runs_root: Path | None, monkeypatch) -> dict:
    from reasoning.report_tools import make_report_tools

    case = _case()
    case["graph"] = {"path": "demo/Graph.graphml", "mtime_ns": 1}
    state = _state_with_case(tmp_path, case, name=name)
    rows, items = _closed_ledger()
    _plant_rows(state, rows, items)
    _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] [E1]."))
    if origin is not None:
        stamp_run_origin(Path(state.run_dir), origin)
    if runs_root is not None:
        monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs_root)
    tools = {tool.name: tool for tool in make_report_tools(state, agent_name="V10")}
    return _loads(tools["submit_report"].invoke({}))


def _calls_sidecar(monkeypatch) -> list[str]:
    written: list[str] = []
    real = __import__("reasoning.report_tools", fromlist=["x"]).write_corrections_sidecar

    def spy(state, overlay, **kwargs):
        written.append(str(state.run_dir))
        return "sidecar-written"

    monkeypatch.setattr("reasoning.report_tools.write_corrections_sidecar", spy)
    del real
    return written


def test_no_origin_outside_the_runs_root_does_not_write(tmp_path: Path, monkeypatch) -> None:
    written = _calls_sidecar(monkeypatch)
    result = _submit(tmp_path, "outside", origin=None, runs_root=tmp_path / "elsewhere", monkeypatch=monkeypatch)
    assert result["submitted"] is True and "sidecar" not in result
    assert written == []


def test_no_origin_inside_the_runs_root_writes(tmp_path: Path, monkeypatch) -> None:
    written = _calls_sidecar(monkeypatch)
    result = _submit(tmp_path, "inside", origin=None, runs_root=tmp_path, monkeypatch=monkeypatch)
    assert result.get("sidecar") == "sidecar-written"
    assert len(written) == 1


def test_origin_app_writes_even_outside_the_root_and_evaluation_never_writes_inside_it(tmp_path: Path, monkeypatch) -> None:
    written = _calls_sidecar(monkeypatch)
    app = _submit(tmp_path, "app", origin="app", runs_root=tmp_path / "elsewhere", monkeypatch=monkeypatch)
    assert app.get("sidecar") == "sidecar-written"
    evaluation = _submit(tmp_path, "evaluation", origin="evaluation", runs_root=tmp_path, monkeypatch=monkeypatch)
    assert "sidecar" not in evaluation
    assert len(written) == 1


def test_an_unknown_origin_value_on_disk_fails_closed(tmp_path: Path, monkeypatch) -> None:
    from reasoning.report_tools import sidecar_allowed
    from reasoning.run_scope import save_run_scope

    run = tmp_path / "run"
    run.mkdir()
    save_run_scope(run, {"origin": "robot"})
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", tmp_path)
    assert sidecar_allowed(run) is False


def test_es2_run_writes_no_sidecar_and_no_mem_entry_through_the_real_submit(tmp_path: Path, monkeypatch) -> None:
    """The scope an es2 start stamped is the one submit_report reads: no sidecar, no _MEM entry."""
    work = _es2_reasoning(tmp_path, monkeypatch)
    assert load_run_scope(work)["origin"] == "evaluation"
    from reasoning.report_tools import sidecar_allowed

    # Even when the work folder sits under the runs root, the stamp wins.
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", tmp_path)
    assert sidecar_allowed(work) is False
    mem_before = dict(reason_mod._MEM)
    case = _case()
    case["graph"] = {"path": "demo/Graph.graphml", "mtime_ns": 1}
    state = _state_with_case(tmp_path, case, name="es2-submit")
    stamp_run_origin(Path(state.run_dir), "evaluation")
    rows, items = _closed_ledger()
    _plant_rows(state, rows, items)
    _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] [E1]."))
    from reasoning.report_tools import make_report_tools

    tools = {tool.name: tool for tool in make_report_tools(state, agent_name="V10")}
    result = _loads(tools["submit_report"].invoke({}))
    assert result["submitted"] is True and "sidecar" not in result
    assert dict(reason_mod._MEM) == mem_before


# --- AC6 / AC7: ledger and keys -----------------------------------------------------------


def test_the_ledger_has_424_in_exactly_one_entry_at_or_below_the_version() -> None:
    entries = [version for version, issues in REASONING_CACHE_BUMPS.items() if "STA-424" in issues]
    assert len(entries) == 1 and entries[0] <= REASONING_CACHE_VERSION


def test_the_rules_engine_revision_moved_off_master() -> None:
    assert ENGINE_REVISIONS["rules_engine"] == "kleene-unknown-2-no-app-cache"
    assert ENGINE_REVISIONS["rules_engine"] != "kleene-unknown-2"
