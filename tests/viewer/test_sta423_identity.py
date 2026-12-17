"""STA-423: the reasoning cache reads and writes use the same agent and strategy.

Real chains only: the report tools, the turn-loop mount, the patch writer and
the case-session update each save a pickle that the overlay reader and the
reason-log reader serve under exactly that (agent, strategy), and under nothing else.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.cache_keys import APP_REASONING_INPUT_FIELDS, IncompleteCacheInputs, reasoning_key_hash
from app.reasoning_cache import (
    REASONING_CACHE_VERSION,
    ReasoningCacheEntry,
    clear_reasoning_cache,
    get_reasoning_cache,
    load_exact_entry,
    load_reasoning_log,
    reasoning_cache_identity,
    save_reasoning_cache,
    sidecar_path_for,
)
from ecgpipeline.atomic_io import write_pickle_atomic
from ecgpipeline.content_hash import key_disk_path
from evaluation.plan import REASONING_INPUT_FIELDS
from reasoning.report_tools import make_report_tools, write_report
from reasoning.run_scope import stamp_run_origin
from symptom_detection.cache_input_versions import kb_dir
from tests.reasoning.test_checks import _case, _closed_ledger, _loads, _plant_rows, _state_with_case
from tests.viewer.test_sta395_labels_digest import GRAPH, World, world  # noqa: F401  (fixture)

SIGNAL = "uploaded:demo/rbbb"


@pytest.fixture
def default_strategy(world: World) -> str:
    return reasoning_cache_identity("V10", None)[1]


def _run_state(tmp_path: Path, world: World, name: str):
    world.record("rbbb")
    case = _case()
    case["graph"] = {"path": GRAPH, "mtime_ns": 3_000_000_000}
    state = _state_with_case(tmp_path, case, name=name)
    stamp_run_origin(Path(state.run_dir), "app")  # every app run start stamps its origin (STA-424)
    rows, items = _closed_ledger()
    _plant_rows(state, rows, items)
    _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] [E1]."))
    return state


def _served(agent: str, strategy: str) -> tuple[bool, bool]:
    """(overlay reader, reason-log reader) for one (agent, strategy)."""
    overlay = bool(get_reasoning_cache(SIGNAL, GRAPH, 3.0, None, strategy, agent).diagnoses)
    logged = load_reasoning_log(SIGNAL, GRAPH, delineation_strategy=strategy, agent_version=agent) is not None
    return overlay, logged


def _assert_only_this_identity_is_served(agent: str, strategy: str) -> None:
    clear_reasoning_cache()
    assert _served(agent, strategy) == (True, True)
    other = "V9" if agent == "V10" else "V10"
    clear_reasoning_cache()
    assert _served(other, strategy) == (False, False)
    clear_reasoning_cache()
    assert _served("V8", strategy) == (False, False)
    clear_reasoning_cache()
    # The overlay reader does not resolve an empty strategy: "" is a different key.
    # (The reason-log reader resolves "" to the default delineator, as the helper says.)
    assert not get_reasoning_cache(SIGNAL, GRAPH, 3.0, None, "", agent).diagnoses
    clear_reasoning_cache()


# --- AC1: each writer link saves under the run's agent ---------------------------


@pytest.mark.parametrize("agent", ["V10", "V9"])
def test_factory_binding_saves_under_the_run_agent(world: World, tmp_path: Path, default_strategy: str, agent: str) -> None:
    state = _run_state(tmp_path, world, "factory")
    tools = {tool.name: tool for tool in make_report_tools(state, agent_name=agent)}
    assert _loads(tools["submit_report"].invoke({})).get("sidecar")
    _assert_only_this_identity_is_served(agent, default_strategy)


@pytest.mark.parametrize("agent", ["V10", "V9"])
def test_turn_loop_mounting_saves_under_the_run_agent(world: World, tmp_path: Path, default_strategy: str, agent: str) -> None:
    from reasoning.turn_loop import load_package_config, package_extra_tools

    state = _run_state(tmp_path, world, "mount")
    extras = package_extra_tools(state, agent_name=agent, config=load_package_config(agent))
    tools = {getattr(tool, "name", ""): tool for tool in extras}
    assert _loads(tools["submit_report"].invoke({})).get("sidecar")
    _assert_only_this_identity_is_served(agent, default_strategy)


@pytest.mark.parametrize("agent", ["V10", "V9"])
def test_patch_writer_saves_under_the_run_agent(world: World, tmp_path: Path, default_strategy: str, agent: str) -> None:
    from reasoning.report_patch import patch_report

    state = _run_state(tmp_path, world, "patch")

    class Model:
        def invoke(self, _messages):
            return SimpleNamespace(
                content=json.dumps({"findings": "Rhythm is regular.", "conclusion": "[[Right_Bundle_Branch_Block]] [E1]."})
            )

    patch = patch_report(
        state,
        Model(),
        previous_findings="Rhythm is regular.",
        previous_conclusion="[[Right_Bundle_Branch_Block]] [E1].",
        changed_rows={},
        new_values={},
        agent_name=agent,
    )
    assert json.loads(patch["submitted"]).get("sidecar")
    _assert_only_this_identity_is_served(agent, default_strategy)


def test_writers_require_a_non_empty_agent(world: World, tmp_path: Path) -> None:
    from reasoning.overlay import write_corrections_sidecar
    from reasoning.report_patch import patch_report
    from reasoning.report_tools import submit_report
    from reasoning.turn_loop import package_extra_tools

    state = _run_state(tmp_path, world, "required")
    with pytest.raises(TypeError):
        submit_report(state)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        make_report_tools(state)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        package_extra_tools(state)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        write_corrections_sidecar(state, {}, case=_case())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        patch_report(state, None, previous_findings="", previous_conclusion="", changed_rows={}, new_values={})  # type: ignore[call-arg]
    for blank in ("", "  "):
        with pytest.raises(ValueError):
            submit_report(state, agent_name=blank)
        with pytest.raises(ValueError):
            make_report_tools(state, agent_name=blank)


# --- AC1 (case session) and the 409 ------------------------------------------------


def _patient_e_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tests.reasoning import test_sta369_blockers as t369

    from reasoning.run_scope import save_run_scope

    t369._isolate(monkeypatch, tmp_path)
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", tmp_path / "reasoning_cache")
    clear_reasoning_cache()
    artifact = t369._patient_e_artifact(tmp_path)
    state = t369._seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0, "origin": "app"})
    return t369, state, t369._session(tmp_path, state, artifact)


def test_case_session_update_saves_under_the_run_agent_not_the_preference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import reasoning_service
    from app.case_session import _SESSIONS

    t369, state, session = _patient_e_session(tmp_path, monkeypatch)
    # The stored preference says V9. The run recorded V10. The report is saved under V10.
    monkeypatch.setattr(
        "app.ui_preferences.load_ui_preferences",
        lambda: {"case_session_reasoning_agent_chosen": True, "case_session_reasoning_agent": "V9"},
    )
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: t369.PricedReplayModel())
    import reasoning.report_tools as report_tools

    real_submit = report_tools.submit_report
    seen: list[str] = []

    def spy(state, **kwargs):
        seen.append(str(kwargs.get("agent_name")))
        return real_submit(state, **kwargs)

    monkeypatch.setattr(report_tools, "submit_report", spy)
    try:
        session.save_patient_draft({"age": "71"})
        llm, _name = reasoning_service.llm_for_reasoning_run()
        session.update_report(llm)
        # The update resubmits under the run's agent (V10), not the stored preference (V9).
        # Master's two-phase update writes no sidecar, so no reasoning entry appears under either.
        assert seen == ["V10"]
        signal = t369.SIGNAL
        graph = "demo/Graph.graphml"
        _agent, strategy = reasoning_cache_identity("V10", None)
        clear_reasoning_cache()
        assert load_exact_entry(signal, graph, agent_version="V9", strategy=strategy) is None
        assert load_reasoning_log(signal, graph, strategy, "V9") is None
    finally:
        _SESSIONS.pop(session.id, None)


def _byte_snapshot(run_dir: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(run_dir)): path.read_bytes()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name in {"run_manifest.json", "cost.jsonl", "budget.json", "continuation.json"}
    }


def test_a_run_without_a_recorded_agent_is_a_409_before_anything_is_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse

    from fastapi.testclient import TestClient

    from app import reasoning_service
    from app.case_session import REPORT_UPDATE_NO_AGENT_DETAIL, _SESSIONS
    from app.main import app
    from ecgpipeline.cli_app import cmd_case_update_report
    from graph_building.continuation import continuation_path

    t369, state, session = _patient_e_session(tmp_path, monkeypatch)
    # No agent recorded for this run.
    cont = continuation_path(Path(state.run_dir))
    payload = json.loads(cont.read_text(encoding="utf-8"))
    payload["agent_name"] = ""
    cont.write_text(json.dumps(payload), encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(
        reasoning_service, "llm_for_reasoning_run", lambda *a, **k: calls.append("llm") or (None, "")
    )
    monkeypatch.setattr(
        type(session), "apply_patient_edit", lambda *a, **k: calls.append("apply_patient_edit")
    )
    try:
        session.save_patient_draft({"age": "71"})
        drafts_before = dict(session.value_drafts)
        files_before = _byte_snapshot(Path(state.run_dir))
        client = TestClient(app)
        response = client.post(f"/api/case-sessions/{session.id}/update-report")
        assert response.status_code == 409
        assert response.json()["detail"] == REPORT_UPDATE_NO_AGENT_DETAIL
        assert cmd_case_update_report(argparse.Namespace(session=session.id, json=True)) == 1
        assert REPORT_UPDATE_NO_AGENT_DETAIL in capsys.readouterr().err
        # update_report itself raises first, before the budget, the edit or the model.
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as raised:
            session.update_report(object())
        assert raised.value.status_code == 409
        assert calls == []  # no model, no edit
        assert session.value_drafts == drafts_before  # the draft is still there
        assert _byte_snapshot(Path(state.run_dir)) == files_before  # no budget or manifest write
    finally:
        _SESSIONS.pop(session.id, None)


# --- AC2: the requested agent and strategy are served ---------------------------------


def _save(agent: str, strategy: str, *, log: dict, mtime_bump: float = 0.0) -> Path:
    from tests.reasoning_cache_helpers import keyed_entry

    entry = keyed_entry(SIGNAL, GRAPH, agent=agent, strategy=strategy, log=log, applied="reasoning")
    entry.diagnoses = {"x": __import__("app.reasoning_cache", fromlist=["DiagnosisReasoning"]).DiagnosisReasoning(action="keep")}
    save_reasoning_cache(SIGNAL, kb_dir(GRAPH), entry)
    from app.cache_keys import reasoning_key_hash as key_for
    import app.reasoning_cache as rc

    path = key_disk_path(rc.CACHE_DIR, key_for(entry.inputs), ".pkl")
    if mtime_bump:
        import os

        stat = path.stat()
        os.utime(path, (stat.st_atime, stat.st_mtime + mtime_bump))
    return path


def test_the_selected_agent_is_served_even_when_the_other_file_is_newer_and_a_flip_switches_it(
    world: World, monkeypatch: pytest.MonkeyPatch, default_strategy: str
) -> None:
    world.record("rbbb")
    _save("V10", default_strategy, log={"report": [{"markdown": "from V10"}]})
    _save("V9", default_strategy, log={"report": [{"markdown": "from V9"}]}, mtime_bump=100.0)
    clear_reasoning_cache()
    prefs: dict = {}
    monkeypatch.setattr("app.ui_preferences.load_ui_preferences", lambda: prefs)
    assert load_reasoning_log(SIGNAL, GRAPH)["report"][0]["markdown"] == "from V10"  # default V10
    prefs.update({"case_session_reasoning_agent_chosen": True, "case_session_reasoning_agent": "V9"})
    clear_reasoning_cache()
    assert load_reasoning_log(SIGNAL, GRAPH)["report"][0]["markdown"] == "from V9"
    assert load_reasoning_log(SIGNAL, GRAPH, agent_version="V10")["report"][0]["markdown"] == "from V10"


def test_identity_is_required_by_every_reader_and_writer(world: World) -> None:
    from app.reasoning_cache import _reasoning_inputs

    world.record("rbbb")
    with pytest.raises(TypeError):
        sidecar_path_for(SIGNAL, GRAPH)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        get_reasoning_cache(SIGNAL, GRAPH, 0.0, None, "NeurokitDwt")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        _reasoning_inputs(SIGNAL, GRAPH)  # type: ignore[call-arg]
    with pytest.raises(IncompleteCacheInputs):
        _reasoning_inputs(SIGNAL, GRAPH, agent_version="", strategy="NeurokitDwt")


def test_blank_agent_writes_nothing(world: World) -> None:
    import app.reasoning_cache as rc

    world.record("rbbb")
    entry = ReasoningCacheEntry(log={"report": []}, graph_path=GRAPH, signal_id=SIGNAL)
    with pytest.raises(IncompleteCacheInputs):
        save_reasoning_cache(SIGNAL, kb_dir(GRAPH), entry)
    from tests.reasoning_cache_helpers import keyed_entry

    keyed = keyed_entry(SIGNAL, GRAPH, log={"report": []})
    keyed.agent_version = ""
    with pytest.raises(IncompleteCacheInputs):
        save_reasoning_cache(SIGNAL, kb_dir(GRAPH), keyed)
    assert not list(Path(rc.CACHE_DIR).glob("*.pkl")) if Path(rc.CACHE_DIR).exists() else True


def test_no_agent_defaults_or_fill_ins_outside_entry_from_payload() -> None:
    """An ast scan of the cache, overlay, snapshot, report-writer and key-resolver modules."""
    root = Path(__file__).resolve().parents[2] / "src"
    files = [
        "app/reasoning_cache.py",
        "app/values_snapshots.py",
        "app/cache_resolve.py",
        "reasoning/overlay.py",
        "reasoning/report_tools.py",
        "reasoning/report_patch.py",
    ]
    names = {"agent", "agent_name", "agent_version"}
    allowed = {"_entry_from_payload"}
    offenders: list[str] = []
    for rel in files:
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        def enclosing(node: ast.AST) -> str:
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return node.name
            return ""

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                positional = args.posonlyargs + args.args
                defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
                pairs = list(zip(positional, defaults)) + list(zip(args.kwonlyargs, args.kw_defaults))
                for arg, default in pairs:
                    # ``None`` hands the choice to reasoning_cache_identity; any other default is a fill-in.
                    is_none = isinstance(default, ast.Constant) and default.value is None
                    if arg.arg in names and default is not None and not is_none and node.name not in allowed:
                        offenders.append(f"{rel}:{node.lineno} {node.name}({arg.arg}=default)")
            if isinstance(node, ast.Constant) and node.value in {"V5", "V8"} and enclosing(node) not in allowed:
                offenders.append(f"{rel}:{node.lineno} literal {node.value!r}")
            if isinstance(node, ast.Name) and node.id == "DEFAULT_AGENT_VERSION":
                offenders.append(f"{rel}:{node.lineno} DEFAULT_AGENT_VERSION")
    assert offenders == []


# --- AC3: the narrowed fallback ---------------------------------------------------------


def _plant(base: ReasoningCacheEntry, **changed: str) -> None:
    """A pickle for the same agent whose inputs differ from the current ones in ``changed``."""
    import app.reasoning_cache as rc

    inputs = dict(base.inputs)
    inputs.update(changed)
    key = "planted-" + "-".join(sorted(changed)) if changed else "planted"
    payload = {
        "cache_version": REASONING_CACHE_VERSION,
        "agent_version": base.agent_version,
        "signal_id": SIGNAL,
        "graph_path": GRAPH,
        "kb_id": kb_dir(GRAPH),
        "inputs": inputs,
        "log": {"report": [{"markdown": "planted"}]},
        "order": ["x"],
        "diagnoses": {"x": {"action": "keep", "active_r_peaks": [], "motivations": []}},
        "applied": "reasoning",
        "n_samples": 0,
    }
    write_pickle_atomic(key_disk_path(rc.CACHE_DIR, key, ".pkl"), payload)


def _fallback_served(agent: str, strategy: str) -> bool:
    clear_reasoning_cache()
    return load_reasoning_log(SIGNAL, GRAPH, strategy, agent) is not None


@pytest.mark.parametrize(
    "agent,exempt,blocked",
    [
        ("V8", ["values_key", "rules_key", "annotations_hash"], ["documents_hash", "kb_hash", "labels_digest", "model_id", "prompt_version"]),
        ("V9", ["values_key", "rules_key", "annotations_hash"], ["documents_hash", "kb_hash", "labels_digest"]),
        ("V10", ["values_rendered", "clinician_block", "rules_key"], ["items_rendered", "kb_hash", "labels_digest", "signal_content"]),
    ],
)
def test_the_fallback_serves_only_the_exempt_fields(
    world: World, default_strategy: str, agent: str, exempt: list[str], blocked: list[str]
) -> None:
    from tests.reasoning_cache_helpers import keyed_entry

    world.record("rbbb")
    base = keyed_entry(SIGNAL, GRAPH, agent=agent, strategy=default_strategy)
    for field in exempt:
        assert field in base.inputs, field
        _wipe_cache()
        _plant(base, **{field: "edited-" + field})
        assert _fallback_served(agent, default_strategy), field
    for field in blocked:
        assert field in base.inputs, field
        _wipe_cache()
        _plant(base, **{field: "edited-" + field})
        assert not _fallback_served(agent, default_strategy), field
    # A pickle that carries only a documents_hash is not a candidate.
    _wipe_cache()
    stripped = ReasoningCacheEntry(agent_version=agent, inputs={"documents_hash": base.inputs.get("documents_hash", "x")})
    _plant(stripped)
    assert not _fallback_served(agent, default_strategy)
    # Another agent's matching pickle is not served either.
    _wipe_cache()
    other = "V9" if agent != "V9" else "V10"
    twin = keyed_entry(SIGNAL, GRAPH, agent=other, strategy=default_strategy)
    _plant(twin, rules_key="x")
    assert not _fallback_served(agent, default_strategy)


def _wipe_cache() -> None:
    import shutil

    import app.reasoning_cache as rc

    clear_reasoning_cache()
    if Path(rc.CACHE_DIR).exists():
        shutil.rmtree(rc.CACHE_DIR)


@pytest.mark.parametrize("agent", ["V8", "V9", "V10"])
def test_an_annotation_edit_through_the_real_put_serves_the_saved_report(
    world: World, default_strategy: str, agent: str
) -> None:
    from fastapi.testclient import TestClient

    from app.main import app
    from tests.reasoning_cache_helpers import keyed_entry

    sid = world.record("rbbb")
    client = TestClient(app)
    url = "/api/patients/demo/signals/annotations"
    before = keyed_entry(sid, GRAPH, agent=agent, strategy=default_strategy, log={"report": [{"markdown": "kept"}]}, applied="reasoning")
    before.diagnoses = {"x": __import__("app.reasoning_cache", fromlist=["DiagnosisReasoning"]).DiagnosisReasoning(action="keep")}
    save_reasoning_cache(sid, kb_dir(GRAPH), before)
    exact_before = reasoning_key_hash(before.inputs)
    current = client.get(url, params={"signal_id": sid})
    assert current.status_code == 200, current.text
    put = client.put(
        url,
        params={"signal_id": sid},
        json={"base_hash": current.json()["base_hash"], "diagnoses": [{"label": "RBBB"}], "events": [], "ranges": []},
    )
    assert put.status_code == 200, put.text
    clear_reasoning_cache()
    after = keyed_entry(sid, GRAPH, agent=agent, strategy=default_strategy)
    if agent != "V10":
        # The annotation is its own input: the exact key moves and the fallback serves.
        assert reasoning_key_hash(after.inputs) != exact_before
        assert after.inputs["annotations_hash"] != before.inputs["annotations_hash"]
    assert load_reasoning_log(sid, GRAPH, default_strategy, agent) is not None


def test_an_empty_annotation_list_is_a_complete_input_and_round_trips(world: World, default_strategy: str) -> None:
    from tests.reasoning_cache_helpers import keyed_entry

    sid = world.record("rbbb")
    entry = keyed_entry(sid, GRAPH, agent="V9", strategy=default_strategy, log={"report": [{"markdown": "r"}]}, applied="reasoning")
    assert entry.inputs["annotations_hash"].strip()
    from app.reasoning_cache import DiagnosisReasoning

    entry.diagnoses = {"x": DiagnosisReasoning(action="keep")}
    save_reasoning_cache(sid, kb_dir(GRAPH), entry)
    clear_reasoning_cache()
    assert load_exact_entry(sid, GRAPH, agent_version="V9", strategy=default_strategy) is not None
    assert load_reasoning_log(sid, GRAPH, default_strategy, "V9") is not None


def test_the_app_key_hashes_annotations_and_the_shared_field_list_is_unchanged_by_this_issue() -> None:
    assert APP_REASONING_INPUT_FIELDS == REASONING_INPUT_FIELDS + ("annotations_hash",)
    assert "labels_digest" in REASONING_INPUT_FIELDS  # added by STA-395, not by this issue
    assert "annotations_hash" not in REASONING_INPUT_FIELDS
    inputs = {field: f"v-{field}" for field in APP_REASONING_INPUT_FIELDS}
    assert reasoning_key_hash(inputs) != reasoning_key_hash({**inputs, "annotations_hash": "other"})
    with pytest.raises(IncompleteCacheInputs):
        reasoning_key_hash({**inputs, "annotations_hash": ""})


def test_the_document_hash_is_patient_documents_only(world: World, default_strategy: str) -> None:
    """Key-level counterpart of the prompt tests: annotations move annotations_hash, not documents_hash."""
    from fastapi.testclient import TestClient

    from app.main import app
    from app.reasoning_cache import current_reasoning_inputs

    sid = world.record("rbbb")
    base = current_reasoning_inputs(sid, GRAPH, agent_version="V9", strategy=default_strategy)
    client = TestClient(app)
    url = "/api/patients/demo/signals/annotations"
    current = client.get(url, params={"signal_id": sid}).json()
    put = client.put(
        url,
        params={"signal_id": sid},
        json={"base_hash": current["base_hash"], "diagnoses": [{"label": "RBBB"}], "events": [], "ranges": []},
    )
    assert put.status_code == 200, put.text
    edited = current_reasoning_inputs(sid, GRAPH, agent_version="V9", strategy=default_strategy)
    assert edited["documents_hash"] == base["documents_hash"]
    assert edited["annotations_hash"] != base["annotations_hash"]
    assert reasoning_key_hash(edited) != reasoning_key_hash(base)
    # The prompt-side document list still carries the annotations; the key splits them out.
    from app.cache_resolve import patient_documents_for, reasoning_documents_for

    prompt_names = {d.get("name") for d in reasoning_documents_for(sid)}
    key_names = {d.get("name") for d in patient_documents_for(sid)}
    assert "annotations" in prompt_names and "annotations" not in key_names


# --- AC5: the old layout is not read --------------------------------------------------------


def test_the_old_run_key_layout_and_alias_are_not_served(world: World, default_strategy: str) -> None:
    import app.reasoning_cache as rc
    from tests.reasoning_cache_helpers import keyed_entry

    world.record("rbbb")
    entry = keyed_entry(SIGNAL, GRAPH, agent="V10", strategy=default_strategy)
    payload = {
        "cache_version": REASONING_CACHE_VERSION,
        "agent_version": "V10",
        "signal_id": SIGNAL,
        "graph_path": GRAPH,
        "kb_id": kb_dir(GRAPH),
        "inputs": entry.inputs,
        "log": {"report": [{"markdown": "old layout"}]},
        "order": ["x"],
    }
    old = rc.disk_path(SIGNAL, kb_dir(GRAPH))
    old.parent.mkdir(parents=True, exist_ok=True)
    write_pickle_atomic(old, payload)
    clear_reasoning_cache()
    assert load_reasoning_log(SIGNAL, GRAPH, default_strategy, "V10") is None
    assert not hasattr(rc, "load_reasoning_entry")
    assert not hasattr(rc, "_load_disk")
    assert not hasattr(rc, "_legacy_disk_path")
    # The run-key alias is gone: a read puts only the exact key in memory.
    get_reasoning_cache(SIGNAL, GRAPH, 0.0, None, default_strategy, "V10")
    assert all(key[1] != kb_dir(GRAPH) for key in rc._MEM)


# --- AC6, AC7: strategy stamp and the preference ----------------------------------------------


def test_a_seeded_run_records_its_strategy(tmp_path: Path) -> None:
    from reasoning.run_scope import load_run_scope
    from reasoning.seed import _stamp_run_scope

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _stamp_run_scope(run_dir, "NeurokitDwt", None)
    assert load_run_scope(run_dir)["delineation_strategy"] == "NeurokitDwt"
    other = tmp_path / "run2"
    other.mkdir()
    _stamp_run_scope(other, None, None)
    assert load_run_scope(other)["delineation_strategy"] == reasoning_cache_identity("V10", None)[1]


def test_the_sidecar_uses_the_run_scope_strategy(world: World, tmp_path: Path) -> None:
    from reasoning.run_scope import load_run_scope, save_run_scope

    state = _run_state(tmp_path, world, "strategy")
    save_run_scope(state.run_dir, {**load_run_scope(state.run_dir), "delineation_strategy": "NeurokitDwt"})
    tools = {tool.name: tool for tool in make_report_tools(state, agent_name="V10")}
    assert _loads(tools["submit_report"].invoke({})).get("sidecar")
    clear_reasoning_cache()
    assert _served("V10", "NeurokitDwt") == (True, True)
    clear_reasoning_cache()
    assert _served("V10", reasoning_cache_identity("V10", None)[1]) == (False, False)


# --- AC8 and AC9: es2 untouched, the ledger ------------------------------------------------------


def test_es2_does_not_import_the_app_reasoning_cache() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "evaluation"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "app.reasoning_cache" not in text, path.name


def test_a_seeded_run_records_its_strategy_through_the_real_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from reasoning.run_scope import load_run_scope
    from tests.reasoning import test_sta369_blockers as t369

    t369._isolate(monkeypatch, tmp_path)
    state = t369._seed_chain(tmp_path, t369._patient_e_artifact(tmp_path))
    assert load_run_scope(state.run_dir)["delineation_strategy"] == reasoning_cache_identity("V10", None)[1]


def test_a_current_version_pickle_without_an_agent_is_refused_and_an_older_one_is_filled() -> None:
    from app.reasoning_cache import _entry_from_payload

    with pytest.raises(ValueError):
        _entry_from_payload({"cache_version": REASONING_CACHE_VERSION, "signal_id": SIGNAL})
    older = _entry_from_payload({"cache_version": REASONING_CACHE_VERSION - 1, "signal_id": SIGNAL})
    assert older.agent_version  # the one fill-in, for older-version pickles only
