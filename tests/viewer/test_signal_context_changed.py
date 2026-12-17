"""STA-216: editing signal context deletes dependent caches. No LLM."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from app.cache_inputs import KB_ID, SIGNAL_CONTEXT, registered_caches, signal_context_changed
from app.patients import (
    add_signal_context,
    create_patient,
    update_signal_context_text,
)
from symptom_detection.signal_catalog import CONTEXT_FILENAME, LABEL_FILENAME, SIGNAL_FILENAME


def _recording(root: Path, dataset: str, name: str, context: str) -> None:
    folder = root / dataset / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SIGNAL_FILENAME).write_bytes(b"npy")
    (folder / LABEL_FILENAME).write_text('{"fs": 500, "channels": ["I"], "subject": {}}', encoding="utf-8")
    (folder / CONTEXT_FILENAME).write_text(context, encoding="utf-8", newline="\n")


def _touch(path: Path, payload: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


@pytest.fixture
def cache_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    from app import (
        book_cache,
        context_tabs_cache,
        diagnosis_match_cache,
        patient_assignment_cache,
        reasoning_cache,
    )
    from symptom_detection import delineation_cache, rule_cache
    from reasoning import paths as reasoning_paths

    roots = {
        "assignment": tmp_path / "assignment",
        "rules": tmp_path / "rules",
        "reasoning": tmp_path / "reasoning",
        "runs": tmp_path / "reasoning_runs",
        "tabs": tmp_path / "context_tabs",
        "delineation": tmp_path / "delineation",
        "match": tmp_path / "match",
        "book": tmp_path / "book",
    }
    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", roots["assignment"])
    monkeypatch.setattr(rule_cache, "CACHE_DIR", roots["rules"])
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", roots["reasoning"])
    monkeypatch.setattr(reasoning_paths, "REASONING_RUNS_ROOT", roots["runs"])
    monkeypatch.setattr(context_tabs_cache, "CACHE_DIR", roots["tabs"])
    monkeypatch.setattr(delineation_cache, "CACHE_DIR", roots["delineation"])
    monkeypatch.setattr(diagnosis_match_cache, "CACHE_DIR", roots["match"])
    monkeypatch.setattr(book_cache, "BOOK_VIEWER_CACHE_DIR", roots["book"])
    monkeypatch.setattr(book_cache, "REFERENCES_CACHE_DIR", roots["book"] / "references")
    monkeypatch.setattr(book_cache, "DOCUMENT_DIFF_CACHE_DIR", roots["book"] / "document_diff")
    context_tabs_cache.clear_memory()
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()
    delineation_cache.clear_cache()
    yield roots
    context_tabs_cache.clear_memory()
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()
    delineation_cache.clear_cache()


def _seed_case_caches(patient_id: str, signal_id: str, *, other: bool = False) -> dict[str, Path]:
    from app.book_cache import references_cache_path
    from app.context_tabs_cache import store_tabs
    from symptom_detection.delineation_cache import disk_path as delineation_path
    from app.diagnosis_match_cache import disk_path as match_path
    from app.patient_assignment_cache import disk_path as assignment_path, save_assignment_cache
    from app.reasoning_cache import disk_path as reasoning_path
    from symptom_detection.rule_cache import disk_path as rule_path, run_key_from_graph_path
    from symptom_detection.signal_catalog import decode_signal_id
    from reasoning.paths import reasoning_run_dir

    graph = "kb/Graph.graphml"
    run_key = run_key_from_graph_path(graph)
    save_assignment_cache(
        graph,
        patient_id,
        signal_id,
        [{"node_name": "age", "value": 70, "datatype": "number"}],
    )
    assignment = assignment_path(graph, patient_id, signal_id)
    rule_a = _touch(rule_path(signal_id, run_key, patient_id, "NeurokitDwt"))
    rule_b = _touch(rule_path(signal_id, run_key, patient_id, "NeurokitProminence"))
    reasoning = _touch(reasoning_path(signal_id, run_key))
    kind, dataset, name = decode_signal_id(signal_id)
    run_dir = reasoning_run_dir(run_key, kind, dataset, name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.md").write_text("report", encoding="utf-8")
    from app.cache_keys import build_context_tabs_inputs, context_tabs_key

    def _row(kind: str, recording: str = "") -> dict[str, str]:
        return build_context_tabs_inputs(
            kind=kind,
            kb_hash="kb1:" + "11" * 8,
            model_id="m",
            prompt_version="V8",
            records_hash="-" if kind != "patient_context" else "ck1:rec",
            signal_content="sh1:" + "ab" * 32 if kind != "patient_context" else "-",
            mapped_context_hash="ck1:map" if kind != "patient_context" else "-",
            candidates="dx" if kind != "patient_context" else "-",
        )

    signal_inputs = _row("signal_context")
    patient_inputs = _row("patient_context")
    other_inputs = _row("signal_context")
    other_inputs["candidates"] = "other"
    keys = {
        "signal": context_tabs_key(signal_inputs),
        "patient": context_tabs_key(patient_inputs),
        "other": context_tabs_key(other_inputs),
    }
    store_tabs(
        patient_id,
        signal_inputs,
        "signal_context",
        [{"id": "sig-tab", "title": "Labs"}],
        signal_id=signal_id,
    )
    store_tabs(
        patient_id,
        patient_inputs,
        "patient_context",
        [{"id": "pat-tab", "title": "Notes"}],
    )
    if not other:
        store_tabs(
            patient_id,
            other_inputs,
            "signal_context",
            [{"id": "other-tab", "title": "Other"}],
            signal_id=f"uploaded:{patient_id}/other",
        )
    delineation = _touch(delineation_path(signal_id, "NeurokitDwt"))
    match = _touch(match_path("a.graphml", "b.graphml"), b"{}")
    book = references_cache_path("Source.pdf", "V1")
    _touch(book, b"{}")
    return {
        "assignment": assignment,
        "rule_a": rule_a,
        "rule_b": rule_b,
        "reasoning": reasoning,
        "run_dir": run_dir,
        "delineation": delineation,
        "match": match,
        "book": book,
        "signal_key": keys["signal"],
        "patient_key": keys["patient"],
        "other_key": keys["other"],
    }


def test_registered_caches_declare_inputs():
    import app

    app_dir = Path(app.__file__).resolve().parent
    registered = {cache.name: cache for cache in registered_caches()}
    for cache in registered.values():
        assert cache.inputs, f"{cache.name} declares no inputs"
    for path in sorted(app_dir.glob("*_cache.py")):
        module = importlib.import_module(f"app.{path.stem}")
        inputs = getattr(module, "CACHE_INPUTS", None)
        assert inputs, f"{path.stem} declares no inputs"
        name = getattr(module, "CACHE_NAME", "")
        assert name in registered, f"{path.stem} is not in the cache registry"
        assert registered[name].inputs == frozenset(inputs)
        if SIGNAL_CONTEXT in registered[name].inputs:
            assert registered[name].clear is not None
        if KB_ID in registered[name].inputs and name in {
            "patient_assignment",
            "rule_snapshots",
            "reasoning_results",
            "diagnosis_match",
        }:
            assert registered[name].clear_kb is not None


def test_signal_context_edit_clears_dependents_and_keeps_delineation(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    from app.context_tabs_cache import lookup_tabs
    from app.patient_assignment_cache import load_assignment_cache

    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    patient_id = ward["id"]
    signal_id = f"uploaded:{patient_id}/ecg1"
    _recording(uploaded, patient_id, "ecg1", "age: 62\n")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, patient_id, signal_id)
    files = _seed_case_caches(patient_id, signal_id)
    other = create_patient(builtin, uploaded, "Other")
    other_id = other["id"]
    other_signal = f"uploaded:{other_id}/ecg1"
    _recording(uploaded, other_id, "ecg1", "age: 40\n")
    assign_signal(builtin, uploaded, other_id, other_signal)
    other_files = _seed_case_caches(other_id, other_signal, other=True)

    reasoning_calls: list[object] = []
    monkeypatch.setattr(
        "app.reasoning_service.start_click_time_reasoning_run",
        lambda **kwargs: reasoning_calls.append(kwargs) or {"id": "nope"},
    )
    monkeypatch.setattr(
        "app.case_session.CaseSession.request_run",
        lambda self: reasoning_calls.append("request_run") or self.public_state(),
    )
    mapping_calls: list[object] = []
    monkeypatch.setattr(
        "app.patient_assignment.assign_patient_nodes",
        lambda *args, **kwargs: mapping_calls.append(kwargs) or {"assignments": []},
    )
    dropped_jobs: list[str] = []
    monkeypatch.setattr("symptom_detection.cache_input_versions._DROP_JOB", lambda sid: dropped_jobs.append(str(sid)))

    saved = update_signal_context_text(builtin, uploaded, patient_id, signal_id, "age: 71\n")
    assert saved["text"] == "age: 71\n"

    assert not files["assignment"].is_file()
    assert load_assignment_cache("kb/Graph.graphml", patient_id, signal_id) is None
    assert not files["rule_a"].is_file()
    assert not files["rule_b"].is_file()
    assert not files["reasoning"].is_file()
    assert not files["run_dir"].exists()
    assert lookup_tabs(patient_id, files["signal_key"]) is None
    assert lookup_tabs(patient_id, files["patient_key"]) is not None
    assert lookup_tabs(patient_id, files["other_key"]) is not None
    assert files["delineation"].is_file()
    assert files["match"].is_file()
    assert files["book"].is_file()

    assert other_files["assignment"].is_file()
    assert other_files["rule_a"].is_file()
    assert other_files["reasoning"].is_file()
    assert other_files["run_dir"].is_dir()
    assert other_files["delineation"].is_file()
    assert lookup_tabs(other_id, other_files["signal_key"]) is not None

    assert reasoning_calls == []
    assert mapping_calls == []
    assert dropped_jobs == [signal_id]


def test_saving_unchanged_signal_context_does_not_delete_caches(
    tmp_path: Path,
    cache_roots: dict[str, Path],
):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    patient_id = ward["id"]
    signal_id = f"uploaded:{patient_id}/ecg1"
    _recording(uploaded, patient_id, "ecg1", "age: 62\n")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, patient_id, signal_id)
    files = _seed_case_caches(patient_id, signal_id)

    saved = update_signal_context_text(builtin, uploaded, patient_id, signal_id, "age: 62\n")
    assert saved["text"] == "age: 62\n"
    assert files["assignment"].is_file()
    assert files["rule_a"].is_file()
    assert files["reasoning"].is_file()
    assert files["run_dir"].is_dir()
    assert files["delineation"].is_file()


def test_signal_context_changed_is_the_owner(tmp_path: Path, cache_roots: dict[str, Path]):
    from app.patient_assignment_cache import save_assignment_cache

    patient_id = "ward"
    signal_id = "uploaded:ward/ecg1"
    save_assignment_cache(
        "kb/Graph.graphml",
        patient_id,
        signal_id,
        [{"node_name": "age", "value": 1, "datatype": "number"}],
    )
    deleted = signal_context_changed(patient_id, signal_id)
    assert "patient_assignment" in deleted
    assert "rule_snapshots" in deleted
    assert "reasoning_results" in deleted
    assert "context_tabs" in deleted
    assert "delineation" not in deleted
    cleared = {cache.name for cache in registered_caches() if SIGNAL_CONTEXT in cache.inputs}
    kept = {cache.name for cache in registered_caches() if SIGNAL_CONTEXT not in cache.inputs}
    assert cleared == {"patient_assignment", "rule_snapshots", "reasoning_results", "context_tabs"}
    assert "delineation" in kept
    assert "diagnosis_match" in kept
    assert "book_viewer" in kept


def test_add_signal_context_does_not_start_reasoning(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    patient_id = ward["id"]
    signal_id = f"uploaded:{patient_id}/ecg1"
    _recording(uploaded, patient_id, "ecg1", "age: 62\n")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, patient_id, signal_id)
    calls: list[object] = []
    monkeypatch.setattr(
        "app.reasoning_service.start_click_time_reasoning_run",
        lambda **kwargs: calls.append(kwargs) or {"id": "nope"},
    )
    add_signal_context(builtin, uploaded, patient_id, signal_id, "note.txt", b"age: 80\n")
    assert calls == []
