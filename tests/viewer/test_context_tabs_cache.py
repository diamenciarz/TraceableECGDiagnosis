"""Context-tabs cache: finished marker vs poisoned legacy empty entries. No LLM."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.cache_keys import context_tabs_key
from app.context_tabs_cache import (
    SCHEMA_VERSION,
    STATUS_OK,
    _move_schema1_aside,
    clear_for_kb,
    clear_memory,
    lookup_tabs,
    store_tabs,
)
from symptom_detection.rule_cache import safe_component


def _inputs(**overrides: str) -> dict[str, str]:
    base = {
        "kind": "patient_context",
        "kb_hash": "kb1:" + ("ab" * 8),
        "model_id": "m",
        "prompt_version": "V8",
        "records_hash": "-",
        "signal_content": "-",
        "mapped_context_hash": "-",
        "candidates": "-",
    }
    base.update(overrides)
    return base


@pytest.fixture(autouse=True)
def _reset_memory():
    clear_memory()
    yield
    clear_memory()


def _plant(root: Path, patient_id: str, cache_key: str, *, tabs: list, status: str | None = None) -> None:
    path = root / f"{safe_component(patient_id)}.json"
    payload = {"schema_version": SCHEMA_VERSION, "entries": {}}
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    row: dict = {"kind": "patient_context", "tabs": tabs}
    if status is not None:
        row["status"] = status
    payload.setdefault("entries", {})[cache_key] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    clear_memory()


def test_legacy_empty_tabs_are_a_miss(tmp_path: Path):
    _plant(tmp_path, "p1", "k-empty", tabs=[])
    assert lookup_tabs("p1", "k-empty", tmp_path) is None


def test_legacy_nonempty_tabs_are_a_hit(tmp_path: Path):
    _plant(tmp_path, "p1", "k-tab", tabs=[{"id": "pat", "title": "Patient"}])
    cached = lookup_tabs("p1", "k-tab", tmp_path)
    assert cached is not None
    assert cached[0]["id"] == "pat"


def test_new_ok_empty_tabs_are_a_hit(tmp_path: Path):
    inputs = _inputs()
    store_tabs("p1", inputs, "patient_context", [], tmp_path)
    key = context_tabs_key(inputs)
    cached = lookup_tabs("p1", key, tmp_path)
    assert cached == []
    store = json.loads((tmp_path / "p1.json").read_text(encoding="utf-8"))
    assert store["schema_version"] == 2
    assert store["entries"][key]["status"] == STATUS_OK
    assert store["entries"][key]["inputs"] == inputs


def test_schema1_file_is_a_miss_and_moves_aside(tmp_path: Path):
    import hashlib

    path = tmp_path / "p1.json"
    body = json.dumps({"schema_version": 1, "entries": {"old": {"kind": "patient_context", "tabs": [{"id": "t"}]}}})
    path.write_text(body, encoding="utf-8")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    assert lookup_tabs("p1", "old", tmp_path) is None
    assert not path.is_file()
    backup = tmp_path / "p1.json.schema1"
    assert backup.is_file()
    assert hashlib.sha256(backup.read_bytes()).hexdigest() == before


def test_two_schema1_generations_keep_both_bytes(tmp_path: Path):
    import hashlib

    first = tmp_path / "p1.json.schema1"
    first.write_text('{"schema_version": 1, "entries": {"a": 1}}', encoding="utf-8")
    first_sha = hashlib.sha256(first.read_bytes()).hexdigest()
    live = tmp_path / "p1.json"
    live.write_text('{"schema_version": 1, "entries": {"b": 2}}', encoding="utf-8")
    live_sha = hashlib.sha256(live.read_bytes()).hexdigest()
    moved = _move_schema1_aside(live)
    assert moved == tmp_path / "p1.json.schema1.1"
    assert hashlib.sha256(first.read_bytes()).hexdigest() == first_sha
    assert hashlib.sha256(moved.read_bytes()).hexdigest() == live_sha
    live.write_text('{"schema_version": 1, "entries": {"c": 3}}', encoding="utf-8")
    third = _move_schema1_aside(live)
    assert third == tmp_path / "p1.json.schema1.2"


def test_placeholder_steps_to_the_next_backup_name(tmp_path: Path):
    live = tmp_path / "p1.json"
    live.write_text('{"schema_version": 1, "entries": {}}', encoding="utf-8")
    (tmp_path / "p1.json.schema1").write_text("kept", encoding="utf-8")
    (tmp_path / "p1.json.schema1.1").write_bytes(b"")
    moved = _move_schema1_aside(live)
    assert moved == tmp_path / "p1.json.schema1.2"
    assert (tmp_path / "p1.json.schema1").read_text(encoding="utf-8") == "kept"


def test_cache_inputs_match_the_field_event_set() -> None:
    from app.context_tabs_cache import CACHE_INPUTS

    assert CACHE_INPUTS == frozenset({
        "signal_context",
        "kb_hash",
        "signal_content",
        "patient_id",
        "signal_id",
    })


_DEMO_E = Path(__file__).resolve().parents[2] / "data" / "demo" / "E"
_DEMO_SIGNAL = "uploaded:Demo_patient_E/ecg_2026-11-02_1144"
_DEMO_GRAPH = "run_20261028_175641_sex_enum/Graph.graphml"
_LUNA = "openai/gpt-6-luna"
_DEMO_ASSIGNMENT_NAME = "ck1_d992d329b5ec1cf4.json"


def _committed_assignment_path() -> Path:
    return _DEMO_E / "generated" / "patient_assignment_cache" / _DEMO_ASSIGNMENT_NAME


def _serve_committed_assignment(session: object) -> dict[str, object]:
    del session
    payload = json.loads(_committed_assignment_path().read_text(encoding="utf-8"))
    rows = payload.get("assignments")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("committed demo E assignment has no rows")
    return {
        "assignments": rows,
        "mapping_complete": True,
        "status": str(payload.get("status") or "ok"),
    }


def _start_demo_e_case(
    *,
    context_tabs_fn,
    context_cache_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    graph_root: Path,
    assignment_cache: Path,
    assign_fn=None,
):
    """``start_case_session(..., synchronous=True)`` with the committed mapping."""
    import app.patient_assignment_cache as assignment
    import app.patients as patients
    from app.case_session import start_case_session
    from app.config import settings

    saved_cache = assignment.CACHE_DIR
    saved_signal = settings.signal_root
    saved_uploaded = settings.uploaded_signal_root
    saved_save = patients._save
    assignment.CACHE_DIR = Path(assignment_cache)
    settings.signal_root = Path(signal_root)
    settings.uploaded_signal_root = Path(uploaded_root)
    patients._save = lambda *_args, **_kwargs: None
    try:
        return start_case_session(
            patient_id="Demo_patient_E",
            signal_id=_DEMO_SIGNAL,
            graph_path=_DEMO_GRAPH,
            graph_root=Path(graph_root),
            signal_root=Path(signal_root),
            uploaded_root=Path(uploaded_root),
            assign_fn=_serve_committed_assignment if assign_fn is None else assign_fn,
            context_tabs_fn=context_tabs_fn,
            context_cache_root=Path(context_cache_root),
            synchronous=True,
        )
    finally:
        assignment.CACHE_DIR = saved_cache
        settings.signal_root = saved_signal
        settings.uploaded_signal_root = saved_uploaded
        patients._save = saved_save


def _stand_in_demo_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Copy demo inputs into tmp and point every bound cache root there.

    A module-level ``from ecgpipeline.paths import GENERATED_ROOT`` keeps the
    real path if only ``ecgpipeline.paths`` is patched, so each bound name is
    patched too. Nothing here writes ``data/demo`` or ``data/generated``.
    """
    import shutil

    import app.context_tabs_cache as context_tabs_cache
    import app.patient_assignment_cache as assignment
    import mapping.paths as mapping_paths
    import reasoning.paths as reasoning_paths
    import symptom_detection.delineation_cache as symptom_delineation
    import symptom_detection.rule_cache as rule_cache
    from ecgpipeline import paths

    tmp_path.mkdir(parents=True, exist_ok=True)
    stand = tmp_path / "stand_in_real_generated"
    stand.mkdir()
    uploaded = tmp_path / "uploaded"
    shutil.copytree(_DEMO_E / "uploaded", uploaded)
    assignment_cache = tmp_path / "patient_assignment_cache"
    shutil.copytree(_DEMO_E / "generated" / "patient_assignment_cache", assignment_cache)
    context = tmp_path / "context_tabs_cache"
    context.mkdir()
    monkeypatch.setattr(paths, "GENERATED_ROOT", stand)
    monkeypatch.setattr(reasoning_paths, "GENERATED_ROOT", stand)
    monkeypatch.setattr(mapping_paths, "GENERATED_ROOT", stand)
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", stand / "mapping_reviews")
    cache_dir = stand / "delineation_cache"
    monkeypatch.setattr(symptom_delineation, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(rule_cache, "CACHE_DIR", stand / "rule_cache")
    monkeypatch.setattr(context_tabs_cache, "CACHE_DIR", context)
    monkeypatch.setattr(assignment, "CACHE_DIR", assignment_cache)
    from app.signal_sources import source_for
    import symptom_detection.delineation_cache as delineation_cache
    import symptom_detection.rule_cache as rule_cache
    import symptom_detection.signal_eval as signal_eval

    monkeypatch.setattr(signal_eval, "_SOURCE_FOR", source_for)
    monkeypatch.setattr(delineation_cache, "_SOURCE_FOR", source_for)
    monkeypatch.setattr(rule_cache, "_SOURCE_FOR", source_for)
    return uploaded, assignment_cache, context


def _demo_graph_root() -> Path:
    from app.kb_identity import kb_hash_for_graph

    graph_root = Path(__file__).resolve().parents[2] / "data" / "graph_building" / "runs"
    graph_file = graph_root / _DEMO_GRAPH
    if not graph_file.is_file():
        from ecgpipeline.make_sex_enum_kb import make_sex_enum_kb

        make_sex_enum_kb(check_git=False)
    assert kb_hash_for_graph(graph_file) == "kb1:68531e4f7f391e9a"
    return graph_root


def _demo_e_inputs_today(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, str]]:
    """Inputs a real ``start(synchronous=True)`` computes for demo E. No model call."""
    from ecgpipeline.llm_resilience import ResilientChatOpenAI
    from ecgpipeline.llm_settings import override_use_case_models

    for name in ("API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    uploaded, assignment_cache, context = _stand_in_demo_roots(tmp_path, monkeypatch)
    calls = {"n": 0}

    def _generate(self, *args, **kwargs):  # noqa: ANN001
        del self, args, kwargs
        calls["n"] += 1
        raise AssertionError("transport")

    monkeypatch.setattr(ResilientChatOpenAI, "_generate", _generate)
    from app.config import settings

    settings.signal_root = uploaded
    settings.uploaded_signal_root = uploaded
    with override_use_case_models({"diagnosis_reasoning": _LUNA}):
        session = _start_demo_e_case(
            context_tabs_fn=lambda *_a, **_k: {"tabs": [], "status": "ok"},
            context_cache_root=context,
            signal_root=uploaded,
            uploaded_root=uploaded,
            graph_root=_demo_graph_root(),
            assignment_cache=assignment_cache,
        )
    assert calls["n"] == 0
    assert session.patient_values
    built = {
        kind: session._context_tabs_inputs(kind, _LUNA)
        for kind in ("patient_context", "signal_context")
    }
    session.stop()
    return built


def test_demo_e_inputs_are_computed_without_a_transport_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _demo_e_inputs_today(tmp_path, monkeypatch)
    assert set(built) == {"patient_context", "signal_context"}
    for inputs in built.values():
        assert inputs["model_id"] == _LUNA
        assert inputs["kb_hash"]


def test_demo_e_start_key_matches_a_second_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A demo-E start and a second start look up the same key. $0, key unset.

    Both sides are ``start(synchronous=True)`` with mapping served from the
    committed assignment. ``_generate`` is scripted so a built client cannot
    leave the process. ``chat_openai`` refuses first when ``API_KEY`` is unset.
    """
    from app.cache_keys import context_tabs_key
    from app.case_session import start_case_session
    from app.config import settings
    from ecgpipeline.llm_resilience import ResilientChatOpenAI
    from ecgpipeline.llm_settings import override_use_case_models

    for name in ("API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    uploaded, assignment_cache, context = _stand_in_demo_roots(tmp_path, monkeypatch)
    calls = {"n": 0}

    def _generate(self, *args, **kwargs):  # noqa: ANN001
        del self, args, kwargs
        calls["n"] += 1
        raise RuntimeError("transport")

    monkeypatch.setattr(ResilientChatOpenAI, "_generate", _generate)
    settings.signal_root = uploaded
    settings.uploaded_signal_root = uploaded
    graph_root = _demo_graph_root()
    with override_use_case_models({"diagnosis_reasoning": _LUNA}):
        commanded = _start_demo_e_case(
            context_tabs_fn=lambda *_a, **_k: {"tabs": [], "status": "ok"},
            context_cache_root=context,
            signal_root=uploaded,
            uploaded_root=uploaded,
            graph_root=graph_root,
            assignment_cache=assignment_cache,
        )
        command_keys = {
            kind: context_tabs_key(commanded._context_tabs_inputs(kind, _LUNA))
            for kind in ("patient_context", "signal_context")
        }
        written = json.loads((context / "Demo_patient_E.json").read_text(encoding="utf-8"))
        assert set(written["entries"]) == set(command_keys.values())
        commanded.stop()
        settings.signal_root = uploaded
        settings.uploaded_signal_root = uploaded
        started = start_case_session(
            patient_id="Demo_patient_E",
            signal_id=_DEMO_SIGNAL,
            graph_path=_DEMO_GRAPH,
            graph_root=graph_root,
            signal_root=uploaded,
            uploaded_root=uploaded,
            assign_fn=_serve_committed_assignment,
            context_tabs_fn=lambda *_a, **_k: {"tabs": [], "status": "ok"},
            context_cache_root=context / "lookup",
            synchronous=True,
        )
        lookup_keys = {
            kind: context_tabs_key(started._context_tabs_inputs(kind, _LUNA))
            for kind in ("patient_context", "signal_context")
        }
        started.stop()
    assert calls["n"] == 0
    assert command_keys == lookup_keys
    assert command_keys["patient_context"] != command_keys["signal_context"]
    print("DEMO_E_PATIENT_KEY", command_keys["patient_context"])
    print("DEMO_E_SIGNAL_KEY", command_keys["signal_context"])
    captured = capsys.readouterr()
    assert "DEMO_E_PATIENT_KEY" in captured.out
    assert "sk-" not in captured.out


def test_demo_patient_e_schema1_cache_file_is_a_clean_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Committed schema-1 ``Demo_patient_E.json`` must miss, not hit or crash."""
    import shutil

    from app.context_tabs_cache import lookup_tabs
    from ecgpipeline.llm_resilience import ResilientChatOpenAI
    from ecgpipeline.llm_settings import override_use_case_models

    source = _DEMO_E / "generated" / "context_tabs_cache" / "Demo_patient_E.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    assert payload.get("schema_version") == 1

    for name in ("API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    uploaded, assignment_cache, context = _stand_in_demo_roots(tmp_path, monkeypatch)
    shutil.copy2(source, context / "Demo_patient_E.json")
    calls = {"transport": 0, "fn": 0}

    def _generate(self, *args, **kwargs):  # noqa: ANN001
        del self, args, kwargs
        calls["transport"] += 1
        raise AssertionError("transport")

    monkeypatch.setattr(ResilientChatOpenAI, "_generate", _generate)

    def _fake_tabs(_session, request):
        calls["fn"] += 1
        kind = str(request.get("kind") or "")
        return {
            "tabs": [{"id": f"miss-{kind}", "title": "miss", "blocks": []}],
            "status": "ok",
        }

    lookups: list[tuple[str, str]] = []
    real_lookup = lookup_tabs

    def _spy_lookup(patient_id: str, cache_key: str, root: Path | None = None):
        lookups.append((patient_id, cache_key))
        return real_lookup(patient_id, cache_key, root)

    monkeypatch.setattr("app.context_tabs_cache.lookup_tabs", _spy_lookup)

    with override_use_case_models({"diagnosis_reasoning": _LUNA}):
        session = _start_demo_e_case(
            context_tabs_fn=_fake_tabs,
            context_cache_root=context,
            signal_root=uploaded,
            uploaded_root=uploaded,
            graph_root=_demo_graph_root(),
            assignment_cache=assignment_cache,
        )
        try:
            assert session._context_kinds_done == {"patient_context", "signal_context"}
        finally:
            session.stop()
    assert calls["transport"] == 0
    assert calls["fn"] == 2
    assert any(context.glob("Demo_patient_E.json.schema1*"))
    ck1_lookups = [key for _, key in lookups if str(key).startswith("ck1:")]
    assert len(ck1_lookups) == 2
    assert len(ck1_lookups) == len(set(ck1_lookups))
    monkeypatch.setattr("app.context_tabs_cache.lookup_tabs", real_lookup)
    assert lookup_tabs("Demo_patient_E", "ck1:" + ("00" * 8), context) is None


def _plant_schema1_backups(tmp_path: Path) -> None:
    (tmp_path / "p1.json.schema1").write_text("one", encoding="utf-8")
    (tmp_path / "p1.json.schema1.1").write_text("two", encoding="utf-8")


def _plant_schema1_backups_and_entry(tmp_path: Path) -> str:
    """Schema-2 file with one complete entry (for kb clear)."""
    _plant_schema1_backups(tmp_path)
    kb = "kb1:" + "cd" * 8
    (tmp_path / "p1.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "entries": {
                    "k": {
                        "kind": "patient_context",
                        "kb_hash": kb,
                        "tabs": [{"id": "t"}],
                        "status": "ok",
                        "inputs": _inputs(kb_hash=kb),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return kb


def test_clear_legacy_context_tabs_leaves_schema1_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.cache_cli import _clear_legacy_context_tabs
    from app import context_tabs_cache

    monkeypatch.setattr(context_tabs_cache, "CACHE_DIR", tmp_path)
    _plant_schema1_backups(tmp_path)
    token = "legacy-k"
    live = tmp_path / "p1.json"
    live.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "entries": {
                    token: {
                        "kind": "patient_context",
                        "kb_hash": "kb1:" + "ab" * 8,
                        "tabs": [{"id": "t"}],
                        "inputs": {"kind": "patient_context", "kb_hash": "kb1:" + "ab" * 8},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    removed = _clear_legacy_context_tabs(0)
    assert removed == [f"{live}#{token}"]
    assert not live.is_file()
    assert (tmp_path / "p1.json.schema1").read_text(encoding="utf-8") == "one"
    assert (tmp_path / "p1.json.schema1.1").read_text(encoding="utf-8") == "two"


def test_clear_for_kb_leaves_schema1_backups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import context_tabs_cache

    monkeypatch.setattr(context_tabs_cache, "CACHE_DIR", tmp_path)
    kb = _plant_schema1_backups_and_entry(tmp_path)
    live = tmp_path / "p1.json"
    assert clear_for_kb(kb_hash=kb) == 1
    assert not live.is_file()
    assert (tmp_path / "p1.json.schema1").read_text(encoding="utf-8") == "one"
    assert (tmp_path / "p1.json.schema1.1").read_text(encoding="utf-8") == "two"
