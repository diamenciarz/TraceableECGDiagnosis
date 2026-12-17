"""Builtin context-tabs LLM wiring. No real provider calls."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.case_session import CaseSession, clear_case_sessions, start_case_session
from app.context_tabs_cache import clear_memory, load_into_memory
from ecgpipeline.llm_settings import ModelUnreachable
from reasoning.context_tabs import _llm_for_builtin, builtin_context_tabs_fn


def _meta(_session: CaseSession) -> dict:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def test_missing_openrouter_key_is_model_unreachable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("ecgpipeline.llm_settings.openrouter_key", lambda: "")
    with pytest.raises(ModelUnreachable) as exc:
        _llm_for_builtin()
    assert exc.value.cause == "bad_key"


@pytest.fixture(autouse=True)
def _reset_sessions():
    clear_case_sessions()
    clear_memory()
    yield
    clear_case_sessions()
    clear_memory()


def test_unset_key_does_not_cache_tabs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("ecgpipeline.llm_settings.openrouter_key", lambda: "")
    cache_root = tmp_path / "ctx-cache"
    clear_memory()
    session = start_case_session(
        patient_id="p1",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        evaluate_fn=lambda _s: {"candidates": []},
        assign_fn=lambda _s: {"assignments": []},
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 200}]),
        context_tabs_fn=builtin_context_tabs_fn,
        context_cache_root=cache_root,
        patient_records={"labs": [], "meds": [], "visits": []},
        synchronous=True,
    )
    assert session.model_unreachable is True
    assert session.public_state()["model_unreachable"] is True
    assert session.stages["context"]["state"] == "error"
    assert "API key" in str(session.stages["context"]["detail"].get("error") or "")
    store = load_into_memory("p1", cache_root)
    assert not (store.get("entries") or {})
