"""Reasoning LLM clients raise ModelUnreachable like other chat_openai paths.

STA-314: V7 workers use the shared WorkerErrorPolicy (abort, 429 retried in
the client, keep other workers' results). V5/V6 stay on today's flags.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from langchain_openai.chat_models.base import ChatOpenAI

from agent_harness.errors import WorkerErrorPolicy, load_model_unreachable_notice
from app.main import app
from ecgpipeline import llm_settings
from ecgpipeline.llm_settings import CAUSE_NO_INTERNET, ModelUnreachable
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, seed_zero_beat_run
from reasoning.lead_worker import STATUS_ERROR, STATUS_FINISHED, LeadWorker
from reasoning.run_state import discard_reasoning_run_state
from reasoning.turn_loop import load_package_config
from reasoning.workers import run_open_workers
from tests.reasoning.test_reasoning_workers import RHYTHM_ID, _seed_linked

client = TestClient(app)


def _settings_file(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(llm_settings, "PREFERENCES_PATH", path)
    monkeypatch.setenv("API_KEY", "sk-test")
    llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-test",
            "models": {"diagnosis_reasoning": "openai/gpt-test"},
        },
        path,
    )


class _APIConnectionError(ConnectionError):
    pass


def _model_unreachable_http_body(exc: llm_settings.ModelUnreachable) -> dict:
    notice = exc.notice()
    return {
        "status": "model_unreachable",
        "detail": notice["message"],
        **notice,
    }


def _assert_api_notice_shape(body: dict) -> None:
    assert body["status"] == "model_unreachable"
    assert body["detail"] == body["message"]
    assert isinstance(body["cause"], str) and body["cause"]
    assert isinstance(body["user_fixable"], bool)
    assert isinstance(body["wait"], bool)


@pytest.fixture
def patch_connection_generate(monkeypatch: pytest.MonkeyPatch):
    def fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise _APIConnectionError("getaddrinfo failed")

    monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)
    monkeypatch.setattr("ecgpipeline.llm_resilience.time.sleep", lambda _delay: None)


def test_llm_for_run_raises_model_unreachable_with_cause(
    tmp_path, monkeypatch: pytest.MonkeyPatch, patch_connection_generate
):
    from app import reasoning_service

    _settings_file(tmp_path, monkeypatch)
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", None)

    llm, model_name = reasoning_service._llm_for_run()
    assert model_name == "openai/gpt-test"

    with pytest.raises(llm_settings.ModelUnreachable) as exc_info:
        llm._generate([HumanMessage(content="ping")])

    assert exc_info.value.cause == llm_settings.CAUSE_NO_INTERNET
    body = _model_unreachable_http_body(exc_info.value)
    _assert_api_notice_shape(body)


def test_chat_openai_raises_model_unreachable_with_cause(
    tmp_path, monkeypatch: pytest.MonkeyPatch, patch_connection_generate
):
    _settings_file(tmp_path, monkeypatch)

    llm = llm_settings.chat_openai("diagnosis_reasoning")
    with pytest.raises(llm_settings.ModelUnreachable) as exc_info:
        llm._generate([HumanMessage(content="ping")])

    assert exc_info.value.cause == llm_settings.CAUSE_NO_INTERNET
    _assert_api_notice_shape(_model_unreachable_http_body(exc_info.value))


def test_assign_patient_api_returns_same_model_unreachable_shape(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
):
    from app.patient_assignment import assign_patient_nodes

    _settings_file(tmp_path, monkeypatch)

    def boom(*_args, **_kwargs):
        raise llm_settings.ModelUnreachable(cause=llm_settings.CAUSE_NO_INTERNET)

    monkeypatch.setattr("app.routes.diagnosis.assign_patient_nodes", boom)

    response = client.post(
        "/api/diagnosis/assign-patient",
        json={"graph_path": "demo.graphml", "patient_id": "p1", "signal_id": "uploaded:p1/ecg"},
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    _assert_api_notice_shape(response.json())


class _RateLimit(Exception):
    def __init__(self, retry_after: str | None = "1"):
        super().__init__("rate limited")
        self.status_code = 429
        headers = {"Retry-After": retry_after} if retry_after else {}
        self.response = type("Resp", (), {"headers": headers, "status_code": 429})()


def _package_config(name: str, **overrides) -> dict:
    cfg = load_package_config(name)
    cfg.update(overrides)
    return cfg


def _v8_config(**overrides) -> dict:
    return _package_config("V8", **overrides)


def test_v7_worker_model_unreachable_aborts_with_lead_notice(tmp_path: Path) -> None:
    state, graph = _seed_linked(tmp_path / "v7-unreach")
    try:
        def factory(_diagnosis: str):
            raise ModelUnreachable(cause=CAUSE_NO_INTERNET)

        with pytest.raises(ModelUnreachable):
            run_open_workers(
                state,
                llm=factory,
                graph=graph,
                recording_id="uploaded:demo/workers",
                graph_label="graph",
                slot_range="all",
                agent_name="V8",
                config=_v8_config(),
            )
        notice = load_model_unreachable_notice(state.run_dir)
        assert notice is not None
        _assert_api_notice_shape(notice)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v7_worker_429_then_success_is_retried_in_the_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ecgpipeline.llm_resilience import ResilientChatOpenAI

    state, _fixture = seed_zero_beat_run(tmp_path / "v7-429")
    try:
        calls = {"n": 0}
        sleeps: list[float] = []
        slowed: list[float] = []
        scripted = ScriptedChatModel(
            responses=[
                ai_tool_call("finish", {"note": "ok"}, call_id="fin-a"),
                ai_stop("done"),
            ]
        )

        def fake(self, messages, stop=None, run_manager=None, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _RateLimit(retry_after="4")
            return scripted._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        monkeypatch.setattr(ChatOpenAI, "_generate", fake)
        policy = WorkerErrorPolicy.from_config(
            _v8_config(), sleep=sleeps.append, on_slow_down=slowed.append
        )
        assert policy is not None
        llm = policy.bind(ResilientChatOpenAI(model="test-model", api_key="local", max_retries=0))

        from tests.reasoning.test_v6_sta260_264 import _fake_kind

        starts = {"n": 0}
        worker = LeadWorker(
            state,
            _fake_kind(),
            llm,
            agent_name="V8",
            config=_v8_config(),
        )
        original_run = worker._run

        def _counted_run(*args, **kwargs):
            starts["n"] += 1
            return original_run(*args, **kwargs)

        worker._run = _counted_run  # type: ignore[method-assign]
        result = worker.start("item-a")
        assert result.status == STATUS_FINISHED
        assert starts["n"] == 1
        assert calls["n"] == 3
        assert sleeps == [4.0]
        assert slowed == [4.0]
        assert load_model_unreachable_notice(state.run_dir) is None
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v7_worker_exhausted_429_is_one_worker_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ecgpipeline.llm_resilience import ResilientChatOpenAI

    state, _fixture = seed_zero_beat_run(tmp_path / "v7-429-exhausted")
    try:
        calls = {"n": 0}

        def fake(self, messages, stop=None, run_manager=None, **kwargs):
            calls["n"] += 1
            raise _RateLimit()

        monkeypatch.setattr(ChatOpenAI, "_generate", fake)
        policy = WorkerErrorPolicy.from_config(
            _v8_config(), attempts=2, sleep=lambda _delay: None
        )
        assert policy is not None
        llm = policy.bind(ResilientChatOpenAI(model="test-model", api_key="local", max_retries=0))

        from tests.reasoning.test_v6_sta260_264 import _fake_kind

        starts = {"n": 0}
        worker = LeadWorker(
            state,
            _fake_kind(),
            llm,
            agent_name="V8",
            config=_v8_config(),
        )
        original_run = worker._run

        def _counted_run(*args, **kwargs):
            starts["n"] += 1
            return original_run(*args, **kwargs)

        worker._run = _counted_run  # type: ignore[method-assign]
        result = worker.start("item-a")
        assert result.status == STATUS_ERROR
        assert starts["n"] == 1
        assert calls["n"] == 2
        assert load_model_unreachable_notice(state.run_dir) is None
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v7_plain_exception_in_one_worker_keeps_the_other(tmp_path: Path) -> None:
    state, graph = _seed_linked(tmp_path / "v7-runtime")
    try:
        class BoomModel(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                raise RuntimeError("worker boom")

        def factory(diagnosis: str):
            if diagnosis == RHYTHM_ID:
                return BoomModel(responses=[])
            return ScriptedChatModel(
                responses=[
                    ai_tool_call(
                        "return_result",
                        {
                            "verdict": "undetermined",
                            "reasoning": f"{diagnosis} stays open.",
                            "concerns": [],
                            "report_snippet": f"{diagnosis} cannot be settled.",
                        },
                        call_id=f"ret-{diagnosis}",
                    ),
                    ai_stop("Returned."),
                ]
            )

        results = run_open_workers(
            state,
            llm=factory,
            graph=graph,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
            agent_name="V8",
            config=_v8_config(),
        )
        by_id = {item.diagnosis: item for item in results}
        assert by_id[RHYTHM_ID].status == STATUS_ERROR
        assert by_id[RHYTHM_ID].error
        finished = [item for item in results if item.status == STATUS_FINISHED]
        assert finished
        assert load_model_unreachable_notice(state.run_dir) is None
    finally:
        discard_reasoning_run_state(state.run_dir)

