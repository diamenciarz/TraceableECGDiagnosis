import json
import logging
import threading
from pathlib import Path

import httpx
import pytest
import yaml
from langchain_core.messages import HumanMessage, SystemMessage

from agent_harness.errors import WorkerErrorPolicy, load_model_unreachable_notice
from agent_harness.prompt_cache import (
    arm_prefix_breakpoint,
    configure_prompt_cache,
    set_kb_cache_breakpoint,
)
from ecgpipeline import llm_settings
from ecgpipeline.llm_settings import CAUSE_NO_INTERNET, ModelUnreachable
from ecgpipeline.paths import AGENTS_DIR
from graph_building.lead_worker import ask_sections
from tests.graph_building.test_lead_worker import (
    SID,
    SID_B,
    _lookup,
    _not_found_runner,
    _record,
)
from ecgpipeline.llm_resilience import (
    BODY_ATTEMPTS,
    BODY_BACKOFF_S,
    ResilientChatOpenAI,
    call_with_body_retries,
    call_with_body_retries_async,
    is_retryable_provider_body,
    provider_body_excerpt,
)
from run_records.context import bound_agent


class _Response:
    def __init__(self, body: bytes):
        self.status_code = 200
        self.headers = {"content-type": "application/json"}
        self.content = body


def _json_error(body: bytes = b"{\n") -> json.JSONDecodeError:
    exc = json.JSONDecodeError("Expecting value", body.decode("utf-8", errors="replace"), 0)
    exc.response = _Response(body)  # type: ignore[attr-defined]
    return exc


def test_json_decode_error_is_retried_then_returns():
    sleeps: list[float] = []
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _json_error(b'{"id":')
        return "ok"

    assert call_with_body_retries(fn, sleep=sleeps.append) == "ok"
    assert calls["n"] == 3
    assert sleeps == [BODY_BACKOFF_S[0], BODY_BACKOFF_S[1]]


def test_exhausted_json_decode_reraises_original(caplog: pytest.LogCaptureFixture):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise _json_error()

    with caplog.at_level(logging.WARNING, logger="ecgpipeline.llm_resilience"):
        with pytest.raises(json.JSONDecodeError):
            call_with_body_retries(fn, sleep=lambda _delay: None)
    assert calls["n"] == BODY_ATTEMPTS
    assert "giving up" in caplog.text
    assert "status=200" in caplog.text
    assert "application/json" in caplog.text


def test_client_error_payload_is_not_retried():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise ValueError({"message": "bad request", "code": 400})

    with pytest.raises(ValueError, match="bad request"):
        call_with_body_retries(fn, sleep=lambda _delay: None)
    assert calls["n"] == 1


def test_status_digit_inside_a_message_is_not_retried():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise ValueError("prompt already used 500 tokens")

    with pytest.raises(ValueError, match="500 tokens"):
        call_with_body_retries(fn, sleep=lambda _delay: None)
    assert calls["n"] == 1
    assert is_retryable_provider_body(ValueError({"message": "no", "code": 401})) is False
    assert is_retryable_provider_body(ValueError({"message": "gateway", "code": "502"})) is True


def test_html_body_and_provider_502_are_retried():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError(
                "Unexpected response type from OpenAI-compatible endpoint. "
                "Expected a dict or openai.BaseModel, got str: '<html>'"
            )
        raise ValueError({"message": "bad gateway", "code": 502})

    with pytest.raises(ValueError, match="bad gateway"):
        call_with_body_retries(fn, attempts=2, sleep=lambda _delay: None)
    assert calls["n"] == 2


def test_missing_choices_is_retried_and_excerpt_survives_odd_bytes():
    exc = KeyError("Response missing 'choices' key: dict_keys(['error'])")
    assert is_retryable_provider_body(exc) is True
    broken = json.JSONDecodeError("Expecting value", "", 0)
    broken.response = _Response(b"\xff\xfe not json")  # type: ignore[attr-defined]
    excerpt = provider_body_excerpt(broken)
    assert "status=200" in excerpt
    assert "body=" in excerpt


def test_generate_retries_before_the_run_sees_the_error(monkeypatch: pytest.MonkeyPatch):
    from langchain_openai.chat_models.base import ChatOpenAI

    calls = {"n": 0}

    def fake(self, messages, stop=None, run_manager=None, **kwargs):
        calls["n"] += 1
        if calls["n"] < 2:
            raise _json_error()
        return "chat-result"

    monkeypatch.setattr(ChatOpenAI, "_generate", fake)
    monkeypatch.setattr("ecgpipeline.llm_resilience.time.sleep", lambda _delay: None)
    model = ResilientChatOpenAI(model="test-model", api_key="local")
    assert model._generate([]) == "chat-result"
    assert calls["n"] == 2


def test_agenerate_retries(monkeypatch: pytest.MonkeyPatch):
    import asyncio

    from langchain_openai.chat_models.base import ChatOpenAI

    calls = {"n": 0}

    async def fake(self, messages, stop=None, run_manager=None, **kwargs):
        calls["n"] += 1
        if calls["n"] < 2:
            raise _json_error()
        return "chat-result"

    async def _no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(ChatOpenAI, "_agenerate", fake)
    monkeypatch.setattr("ecgpipeline.llm_resilience.asyncio.sleep", _no_sleep)
    model = ResilientChatOpenAI(model="test-model", api_key="local")
    assert asyncio.run(model._agenerate([])) == "chat-result"
    assert calls["n"] == 2


def test_async_helper_retries():
    import asyncio

    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        if calls["n"] < 2:
            raise _json_error()
        return "ok"

    async def _no_sleep(_delay: float) -> None:
        return None

    result = asyncio.run(call_with_body_retries_async(fn, sleep=_no_sleep))
    assert result == "ok"
    assert calls["n"] == 2


def test_chat_openai_and_reasoning_use_the_resilient_client(tmp_path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(llm_settings, "PREFERENCES_PATH", path)
    monkeypatch.setenv("API_KEY", "sk-test")
    llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-test",
            "models": {"kb_building": "openai/gpt-test"},
        },
        path,
    )
    client = llm_settings.chat_openai("kb_building", extra_headers={"X-Title": "KGBuilder"})
    assert isinstance(client, ResilientChatOpenAI)
    assert client.model_name == "openai/gpt-test"
    assert client.max_retries == 0
    assert client.transport_max_retries == 6
    headers = dict(client.default_headers or {})
    assert headers["X-Title"] == "KGBuilder"

    llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-test",
            "models": {"diagnosis_reasoning": "openai/gpt-test"},
        },
        path,
    )
    reasoning = llm_settings.chat_openai("diagnosis_reasoning")
    assert isinstance(reasoning, ResilientChatOpenAI)
    assert dict(reasoning.default_headers or {})["X-Title"] == "ECGPipeline"


def _v7_builder_policy(**kwargs) -> WorkerErrorPolicy:
    config = yaml.safe_load((AGENTS_DIR / "V7" / "config.yaml").read_text(encoding="utf-8"))
    policy = WorkerErrorPolicy.from_config(config, **kwargs)
    assert policy is not None
    return policy


def test_v5_v6_builder_and_reasoning_packages_do_not_opt_into_policy() -> None:
    v5 = yaml.safe_load((AGENTS_DIR / "V5" / "config.yaml").read_text(encoding="utf-8"))
    v7 = yaml.safe_load((AGENTS_DIR / "V7" / "config.yaml").read_text(encoding="utf-8"))
    assert WorkerErrorPolicy.from_config(v5) is None
    assert v7.get("worker_error_policy") is True
    v5_run = (AGENTS_DIR / "V5" / "run.py").read_text(encoding="utf-8")
    v7_run = (AGENTS_DIR / "V7" / "run.py").read_text(encoding="utf-8")
    assert "WorkerErrorPolicy" not in v5_run
    assert "WorkerErrorPolicy.from_config" in v7_run
    assert "policy.bind" in v7_run
    assert "raise_if_model_unreachable" in v7_run


def test_v7_builder_model_unreachable_aborts_with_lead_notice(tmp_path: Path) -> None:
    lookup = _lookup({SID: _record(SID)})

    def runner(**_kwargs):
        raise ModelUnreachable(cause=CAUSE_NO_INTERNET)

    with pytest.raises(ModelUnreachable):
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
            lookup=lookup,
            worker_runner=runner,
            worker_error_policy=_v7_builder_policy(),
        )
    notice = load_model_unreachable_notice(tmp_path)
    assert notice is not None
    assert notice["status"] == "model_unreachable"
    assert notice["cause"] == CAUSE_NO_INTERNET


def test_v5_builder_model_unreachable_stays_a_worker_error(tmp_path: Path) -> None:
    lookup = _lookup({SID: _record(SID)})

    def runner(**_kwargs):
        raise ModelUnreachable(cause=CAUSE_NO_INTERNET)

    payload = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
            lookup=lookup,
            worker_runner=runner,
        )
    )
    row = payload["results"][0]
    assert row["ok"] is False
    assert "crashed" in row["error"].lower()
    assert SID in row["error"]
    assert load_model_unreachable_notice(tmp_path) is None


def _openai_429(retry_after: str | None = None) -> httpx.Response:
    headers = {"Retry-After": retry_after} if retry_after else {}
    return httpx.Response(
        429,
        headers=headers,
        json={"error": {"message": "rate limited", "code": 429}},
    )


def _status_llm(handler, **kwargs) -> ResilientChatOpenAI:
    return ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
        **kwargs,
    )


def test_v7_builder_429_then_success_is_retried_in_the_client(tmp_path: Path) -> None:
    lookup = _lookup({SID: _record(SID)})
    http_calls = {"n": 0}
    runner_calls = {"n": 0}
    sleeps: list[float] = []
    slowed: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls["n"] += 1
        if http_calls["n"] == 1:
            return _openai_429(retry_after="4")
        return httpx.Response(200, json=_openai_ok())

    policy = _v7_builder_policy(sleep=sleeps.append, on_slow_down=slowed.append)
    llm = policy.bind(_status_llm(handler))

    def runner(**kwargs):
        runner_calls["n"] += 1
        llm.invoke([HumanMessage(content="ping")])
        return _not_found_runner()(**kwargs)

    payload = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
            lookup=lookup,
            worker_runner=runner,
            worker_error_policy=policy,
            model=llm,
        )
    )
    assert payload["results"][0]["ok"] is True
    assert runner_calls["n"] == 1
    assert http_calls["n"] == 2
    assert sleeps == [4.0]
    assert slowed == [4.0]


def test_client_without_policy_does_not_retry_http_429_in_the_body_loop() -> None:
    http_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls["n"] += 1
        return _openai_429(retry_after="4")

    llm = _status_llm(handler)
    with pytest.raises(ModelUnreachable):
        llm.invoke([HumanMessage(content="ping")])
    assert http_calls["n"] == 1


def test_v7_client_honours_retry_after_on_429() -> None:
    sleeps: list[float] = []
    slowed: list[float] = []
    http_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls["n"] += 1
        if http_calls["n"] == 1:
            return _openai_429(retry_after="4")
        return httpx.Response(200, json=_openai_ok())

    policy = WorkerErrorPolicy(sleep=sleeps.append, on_slow_down=slowed.append)
    llm = policy.bind(_status_llm(handler))
    assert llm.invoke([HumanMessage(content="ping")]).content == "ok"
    assert http_calls["n"] == 2
    assert sleeps == [4.0]
    assert slowed == [4.0]


def test_v7_builder_exhausted_429_is_one_worker_error(tmp_path: Path) -> None:
    lookup = _lookup({SID: _record(SID)})
    http_calls = {"n": 0}
    runner_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls["n"] += 1
        return _openai_429()

    policy = _v7_builder_policy(sleep=lambda _delay: None, attempts=2)
    llm = policy.bind(_status_llm(handler))

    def runner(**kwargs):
        runner_calls["n"] += 1
        llm.invoke([HumanMessage(content="ping")])
        return _not_found_runner()(**kwargs)

    payload = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
            lookup=lookup,
            worker_runner=runner,
            worker_error_policy=policy,
            model=llm,
        )
    )
    row = payload["results"][0]
    assert row["ok"] is False
    assert runner_calls["n"] == 1
    assert http_calls["n"] == 2
    assert load_model_unreachable_notice(tmp_path) is None


def test_v7_builder_plain_exception_keeps_the_other_worker(tmp_path: Path) -> None:
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})

    def runner(**kwargs):
        if kwargs["section_id"] == SID:
            raise RuntimeError("plain boom")
        return _not_found_runner()(**kwargs)

    payload = json.loads(
        ask_sections(
            tmp_path,
            [
                {"section_id": SID, "questions": ["What criterion does this section state?"]},
                {"section_id": SID_B, "questions": ["What criterion does this section state?"]},
            ],
            lookup=lookup,
            worker_runner=runner,
            worker_error_policy=_v7_builder_policy(),
        )
    )
    by_sid = {row["section_id"]: row for row in payload["results"]}
    assert by_sid[SID]["ok"] is False
    assert "plain boom" in by_sid[SID]["error"]
    assert by_sid[SID_B]["ok"] is True
    assert load_model_unreachable_notice(tmp_path) is None


def _openai_ok() -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _capturing_llm(**kwargs) -> tuple[ResilientChatOpenAI, dict]:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_openai_ok())

    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
        **kwargs,
    )
    return llm, captured


def _breakpoint_texts(payload: dict) -> list[str]:
    found: list[str] = []
    for message in payload.get("messages") or []:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and "prompt_cache_breakpoint" in block:
                found.append(str(block.get("text") or ""))
    return found


def test_v7_explicit_payload_from_get_request_payload_has_no_top_level_cache_control():
    llm, _captured = _capturing_llm(extra_body={"cache_control": {"type": "ephemeral"}})
    configure_prompt_cache(llm, "run_v7", isolate=True)
    messages = [
        SystemMessage(content="Review one recording.", id="reasoning-system"),
        HumanMessage(content="Write the diagnostic ECG report.", id="reasoning-task"),
    ]
    with bound_agent(Path("."), agent_id="V7", role="lead"):
        set_kb_cache_breakpoint(("reasoning-task",))
        payload = llm._get_request_payload(messages)
    assert "cache_control" not in payload
    assert "cache_control" not in (payload.get("extra_body") or {})
    assert payload["prompt_cache_options"]["mode"] == "explicit"
    assert _breakpoint_texts(payload) == ["Write the diagnostic ECG report."]


def test_v7_worker_and_lead_payloads_from_fake_transport_stay_isolated(tmp_path: Path):
    llm, captured = _capturing_llm(extra_body={"cache_control": {"type": "ephemeral"}})
    configure_prompt_cache(llm, "run_v7", isolate=True)
    lead_messages = [
        SystemMessage(content="Review one recording.", id="reasoning-system"),
        HumanMessage(content="Write the diagnostic ECG report.", id="reasoning-task"),
    ]
    worker_prefix = [
        SystemMessage(content="Worker system.", id="reasoning-worker-system"),
        HumanMessage(content="Shared case facts.", id="reasoning-worker-case"),
    ]
    worker_messages = worker_prefix + [HumanMessage(content="Inspect STEMI.", id="own")]
    barrier = threading.Barrier(2)
    payloads: dict[str, dict] = {}
    errors: list[BaseException] = []

    def lead() -> None:
        try:
            with bound_agent(tmp_path, agent_id="V7", role="lead"):
                set_kb_cache_breakpoint(("reasoning-task",))
                barrier.wait()
                payloads["lead"] = llm._get_request_payload(lead_messages)
        except BaseException as exc:
            errors.append(exc)

    def worker() -> None:
        try:
            with bound_agent(tmp_path, agent_id="worker-1", role="worker"):
                arm_prefix_breakpoint(worker_prefix)
                barrier.wait()
                payloads["worker"] = llm._get_request_payload(worker_messages)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=lead), threading.Thread(target=worker)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert "cache_control" not in payloads["lead"]
    assert "cache_control" not in payloads["worker"]
    assert _breakpoint_texts(payloads["lead"]) == ["Write the diagnostic ECG report."]
    assert _breakpoint_texts(payloads["worker"]) == ["Shared case facts."]

    with bound_agent(tmp_path, agent_id="worker-1", role="worker"):
        arm_prefix_breakpoint(worker_prefix)
        llm.invoke(worker_messages)
    body = captured["body"]
    assert "cache_control" not in body
    assert _breakpoint_texts(body) == ["Shared case facts."]
