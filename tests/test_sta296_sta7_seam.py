"""STA-296 / STA-7 seam checks that use the real SDK and the real gate.

No network. The transport is never opened. Prices are scripted.
"""

from __future__ import annotations

import base64
import hashlib
from types import SimpleNamespace

import httpx2
import openai
import pytest
from langchain_core.messages import HumanMessage

from app.evaluation_cost import (
    EMBEDDING_INPUT_MARGIN_TOKENS,
    ModelPrice,
    PriceUnknown,
    UnscopedPaidCall,
    max_tokens_affects_reasoning,
    attempt_ceiling_usd,
)
from ecgpipeline.llm_recording import read_recording, record_model_io
from ecgpipeline.llm_resilience import ResilientChatOpenAI, transport_retry_delay
from ecgpipeline.paid_attempt import (
    AttemptInfo,
    StreamingNotSupported,
    begin_attempt,
    close_hooked_clients,
    finish_error,
    gate_installed,
    hooked_http_clients,
    new_attempt,
    observe_attempts,
    paid_gate,
)


def _status(code: int, headers: dict[str, str] | None = None) -> openai.APIStatusError:
    response = httpx2.Response(code, headers=headers or {}, request=httpx2.Request("POST", "https://example.test"))
    return openai.APIStatusError("status", response=response, body=None)


def _sdk_should(response: httpx2.Response) -> bool:
    client = openai.OpenAI(api_key="not-used", base_url="http://127.0.0.1:9/v1")
    return bool(client._should_retry(response))


def test_c1_sdk_retry_table_matches_installed_openai() -> None:
    """AC12(e) and C1: the loop matches this process's openai, with no 2.x branch."""
    cases = [
        (429, {"retry-after": "1"}, 0, 6, True),
        (500, {}, 0, 6, True),
        (400, {}, 0, 6, False),
        (500, {"x-should-retry": "false"}, 0, 6, False),
        (400, {"x-should-retry": "true"}, 0, 6, True),
        (503, {}, 6, 6, False),
        (429, {"retry-after-ms": "1e999"}, 0, 6, False),
    ]
    for status, headers, taken, limit, expect in cases:
        response = httpx2.Response(status, headers=headers, request=httpx2.Request("POST", "https://example.test"))
        delay = transport_retry_delay(_status(status, headers), taken, limit, rand=lambda: 0.0, now=lambda: 0.0)
        assert _sdk_should(response) is expect or taken >= limit
        if not expect or taken >= limit:
            assert delay is None
        elif headers.get("retry-after") == "1":
            assert delay == 1.0
        else:
            assert delay == pytest.approx(0.5)


def test_c2_stream_refused_when_a_gate_is_installed() -> None:
    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="not-used",
        max_retries=0,
        transport_max_retries=0,
        paid_use_case="diagnosis_reasoning",
    )
    snapshot = {"openai/gpt-test": {"p_in": 0.0, "p_out": 0.001, "max_completion_tokens": 16, "reasoning": None}}
    with paid_gate(lambda message: (_ for _ in ()).throw(PriceUnknown(message)), snapshot):
        assert gate_installed()
        with pytest.raises(StreamingNotSupported, match="streaming not supported under a budget"):
            list(llm._stream([HumanMessage(content="hi")]))


def test_c3_hooked_clients_are_cached_and_match_langchain_defaults() -> None:
    from langchain_openai.chat_models._client_utils import (
        _get_default_async_httpx_client,
        _get_default_httpx_client,
        _resolve_socket_options,
    )

    first_sync, first_async = hooked_http_clients(base_url="http://127.0.0.1:9/v1", timeout=30.0, deadline=600.0)
    second_sync, second_async = hooked_http_clients(base_url="http://127.0.0.1:9/v1", timeout=30.0, deadline=600.0)
    assert first_sync is second_sync
    assert first_async is second_async
    assert isinstance(first_sync, openai.DefaultHttpxClient)
    assert isinstance(first_async, openai.DefaultAsyncHttpxClient)
    options = _resolve_socket_options(None)
    reference = _get_default_httpx_client(None, 30.0, options)
    async_reference = _get_default_async_httpx_client(None, 30.0, options)
    for ours, default in ((first_sync, reference), (first_async, async_reference)):
        assert ours.timeout == default.timeout
        assert ours.trust_env == default.trust_env
        pool = ours._transport._pool
        other = default._transport._pool
        assert pool._max_connections == other._max_connections
        assert pool._max_keepalive_connections == other._max_keepalive_connections
        assert pool._keepalive_expiry == other._keepalive_expiry
        assert pool._socket_options == other._socket_options
        assert pool._http2 == other._http2
        assert pool._retries == other._retries
        assert pool._ssl_context.verify_mode == other._ssl_context.verify_mode
        assert pool._ssl_context.check_hostname == other._ssl_context.check_hostname
    close_hooked_clients()


def test_c4_embedding_margin_and_unscoped_subclass() -> None:
    price = ModelPrice(p_in=2e-8, p_out=0.0, max_completion_tokens=None, fetched_at="t")
    info = AttemptInfo(
        attempt_id="a",
        invoke_id="i",
        attempt_index=1,
        use_case="kb_building",
        model="openai/text-embedding-3-small",
        payload={"model": "openai/text-embedding-3-small", "input": ["one", "two"]},
        payload_bytes=100,
        max_tokens=0,
        worker_id="w",
        kind="embedding",
    )
    assert attempt_ceiling_usd(info, price) == pytest.approx((100 + EMBEDDING_INPUT_MARGIN_TOKENS * 2) * 2e-8)
    assert issubclass(UnscopedPaidCall, type(PriceUnknown()).__bases__[0]) or issubclass(UnscopedPaidCall, Exception)
    from graph_building.cost import CostLimitReached

    assert issubclass(UnscopedPaidCall, CostLimitReached)
    assert str(UnscopedPaidCall()) == "unscoped paid call"


def test_c5_max_tokens_reasoning_flag_from_the_snapshot() -> None:
    assert max_tokens_affects_reasoning("openai/gpt-6-luna", {"reasoning": {"effort": "low"}}) is False
    assert max_tokens_affects_reasoning("anthropic/claude", {"reasoning": None}) is True
    assert max_tokens_affects_reasoning("qwen/qwen", {}) is True
    assert max_tokens_affects_reasoning(
        "google/gemini-flash",
        {"reasoning": {"supports_max_tokens": False}},
    ) is True
    assert max_tokens_affects_reasoning(
        "openai/other",
        {"reasoning": {"supports_max_tokens": True}},
    ) is True
    assert max_tokens_affects_reasoning("openai/plain", {}) is False


def test_unscoped_paid_call_is_refused_before_a_hold(tmp_path) -> None:
    seen: list[str] = []

    class _Gate:
        def on_request(self, info: AttemptInfo) -> None:
            from ecgpipeline.paid_attempt import current_invoke_id

            if current_invoke_id() is None:
                raise UnscopedPaidCall()
            seen.append(info.attempt_id)

    info = new_attempt(
        use_case="diagnosis_reasoning",
        model="openai/gpt-test",
        payload={"messages": [{"role": "user", "content": "hi"}]},
        payload_bytes=10,
        max_tokens=8,
    )
    with observe_attempts(_Gate()):
        with pytest.raises(UnscopedPaidCall, match="unscoped paid call"):
            begin_attempt(info)
    assert seen == []
    finish_error(RuntimeError("should be a no-op"))


def test_recorder_gzip_request_not_read_and_no_headers(tmp_path) -> None:
    path = tmp_path / "recording.jsonl"
    info = new_attempt(
        use_case="diagnosis_matching",
        model="openai/gpt-test",
        payload={"messages": [{"role": "user", "content": "hi"}], "extra_body": {"cache_control": {"type": "ephemeral"}}},
        payload_bytes=12,
        max_tokens=8,
    )

    class _Unread:
        method = "POST"
        url = "https://example.test/v1/chat/completions"

        @property
        def content(self) -> bytes:
            raise httpx2.RequestNotRead()

    class _Body:
        method = "POST"
        url = "https://example.test/v1/chat/completions"
        content = b'{"messages":[{"role":"user","content":"hi"}]}'

    with record_model_io(path):
        begin_attempt(info)
        from ecgpipeline.paid_attempt import _dispatch_sent

        _dispatch_sent(_Unread())
        _dispatch_sent(_Body())
        finish_error(RuntimeError("boom"))
    rows = read_recording(path)
    kinds = [row["kind"] for row in rows]
    assert kinds == ["request", "sent", "sent", "error"]
    unread, sent = rows[1], rows[2]
    assert unread["body_b64"] is None
    assert unread["body_unavailable"] == "RequestNotRead"
    raw = base64.b64decode(sent["body_b64"])
    assert raw == _Body.content
    assert sent["body_sha256"] == hashlib.sha256(raw).hexdigest()
    blob = path.read_bytes()
    assert b"authorization" not in blob.lower()
    assert b"api-key" not in blob.lower()
    # 500 KiB of random bytes. Gzip of the base64 sent line is about 518 KB
    # (one draw on this VM was 518,083 bytes) and stays inside the bounds below.
    big = __import__("os").urandom(500 * 1024)
    big_info = new_attempt(
        use_case="diagnosis_matching",
        model="openai/gpt-test",
        payload={"messages": [{"role": "user", "content": "x" * (500 * 1024)}]},
        payload_bytes=len(big),
        max_tokens=8,
    )

    class _Big:
        method = "POST"
        url = "https://example.test/v1/chat/completions"
        content = big

    big_path = tmp_path / "big.jsonl"
    with record_model_io(big_path):
        begin_attempt(big_info)
        _dispatch_sent(_Big())
    size = big_path.stat().st_size
    # Measured on this VM: gzip of the base64 sent line for 500 KB of random bytes.
    assert 490_000 < size < 560_000


def test_output_bound_is_max_completion_tokens_under_a_gate() -> None:
    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="not-used",
        max_retries=0,
        transport_max_retries=0,
        paid_use_case="diagnosis_reasoning",
    )
    snapshot = {
        "openai/gpt-test": {
            "p_in": 0.0,
            "p_out": 0.0005,
            "max_completion_tokens": 1000,
            "reasoning": None,
            "fetched_at": "t",
        }
    }
    captured: list[AttemptInfo] = []

    class _See:
        def on_request(self, info: AttemptInfo) -> None:
            captured.append(info)

    with paid_gate(lambda message: (_ for _ in ()).throw(PriceUnknown(message)), snapshot):
        with observe_attempts(_See()):
            payload = llm._get_request_payload([HumanMessage(content="hi")])
    assert payload["max_completion_tokens"] == 1000
    assert "max_tokens" not in payload
    assert captured and captured[0].max_tokens == 1000
    plain = ResilientChatOpenAI(model="openai/gpt-test", api_key="not-used", max_retries=0)
    outside = plain._get_request_payload([HumanMessage(content="hi")])
    assert "max_completion_tokens" not in outside
    assert "max_tokens" not in outside
