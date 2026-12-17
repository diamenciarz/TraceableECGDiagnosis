"""The hard per-call deadline aborts a model request that keep-alive bytes would hold open forever."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from ecgpipeline.llm_resilience import ResilientChatOpenAI
from ecgpipeline.paid_attempt import hooked_http_clients

COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


class _Server:
    def __init__(self, handler_body):
        self.hits = 0
        self.stop = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def do_POST(self):
                outer.hits += 1
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.flush()
                handler_body(self, outer.stop)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def close(self):
        self.stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)


def _trickle_forever(handler, stop):
    try:
        while not stop.is_set():
            handler.wfile.write(b" ")
            handler.wfile.flush()
            time.sleep(0.2)
    except OSError:
        pass


def _slow_answer(handler, stop):
    time.sleep(1.0)
    handler.wfile.write(json.dumps(COMPLETION).encode())
    handler.wfile.flush()


def _client(url, *, deadline, retries):
    sync, async_client = hooked_http_clients(base_url=url, timeout=30.0, deadline=deadline)
    return ResilientChatOpenAI(
        model="m",
        api_key=SecretStr("test"),
        base_url=url,
        timeout=30.0,
        max_retries=0,
        http_client=sync,
        http_async_client=async_client,
        transport_max_retries=retries,
    )


@pytest.fixture()
def serve():
    servers = []

    def start(body):
        server = _Server(body)
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.close()


def _wait_for_threads(before, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        extra = [t for t in threading.enumerate() if t not in before and t.is_alive()]
        if not extra:
            return []
        time.sleep(0.05)
    return extra


def test_keepalive_trickle_hits_deadline_is_retried_then_names_deadline(serve):
    server = serve(_trickle_forever)
    before = set(threading.enumerate())
    llm = _client(server.url, deadline=1.5, retries=1)
    started = time.monotonic()
    with pytest.raises(Exception) as caught:
        llm.invoke([HumanMessage(content="hi")])
    elapsed = time.monotonic() - started
    assert "hard deadline of 1.5 s" in caught.value.provider_message
    assert server.hits == 2  # first try plus one transport retry
    assert elapsed < 10
    # The trickle gap (0.2 s) is far below the read timeout (30 s): only the deadline can end this.
    assert _wait_for_threads(before | {server.thread}) == []


def test_slow_but_valid_answer_inside_deadline_succeeds(serve):
    server = serve(_slow_answer)
    llm = _client(server.url, deadline=5.0, retries=1)
    result = llm.invoke([HumanMessage(content="hi")])
    assert result.content == "ok"
    assert server.hits == 1


def test_async_path_hits_deadline(serve):
    import asyncio

    server = serve(_trickle_forever)
    llm = _client(server.url, deadline=1.0, retries=0)
    with pytest.raises(Exception) as caught:
        asyncio.run(llm.ainvoke([HumanMessage(content="hi")]))
    assert "hard deadline of 1 s" in caught.value.provider_message
    assert server.hits == 1


# --- per-role deadlines and their log lines ---------------------------------------------------

from ecgpipeline import llm_settings  # noqa: E402
from run_records.context import bound_agent  # noqa: E402
from run_records.log import read_run_log  # noqa: E402


def test_role_deadline_constants():
    assert llm_settings.deadline_for_role("worker") == 90.0
    assert llm_settings.deadline_for_role("finding_check") == 90.0
    assert llm_settings.deadline_for_role("builder") == 600.0
    # A worker sharing the builder's client is narrowed; the builder is not.
    assert llm_settings.effective_deadline(600.0, "worker") == 90.0
    assert llm_settings.effective_deadline(600.0, "builder") == 600.0
    assert llm_settings.effective_deadline(600.0, None) == 600.0
    assert llm_settings.effective_deadline(None, "worker") is None


def test_worker_role_aborts_stalled_server_within_short_deadline(serve, monkeypatch, tmp_path):
    monkeypatch.setitem(llm_settings.ROLE_CALL_DEADLINE_S, "worker", 1.0)
    server = serve(_trickle_forever)
    # Same client the builder uses: only the running agent's role makes it short.
    llm = _client(server.url, deadline=llm_settings.deadline_for_role("builder"), retries=0)
    started = time.monotonic()
    with bound_agent(tmp_path, agent_id="worker-001", role="worker"):
        with pytest.raises(Exception) as caught:
            llm.invoke([HumanMessage(content="hi")])
    assert time.monotonic() - started < 1.0 + 3.0
    assert "hard deadline of 1 s" in caught.value.provider_message


def test_builder_role_keeps_the_long_deadline(serve, monkeypatch, tmp_path):
    monkeypatch.setitem(llm_settings.ROLE_CALL_DEADLINE_S, "worker", 0.3)
    server = serve(_slow_answer)  # answers after 1 s
    llm = _client(server.url, deadline=llm_settings.deadline_for_role("builder"), retries=0)
    with bound_agent(tmp_path, agent_id="lead", role="builder"):
        assert llm.invoke([HumanMessage(content="hi")]).content == "ok"


def test_timeout_then_success_writes_retry_lines_to_run_log(serve, monkeypatch, tmp_path):
    monkeypatch.setitem(llm_settings.ROLE_CALL_DEADLINE_S, "worker", 0.8)
    state = {"n": 0}

    def first_stalls(handler, stop):
        state["n"] += 1
        if state["n"] == 1:
            _trickle_forever(handler, stop)
        else:
            handler.wfile.write(json.dumps(COMPLETION).encode())
            handler.wfile.flush()

    server = serve(first_stalls)
    llm = _client(server.url, deadline=600.0, retries=2)
    llm.call_deadline_s = 600.0
    with bound_agent(tmp_path, agent_id="worker-007", role="worker"):
        assert llm.invoke([HumanMessage(content="hi")]).content == "ok"
    rows = [row for row in read_run_log(tmp_path) if str(row.get("event", "")).startswith("model_call_")]
    assert len(rows) == 1
    row = rows[0]
    assert row["event"] == "model_call_deadline"
    assert row["kind"] == "transport"
    assert row["role"] == "worker"
    assert row["agent_id"] == "worker-007"
    assert row["attempt"] == 1
    assert row["error_type"].endswith("TimeoutError")
    assert row["deadline_s"] == 0.8
    assert 0.7 <= row["elapsed_s"] < 5
    assert row["will_retry"] is True
    assert row["at"]


def test_retry_logging_without_a_run_folder_does_not_crash(serve, caplog):
    server = serve(_trickle_forever)
    llm = _client(server.url, deadline=0.5, retries=1)  # headless: no bound agent, no run folder
    with caplog.at_level("WARNING"), pytest.raises(Exception):
        llm.invoke([HumanMessage(content="hi")])
    assert "model_call_deadline" in caplog.text
