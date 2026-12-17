"""Model-call deadlines and the tree wall clock are enforced by the clock, not when the call ends."""

import json
import socket
import threading
import time

import pytest
from langchain_core.messages import HumanMessage

from ecgpipeline import llm_settings
from run_records.context import bound_agent
from tests.test_llm_call_deadline import COMPLETION, _client, _trickle_forever, serve  # noqa: F401


class _DripServer:
    """Sends the status line, then one header every 0.2 s for ``seconds``; answers afterwards."""

    def __init__(self, seconds: float):
        self.hits: list[float] = []
        self._srv = socket.socket()
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(16)
        self.url = f"http://127.0.0.1:{self._srv.getsockname()[1]}/v1"
        self.seconds = seconds
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            self.hits.append(time.monotonic())
            threading.Thread(target=self._one, args=(conn,), daemon=True).start()

    def _one(self, conn):
        try:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.0 200 OK\r\n")
            end = time.monotonic() + self.seconds
            while time.monotonic() < end:
                time.sleep(0.2)
                conn.sendall(b"X-Keep-Alive: 1\r\n")
            conn.sendall(b"Content-Type: application/json\r\n\r\n" + json.dumps(COMPLETION).encode())
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self._srv.close()


@pytest.fixture()
def drip():
    servers = []

    def start(seconds):
        servers.append(_DripServer(seconds))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


@pytest.fixture()
def small_worker_deadline(monkeypatch):
    monkeypatch.setattr(llm_settings, "WORKER_CALL_DEADLINE_S", 0.5)
    monkeypatch.setitem(llm_settings.ROLE_CALL_DEADLINE_S, "worker", 0.5)


def test_worker_deadline_is_ninety_seconds():
    assert llm_settings.WORKER_CALL_DEADLINE_S == 90.0
    assert llm_settings.ROLE_CALL_DEADLINE_S["worker"] == 90.0


def test_deadline_aborts_a_request_kept_alive_in_the_headers_and_retries_at_the_deadline(
    drip, small_worker_deadline, tmp_path
):
    server = drip(6.0)  # the provider drips header bytes for 6 s: every read finishes in time
    llm = _client(server.url, deadline=600.0, retries=6)
    started = time.monotonic()
    with bound_agent(tmp_path, agent_id="tree:x", worker_kind="tree"):
        with pytest.raises(Exception):
            llm.invoke([HumanMessage(content="hi")])
    elapsed = time.monotonic() - started
    assert len(server.hits) == 2  # the call and exactly one retry
    assert server.hits[1] - server.hits[0] < 2.5  # the retry started after the deadline, not after the 6 s drip
    assert elapsed < 4.0


def test_wall_clock_bound_aborts_the_in_flight_call_once_and_is_not_retried(serve, tmp_path):
    from ecgpipeline.paid_attempt import is_wall_clock_error
    from run_records.context import bound_wall_deadline

    server = serve(_trickle_forever)
    llm = _client(server.url, deadline=600.0, retries=6)
    started = time.monotonic()
    with bound_agent(tmp_path, agent_id="tree:x", worker_kind="tree"):
        with bound_wall_deadline(time.monotonic() + 0.5, 0.5):
            with pytest.raises(Exception) as caught:
                llm.invoke([HumanMessage(content="hi")])
    assert is_wall_clock_error(caught.value)
    assert server.hits == 1
    assert time.monotonic() - started < 3.0


def test_tree_stops_at_its_wall_clock_limit_with_the_call_cancelled(serve, tmp_path, monkeypatch):
    from reasoning.lead_worker import STATUS_FINISHED  # noqa: F401
    from reasoning.run_state import discard_reasoning_run_state
    from reasoning.worker_lifecycle import LEAD_STATE_TIMED_OUT, lead_state
    from reasoning.worker_log import load_worker_index
    from reasoning.worker_wait import _running_count
    from reasoning.workers import run_worker
    from tests.reasoning.test_reasoning_workers import RHYTHM_ID, _seed_linked

    # The per-call deadline is far away; only the tree wall clock can end this call.
    monkeypatch.setattr(llm_settings, "WORKER_CALL_DEADLINE_S", 30.0)
    monkeypatch.setitem(llm_settings.ROLE_CALL_DEADLINE_S, "worker", 30.0)
    server = serve(_trickle_forever)
    llm = _client(server.url, deadline=600.0, retries=6)
    state, graph = _seed_linked(tmp_path)
    try:
        started = time.monotonic()
        outcome = run_worker(state, RHYTHM_ID, llm=llm, graph=graph, config={"worker_wall_clock_timeout_s": 0.5})
        elapsed = time.monotonic() - started
        assert elapsed < 5.0
        assert server.hits == 1
        rows = [r for r in load_worker_index(state.run_dir).get("workers") or [] if isinstance(r, dict)]
        assert rows and all(lead_state(str(r.get("state") or "")) == LEAD_STATE_TIMED_OUT for r in rows)
        assert "wall-clock timeout" in (outcome.error or outcome.reasoning or "")
        assert _running_count(state) == 0  # wait_for_workers has nothing left to wait for
    finally:
        discard_reasoning_run_state(state.run_dir)
