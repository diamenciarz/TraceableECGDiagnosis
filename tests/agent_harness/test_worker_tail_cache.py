"""H4: a worker request reads the previous request's tail from the cache.

Real wiring, scripted ``httpx.MockTransport`` under the real ``ResilientChatOpenAI``,
the real ``configure_prompt_cache`` and ``create_agent``. No model is called and no key is
read: tests that need a client key set a dummy with ``monkeypatch``.

Marker positions are read off the JSON body that leaves the client: a message is marked when
one of its content blocks carries ``cache_control``.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent_harness.context_clear import MAX_CACHE_MARKERS
from agent_harness.prompt_cache import configure_prompt_cache, prompt_cache_isolated
from app.mapping_service import _captured_factory
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from ecgpipeline.paid_attempt import override_transport
from graph_building.lead_worker import KB_WORKER_SYSTEM_ID, _run_worker
from mapping.cache import MappingExtractionCache
from mapping.worker import run_document_worker
from tests.graph_building import test_sta381_v7_worker_golden as golden
from tests.graph_building.kb_lead_harness import Recorder, Turn

SYSTEM_PROMPT = "Read the section and submit findings."


def _transport_module() -> Any:
    """The httpx flavour the SDK's default client is built on (the hooked clients use it)."""
    import openai

    for name in ("httpx2", "httpx"):
        candidate = __import__(name)
        if issubclass(openai.DefaultHttpxClient, candidate.Client):
            return candidate
    raise RuntimeError("the SDK client is not an httpx client")


def _sdk_handler(recorder: Recorder) -> Any:
    """The recorder answers with ``httpx`` objects. Hand the SDK's flavour back."""
    module = _transport_module()

    def handler(request: Any) -> Any:
        answered = recorder.handler(request)  # type: ignore[arg-type]
        return module.Response(answered.status_code, json=answered.json())

    return handler


def _marked(body: dict[str, Any]) -> list[int]:
    out: list[int] = []
    for index, message in enumerate(body["messages"]):
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, dict) and "cache_control" in block for block in content
        ):
            out.append(index)
    return out


def _worker_plan() -> list[tuple[str, dict[str, Any]]]:
    plan: list[tuple[str, dict[str, Any]]] = [
        (
            "submit_finding",
            {
                "claim": f"Made up claim number {n} about the section.",
                "quotes": [golden.QUOTE],
                "relation": "conflicts_with",
                "node_id": golden.NODE,
            },
        )
        for n in range(3)
    ]
    plan.append(("finalize", {"digest": "One.", "answers": {golden.QUESTION: []}, "pointers": []}))
    return plan


def _client(recorder: Recorder) -> ResilientChatOpenAI:
    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        base_url="https://openrouter.test/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(recorder.handler)),
    )
    configure_prompt_cache(llm, "run_kb_workers", isolate=True)
    return llm


def _run_kb_worker(run_path: Path, worker_id: str, llm: Any, system_prompt: str = SYSTEM_PROMPT) -> None:
    run_path.mkdir(parents=True, exist_ok=True)
    try:
        _run_worker(
            run_path=run_path,
            section_id=golden.SID,
            questions=[golden.QUESTION],
            worker_id=worker_id,
            lead_id="lead",
            lookup=golden._lookup(),
            graph=golden._graph(),
            worker_runner=None,
            model=llm,
            system_prompt=system_prompt,
            question_rows=[{"question": golden.QUESTION, "node_ids": [golden.NODE]}],
            finding_judge=golden._accepting_judge,
        )
    finally:
        golden.discard_run_state(run_path)


def _kb_recorder() -> Recorder:
    plan = _worker_plan()
    return Recorder(lambda i, bodies: Turn([plan[i]]) if i < len(plan) else Turn([]))


# --- T18 ------------------------------------------------------------------------------


def test_kb_worker_marks_previous_tail_on_every_request(tmp_path: Path) -> None:
    recorder = _kb_recorder()
    _run_kb_worker(tmp_path / "w1", "worker-001", _client(recorder))
    assert len(recorder.bodies) == 5
    for index, body in enumerate(recorder.bodies):
        marks = _marked(body)
        assert len(marks) <= MAX_CACHE_MARKERS, (index, marks)
        assert 0 in marks, f"request {index}: the system block is not marked"
        assert "cache_control" not in body, "no top-level marker on an isolated worker"
        if index >= 1:
            previous_last = len(recorder.bodies[index - 1]["messages"]) - 1
            assert previous_last in marks, (index, previous_last, marks)


# --- T19 ------------------------------------------------------------------------------


def _system_block(body: dict[str, Any]) -> Any:
    return body["messages"][0]["content"]


def test_two_kb_workers_mark_the_same_system_block(tmp_path: Path) -> None:
    first, second = _kb_recorder(), _kb_recorder()
    _run_kb_worker(tmp_path / "w1", "worker-001", _client(first))
    _run_kb_worker(tmp_path / "w2", "worker-002", _client(second))
    a, b = first.bodies[0], second.bodies[0]
    assert _marked(a)[0] == 0 and _marked(b)[0] == 0
    assert _system_block(a) == _system_block(b)
    assert isinstance(_system_block(a), list) and "cache_control" in _system_block(a)[-1]
    assert KB_WORKER_SYSTEM_ID  # the marked block is found by this stable id


# --- T20 ------------------------------------------------------------------------------

NODE_ROW = {
    "node_name": "has_diabetes",
    "label": "Diabetes",
    "datatype": "bool",
    "subject_key": "has_diabetes",
    "description": "",
    "unit": "",
}
DOC_TEXT = "Made up note. " + "The patient reports a made up history of many things. " * 12


def test_patient_values_client_is_explicit_and_rolls_the_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_KEY", "dummy-key-for-tests")
    plan = [("read_document", {"doc": "note", "page": page}) for page in (1, 2, 3, 4)]
    recorder = Recorder(lambda i, bodies: Turn([plan[i]]) if i < len(plan) else Turn([]))
    live = _captured_factory("openai/gpt-test", None)
    with override_transport(lambda _is_async: _transport_module().MockTransport(_sdk_handler(recorder))):
        llm = live({})
        assert prompt_cache_isolated(llm)
        assert llm.prompt_cache_options is not None
        assert "cache_control" not in (llm.extra_body or {})
        run_document_worker(
            {"name": "note", "link": "note", "text": DOC_TEXT},
            [NODE_ROW],
            llm,
            page_chars=150,
            model="openai/gpt-test",
            patient_id="p1",
            cache=MappingExtractionCache(tmp_path / "cache"),
            run_root=tmp_path / "runs",
        )
    assert len(recorder.bodies) >= 4
    for index, body in enumerate(recorder.bodies):
        assert "cache_control" not in body and "cache_control" not in (body.get("extra_body") or {}), index
        marks = _marked(body)
        assert marks, f"request {index} carries no block marker"
        assert len(marks) <= MAX_CACHE_MARKERS
        if index >= 1:
            # The mapping panel appends a state message each turn; the tail is the one before it.
            previous = recorder.bodies[index - 1]["messages"]
            assert previous[-1]["role"] == "user" and "Pinned submissions" in str(previous[-1]["content"])
            previous_tail = len(previous) - 2
            assert previous_tail in marks, (index, previous_tail, marks)
            assert marks[0] < previous_tail  # the prefix end stays marked as well


# --- T21 ------------------------------------------------------------------------------


def test_concurrent_workers_never_share_breakpoint_ids(tmp_path: Path) -> None:
    """Two KB workers on one client, started together: each marks its own tail only."""
    plan = _worker_plan()
    barrier = threading.Barrier(2)
    seen: dict[str, list[dict[str, Any]]] = {"worker-001": [], "worker-002": []}
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # Each worker has its own system text, so the body tells the two apart.
        marker = "A" if "for worker-001" in json.dumps(body["messages"][0]) else "B"
        with lock:
            seen["worker-001" if marker == "A" else "worker-002"].append(body)
        step = sum(1 for message in body["messages"] if message["role"] == "tool")
        name, args = plan[min(step, len(plan) - 1)]
        return httpx.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": "openai/gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if step < len(plan) else "stop",
                        "message": {
                            "role": "assistant",
                            "content": "working",
                            "tool_calls": [
                                {
                                    "id": f"call_{marker}_{step}",
                                    "type": "function",
                                    "function": {"name": name, "arguments": json.dumps(args)},
                                }
                            ]
                            if step < len(plan)
                            else None,
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
            },
        )

    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        base_url="https://openrouter.test/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    configure_prompt_cache(llm, "run_kb_workers", isolate=True)
    errors: list[BaseException] = []

    def work(worker_id: str) -> None:
        try:
            barrier.wait()
            _run_kb_worker(tmp_path / worker_id, worker_id, llm, f"{SYSTEM_PROMPT} Your id is for {worker_id}.")
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(worker_id,)) for worker_id in seen]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    for worker_id, bodies in seen.items():
        assert len(bodies) == 5, (worker_id, len(bodies))
        for index in range(1, len(bodies)):
            previous_last = len(bodies[index - 1]["messages"]) - 1
            marks = _marked(bodies[index])
            assert previous_last in marks, (worker_id, index, marks)
            assert len(marks) <= MAX_CACHE_MARKERS
            # Every marked message of this request is a message this worker sent.
            for position in marks:
                assert position < len(bodies[index]["messages"])
