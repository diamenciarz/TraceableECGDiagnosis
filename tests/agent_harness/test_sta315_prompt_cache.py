"""STA-315: explicit prompt cache is the V7 default; V5/V6 payloads match master."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_harness.prompt_cache import (
    run_route_suffix,
    PROMPT_CACHE_MODE_EXPLICIT,
    PROMPT_CACHE_TTL,
    arm_prefix_breakpoint,
    cache_payload_slice,
    configure_builder_prompt_cache,
    configure_prompt_cache,
    enable_worker_tail_cache,
    prompt_cache_isolated,
    set_kb_cache_breakpoint,
)
from graph_building.context_editing import (
    MAX_CACHE_MARKERS,
    assemble_cache_markers,
    tail_cache_host_id,
)
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from ecgpipeline.paths import REPO_ROOT
from run_records.context import bound_agent

GOLDEN = Path(__file__).resolve().parent / "goldens" / "master_prompt_cache_payloads.json"
V5_BUILDER_RUN = REPO_ROOT / "data" / "graph_building" / "agents" / "V5" / "run.py"
V7_BUILDER_RUN = REPO_ROOT / "data" / "graph_building" / "agents" / "V7" / "run.py"
V8_REASONING_RUN = REPO_ROOT / "data" / "reasoning_agents" / "V8" / "run.py"
V8_TURN_LOOP = REPO_ROOT / "src" / "reasoning" / "turn_loop.py"
LEAD_WORKER = REPO_ROOT / "src" / "reasoning" / "lead_worker.py"


def _dump(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _builder_messages() -> list:
    return [
        SystemMessage(content="You write the knowledge base.", id="sys"),
        HumanMessage(content="Build the graph from the books.", id="task"),
        AIMessage(
            content="reading",
            id="ai1",
            tool_calls=[{
                "name": "get_sections",
                "id": "g1",
                "args": {"file": "Book"},
                "type": "tool_call",
            }],
        ),
        ToolMessage(
            content="section body " * 3,
            name="get_sections",
            tool_call_id="g1",
            id="sec",
        ),
    ]


def _reasoning_messages() -> list:
    return [
        SystemMessage(content="Review one recording.", id="reasoning-system"),
        HumanMessage(content="Write the diagnostic ECG report.", id="reasoning-task"),
    ]


def _worker_messages() -> list:
    return [
        SystemMessage(content="Worker system.", id="reasoning-worker-system"),
        HumanMessage(content="Shared case facts.", id="reasoning-worker-case"),
        HumanMessage(content="Inspect STEMI.", id="own"),
    ]


def _implicit() -> ResilientChatOpenAI:
    return ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        extra_body={"cache_control": {"type": "ephemeral"}},
    )


def _explicit(*, isolate: bool, session_id: str = "run_master") -> ResilientChatOpenAI:
    model = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        extra_body={"cache_control": {"type": "ephemeral"}},
    )
    configure_prompt_cache(model, session_id, isolate=isolate)
    return model


def _breakpoint_texts(payload: dict) -> list[str]:
    found: list[str] = []
    for message in payload["messages"]:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and "prompt_cache_breakpoint" in block:
                found.append(str(block.get("text") or ""))
    return found


def _text_for_id(messages: list, message_id: str | None) -> str:
    if not message_id:
        return ""
    for message in messages:
        if str(getattr(message, "id", None) or "") != message_id:
            continue
        content = message.content
        if isinstance(content, str):
            return content
        return str(content or "")
    return ""


def _tool_step(index: int) -> list:
    return [
        AIMessage(
            content="",
            id=f"ai{index}",
            tool_calls=[{
                "name": "inspect",
                "id": f"c{index}",
                "args": {"n": index},
                "type": "tool_call",
            }],
        ),
        ToolMessage(
            content=f"tool result {index} " * 3,
            name="inspect",
            tool_call_id=f"c{index}",
            id=f"tool{index}",
        ),
    ]


def _has_top_level_cache_control(payload: dict) -> bool:
    if "cache_control" in payload:
        return True
    extra = payload.get("extra_body") or {}
    return "cache_control" in extra


def _strip_block_cache_control(payload: dict) -> dict:
    """V7 isolated payloads add Anthropic cache_control on breakpoint blocks."""
    copied = json.loads(json.dumps(payload))
    for message in copied.get("messages") or []:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict):
                block.pop("cache_control", None)
    return copied


def _has_block_cache_control(payload: dict) -> bool:
    for message in payload.get("messages") or []:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if (
                isinstance(block, dict)
                and "prompt_cache_breakpoint" in block
                and block.get("cache_control") == {"type": "ephemeral"}
            ):
                return True
    return False


def test_v5_v6_request_bodies_match_master_snapshot() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    set_kb_cache_breakpoint(("task", "sec"))
    implicit = _implicit()
    assert cache_payload_slice(implicit._get_request_payload(_builder_messages())) == (
        golden["v5_implicit_ignores_armed_ids"]
    )
    set_kb_cache_breakpoint(("reasoning-task",))
    assert cache_payload_slice(implicit._get_request_payload(_reasoning_messages())) == (
        golden["v5_reasoning_implicit"]
    )
    assert cache_payload_slice(implicit._get_request_payload(_reasoning_messages())) == (
        golden["v6_reasoning_implicit"]
    )
    set_kb_cache_breakpoint(("reasoning-worker-case",))
    assert cache_payload_slice(implicit._get_request_payload(_worker_messages())) == (
        golden["v5_reasoning_worker_implicit"]
    )

    set_kb_cache_breakpoint(("task", "sec"))
    builder = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        extra_body={"cache_control": {"type": "ephemeral"}},
    )
    configure_builder_prompt_cache(builder, "run_master")
    assert prompt_cache_isolated(builder) is False
    assert cache_payload_slice(builder._get_request_payload(_builder_messages())) == (
        golden["v5_builder_explicit"]
    )
    assert _dump(cache_payload_slice(builder._get_request_payload(_builder_messages()))) == (
        _dump(golden["v5_builder_explicit"])
    )


def test_v7_builder_lead_payload_matches_v5_explicit() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    set_kb_cache_breakpoint(("task", "sec"))
    v7 = _explicit(isolate=True, session_id="run_master")
    live = cache_payload_slice(v7._get_request_payload(_builder_messages()))
    assert _has_block_cache_control(live)
    assert _strip_block_cache_control(live) == golden["v5_builder_explicit"]
    assert not _has_top_level_cache_control(live)


def test_v7_reasoning_lead_payload_has_prefix_breakpoint_and_no_top_level() -> None:
    llm = _explicit(isolate=True, session_id="run_v7")
    messages = _reasoning_messages()
    with bound_agent(Path("."), agent_id="V7", role="lead"):
        set_kb_cache_breakpoint(("reasoning-task",))
        payload = llm._get_request_payload(messages)
    assert not _has_top_level_cache_control(payload)
    assert payload["prompt_cache_options"] == {"mode": PROMPT_CACHE_MODE_EXPLICIT, "ttl": PROMPT_CACHE_TTL}
    key = payload["prompt_cache_key"]
    assert key.startswith("run_v7:") and key.endswith(":lead")
    assert key == f"run_v7:{run_route_suffix(Path('.'), 'lead')}"
    assert _breakpoint_texts(payload) == ["Write the diagnostic ECG report."]
    system = next(item for item in payload["messages"] if item["role"] == "system")
    assert isinstance(system["content"], str)
    task = next(item for item in payload["messages"] if item["role"] == "user")
    blocks = task["content"]
    assert isinstance(blocks, list)
    assert any(
        isinstance(block, dict) and block.get("cache_control") == {"type": "ephemeral"}
        for block in blocks
    )


def test_v7_reasoning_worker_marks_shared_prefix() -> None:
    llm = _explicit(isolate=True, session_id="run_v7")
    prefix = _worker_messages()[:2]
    messages = _worker_messages()
    with bound_agent(Path("."), agent_id="worker-1", role="worker"):
        arm_prefix_breakpoint(prefix)
        payload = llm._get_request_payload(messages)
    assert not _has_top_level_cache_control(payload)
    assert _breakpoint_texts(payload) == ["Shared case facts."]
    own = next(item for item in payload["messages"] if item.get("content") == "Inspect STEMI.")
    assert isinstance(own["content"], str)


def test_v7_worker_multistep_marks_prefix_and_previous_tail() -> None:
    llm = _explicit(isolate=True, session_id="run_v7")
    prefix = _worker_messages()[:2]
    history = list(_worker_messages())
    previous_tail_text: str | None = None
    with bound_agent(Path("."), agent_id="worker-1", role="worker"):
        arm_prefix_breakpoint(prefix)
        enable_worker_tail_cache(assemble_cache_markers, prefix=prefix)
        for step in range(4):
            payload = llm._get_request_payload(history)
            marks = _breakpoint_texts(payload)
            assert "Shared case facts." in marks
            assert len(marks) <= MAX_CACHE_MARKERS
            if previous_tail_text is not None:
                assert previous_tail_text in marks
            previous_tail_text = _text_for_id(history, tail_cache_host_id(history))
            history.extend(_tool_step(step))
    assert previous_tail_text is not None


def test_concurrent_lead_and_worker_never_share_breakpoint_ids(tmp_path: Path) -> None:
    llm = _explicit(isolate=True, session_id="run_v7")
    barrier = threading.Barrier(2)
    results: dict[str, dict] = {}
    errors: list[BaseException] = []

    def lead() -> None:
        try:
            with bound_agent(tmp_path, agent_id="V7", role="lead"):
                set_kb_cache_breakpoint(("reasoning-task",))
                barrier.wait()
                results["lead"] = llm._get_request_payload(_reasoning_messages())
        except BaseException as exc:
            errors.append(exc)

    def worker() -> None:
        try:
            with bound_agent(tmp_path, agent_id="worker-1", role="worker"):
                arm_prefix_breakpoint(_worker_messages()[:2])
                barrier.wait()
                results["worker"] = llm._get_request_payload(_worker_messages())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=lead), threading.Thread(target=worker)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert _breakpoint_texts(results["lead"]) == ["Write the diagnostic ECG report."]
    assert _breakpoint_texts(results["worker"]) == ["Shared case facts."]
    assert "Shared case facts." not in _breakpoint_texts(results["lead"])
    assert "Write the diagnostic ECG report." not in _breakpoint_texts(results["worker"])
    lead_marks = _breakpoint_texts(results["lead"])
    worker_marks = _breakpoint_texts(results["worker"])
    worker_tail = _text_for_id(_worker_messages(), tail_cache_host_id(_worker_messages()))
    lead_tail = _text_for_id(_reasoning_messages(), tail_cache_host_id(_reasoning_messages()))
    assert worker_tail not in lead_marks
    assert lead_tail not in worker_marks


def test_concurrent_lead_and_rolling_worker_never_share_breakpoint_ids(tmp_path: Path) -> None:
    llm = _explicit(isolate=True, session_id="run_v7")
    barrier = threading.Barrier(2)
    results: dict[str, dict] = {}
    errors: list[BaseException] = []

    def lead() -> None:
        try:
            with bound_agent(tmp_path, agent_id="V7", role="lead"):
                set_kb_cache_breakpoint(("reasoning-task",))
                barrier.wait()
                results["lead"] = llm._get_request_payload(_reasoning_messages())
        except BaseException as exc:
            errors.append(exc)

    def worker() -> None:
        try:
            with bound_agent(tmp_path, agent_id="worker-1", role="worker"):
                enable_worker_tail_cache(assemble_cache_markers, prefix=_worker_messages()[:2])
                barrier.wait()
                results["worker"] = llm._get_request_payload(_worker_messages())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=lead), threading.Thread(target=worker)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    lead_marks = _breakpoint_texts(results["lead"])
    worker_marks = _breakpoint_texts(results["worker"])
    assert "Write the diagnostic ECG report." in lead_marks
    assert "Shared case facts." in worker_marks
    assert "Inspect STEMI." in worker_marks
    assert not set(lead_marks) & set(worker_marks)
    worker_tail = _text_for_id(_worker_messages(), tail_cache_host_id(_worker_messages()))
    lead_tail = _text_for_id(_reasoning_messages(), tail_cache_host_id(_reasoning_messages()))
    assert worker_tail not in lead_marks
    assert lead_tail not in worker_marks
    assert not _has_top_level_cache_control(results["lead"])
    assert not _has_top_level_cache_control(results["worker"])


def test_concurrent_kb_workers_never_share_breakpoint_ids(tmp_path: Path) -> None:
    """Two KB section workers (system message id ``KB_WORKER_SYSTEM_ID``) on one client."""
    from graph_building.lead_worker import KB_WORKER_SYSTEM_ID

    llm = _explicit(isolate=True, session_id="run_kb")
    barrier = threading.Barrier(2)
    results: dict[str, list[dict]] = {"worker-1": [], "worker-2": []}
    errors: list[BaseException] = []

    def history(name: str, steps: int) -> list:
        messages = [
            SystemMessage(content="KB worker system.", id=KB_WORKER_SYSTEM_ID),
            HumanMessage(content=f"Task of {name}.", id=f"task-{name}"),
        ]
        for step in range(steps):
            messages.extend(_tool_step(step))
            messages[-2].id = f"{name}-ai{step}"
            messages[-1].id = f"{name}-tool{step}"
        return messages

    def worker(name: str) -> None:
        try:
            with bound_agent(tmp_path / name, agent_id=name, role="worker"):
                enable_worker_tail_cache(assemble_cache_markers, prefix=[history(name, 0)[0]])
                barrier.wait()
                for steps in range(3):
                    results[name].append(llm._get_request_payload(history(name, steps)))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(name,)) for name in results]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    marks = {name: [_breakpoint_texts(payload) for payload in payloads] for name, payloads in results.items()}
    for name, rows in marks.items():
        assert all("KB worker system." in row and len(row) <= MAX_CACHE_MARKERS for row in rows)
        assert any(f"Task of {name}." in row for row in rows)
    for row in marks["worker-1"]:
        assert "Task of worker-2." not in row
    for row in marks["worker-2"]:
        assert "Task of worker-1." not in row
    # The second request marks the first request's tail again.
    assert _text_for_id(history("worker-1", 1), tail_cache_host_id(history("worker-1", 0))) in marks["worker-1"][1]


def test_v5_worker_thread_still_reads_process_fallback(tmp_path: Path) -> None:
    llm = _explicit(isolate=False, session_id="run_v5")
    barrier = threading.Barrier(2)
    results: dict[str, list[str]] = {}

    def lead() -> None:
        with bound_agent(tmp_path, agent_id="V5", role="lead"):
            set_kb_cache_breakpoint(("task",))
            barrier.wait()
            results["lead"] = _breakpoint_texts(llm._get_request_payload(_builder_messages()[:2]))

    def worker() -> None:
        with bound_agent(tmp_path, agent_id="worker-1", role="worker"):
            barrier.wait()
            results["worker"] = _breakpoint_texts(llm._get_request_payload(_builder_messages()[:2]))

    threads = [threading.Thread(target=lead), threading.Thread(target=worker)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results["lead"] == ["Build the graph from the books."]
    assert results["worker"] == ["Build the graph from the books."]


def test_v7_packages_opt_in_v5_v6_do_not() -> None:
    assert "configure_prompt_cache" in V7_BUILDER_RUN.read_text(encoding="utf-8")
    assert "isolate=True" in V7_BUILDER_RUN.read_text(encoding="utf-8")
    assert "configure_prompt_cache" not in V5_BUILDER_RUN.read_text(encoding="utf-8")
    v8_reasoning = V8_REASONING_RUN.read_text(encoding="utf-8")
    assert "configure_prompt_cache" in v8_reasoning
    assert "isolate=True" in v8_reasoning
    worker = LEAD_WORKER.read_text(encoding="utf-8")
    assert "enable_worker_tail_cache" in worker
    assert "assemble_cache_markers" in worker
    assert "prompt_cache_isolated" in worker
    lead_loop = V8_TURN_LOOP.read_text(encoding="utf-8")
    assert "enable_worker_tail_cache" in lead_loop
    assert "assemble_cache_markers" in lead_loop
