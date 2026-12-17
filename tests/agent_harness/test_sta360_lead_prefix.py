"""STA-360: lead prefix stays cacheable across turns; old wait results compact."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)

from agent_harness.context_clear import is_cleared_stub
from agent_harness.prompt_cache import (
    apply_explicit_breakpoints,
    configure_prompt_cache,
    set_kb_cache_breakpoint,
)
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from run_records.context import bound_agent
from tests.agent_harness.test_sta311_context import (
    _ai,
    _closed_work,
    _middleware,
    _tool,
)
from tests.agent_harness.test_sta315_prompt_cache import (
    _breakpoint_texts,
    _has_block_cache_control,
    _has_top_level_cache_control,
)


def _lead_llm() -> ResilientChatOpenAI:
    model = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        extra_body={"cache_control": {"type": "ephemeral"}},
    )
    configure_prompt_cache(model, "run_v7", isolate=True)
    return model


def _strip_ids(messages: list) -> list:
    stripped = []
    for message in messages:
        copied = message.model_copy(deep=True)
        copied.id = None
        stripped.append(copied)
    return stripped


def _apply(update, original: list) -> list:
    if not update:
        return list(original)
    messages = list(update["messages"])
    if messages and isinstance(messages[0], RemoveMessage):
        return messages[1:]
    return messages


def _wait_payload(*, running: int, done: bool = False, name: str = "STEMI") -> str:
    return json.dumps(
        {
            "workers": [{"id": "w-stemi", "diagnosis": name, "state": "done" if done else "running"}],
            "still_running": running,
            "done": done,
        }
    )


def test_lead_prefix_cache_survives_stripped_ids_across_turns(tmp_path: Path) -> None:
    llm = _lead_llm()
    prefix = [
        SystemMessage(content="Review one recording."),
        HumanMessage(content="Write the diagnostic ECG report."),
    ]
    later = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "wait_for_workers",
                "id": "w1",
                "args": {},
                "type": "tool_call",
            }],
        ),
        ToolMessage(
            content=_wait_payload(running=2),
            name="wait_for_workers",
            tool_call_id="w1",
        ),
        HumanMessage(content="Workers: 2 running · 14:32:01"),
    ]
    with bound_agent(tmp_path, agent_id="V7", role="lead"):
        set_kb_cache_breakpoint(())
        first = llm._get_request_payload(_strip_ids(prefix))
        second = llm._get_request_payload(_strip_ids([*prefix, *later]))
    assert not _has_top_level_cache_control(first)
    assert not _has_top_level_cache_control(second)
    assert _has_block_cache_control(first)
    assert _has_block_cache_control(second)
    assert _breakpoint_texts(first) == ["Write the diagnostic ECG report."]
    assert "Write the diagnostic ECG report." in _breakpoint_texts(second)
    assert first["messages"][0]["content"] == second["messages"][0]["content"]
    first_user = next(item for item in first["messages"] if item["role"] == "user")
    second_user = next(item for item in second["messages"] if item["role"] == "user")
    assert first_user["content"] == second_user["content"]


def test_apply_explicit_breakpoints_rearms_when_ids_are_missing(tmp_path: Path) -> None:
    llm = _lead_llm()
    messages = _strip_ids(
        [
            SystemMessage(content="Review one recording."),
            HumanMessage(content="Write the diagnostic ECG report."),
        ]
    )
    with bound_agent(tmp_path, agent_id="V7", role="lead"):
        set_kb_cache_breakpoint(("reasoning-task",))
        marked = apply_explicit_breakpoints(llm, messages)
    assert any(str(getattr(item, "id", "") or "") == "prompt-cache-task" for item in marked)
    task = next(item for item in marked if str(getattr(item, "id", "") or "") == "prompt-cache-task")
    content = task.content
    assert isinstance(content, list)
    assert any(
        isinstance(block, dict)
        and (block.get("extras") or {}).get("prompt_cache_breakpoint")
        for block in content
    )


def _wait_history() -> list:
    return [
        SystemMessage(content="Review one recording.", id="sys"),
        HumanMessage(content="Write the diagnostic ECG report.", id="task"),
        *_pair("w1", "wait_for_workers", _wait_payload(running=3)),
        *_pair("s1", "worker_status", _wait_payload(running=2)),
        *_pair("w2", "wait_for_workers", _wait_payload(running=1)),
        *_pair("s2", "worker_status", _wait_payload(running=0, done=True)),
    ]


def test_older_wait_and_status_results_are_not_rewritten_each_turn(tmp_path: Path) -> None:
    """A rewrite of an old result changes the sent prefix and loses the cache."""
    messages = _wait_history()
    middleware = _middleware(tmp_path, closed=_closed_work(ids=[]))
    result = _apply(middleware.before_model({"messages": messages}), messages)
    by_id = {
        message.tool_call_id: message
        for message in result
        if isinstance(message, ToolMessage)
    }
    for call_id in ("w1", "s1", "w2", "s2"):
        assert not is_cleared_stub(by_id[call_id].content), call_id
    assert json.loads(by_id["s2"].content)["done"] is True


def test_superseded_wait_results_go_first_in_a_deliberate_clear() -> None:
    from agent_harness.context_clear import clear_to_low_mark

    cleared, removed, cut_id = clear_to_low_mark(
        _wait_history(),
        prompt_tokens=10_000,
        low_tokens=9_990,
        keep_pairs=1,
        stub=True,
        closed_ids=set(),
    )
    by_id = {
        message.tool_call_id: message
        for message in cleared
        if isinstance(message, ToolMessage)
    }
    assert removed and removed[0] == "w1"
    assert cut_id is not None
    assert is_cleared_stub(by_id["w1"].content)
    assert "STEMI" in by_id["w1"].content
    assert not is_cleared_stub(by_id["s2"].content)


def _pair(call_id: str, name: str, content: str) -> list:
    return [_ai(call_id, name), _tool(call_id, name, content)]
