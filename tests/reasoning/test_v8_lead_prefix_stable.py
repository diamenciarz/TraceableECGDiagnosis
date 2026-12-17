"""V8 lead request N+1 is a byte-identical extension of request N.

Real wiring: ``run_turn_loop`` with the V8 harness middleware, the V8 lead
tools (decide, write_report, wait_for_workers, worker_status) and the V8
context code. Only the model is a local fake. Each request the fake receives is
serialized with the same OpenAI payload builder the production client uses, so
the comparison is on bytes, not on message objects.

Measured on a real run (evaluation run aafc8c9d..., attempt at-0b4db9b1...):
committed ``decide`` results were re-stubbed on every turn, so the text of every
stub changed each turn and the provider cache kept only the system prompt and
tool head.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import Field

from agent_harness.context import ContextEditingMiddleware
from agent_harness.context_clear import STATE_MESSAGE_ID, is_cleared_stub
from agent_harness.tool_contracts import ToolContractSpec
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from reasoning.context_editing import (
    reasoning_context_kwargs,
    reasoning_injections,
)
from reasoning.harness import (
    LONG_QT_ID,
    STEMI_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    seed_zero_beat_run,
)
from reasoning.preclose import STATUS_OPEN
from reasoning.run_state import LEDGER_STORE, discard_reasoning_run_state
from reasoning.turn_loop import (
    load_package_config,
    package_extra_tools,
    run_turn_loop,
)
from graph_building.run_state import thaw
from run_records.log import read_run_log

WINDOW = 100_000
CLEAR_PROMPT = 60_000
RESET_PROMPT = 85_000
DELIBERATE_EVENTS = frozenset({"context_cleared", "context_compacted", "context_trimmed"})


def _reopen_all(state) -> None:
    with state.write("reopen") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        rows = dict(ledger.get("rows") or {})
        for dx_id in (STEMI_ID, LONG_QT_ID):
            row = dict(rows.get(dx_id) or {})
            row["status"] = STATUS_OPEN
            row["decided_by"] = ""
            row["evidence_ids"] = []
            row["note"] = ""
            rows[dx_id] = row
        ledger["rows"] = rows
        tx.replace(LEDGER_STORE, ledger)


def _decide(dx_id: str, call_id: str, thought: str) -> BaseMessage:
    return ai_tool_call(
        "decide",
        {
            "diagnosis": dx_id,
            "status": "undetermined",
            "beats": "all",
            "missing": ["age"],
            "evidence_items": [
                {
                    "direction": "caveat",
                    "claim": f"No analysable beats for {dx_id}.",
                    "refs": [f"rule:{dx_id.lower()}_rule@all"],
                }
            ],
        },
        thought=thought,
        call_id=call_id,
    )


def _with_prompt(message: BaseMessage, prompt_tokens: int) -> BaseMessage:
    """The billed prompt size the middleware reads on the next turn."""
    return message.model_copy(
        update={
            "response_metadata": {
                "token_usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 8,
                    "cost": 0,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }
            }
        }
    )


class RecordingLead(ScriptedChatModel):
    """Scripted lead that keeps the serialized bytes of every request it gets."""

    serializer: Any = None
    run_dir: Any = None
    requests: list[list[bytes]] = Field(default_factory=list)
    tools_per_request: list[list[str]] = Field(default_factory=list)
    deliberate_before: list[int] = Field(default_factory=list)
    pending_tools: list[str] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        super().bind_tools(tools, **kwargs)
        self.pending_tools = list(self.captured_tool_names)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        payload = self.serializer._get_request_payload(list(messages))
        self.requests.append(
            [
                json.dumps(item, sort_keys=True, ensure_ascii=False).encode("utf-8")
                for item in payload["messages"]
            ]
        )
        self.tools_per_request.append(list(self.pending_tools))
        events = [
            row
            for row in read_run_log(Path(self.run_dir))
            if str(row.get("event") or "") in DELIBERATE_EVENTS
        ]
        self.deliberate_before.append(len(events))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _lead_script() -> list[BaseMessage]:
    return [
        ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID]}, call_id="c-inspect-stemi"),
        _decide(STEMI_ID, "c-decide-stemi", "Close STEMI."),
        ai_tool_call("inspect_diagnosis", {"diagnoses": [LONG_QT_ID]}, call_id="c-inspect-lqt"),
        _decide(LONG_QT_ID, "c-decide-lqt", "Close Long QT."),
        ai_tool_call("wait_for_workers", {}, call_id="c-wait-1"),
        ai_tool_call("worker_status", {}, call_id="c-status-1"),
        ai_tool_call("wait_for_workers", {}, call_id="c-wait-2"),
        ai_tool_call("worker_status", {}, call_id="c-status-2"),
        ai_tool_call(
            "write_report",
            {"section": "findings", "markdown": "Both rows stay undetermined."},
            call_id="c-findings",
        ),
        # Billed prompt over the high mark: the next request clears (deliberate).
        _with_prompt(
            ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID]}, call_id="c-inspect-2"),
            CLEAR_PROMPT,
        ),
        ai_tool_call("worker_status", {}, call_id="c-status-3"),
        # Billed prompt over 80 % of the window: the next request resets (deliberate).
        _with_prompt(
            ai_tool_call("inspect_diagnosis", {"diagnoses": [LONG_QT_ID]}, call_id="c-inspect-3"),
            RESET_PROMPT,
        ),
        ai_tool_call("worker_status", {}, call_id="c-status-4"),
        ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID]}, call_id="c-inspect-4"),
        ai_tool_call("worker_status", {}, call_id="c-status-5"),
        ai_tool_call("inspect_diagnosis", {"diagnoses": [LONG_QT_ID]}, call_id="c-inspect-5"),
        ai_tool_call("worker_status", {}, call_id="c-status-6"),
        ai_stop("Done."),
    ]


def _run_lead(tmp_path: Path) -> tuple[RecordingLead, Any]:
    config = load_package_config("V8")
    config["context_length"] = WINDOW
    config["max_iterations"] = 40
    config["context_editing"] = {
        **dict(config.get("context_editing") or {}),
        "clear_high_tokens": 50_000,
        "clear_low_tokens": 10,
        "keep_pairs": 2,
    }
    state, fixture = seed_zero_beat_run(tmp_path / "prefix-run", config=config)
    _reopen_all(state)
    extras = package_extra_tools(
        state,
        agent_name="V8",
        config=config,
        llm=None,
        graph=fixture.graph,
        recording_id="uploaded:demo/zero_beat_039c",
        graph_label="run_x/Graph.graphml",
        slot_range="all",
    )
    handoff, panel, writes, closed = reasoning_injections(state, config=config)
    middleware = ContextEditingMiddleware(
        state.run_dir,
        handoff=handoff,
        state_panel=panel,
        committed_writes=writes,
        closed_work=closed,
        context_length=config.get("context_length"),
        **reasoning_context_kwargs(config),
    )
    lead = RecordingLead(
        responses=_lead_script(),
        serializer=ResilientChatOpenAI(model="openai/gpt-test", api_key="test"),
        run_dir=str(state.run_dir),
    )
    run_turn_loop(
        state,
        llm=lead,
        model_name="fake-test-model",
        agent_name="V8",
        config=config,
        extra_tools=extras,
        tool_contract=ToolContractSpec(),
        middleware=middleware,
        graph=fixture.graph,
        recording_id="uploaded:demo/zero_beat_039c",
        graph_label="run_x/Graph.graphml",
        slot_range="all",
    )
    return lead, state


def _state_message_is_last(request: list[bytes]) -> bool:
    return STATE_MESSAGE_ID.encode() not in request[-1] and b"Case facts" in request[-1]


def test_lead_request_extends_previous_request_byte_for_byte(tmp_path: Path) -> None:
    lead, state = _run_lead(tmp_path)
    try:
        requests = lead.requests
        assert len(requests) >= 15, len(requests)
        events = [
            str(row.get("event") or "")
            for row in read_run_log(Path(state.run_dir))
            if str(row.get("event") or "") in DELIBERATE_EVENTS
        ]
        # The script must really exercise a trim/clear and a reset.
        assert "context_cleared" in events, events
        assert "context_compacted" in events, events

        stable_pairs = 0
        for index in range(len(requests) - 1):
            before, after = requests[index], requests[index + 1]
            assert _state_message_is_last(before), index
            deliberate = lead.deliberate_before[index + 1] != lead.deliberate_before[index]
            if deliberate:
                continue
            # The trailing state message is rebuilt each turn. Everything before
            # it must be sent again unchanged.
            carried = before[:-1]
            assert after[: len(carried)] == carried, (
                f"request {index + 1} rewrote message "
                f"{next(i for i, (a, b) in enumerate(zip(carried, after)) if a != b)} "
                f"of request {index}"
            )
            stable_pairs += 1
        # Two deliberate edits cost two pairs; every other pair is checked.
        assert stable_pairs >= len(requests) - 1 - 3, stable_pairs
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_head_is_stable_again_after_reset(tmp_path: Path) -> None:
    lead, state = _run_lead(tmp_path)
    try:
        reset_at = next(
            index
            for index in range(1, len(lead.requests))
            if lead.deliberate_before[index] > lead.deliberate_before[index - 1]
            and b"continues after a context reset" in b"".join(lead.requests[index][:2])
        )
        after_reset = lead.requests[reset_at:]
        assert len(after_reset) >= 4
        head = after_reset[0][:2]
        for request in after_reset[1:]:
            assert request[:2] == head
        for index in range(len(after_reset) - 1):
            carried = after_reset[index][:-1]
            assert after_reset[index + 1][: len(carried)] == carried, index
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_system_prompt_and_tool_schemas_never_change_or_reorder(tmp_path: Path) -> None:
    lead, state = _run_lead(tmp_path)
    try:
        assert len(lead.tools_per_request) == len(lead.requests)
        first_tools = lead.tools_per_request[0]
        assert first_tools and "wait_for_workers" in first_tools
        assert all(tools == first_tools for tools in lead.tools_per_request)
        system = lead.requests[0][0]
        assert all(request[0] == system for request in lead.requests)
    finally:
        discard_reasoning_run_state(state.run_dir)


def _tool_result(request: list[bytes], call_id: str) -> str:
    for raw in request:
        item = json.loads(raw)
        if item.get("role") == "tool" and item.get("tool_call_id") == call_id:
            content = item["content"]
            return content if isinstance(content, str) else json.dumps(content)
    raise AssertionError(f"no result for {call_id}")


def test_committed_results_stay_whole_until_the_clear_batch_and_are_stubbed_once(
    tmp_path: Path,
) -> None:
    """RL2: a decide result is never rewritten on a quiet turn.

    Between clear batches the transcript is append-only: every request before
    the first clear carries each decide result whole and is a byte prefix of the
    next one. The first clear batch stubs them, once.
    """
    lead, state = _run_lead(tmp_path)
    try:
        first_edit = next(
            index
            for index in range(1, len(lead.requests))
            if lead.deliberate_before[index] > lead.deliberate_before[index - 1]
        )
        assert first_edit >= 8, "the script must run several quiet turns with decides first"
        decide_ids = ("c-decide-stemi", "c-decide-lqt")
        for index in range(2, first_edit):
            for call_id in decide_ids:
                if any(call_id.encode() in raw for raw in lead.requests[index]):
                    text = _tool_result(lead.requests[index], call_id)
                    assert not is_cleared_stub(text), (index, call_id, text[:80])
                    assert '"decided_by"' in text or "diagnosis" in text, text[:120]
        for index in range(first_edit - 1):
            carried = lead.requests[index][:-1]
            assert lead.requests[index + 1][: len(carried)] == carried, index
        after = lead.requests[first_edit]
        for call_id in decide_ids:
            if any(call_id.encode() in raw for raw in after):
                text = _tool_result(after, call_id)
                assert is_cleared_stub(text)
                assert text.count("Cleared decide result") == 1, text
    finally:
        discard_reasoning_run_state(state.run_dir)
