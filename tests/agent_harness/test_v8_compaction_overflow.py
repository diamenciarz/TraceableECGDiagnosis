"""V8 lead compaction: kept tool results are bounded and no request overflows.

Evidence: run_20261130_235430 stopped at turn 71 with context_length_exceeded.
Three kept ask_sections results of about 1 MB each were sent verbatim.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from agent_harness.context import ContextEditingMiddleware
from agent_harness.context_clear import (
    TRIM_NOTICE,
    ContextWindowExceeded,
    estimate_lead_request_size,
    kept_result_budget_tokens,
    message_text,
    reset_trigger_tokens,
)
from ecgpipeline.paths import REPO_ROOT
from run_records.log import read_run_log
from graph_building.v7_context import (
    BuilderCommittedWrites,
    BuilderStatePanel,
    builder_closed_work,
    builder_context_kwargs,
    builder_handoff_policy,
)

WINDOW = 524_288
MODEL_WINDOW = 1_050_000
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "v8_run_20261130" / "turn70_tail.json"
V8_CONFIG = REPO_ROOT / "data" / "graph_building" / "agents" / "V8" / "config.yaml"
RESULT_BYTES = 1_500_000
NOTICE_HEAD = TRIM_NOTICE.split("{tool}")[0]


class OverflowError400(RuntimeError):
    """Stands in for OpenAI 400 context_length_exceeded."""


def _ask_args(prefix: str) -> dict[str, Any]:
    return {"requests": [{"section_id": f"{prefix}/{n}"} for n in range(1, 4)]}


def _big_result(seed: str, size: int = RESULT_BYTES) -> str:
    unit = json.dumps({"results": [{"section_id": seed, "ok": True, "answers": "x" * 90}]})
    return (unit * (size // len(unit) + 1))[:size]


class _FakeLead(BaseChatModel):
    """Records each request; raises when the request is over the window."""

    run_path: Path
    window: int
    script: list[list[dict[str, Any]]]
    requests: list[dict[str, Any]] = []
    turn: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-lead"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_FakeLead":
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        estimate = estimate_lead_request_size(list(messages))["total"]
        self.requests.append({"messages": list(messages), "estimate": estimate})
        if estimate >= self.window:
            raise OverflowError400("context_length_exceeded")
        row = {
            "prompt_tokens": estimate,
            "context_length": MODEL_WINDOW,
            "category": "tools",
            "role": "builder",
            "turn": self.turn,
        }
        with (self.run_path / "cost.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        calls = self.script[self.turn] if self.turn < len(self.script) else []
        self.turn += 1
        message = AIMessage(content="done" if not calls else "", tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=message)])


def _ask_tool() -> StructuredTool:
    def ask_sections(requests: list) -> str:
        return _big_result(str(requests[0]["section_id"]))

    return StructuredTool.from_function(
        ask_sections, name="ask_sections", description="Ask sections."
    )


def _middleware(run_path: Path) -> ContextEditingMiddleware:
    prefs = run_path / "preferences.json"
    prefs.write_text(json.dumps({"builder_context_tokens": WINDOW}), encoding="utf-8")
    (run_path / "source_selection.json").write_text(
        json.dumps({"files": [{"name": "Doc", "version": "V1", "sections": [0]}]}), encoding="utf-8"
    )
    config = yaml.safe_load(V8_CONFIG.read_text(encoding="utf-8"))
    return ContextEditingMiddleware(
        run_path,
        handoff=builder_handoff_policy(run_path),
        state_panel=BuilderStatePanel(
            run_path,
            context_length=MODEL_WINDOW,
            context_cap_path=prefs,
        ),
        committed_writes=BuilderCommittedWrites(run_path),
        closed_work=builder_closed_work(run_path),
        context_length=MODEL_WINDOW,
        **builder_context_kwargs(config),
    )


def _calls(turn: int, count: int) -> list[dict[str, Any]]:
    return [
        {"id": f"call_{turn}_{n}", "name": "ask_sections", "args": _ask_args(f"Doc{turn}{n}")}
        for n in range(count)
    ]


def _run(run_path: Path, *, system: str = "System prompt.") -> _FakeLead:
    model = _FakeLead(
        run_path=run_path,
        window=WINDOW,
        script=[_calls(1, 3), _calls(2, 3)],
        requests=[],
    )
    agent = create_agent(
        model,
        [_ask_tool()],
        system_prompt=SystemMessage(content=system),
        middleware=[_middleware(run_path)],
    )
    agent.invoke({"messages": [HumanMessage(content="Build the graph.")]})
    return model


def test_no_request_over_window_and_trim_notice_present(tmp_path: Path) -> None:
    model = _run(tmp_path)
    assert len(model.requests) == 3
    reset_at = reset_trigger_tokens(WINDOW)
    assert reset_at is not None
    for row in model.requests:
        assert row["estimate"] < WINDOW, "request over window"
    for row in model.requests[1:]:
        assert row["estimate"] < reset_at, "request at or over the reset mark"
    results = [
        message_text(m.content)
        for m in model.requests[-1]["messages"]
        if isinstance(m, ToolMessage)
    ]
    notices = [text for text in results if text.startswith(NOTICE_HEAD)]
    assert notices, "no trim notice in a post-reset request"
    first = notices[0]
    assert "ask_sections result" in first
    assert f"{RESULT_BYTES} bytes" in first
    assert f"~{RESULT_BYTES // 4} tokens" in first
    assert "ask_sections with the same section_ids" in first
    assert "Doc" in first and "/1" in first


def test_replay_turn70_tail(tmp_path: Path) -> None:
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))
    messages: list[Any] = [SystemMessage(content="System."), HumanMessage(content="Build.")]
    originals: dict[str, int] = {}
    for row in rows:
        if row["type"] == "ai":
            messages.append(AIMessage(content="", tool_calls=row["tool_calls"]))
            continue
        text = row["content"]
        full = (text * (row["original_bytes"] // len(text) + 1))[: row["original_bytes"]]
        originals[row["tool_call_id"]] = len(full.encode("utf-8"))
        messages.append(
            ToolMessage(content=full, name=row["name"], tool_call_id=row["tool_call_id"])
        )
    middleware = _middleware(tmp_path)
    kept, _removed, kept_count = middleware._reset(messages)
    assert kept_count == 3
    tools = [m for m in kept if isinstance(m, ToolMessage)]
    assert len(tools) == 3
    budget = kept_result_budget_tokens(WINDOW, middleware.clear_low_tokens, middleware.keep_pairs)
    total = estimate_lead_request_size(kept)["total"]
    assert total <= middleware.clear_low_tokens + 10_000, "kept tail over budget"
    for message in tools:
        text = message_text(message.content)
        assert len(text) // 4 <= budget + 600
        assert text.startswith(NOTICE_HEAD)
        assert f"{originals[message.tool_call_id]} bytes" in text
        assert "ask_sections with the same section_ids" in text
    joined = "\n".join(message_text(m.content) for m in tools)
    for section_id in (
        "AHA_Standard_Statements_2007_PartII/V1/3",
        "Fourth_Definition_of_MI_2018/V2/38",
        "ECG_Emergency_Decision_Making/V1/13",
    ):
        assert section_id in joined


def test_guard_raises_when_prefix_too_big(tmp_path: Path) -> None:
    system = "x" * (WINDOW * 4 + 1000)
    model = _FakeLead(run_path=tmp_path, window=WINDOW, script=[_calls(1, 1)], requests=[])
    agent = create_agent(
        model,
        [_ask_tool()],
        system_prompt=SystemMessage(content=system),
        middleware=[_middleware(tmp_path)],
    )
    with pytest.raises(ContextWindowExceeded):
        agent.invoke({"messages": [HumanMessage(content="Build.")]})
    assert model.requests == []


def _pairs(count: int, size: int) -> list[Any]:
    messages: list[Any] = [HumanMessage(content="Build the graph.")]
    for n in range(count):
        call_id = f"call_{n}"
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {"id": call_id, "name": "ask_sections", "args": _ask_args(f"Doc{n}")}
                ],
            )
        )
        messages.append(
            ToolMessage(
                content=_big_result(f"Doc{n}", size),
                name="ask_sections",
                tool_call_id=call_id,
            )
        )
    return messages


def test_stage2_trims_kept_pairs_when_clearing_older_pairs_is_not_enough(
    tmp_path: Path,
) -> None:
    """5 results of ~55k tokens: above the high mark (220k), below the reset mark.

    Stage 1 drops the two older pairs; the three kept pairs (165k) are still
    above the low mark (120k), so stage 2 must trim them to 40k tokens each.
    """
    middleware = _middleware(tmp_path)
    middleware.set_request_overhead("System prompt.", [])
    messages = _pairs(5, 220_000)
    start = estimate_lead_request_size(messages)["total"]
    assert 220_000 <= start < reset_trigger_tokens(WINDOW)
    update = middleware.before_model({"messages": messages})
    assert update is not None
    out = [m for m in update["messages"] if not isinstance(m, RemoveMessage)]
    results = [message_text(m.content) for m in out if isinstance(m, ToolMessage)]
    live = [text for text in results if text.startswith(NOTICE_HEAD)]
    assert len(live) == 3, "kept pairs were not trimmed by stage 2"
    assert estimate_lead_request_size(out)["total"] <= middleware.clear_low_tokens + 10_000
    events = read_run_log(tmp_path)
    assert any(
        e.get("event") == "context_cleared" and e.get("stage") == 2 for e in events
    )


def test_fixed_overhead_is_counted_before_the_first_model_call(tmp_path: Path) -> None:
    """System prompt and tools count in the very first before_model estimate."""
    middleware = _middleware(tmp_path)
    assert middleware._fixed_tokens == 0
    system = "S" * (4 * 450_000)
    middleware.set_request_overhead(system, [])
    assert middleware._fixed_tokens == 450_000
    messages = _pairs(1, 200_000)
    reset_at = reset_trigger_tokens(WINDOW)
    assert estimate_lead_request_size(messages)["total"] < reset_at
    update = middleware.before_model({"messages": messages})
    assert update is not None, "reset did not fire on the first before_model"
    assert any(e.get("event") == "context_compacted" for e in read_run_log(tmp_path))
