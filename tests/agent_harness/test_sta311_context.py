"""STA-311: V7 shared context middleware and batched close-clearing."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_harness.context import ClosedWork, ContextEditingMiddleware, context_editing_kwargs
from agent_harness.context_clear import (
    FINDING_RESULT_TOOLS,
    PROTECTED_CLEAR_TOOLS,
    cleared_tool_stub,
    clear_closed_section_results,
    estimate_turns_left,
    extract_section_findings,
    first_changed_message_id,
    fit_to_window,
    is_cleared_stub,
    is_trimmed_result,
    message_text,
    stage1_should_fire,
    tokens_after_edit_point,
    tokens_of_results,
)
from ecgpipeline.paths import REPO_ROOT

V5_BUILDER = REPO_ROOT / "data" / "graph_building" / "agents" / "V5" / "run.py"
V7_BUILDER = REPO_ROOT / "data" / "graph_building" / "agents" / "V7" / "run.py"
V8_REASONING = REPO_ROOT / "data" / "reasoning_agents" / "V8" / "run.py"
SRC_ROOT = REPO_ROOT / "src"
REPLAY_RUN = REPO_ROOT / "data" / "graph_building" / "runs" / "run_20261028_175641"


class _Handoff:
    def __init__(self) -> None:
        self.writes = 0

    def write(self) -> None:
        self.writes += 1


class _Panel:
    def __init__(self, prompt: int | None = 1_000, window: int | None = 1_000_000) -> None:
        self.prompt = prompt
        self.window = window
        self.logs: list[dict] = []

    def parts(self, messages=None):
        del messages
        return ["Ledger: test."]

    def window_numbers(self):
        return self.prompt, self.window, False

    def place_prefix(self, messages):
        return messages, False

    def reset_prefix(self, messages):
        del messages
        return []

    def model_facing_tools(self, tools):
        return list(tools or [])

    def publish_cache_log(self, payload):
        self.logs.append(payload)

    def merge_request_size(self, estimates):
        del estimates

    def set_turn_hint(self, turn, *, prompt_tokens=None):
        del turn, prompt_tokens


class _Writes:
    names = frozenset()

    def wrap(self, request, handler):
        return handler(request)

    async def awrap(self, request, handler):
        return await handler(request)

    stubs_in_any_clear_batch = False

    def at_clear(self, messages, *, keep_pairs):
        del keep_pairs
        return messages, []


def _call(call_id: str, name: str, args: dict | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}


def _ai(call_id: str, name: str, args: dict | None = None) -> AIMessage:
    return AIMessage(content="", id=f"ai-{call_id}", tool_calls=[_call(call_id, name, args)])


def _tool(call_id: str, name: str, content: str) -> ToolMessage:
    return ToolMessage(content=content, id=f"tm-{call_id}", tool_call_id=call_id, name=name)


def _ask(call_id: str, section_id: str, body: str) -> list:
    payload = json.dumps(
        {
            "results": [
                {
                    "section_id": section_id,
                    "ok": True,
                    "findings": [{"id": f"{call_id}-f1", "statement": body}],
                }
            ]
        }
    )
    return [
        _ai(call_id, "ask_sections"),
        _tool(call_id, "ask_sections", payload),
    ]


def _covers(content: str, closed, **_kwargs) -> bool:
    section_ids = {
        section_id for section_id, _ids in extract_section_findings(content) if section_id
    }
    return bool(section_ids) and section_ids <= set(closed)


def _closed_work(*, ids, open_count=2, turns=(3,)):
    return ClosedWork(
        closed_ids=lambda: set(ids),
        open_count=lambda: open_count,
        turns_per_closed=lambda: list(turns),
        stub_renderer=cleared_tool_stub,
        covers=_covers,
        result_tools=FINDING_RESULT_TOOLS,
    )


def _middleware(tmp_path: Path, *, closed, prompt=1_000, window=1_000_000, **kwargs):
    return ContextEditingMiddleware(
        tmp_path,
        handoff=_Handoff(),
        state_panel=_Panel(prompt=prompt, window=window),
        committed_writes=_Writes(),
        closed_work=closed,
        **kwargs,
    )


def test_v7_builder_and_reasoning_mount_the_same_class() -> None:
    builder = V7_BUILDER.read_text(encoding="utf-8")
    reasoning = V8_REASONING.read_text(encoding="utf-8")
    assert "from agent_harness.context import ContextEditingMiddleware" in builder
    assert "from agent_harness.context import ContextEditingMiddleware" in reasoning
    assert "HandoffPolicy" not in builder  # constructed via builder_* helpers
    assert "reasoning_injections" in reasoning
    assert "from reasoning.context_editing import" in reasoning
    assert "builder_closed_work" in builder
    assert "builder_handoff_policy" in builder
    assert "BuilderStatePanel" in builder
    assert "BuilderCommittedWrites" in builder


def test_v5_builder_still_uses_the_old_class() -> None:
    import inspect as py_inspect

    from graph_building.context_editing import ContextEditingMiddleware as BuilderV5
    from reasoning.context_editing import ReasoningContextEditingMiddleware

    v5_builder = V5_BUILDER.read_text(encoding="utf-8")
    assert "from graph_building.context_editing import" in v5_builder
    assert "ContextEditingMiddleware" in v5_builder
    assert "agent_harness.context" not in v5_builder
    builder_edit = py_inspect.getsource(BuilderV5._edit)
    reason_edit = py_inspect.getsource(ReasoningContextEditingMiddleware._edit)
    assert "_stage1" not in builder_edit
    assert "_stage1" not in reason_edit
    assert "_clear_if_high" in builder_edit
    assert "_clear_if_high" in reason_edit


def test_single_close_clearing_helper() -> None:
    defs: list[str] = []
    for path in SRC_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "clear_closed_section_results":
                defs.append(path.relative_to(SRC_ROOT).as_posix())
    assert defs == ["agent_harness/context_clear.py"]
    source = (SRC_ROOT / "agent_harness" / "context.py").read_text(encoding="utf-8")
    assert "return clear_closed_section_results(" in source
    assert "def clear_closed_" not in source.replace(
        "def _clear_closed_sections", "", 1
    )


def test_stage1_never_fires_before_first_close(tmp_path: Path) -> None:
    sid = "book/v9/1"
    original = [
        HumanMessage(content="TASK", id="task"),
        *_ask("ask-1", sid, "finding body " * 80),
        _ai("fin", "finish_sections", {"section_ids": [sid]}),
        _tool("fin", "finish_sections", json.dumps({"results": [{"section_id": sid, "ok": True}]})),
        *_ask("later", "book/v9/2", "open work"),
    ]
    mw = _middleware(tmp_path, closed=_closed_work(ids={sid}, turns=()))
    edited_messages, edited = mw._stage1(list(original))
    assert edited is False
    assert edited_messages == original
    assert mw._stage1_fired is False


def test_stage1_fires_only_when_inequality_holds(tmp_path: Path) -> None:
    sid = "book/v9/1"
    body = "x" * 400
    original = [
        HumanMessage(content="TASK", id="task"),
        *_ask("ask-1", sid, body),
        *_ask("later", "book/v9/2", "open"),
    ]
    closed = _closed_work(ids={sid}, open_count=2, turns=(4,))
    proposed, removed = clear_closed_section_results(
        original,
        closed_ids={sid},
        stub_renderer=cleared_tool_stub,
        covers=_covers,
        result_tools=FINDING_RESULT_TOOLS,
    )
    assert removed == ["ask-1"]
    cut = first_changed_message_id(original, proposed)
    cleared = tokens_of_results(original, removed)
    after = tokens_after_edit_point(original, cut)
    turns = estimate_turns_left(2, (4,))
    assert turns == 8.0
    assert stage1_should_fire(
        tokens_cleared=cleared,
        est_turns_left=turns,
        tokens_after_edit_point=after,
        cache_read_ratio=0.1,
        cache_write_ratio=1.25,
    ) is (cleared * turns * 0.1 > after * 1.25)

    fire_mw = _middleware(
        tmp_path,
        closed=closed,
        cache_read_ratio=10.0,
        cache_write_ratio=0.01,
    )
    out, edited = fire_mw._stage1(list(original))
    assert edited is True
    assert fire_mw._stage1_fired is True
    assert is_cleared_stub(message_text(out[2].content))

    hold_mw = _middleware(
        tmp_path,
        closed=closed,
        cache_read_ratio=0.0001,
        cache_write_ratio=100.0,
    )
    held, held_edited = hold_mw._stage1(list(original))
    assert held_edited is False
    assert hold_mw._stage1_fired is False
    assert held == original


def test_stage1_boundary_is_strictly_greater() -> None:
    assert stage1_should_fire(
        tokens_cleared=100,
        est_turns_left=2,
        tokens_after_edit_point=16,
        cache_read_ratio=0.1,
        cache_write_ratio=1.25,
    ) is False
    assert stage1_should_fire(
        tokens_cleared=100,
        est_turns_left=2,
        tokens_after_edit_point=15,
        cache_read_ratio=0.1,
        cache_write_ratio=1.25,
    ) is True


def test_batch_of_stubs_is_one_cache_cut(tmp_path: Path) -> None:
    first, second = "book/v9/1", "book/v9/2"
    original = [
        HumanMessage(content="TASK", id="task"),
        *_ask("ask-1", first, "one " * 40),
        *_ask("ask-2", second, "two " * 40),
        *_ask("later", "book/v9/3", "open"),
    ]
    mw = _middleware(
        tmp_path,
        closed=_closed_work(ids={first, second}, open_count=1, turns=(3,)),
        cache_read_ratio=10.0,
        cache_write_ratio=0.01,
    )
    out, edited = mw._stage1(list(original))
    assert edited is True
    assert mw._last_cleared_ids == ["ask-1", "ask-2"]
    assert mw._last_clear_cut_id is not None
    assert is_cleared_stub(message_text(out[2].content))
    assert is_cleared_stub(message_text(out[4].content))
    assert not is_cleared_stub(message_text(out[6].content))


def test_protected_items_are_never_cleared(tmp_path: Path) -> None:
    sid = "book/v9/1"
    original = [
        HumanMessage(content="TASK", id="task"),
        *_ask("ask-1", sid, "closed finding " * 20),
        _ai("mem", "write_memory"),
        _tool("mem", "write_memory", "remembered " * 20),
        _ai("led", "read_ledger"),
        _tool("led", "read_ledger", "ledger " * 20),
        _ai("skill", "read_skill", {"skill_name": "application"}),
        _tool("skill", "read_skill", "skill body " * 20),
        *_ask("later", "book/v9/2", "still open"),
    ]
    mw = _middleware(
        tmp_path,
        closed=_closed_work(ids={sid}, open_count=1, turns=(4,)),
        cache_read_ratio=10.0,
        cache_write_ratio=0.01,
        keep_pairs=3,
    )
    out, edited = mw._stage1(list(original))
    assert edited is True
    by_id = {
        message.tool_call_id: message
        for message in out
        if isinstance(message, ToolMessage)
    }
    assert is_cleared_stub(message_text(by_id["ask-1"].content))
    assert not is_cleared_stub(message_text(by_id["mem"].content))
    assert not is_cleared_stub(message_text(by_id["led"].content))
    assert not is_cleared_stub(message_text(by_id["skill"].content))
    for name in PROTECTED_CLEAR_TOOLS:
        assert name not in {"ask_sections", "read_findings"}


def test_config_kwargs_read_price_ratios() -> None:
    kwargs = context_editing_kwargs(
        {
            "context_editing": {
                "cache_read_ratio": 0.1,
                "cache_write_ratio": 1.25,
                "keep_pairs": 3,
            }
        }
    )
    assert kwargs["cache_read_ratio"] == 0.1
    assert kwargs["cache_write_ratio"] == 1.25
    assert kwargs["keep_pairs"] == 3


def test_offline_replay_logs_ids_and_counts_only(tmp_path: Path) -> None:
    if not REPLAY_RUN.is_dir():
        return
    import shutil

    from langchain_core.load import load as load_lc

    from graph_building.v7_context import builder_closed_work

    replay = tmp_path / "replay"
    shutil.copytree(
        REPLAY_RUN,
        replay,
        ignore=shutil.ignore_patterns("builder.pid"),
    )
    messages_path = replay / "messages.json"
    payload = json.loads(messages_path.read_text(encoding="utf-8"))
    messages = [load_lc(item, allowed_objects="messages") for item in payload]
    work = builder_closed_work(replay)
    turns_left = estimate_turns_left(work.open_count(), work.turns_per_closed())
    fires: list[dict[str, object]] = []
    if turns_left is not None:
        proposed, removed = clear_closed_section_results(
            messages,
            closed_ids=work.closed_ids(),
            stub_renderer=work.stub_renderer,
            covers=work.covers,
            result_tools=work.result_tools,
        )
        if removed:
            cut = first_changed_message_id(messages, proposed)
            if stage1_should_fire(
                tokens_cleared=tokens_of_results(messages, removed),
                est_turns_left=turns_left,
                tokens_after_edit_point=tokens_after_edit_point(messages, cut),
                cache_read_ratio=0.1,
                cache_write_ratio=1.25,
            ):
                fires.append(
                    {
                        "removed_count": len(removed),
                        "removed_ids": list(removed),
                    }
                )
    assert all(set(row) <= {"removed_count", "removed_ids"} for row in fires)
    assert all(isinstance(row["removed_count"], int) for row in fires)


class _Request:
    def __init__(self, messages, system_message=None) -> None:
        self.messages = list(messages)
        self.system_message = system_message
        self.tools = []

    def override(self, **kwargs):
        return _Request(kwargs.get("messages", self.messages), self.system_message)


def _serialized_prefix(messages, tail_id: str) -> str:
    cut = [getattr(m, "id", None) for m in messages].index(tail_id) + 1
    return json.dumps([m.model_dump(mode="json") for m in messages[:cut]], sort_keys=True)


def _result_text(messages, call_id: str) -> str:
    for message in messages:
        if isinstance(message, ToolMessage) and message.tool_call_id == call_id:
            return message_text(message.content)
    raise AssertionError(call_id)


def test_guard_request_replays_earlier_trim_byte_identically(tmp_path: Path) -> None:
    window = 100_000
    mw = _middleware(tmp_path, closed=_closed_work(ids=()), window=window)
    system = SystemMessage(content="sys", id="sys")
    task = HumanMessage(content="task", id="task")
    a_whole = "alpha " * 30_000  # ~45k tokens; with B it crosses the reset mark
    request1 = [
        system,
        task,
        _ai("A", "read_doc"),
        _tool("A", "read_doc", a_whole),
        _ai("B", "read_doc"),
        _tool("B", "read_doc", "beta " * 32_000),  # ~40k tokens
    ]
    out1 = mw._guard_request(_Request(request1, system), []).messages
    a_trimmed = _result_text(out1, "A")
    assert is_trimmed_result(a_trimmed)
    tail_id = "tm-A"  # request 1's tail cache marker host (B is gone by request 2)

    # Request 2 re-sends A whole (state is not rewritten), B is gone, and a newer,
    # larger C arrives.
    c_whole = "gamma " * 40_000  # ~60k tokens
    request2 = [*request1[:4], _ai("C", "read_doc"), _tool("C", "read_doc", c_whole)]
    # A fresh fit would cut the largest result (C) and leave A whole.
    fresh, fresh_trimmed = fit_to_window(
        request2,
        window=window,
        overhead_tokens=mw._fixed_tokens,
        max_result_tokens=mw._kept_result_budget(),
    )
    assert "C" in fresh_trimmed
    assert _result_text(fresh, "A") != a_trimmed

    out2 = mw._guard_request(_Request(request2, system), []).messages
    assert _result_text(out2, "A") == a_trimmed
    assert _serialized_prefix(out2, tail_id) == _serialized_prefix(out1, tail_id)
