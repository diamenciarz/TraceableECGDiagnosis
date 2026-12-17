"""H1/H2: an identical repeated tool result becomes one pointer line, never a dangling one.

Real wiring, both leads, scripted model only (no model is called):

* reasoning lead: ``run_turn_loop`` with the harness middleware built the way
  ``data/reasoning_agents/V*/run.py`` builds it (``reasoning_injections`` and
  ``reasoning_context_kwargs``). The ``turn_loop.py`` fallback that builds
  ``ReasoningContextEditingMiddleware`` is never used: ``_reasoning`` passes the
  middleware in and ``test_reasoning_lead_is_built_with_the_harness_middleware`` asserts the
  class of the middleware ``create_agent`` received.
* KB lead: the V8 package's own ``build_tools`` and ``build_editing`` over a
  scripted transport (``tests/graph_building/kb_lead_harness.py``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from unittest import mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage

import reasoning.turn_loop as turn_loop
import reasoning.report_tools as report_tools
from agent_harness.context import ContextEditingMiddleware
from agent_harness.context_clear import (
    apply_pair_clear,
    is_cleared_stub,
    is_trimmed_result,
    message_text,
    trimmed_result_text,
)
from agent_harness.duplicate_results import (
    POINTER_PREFIX,
    reconcile_pointers,
    find_full_copy,
    is_pointer,
    pointer_stub_text,
    pointer_target,
    pointer_text,
)
from agent_harness.tool_contracts import ToolContractSpec
from ecgpipeline.step_records import execution_rows
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from graph_building.corpus import CorpusFile, SourceCatalog, load_jsonl_sections
from graph_building.run_state import FINDINGS_STORE, replace_store
from reasoning.context_editing import reasoning_context_kwargs, reasoning_injections
from reasoning.harness import (
    STEMI_ID,
    ai_stop,
    ScriptedChatModel,
    ai_tool_call,
    seed_zero_beat_run,
)
from reasoning.run_state import discard_reasoning_run_state
from reasoning.turn_loop import load_package_config, package_extra_tools, run_turn_loop
from run_records.log import read_run_log
from tests.graph_building.kb_lead_harness import Lead, Turn, builder, patients, tool_results
from tests.graph_building.test_fewer_turns import _write_jsonl
from tests.graph_building.test_kb_builder_cost import _without_tail
from tests.reasoning.test_v8_lead_prefix_stable import (
    CLEAR_PROMPT,
    RESET_PROMPT,
    WINDOW,
    RecordingLead,
    _with_prompt,
)

HIGH = 230_000  # over the 220k high mark of a 1M window
RESET = 850_000  # over 80% of a 1M window
SECTION = "Book/V2/0"
RECORDING = "uploaded:demo/zero_beat_039c"

_POINTER_RE = re.compile(r"\((?P<tool>[^,()]*), (?P<chars>\d+) chars\)")


@contextmanager
def _recording_states() -> Iterator[list[dict[str, str]]]:
    """Keep the transcript every ``before_model`` leaves in the state, before any request guard."""
    states: list[dict[str, str]] = []
    original = ContextEditingMiddleware.before_model

    def spy(self: Any, state: Any, runtime: Any = None) -> Any:
        update = original(self, state, runtime)
        messages = list(state["messages"]) if update is None else list(update["messages"])[1:]
        states.append(
            {
                str(message.tool_call_id): message_text(message.content)
                for message in messages
                if isinstance(message, ToolMessage)
            }
        )
        return update

    with mock.patch.object(ContextEditingMiddleware, "before_model", spy):
        yield states


class LeadOnlyModel(RecordingLead):
    """Answers the lead from the script. The diagnosis workers share the model and get a stop."""

    lead_system: str = ""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        system = message_text(messages[0].content)
        if not self.lead_system:
            self.lead_system = system
        if system != self.lead_system:
            self.requests.append([])  # keep the request log shape; workers are not lead requests
            return ScriptedChatModel._generate(
                self.model_copy(update={"responses": [ai_stop("Done.")], "cursor": 0}),
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


# --- one view of both leads -----------------------------------------------------------


@dataclass
class Session:
    """What the model was sent: per request, tool call id -> result text."""

    lead: str
    requests: list[dict[str, str]]
    run_dir: Path
    middleware: ContextEditingMiddleware
    raw: list[Any]  # per request: the serialized messages (bytes for reasoning, dict for KB)
    states: list[dict[str, str]]  # per ``before_model``: tool call id -> text of the stored transcript

    def result(self, request: int, call_id: str) -> str:
        return self.requests[request][call_id]


def _kb_corpus(tmp_path: Path) -> tuple[SourceCatalog, list[Any]]:
    v2 = tmp_path / "corpus" / "Book" / "generated_documents" / "V2" / "book_documents.jsonl"
    rows = [(f"Made up section {n}", f"made up words for section number {n} " * 4) for n in range(14)]
    _write_jsonl(v2, rows)
    catalog = SourceCatalog(
        documents_root=tmp_path / "corpus",
        files=[CorpusFile("Book", "V2", ("V2",), v2)],
    )
    return catalog, load_jsonl_sections(v2, file_name="Book", version="V2")


def _seed_findings(run: Path, statements: list[str]) -> None:
    findings: dict[str, Any] = {}
    for number, text in enumerate(statements, start=1):
        fid = f"worker-001/f{number}"
        findings[fid] = {
            "id": fid,
            "section_id": SECTION,
            "statement": text,
            "spans": [],
            "relation": "",
            "target": "",
            "worker_id": "worker-001",
            "decision": "",
            "decision_target": "",
        }
    replace_store(
        run,
        FINDINGS_STORE,
        {"schema_version": 1, "next_worker": 2, "findings": findings, "sections": {}},
    )


STATEMENTS = [f"Made up finding number {n} states a made up window. " * 3 for n in range(1, 4)]

KB_ARGS = {
    "list_sections": {"file": "Book"},
    "read_findings": {"section_id": SECTION},
    "read_skill": {"skill_name": "application"},
}
FILLER = ("get_graph_summary", {})


def _kb(
    tmp_path: Path,
    plan: list[tuple[list[tuple[str, dict[str, Any]]], int]],
    *,
    keep_pairs: int = 2,
    on_turn: Callable[[int, Path], None] | None = None,
) -> Session:
    """Run the V8 lead through ``plan``: one (calls, billed prompt) per turn."""
    run = tmp_path / "kb-run"
    run.mkdir()
    catalog, documents = _kb_corpus(tmp_path)
    graph = builder()
    patients(graph)
    _seed_findings(run, STATEMENTS)
    # The reset writes the builder handoff, which reads the run's source selection.
    (run / "source_selection.json").write_text(
        json.dumps({"files": [{"name": "Book", "version": "V2", "sections": list(range(14))}]}),
        encoding="utf-8",
    )

    def script(index: int, bodies: list[dict[str, Any]]) -> Turn:
        if on_turn is not None:
            on_turn(index, run)
        if index >= len(plan):
            return Turn([])
        calls, prompt = plan[index]
        return Turn(list(calls), prompt_tokens=prompt)

    with _recording_states() as states:
        lead = Lead(run, graph, script, documents=documents, catalog=catalog, keep_pairs=keep_pairs)
        assert type(lead.editing) is ContextEditingMiddleware
        lead.run()
    return Session(
        "kb",
        [tool_results(body) for body in lead.bodies],
        run,
        lead.editing,
        list(lead.bodies),
        states,
    )


def _kb_call(turn: int, position: int = 0) -> str:
    return f"call_{turn}_{position}"


def _tool_rows(request: list[bytes]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in request:
        item = json.loads(raw)
        if item.get("role") != "tool":
            continue
        content = item["content"]
        if isinstance(content, list):
            content = "".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
        out[str(item["tool_call_id"])] = str(content)
    return out


def _reasoning(
    tmp_path: Path,
    script: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    keep_pairs: int = 2,
) -> Session:
    """Run the reasoning lead the way production does: harness middleware passed in."""
    config = load_package_config("V8")
    config["context_length"] = WINDOW
    config["max_iterations"] = 60
    config["context_editing"] = {
        **dict(config.get("context_editing") or {}),
        "clear_high_tokens": 50_000,
        "clear_low_tokens": 30_000,
        "keep_pairs": keep_pairs,
    }
    state, fixture = seed_zero_beat_run(tmp_path / "reasoning-run", config=config)
    extras = package_extra_tools(
        state,
        agent_name="V8",
        config=config,
        llm=None,
        graph=fixture.graph,
        recording_id=RECORDING,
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
    built: list[Any] = []
    real_create_agent = turn_loop.create_agent

    def _spy(*args: Any, **kwargs: Any) -> Any:
        built.extend(kwargs.get("middleware") or [])
        return real_create_agent(*args, **kwargs)

    monkeypatch.setattr(turn_loop, "create_agent", _spy)
    lead = LeadOnlyModel(
        responses=script,
        serializer=ResilientChatOpenAI(model="openai/gpt-test", api_key="test"),
        run_dir=str(state.run_dir),
    )
    try:
        with _recording_states() as states:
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
                recording_id=RECORDING,
                graph_label="run_x/Graph.graphml",
                slot_range="all",
            )
        # The agent was built with exactly the production class, not the turn_loop fallback.
        assert [type(item) for item in built] == [ContextEditingMiddleware]
        assert built[0] is middleware
        mine = [request for request in lead.requests if request]
        return Session(
            "reasoning",
            [_tool_rows(request) for request in mine],
            Path(state.run_dir),
            middleware,
            mine,
            states,
        )
    finally:
        discard_reasoning_run_state(state.run_dir)


def _inspect(call_id: str, *, prompt: int | None = None) -> AIMessage:
    message = ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID]}, call_id=call_id)
    return _with_prompt(message, prompt) if prompt else message


def _view(call_id: str, *, prompt: int | None = None) -> AIMessage:
    message = ai_tool_call("view_report", {}, call_id=call_id)
    return _with_prompt(message, prompt) if prompt else message


def _status(call_id: str, *, prompt: int | None = None) -> AIMessage:
    message = ai_tool_call("worker_status", {}, call_id=call_id)
    return _with_prompt(message, prompt) if prompt else message


def _write(call_id: str) -> AIMessage:
    return ai_tool_call(
        "write_report",
        {"section": "findings", "markdown": "Both rows stay undetermined."},
        call_id=call_id,
    )


def _pointers(session: Session) -> list[tuple[int, str, str]]:
    found = []
    for index, results in enumerate(session.requests):
        for call_id, text in results.items():
            if is_pointer(text):
                found.append((index, call_id, text))
    return found


def _assert_every_pointer_names_a_full_body(session: Session) -> int:
    """Hard constraint 1, for every request that was sent and every stored transcript.

    Returns the pointers checked. The stored transcript (what ``before_model`` leaves in the
    state) is checked as well as the requests, because the request guard repeats the check
    at send time and would hide a missing one in ``before_model``.
    """
    checked = 0
    for index, results in enumerate([*session.requests, *session.states]):
        for call_id, text in results.items():
            target = pointer_target(text)
            if target is None:
                continue
            checked += 1
            assert target in results, f"request {index}: {call_id} names {target}, not in the request"
            body = results[target]
            assert not is_pointer(body), (index, call_id)
            assert not is_cleared_stub(body), (index, call_id, body[:80])
            assert not is_trimmed_result(body), (index, call_id, body[:80])
            chars = int(_POINTER_RE.search(text).group("chars"))  # type: ignore[union-attr]
            assert len(body) == chars, (index, call_id, len(body), chars)
    return checked


# --- T1 --------------------------------------------------------------------------------

# inspect_diagnosis is not here: since case B item 7 the tool itself answers a repeated id with a
# per-diagnosis pointer (tests/reasoning/test_caseB_lead_context.py), so its result is never a
# byte-identical full body. Its pointer_tools entry stays for any all-identical result.
ALL_TOOLS = ["view_report", "list_sections", "read_findings", "read_skill"]


def _two_identical_calls(tool: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Session:
    if tool in KB_ARGS:
        call = (tool, KB_ARGS[tool])
        return _kb(tmp_path, [([call], 1_000), ([call], 1_000), ([FILLER], 1_000)])
    if tool == "inspect_diagnosis":
        script = [_inspect("c1"), _inspect("c2"), _status("c3"), ai_stop("Done.")]
    else:
        script = [_write("c0"), _view("c1"), _view("c2"), _status("c3"), ai_stop("Done.")]
    return _reasoning(tmp_path, script, monkeypatch)


def _ids(tool: str) -> tuple[str, str]:
    if tool in KB_ARGS:
        return _kb_call(0), _kb_call(1)
    return ("c1", "c2")


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_identical_result_gets_pointer_and_earlier_message_untouched(
    tool: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _two_identical_calls(tool, tmp_path, monkeypatch)
    first, second = _ids(tool)
    # The request that carries the second result: the first request after it ran.
    sent = next(i for i, results in enumerate(session.requests) if second in results)
    body = session.result(sent, first)
    assert body and not is_pointer(body)
    assert session.result(sent, second) == pointer_text(tool, first, len(body))
    assert len(session.result(sent, second)) < len(body)
    # The earlier message is the result as the tool returned it, in every later request.
    for index in range(sent, len(session.requests)):
        assert session.result(index, first) == body
    # The tool ran and the pointer is logged with its target.
    events = [row for row in read_run_log(session.run_dir) if row.get("event") == "duplicate_result_pointer"]
    assert [(row["tool"], row["call_id"], row["target_call_id"], row["chars"]) for row in events] == [
        (tool, second, first, len(body))
    ]


def test_reasoning_lead_is_built_with_the_harness_middleware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(c) T1/T2/T6 for the reasoning lead go through production's constructor."""
    session = _reasoning(tmp_path, [_inspect("c1"), ai_stop("Done.")], monkeypatch)
    assert type(session.middleware) is ContextEditingMiddleware
    assert session.middleware.pointer_tools == frozenset({"inspect_diagnosis", "view_report"})


def test_kb_lead_is_built_with_the_harness_middleware_and_its_three_pointer_tools(
    tmp_path: Path,
) -> None:
    session = _kb(tmp_path, [([FILLER], 1_000)])
    assert type(session.middleware) is ContextEditingMiddleware
    assert session.middleware.pointer_tools == frozenset({"list_sections", "read_findings", "read_skill"})


# --- T2 --------------------------------------------------------------------------------


def _kb_long_plan() -> list[tuple[list[tuple[str, dict[str, Any]]], int]]:
    ls = ("list_sections", KB_ARGS["list_sections"])
    rf = ("read_findings", KB_ARGS["read_findings"])
    rs = ("read_skill", KB_ARGS["read_skill"])
    return [
        ([ls], 1_000),  # 0 full
        ([ls], 1_000),  # 1 pointer to 0
        ([rs], 1_000),  # 2 full
        ([rs], 1_000),  # 3 pointer to 2
        ([rf], 1_000),  # 4 full
        ([ls], HIGH),  # 5 pointer to 0, then a clear that keeps 4 and 5 and stubs 0
        ([ls], 1_000),  # 6
        ([rs], 1_000),  # 7
        ([rf], 1_000),  # 8
        ([ls], HIGH),  # 9, then a clear
        ([ls], 1_000),  # 10
        ([rs], 1_000),  # 11
        ([FILLER], RESET),  # 12, then the 80% reset
        ([ls], 1_000),  # 13 full again
        ([ls], 1_000),  # 14 pointer
        ([rs], 1_000),  # 15
        ([rs], 1_000),  # 16
        ([rf], 1_000),  # 17
        ([rf], 1_000),  # 18
    ]


def test_every_pointer_in_every_request_names_a_full_body_present_in_that_request_kb(
    tmp_path: Path,
) -> None:
    session = _kb(tmp_path, _kb_long_plan(), keep_pairs=2)
    events = [row.get("event") for row in read_run_log(session.run_dir)]
    assert events.count("context_cleared") >= 2 and "context_compacted" in events, events
    assert _assert_every_pointer_names_a_full_body(session) >= 6
    # A pointer that survived a clear became the full body in that same request.
    kinds = {
        call_id: [is_pointer(results[call_id]) for results in session.requests if call_id in results]
        for call_id in {key for results in session.requests for key in results}
    }
    assert any(seen[0] and not seen[-1] and not all(seen) for seen in kinds.values()), kinds


def _reasoning_long_script() -> list[Any]:
    return [
        _inspect("c0"),  # full
        _inspect("c1"),  # pointer to c0
        _write("c2"),
        _view("c3"),  # full
        _view("c4"),  # pointer to c3
        _inspect("c5", prompt=CLEAR_PROMPT),  # pointer to c0, then a clear
        _inspect("c6"),
        _view("c7"),
        _status("c8", prompt=CLEAR_PROMPT),  # then a clear
        _inspect("c9"),
        _status("c10", prompt=RESET_PROMPT),  # then the reset
        _inspect("c11"),  # full again
        _inspect("c12"),  # pointer
        _view("c13"),
        _view("c14"),
        ai_stop("Done."),
    ]


def test_every_pointer_in_every_request_names_a_full_body_present_in_that_request_reasoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _reasoning(tmp_path, _reasoning_long_script(), monkeypatch)
    events = [row.get("event") for row in read_run_log(session.run_dir)]
    assert events.count("context_cleared") >= 2 and "context_compacted" in events, events
    assert _assert_every_pointer_names_a_full_body(session) >= 4
    kinds = {
        call_id: [is_pointer(results[call_id]) for results in session.requests if call_id in results]
        for call_id in {key for results in session.requests for key in results}
    }
    assert any(seen[0] and not seen[-1] and not all(seen) for seen in kinds.values()), kinds


# --- T3 --------------------------------------------------------------------------------


def test_after_a_clear_the_next_identical_result_is_full_again(tmp_path: Path) -> None:
    ls = ("list_sections", KB_ARGS["list_sections"])
    plan = [
        ([ls], 1_000),  # 0 A, full
        ([FILLER], 1_000),
        ([FILLER], 1_000),
        ([FILLER], HIGH),  # 3: the clear stubs A before request 4
        ([ls], 1_000),  # 4 B: full, not a pointer
        ([ls], 1_000),  # 5 C: pointer to B
        ([FILLER], 1_000),
    ]
    session = _kb(tmp_path, plan, keep_pairs=2)
    body = session.result(1, _kb_call(0))
    after_clear = next(i for i, r in enumerate(session.requests) if _kb_call(4) in r)
    assert is_cleared_stub(session.result(after_clear, _kb_call(0))), "the clear must stub A"
    assert session.result(after_clear, _kb_call(4)) == body
    assert not is_pointer(session.result(after_clear, _kb_call(4)))
    last = len(session.requests) - 1
    assert session.result(last, _kb_call(5)) == pointer_text("list_sections", _kb_call(4), len(body))
    _assert_every_pointer_names_a_full_body(session)


def test_after_a_drop_the_next_identical_result_is_full_again() -> None:
    body = "x" * 400
    messages = [
        AIMessage(content="", tool_calls=[{"name": "read_findings", "id": "a", "args": {}, "type": "tool_call"}]),
        ToolMessage(content=body, tool_call_id="a", name="read_findings"),
    ]
    assert find_full_copy(messages, "read_findings", body) == "a"
    dropped, _ = apply_pair_clear(messages, ["a"], {"a": "read_findings"}, stub=False)
    assert find_full_copy(dropped, "read_findings", body) is None
    stubbed, _ = apply_pair_clear(messages, ["a"], {"a": "read_findings"}, stub=True)
    assert find_full_copy(stubbed, "read_findings", body) is None
    assert find_full_copy(messages, "list_sections", body) is None  # another tool never matches


# --- T4, T5 ----------------------------------------------------------------------------


def test_pointer_that_survives_a_clear_is_expanded_when_its_target_is_cleared(tmp_path: Path) -> None:
    ls = ("list_sections", KB_ARGS["list_sections"])
    plan = [([ls], 1_000), ([ls], HIGH), ([FILLER], 1_000)]  # B is a pointer; the clear keeps one pair
    session = _kb(tmp_path, plan, keep_pairs=1)
    body = session.result(1, _kb_call(0))
    # The pointer is issued by the tool call; the clear runs before the next request is sent.
    issued = [row for row in read_run_log(session.run_dir) if row.get("event") == "duplicate_result_pointer"]
    assert [(row["call_id"], row["target_call_id"]) for row in issued] == [(_kb_call(1), _kb_call(0))]
    assert is_cleared_stub(session.result(2, _kb_call(0)))
    assert session.result(2, _kb_call(1)) == body  # expanded
    assert not any(pointer_target(text) == _kb_call(0) for text in session.requests[2].values())
    _assert_every_pointer_names_a_full_body(session)


def test_many_pointers_to_one_cleared_target_leave_one_full_copy(tmp_path: Path) -> None:
    ls = ("list_sections", KB_ARGS["list_sections"])
    plan = [([ls], 1_000), ([ls], 1_000), ([ls], 1_000), ([ls], HIGH), ([FILLER], 1_000)]
    session = _kb(tmp_path, plan, keep_pairs=3)
    body = session.result(1, _kb_call(0))
    cleared = session.requests[4]
    assert is_cleared_stub(cleared[_kb_call(0)])
    assert sum(1 for text in cleared.values() if text == body) == 1
    assert cleared[_kb_call(1)] == body
    for later in (_kb_call(2), _kb_call(3)):
        assert cleared[later] == pointer_text("list_sections", _kb_call(1), len(body))
    _assert_every_pointer_names_a_full_body(session)


# --- T6 --------------------------------------------------------------------------------


def test_non_clear_turns_send_the_previous_request_plus_appended_messages_kb(tmp_path: Path) -> None:
    ls = ("list_sections", KB_ARGS["list_sections"])
    rs = ("read_skill", KB_ARGS["read_skill"])
    rf = ("read_findings", KB_ARGS["read_findings"])
    plan = [([ls], 1_000), ([ls], 1_000), ([rs], 1_000), ([rs], 1_000), ([rf], 1_000), ([rf], 1_000), ([ls], 1_000)]
    session = _kb(tmp_path, plan)
    events = [row.get("event") for row in read_run_log(session.run_dir)]
    assert "context_cleared" not in events and "context_compacted" not in events
    sent = [_without_tail(body) for body in session.raw]
    for index in range(len(sent) - 1):
        assert sent[index + 1][: len(sent[index])] == sent[index], index
    assert len(_pointers(session)) >= 4  # the session really carried pointers


def test_non_clear_turns_send_the_previous_request_plus_appended_messages_reasoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = [
        _inspect("c0"),
        _inspect("c1"),
        _write("c2"),
        _view("c3"),
        _view("c4"),
        _inspect("c5"),
        _status("c6"),
        ai_stop("Done."),
    ]
    session = _reasoning(tmp_path, script, monkeypatch)
    events = [row.get("event") for row in read_run_log(session.run_dir)]
    assert "context_cleared" not in events and "context_compacted" not in events
    for index in range(len(session.raw) - 1):
        carried = session.raw[index][:-1]  # the trailing state message is rebuilt each turn
        assert session.raw[index + 1][: len(carried)] == carried, index
    assert len(_pointers(session)) >= 3  # the session really carried pointers


# --- T7 --------------------------------------------------------------------------------


def test_tool_side_effects_run_when_a_pointer_is_returned_skill(tmp_path: Path) -> None:
    rs = ("read_skill", KB_ARGS["read_skill"])
    session = _kb(tmp_path, [([rs], 1_000), ([rs], 1_000), ([FILLER], 1_000)])
    assert is_pointer(session.result(2, _kb_call(1)))
    rows = read_run_log(session.run_dir)
    loaded = [row for row in rows if row.get("event") == "skill_loaded"]
    assert [row.get("skill") for row in loaded] == ["application", "application"]
    assert [row.get("call_id") for row in loaded] == [_kb_call(0), _kb_call(1)]


def test_tool_side_effects_run_when_a_pointer_is_returned_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exports: list[int] = []
    per_view: list[int] = []
    real_export = report_tools.export_report_artifacts
    real_view = report_tools.view_report

    def _count(*args: Any, **kwargs: Any) -> Any:
        exports.append(1)
        return real_export(*args, **kwargs)

    def _view_counting(*args: Any, **kwargs: Any) -> Any:
        before = len(exports)
        try:
            return real_view(*args, **kwargs)
        finally:
            per_view.append(len(exports) - before)

    monkeypatch.setattr(report_tools, "export_report_artifacts", _count)
    monkeypatch.setattr(report_tools, "view_report", _view_counting)
    script = [_write("c0"), _view("c1"), _view("c2"), ai_stop("Done.")]
    session = _reasoning(tmp_path, script, monkeypatch)
    assert is_pointer(session.requests[-1]["c2"])
    assert per_view == [1, 1]  # view_report rewrote the report sidecar on the repeat as well


# --- T8, T9, T10, T11 --------------------------------------------------------------------


def test_pointer_stub_names_no_call(tmp_path: Path) -> None:
    ls = ("list_sections", KB_ARGS["list_sections"])
    plan = [([ls], 1_000), ([ls], 1_000), ([FILLER], 1_000), ([FILLER], HIGH), ([FILLER], 1_000)]
    session = _kb(tmp_path, plan, keep_pairs=1)
    stub = session.requests[4][_kb_call(1)]
    assert is_cleared_stub(stub)
    assert stub == pointer_stub_text("list_sections")
    assert "call_" not in stub and POINTER_PREFIX not in stub and not is_pointer(stub)


def test_clear_keeps_the_full_skill_read_not_the_pointer(tmp_path: Path) -> None:
    rs = ("read_skill", KB_ARGS["read_skill"])
    plan = [([rs], 1_000), ([rs], 1_000), ([FILLER], HIGH), ([FILLER], 1_000)]
    session = _kb(tmp_path, plan, keep_pairs=1)
    body = session.result(1, _kb_call(0))
    issued = [row for row in read_run_log(session.run_dir) if row.get("event") == "duplicate_result_pointer"]
    assert [(row["call_id"], row["target_call_id"]) for row in issued] == [(_kb_call(1), _kb_call(0))]
    after = session.requests[3]
    assert after[_kb_call(0)] == body  # the original read is the one that stays
    assert after[_kb_call(1)] == pointer_stub_text("read_skill")
    _assert_every_pointer_names_a_full_body(session)


def test_reset_then_identical_result_is_full(tmp_path: Path) -> None:
    ls = ("list_sections", KB_ARGS["list_sections"])
    plan = [
        ([ls], 1_000),
        ([FILLER], 1_000),
        ([FILLER], 1_000),
        ([FILLER], RESET),
        ([ls], 1_000),  # 4: after the reset, full
        ([ls], 1_000),  # 5: pointer to 4
        ([FILLER], 1_000),
    ]
    session = _kb(tmp_path, plan, keep_pairs=2)
    events = [row.get("event") for row in read_run_log(session.run_dir)]
    assert "context_compacted" in events
    body = session.result(1, _kb_call(0))
    last = len(session.requests) - 1
    assert _kb_call(0) not in session.requests[last]  # the reset removed it
    assert session.result(last, _kb_call(4)) == body
    assert session.result(last, _kb_call(5)) == pointer_text("list_sections", _kb_call(4), len(body))
    _assert_every_pointer_names_a_full_body(session)


def test_errors_and_changed_results_are_never_pointers(tmp_path: Path) -> None:
    bad = ("read_findings", {"section_id": "Book/V2/" + "9" * 60})
    rf = ("read_findings", KB_ARGS["read_findings"])

    def change_findings(index: int, run: Path) -> None:
        if index == 3:
            _seed_findings(run, [*STATEMENTS, "A fourth made up finding that changes the result. " * 3])

    unknown = ("read_skill", {"skill_name": "no_such_skill_" + "x" * 150})
    plan = [
        ([bad], 1_000),
        ([bad], 1_000),
        ([rf], 1_000),
        ([rf], 1_000),
        ([unknown], 1_000),
        ([unknown], 1_000),
        ([FILLER], 1_000),
    ]
    session = _kb(tmp_path, plan, on_turn=change_findings)
    last = session.requests[-1]
    missing = last[_kb_call(4)]
    assert missing.startswith("Skill not found:") and len(missing) > 150
    assert last[_kb_call(5)] == missing  # an identical "Skill not found" is returned in full
    error = last[_kb_call(0)]
    assert error.startswith("Error") and len(error) > len(pointer_text("read_findings", _kb_call(0), len(error)))
    assert last[_kb_call(1)] == error  # an identical error is returned in full
    assert last[_kb_call(2)] != last[_kb_call(3)]  # one finding more
    assert not is_pointer(last[_kb_call(3)])
    assert _pointers(session) == []


def test_pointer_helpers_round_trip() -> None:
    text = pointer_text("view_report", "call-9", 1234)
    assert text.startswith(POINTER_PREFIX) and "\n" not in text
    assert is_pointer(text) and pointer_target(text) == "call-9"
    assert not is_pointer(POINTER_PREFIX + "something else")
    assert pointer_target("Cleared view_report result.") is None
    assert message_text(text) == text


# --- r2: the log keeps the true body, the model gets the pointer ---------------------------


@pytest.mark.parametrize("tool", ["view_report"])
def test_execution_log_keeps_the_true_body_of_a_pointered_result(
    tool: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _two_identical_calls(tool, tmp_path, monkeypatch)
    first, second = _ids(tool)
    sent = next(i for i, results in enumerate(session.requests) if second in results)
    true_body = session.result(sent, first)
    pointer = session.result(sent, second)
    # The model saw the pointer for the repeat.
    assert is_pointer(pointer) and true_body and not is_pointer(true_body)
    rows = [
        row
        for row in execution_rows(session.run_dir)
        if row.get("kind") == "tool_result" and row.get("call_id") in {first, second}
    ]
    by_call = {row["call_id"]: row for row in rows}
    assert set(by_call) == {first, second}
    assert by_call[first]["body"] == true_body
    # The evidence of what the reasoning step saw and did: the repeat is logged in full.
    assert by_call[second]["body"] == true_body, "the log holds the pointer, not the tool body"
    assert by_call[second]["pointer"] == pointer
    assert "pointer" not in by_call[first]


# --- r2: D2, a pointer whose target is trimmed becomes a stub, never a pointer to nothing ---


def _ask_pair(call_id: str, content: str) -> list[Any]:
    from tests.agent_harness.test_v8_compaction_overflow import _ask_args

    return [
        AIMessage(
            content="",
            id=f"ai-{call_id}",
            tool_calls=[{"id": call_id, "name": "ask_sections", "args": _ask_args("Doc0")}],
        ),
        ToolMessage(content=content, name="ask_sections", tool_call_id=call_id, id=f"tool-{call_id}"),
    ]


def test_reconcile_stubs_a_pointer_whose_target_was_trimmed_even_when_before_holds_the_body() -> None:
    body = "x" * 2_000
    messages = [
        HumanMessage(content="Go.", id="h"),
        *_ask_pair("c1", body),
        *_ask_pair("c2", pointer_text("ask_sections", "c1", len(body))),
    ]
    trimmed = list(messages)
    trimmed[2] = messages[2].model_copy(
        update={"content": trimmed_result_text("ask_sections", body, {}, head_tokens=0)}
    )
    assert is_trimmed_result(message_text(trimmed[2].content))
    out, changed = reconcile_pointers(messages, trimmed)
    assert changed
    assert message_text(out[4].content) == pointer_stub_text("ask_sections")
    assert message_text(out[4].content) != body  # not brought back to the full body
    assert is_trimmed_result(message_text(out[2].content))


def test_pointer_to_a_trimmed_target_is_a_stub_after_before_model_and_a_recall_is_full(
    tmp_path: Path,
) -> None:
    """Real ``before_model`` overflow trim, then a real ``wrap_tool_call`` re-call."""
    from types import SimpleNamespace

    from tests.agent_harness.test_v8_compaction_overflow import _big_result, _middleware

    middleware = _middleware(tmp_path)
    middleware.pointer_tools = frozenset({"ask_sections"})
    middleware.set_request_overhead("System prompt.", [])
    body = _big_result("Doc0", 1_200_000)  # ~300k tokens: the window forces a trim
    pointer = pointer_text("ask_sections", "c1", len(body))
    transcript = [
        HumanMessage(content="Build.", id="h"),
        *_ask_pair("c1", body),
        *_ask_pair("c2", pointer),
    ]
    update = middleware.before_model({"messages": transcript})
    assert update is not None
    kept = [m for m in update["messages"] if not isinstance(m, RemoveMessage)]
    texts = {str(m.tool_call_id): message_text(m.content) for m in kept if isinstance(m, ToolMessage)}
    assert is_trimmed_result(texts["c1"])  # the target was trimmed to fit the window
    # The pointer comes out as a stub: no pointer, no call named, no full body.
    assert texts["c2"] == pointer_stub_text("ask_sections"), texts["c2"][:120]
    assert not is_pointer(texts["c2"]) and body not in texts["c2"]
    # A re-call of the same tool returns the full body: find_full_copy ignores trimmed and stubbed.
    assert find_full_copy(kept, "ask_sections", body) is None
    request = SimpleNamespace(
        tool_call={"name": "ask_sections", "id": "c3", "args": {}},
        state={"messages": kept},
    )

    class _Writes:
        def wrap(self, request: Any, handler: Any) -> Any:
            return handler(request)

    middleware.committed_writes = _Writes()
    recalled = middleware.wrap_tool_call(
        request,
        lambda _req: ToolMessage(content=body, name="ask_sections", tool_call_id="c3"),
    )
    assert message_text(recalled.content) == body
    assert not is_pointer(message_text(recalled.content))
