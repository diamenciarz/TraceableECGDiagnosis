"""The V8 lead's request stays an append-only extension of the one before it.

Real wiring, no network: the real ``chat_openai`` client for the reasoning
use case talks to a local OpenAI-compatible stub server; the real V8 package
``run`` drives the real turn loop, context middleware, tools, worker fan-out
and ``wait_for_workers``. Only the model's answers are scripted.

"Stable" means the request the provider's prefix cache sees: every message
before the trailing state message is the same bytes as in the request before.
A cache breakpoint annotation is the one thing allowed to move; it marks the
newest history messages and is not prompt content (``_strip_annotations``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import tool

from agent_harness.prompt_cache import run_route_suffix
from agent_harness.context_clear import RESET_CONTINUATION_LINE
from ecgpipeline import llm_settings
from reasoning.harness import run_dry_v5
from reasoning.run_state import discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run
from reasoning.turn_loop import load_package_config
from reasoning.worker_lifecycle import forget_worker_lifecycle
from reasoning.worker_wait import forget_worker_wait
from tests.reasoning.chat_stub_server import (
    ChatStubServer,
    RecordedRequest,
    stop_reply,
    strip_annotations,
    tool_call_reply,
)
from tests.reasoning.test_reasoning_workers import _beats
from tests.reasoning.test_sta360_wait_for_workers import (
    _DX,
    _open_rows,
    _three_graph,
    _three_visualization,
)

CONTEXT_LENGTH = 60_000
# Clear batch marks below the reset mark (0.8 * window), so a trim comes first.
CLEAR_HIGH = 24_000
CLEAR_LOW = 14_000
# Padding in the lead's own turns: grows the prompt to the clear and reset marks.
NOTE = "Working note: " + "reading the case evidence and the rule status again. " * 440


@tool
def read_notes(page: int) -> str:
    """Return one page of long case notes."""
    return f"Page {page}. " + ("The ECG notes repeat the rule status and the beat counts. " * 90)


def _history(request: RecordedRequest) -> list[dict[str, Any]]:
    """Messages before the trailing state message."""
    messages = request.messages
    assert _is_state(messages[-1]), "the dynamic state message must come last"
    return messages[:-1]


def _is_state(message: dict[str, Any]) -> bool:
    text = json.dumps(message, ensure_ascii=False)
    return message.get("role") == "user" and "Case facts" in text and "Ledger" in text


def _tools_bytes(request: RecordedRequest) -> bytes:
    return json.dumps(request.body.get("tools"), ensure_ascii=False).encode("utf-8")


def _is_lead(request: RecordedRequest) -> bool:
    return "wait_for_workers" in request.tool_names


def _text(request: RecordedRequest) -> str:
    return json.dumps(request.messages, ensure_ascii=False)


@pytest.fixture()
def reasoning_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build the model the way the app does for a reasoning run."""
    prefs = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(llm_settings, "PREFERENCES_PATH", prefs)
    monkeypatch.setenv("API_KEY", "sk-test")
    llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-stub",
            "models": {"diagnosis_reasoning": "openai/gpt-stub"},
        },
        prefs,
    )
    servers: list[ChatStubServer] = []

    def build(responder):
        server = ChatStubServer(responder)
        servers.append(server)
        llm = llm_settings.chat_openai(
            "diagnosis_reasoning",
            model="openai/gpt-stub",
            base_url=server.url,
            timeout=30,
            max_retries=0,
        )
        return llm, server

    yield build
    for server in servers:
        server.close()


def _seed(tmp_path: Path):
    """An evaluation-shaped run folder: ``<attempt>/work/reasoning``."""
    config = load_package_config("V8")
    config["context_length"] = CONTEXT_LENGTH
    config["context_editing"] = {
        **config.get("context_editing", {}),
        "clear_high_tokens": CLEAR_HIGH,
        "clear_low_tokens": CLEAR_LOW,
    }
    graph = _three_graph()
    state = seed_reasoning_run(
        tmp_path / "attempt" / "work" / "reasoning",
        graph=graph,
        visualization=_three_visualization(),
        beats=_beats(),
        signal_id="uploaded:demo/prefix",
        slot_range="all",
        config=config,
        agent_name="V8",
        persist=True,
    )
    _open_rows(state)
    return state, graph, config


def _lead_script(turns: int):
    """A worker wait, long reads that get trimmed, then notes until the reset."""
    plan: list[tuple[str, dict[str, Any]]] = [
        ("inspect_diagnosis", {"diagnoses": [_DX[0]]}),
        ("wait_for_workers", {}),
    ]
    for index in range(turns // 2):
        plan.append(("read_notes", {"page": index}))
    for index in range(turns - turns // 2):
        plan.append(("inspect_diagnosis", {"diagnoses": [_DX[index % len(_DX)]]}))
    return plan


def run_lead(tmp_path: Path, reasoning_llm, *, turns: int):
    plan = _lead_script(turns)
    seen = {"lead": 0}

    def responder(request: RecordedRequest):
        if not _is_lead(request):
            return stop_reply("worker has no result")
        index = seen["lead"]
        seen["lead"] += 1
        if index >= len(plan):
            return stop_reply("done")
        name, args = plan[index]
        reply = tool_call_reply(name, args, call_id=f"call-{index}")
        if name == "inspect_diagnosis":
            reply["message"]["content"] = f"Note {index}. {NOTE}"
        return reply

    llm, server = reasoning_llm(responder)
    state, graph, config = _seed(tmp_path)
    try:
        run_dry_v5(
            state,
            llm,
            via="package",
            agent_name="V8",
            config=config,
            graph=graph,
            recording_id="uploaded:demo/prefix",
            extra_tools=[read_notes],
        )
    finally:
        forget_worker_wait(state.run_dir)
        forget_worker_lifecycle(state.run_dir)
        discard_reasoning_run_state(state.run_dir)
    return server, state


def _rewrite_turns(lead: list[RecordedRequest]) -> dict[str, list[int]]:
    """Lead requests that follow a deliberate clear batch or a context reset.

    Judged from the text the model is shown, not from the code under test: a
    reset drops messages and puts the continuation line in the task message; a
    clear batch adds a ``Cleared`` stub and drops nothing.
    """
    cleared: list[int] = []
    reset: list[int] = []
    stubs = 0
    count = 0
    for position, request in enumerate(lead):
        text = _text(request)
        now = text.count("Cleared ")
        size = len(request.messages)
        if position and size < count:
            assert RESET_CONTINUATION_LINE in text
            reset.append(position)
        elif now > stubs:
            cleared.append(position)
        stubs, count = now, size
    return {"cleared": cleared, "reset": reset}


def test_lead_prefix_is_stable_through_wait_trim_and_reset(
    tmp_path: Path, reasoning_llm
) -> None:
    server, _state = run_lead(tmp_path, reasoning_llm, turns=66)
    lead = [request for request in server.requests if _is_lead(request)]
    assert len(lead) >= 30, f"only {len(lead)} lead requests"

    # The script really waited on workers and the loop really trimmed and reset.
    assert any("wait_for_workers" in _text(request) and '"tool_call_id": "call-1"' in _text(request) for request in lead)
    events = _rewrite_turns(lead)
    assert events["cleared"], "no deliberate clear batch happened; raise the padding"
    assert events["reset"], "no context reset happened; raise the padding"

    rewrites = set(events["cleared"]) | set(events["reset"])
    stable = 0
    for position in range(1, len(lead)):
        before, after = lead[position - 1], lead[position]
        # Tool schemas and the system prompt never move, even across a reset.
        assert _tools_bytes(before) == _tools_bytes(after), f"tools changed at {position}"
        assert before.messages[0] == after.messages[0], f"system changed at {position}"
        if position in rewrites:
            continue
        old = [strip_annotations(item) for item in _history(before)]
        new = [strip_annotations(item) for item in after.messages]
        assert new[: len(old)] == old, f"request {position} rewrote earlier history"
        stable += 1
    # STA-475: write_interpretation adds a tool schema, which moves the trim points; with the STA-476 prompts on top the floor is 17.
    assert stable >= 17

    # After each deliberate rewrite the new head is stable from the next turn on.
    checked = 0
    for position in sorted(rewrites):
        if position + 1 >= len(lead) or position + 1 in rewrites:
            continue
        checked += 1
        head = [strip_annotations(item) for item in _history(lead[position])]
        after = [strip_annotations(item) for item in lead[position + 1].messages]
        assert after[: len(head)] == head, f"head not stable after rewrite at {position}"
    assert checked >= 3
    assert any(position + 1 not in rewrites for position in events["reset"])


def test_lead_cache_hit_rate_with_an_exact_prefix_provider(
    tmp_path: Path, reasoning_llm
) -> None:
    """Same run through the stub's exact-prefix cache: lead turns hit nearly all."""
    server, _state = run_lead(tmp_path, reasoning_llm, turns=60)
    lead = [request for request in server.requests if _is_lead(request)]
    rewrites = set()
    events = _rewrite_turns(lead)
    rewrites.update(events["cleared"])
    rewrites.update(events["reset"])
    rows = [
        (request.index, request.prompt_tokens, request.cached_tokens)
        for position, request in enumerate(lead)
        if position > 1 and position not in rewrites and position - 1 not in rewrites
    ]
    prompt = sum(item[1] for item in rows)
    cached = sum(item[2] for item in rows)
    print(f"lead turns {len(lead)} stable turns {len(rows)} hit rate {cached / prompt:.3f}")
    assert cached / prompt >= 0.9


def test_lead_requests_carry_a_route_key_unique_to_run_and_role(
    tmp_path: Path, reasoning_llm
) -> None:
    server, state = run_lead(tmp_path, reasoning_llm, turns=3)
    lead_keys = {str(r.body.get("prompt_cache_key")) for r in server.requests if _is_lead(r)}
    worker_keys = {str(r.body.get("prompt_cache_key")) for r in server.requests if not _is_lead(r)}
    assert len(lead_keys) == 1
    assert worker_keys
    (lead_key,) = lead_keys
    # The run folder is named "reasoning" like every evaluation attempt's, so
    # the client's own key ("reasoning") alone would be shared by all of them.
    assert Path(state.run_dir).name == "reasoning"
    assert lead_key == f"reasoning:{run_route_suffix(state.run_dir, 'lead')}"
    assert lead_key not in worker_keys
    assert all(key.startswith("reasoning:") and not key.endswith(":lead") for key in worker_keys)


def test_client_route_key_differs_per_run_and_role_on_the_wire(
    tmp_path: Path, reasoning_llm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real client builder, local server: the key sent is the run's and role's own."""
    from langchain_core.messages import HumanMessage

    from agent_harness.prompt_cache import PROMPT_CACHE_MODE_EXPLICIT
    from run_records.context import bound_agent

    server = ChatStubServer(lambda request: stop_reply("ok"))
    try:
        llm = llm_settings.chat_openai(
            "diagnosis_reasoning",
            model="openai/gpt-stub",
            base_url=server.url,
            timeout=30,
            max_retries=0,
            prompt_cache=PROMPT_CACHE_MODE_EXPLICIT,
            prompt_cache_key="reasoning",
        )
        first = tmp_path / "attempt-1" / "work" / "reasoning"
        second = tmp_path / "attempt-2" / "work" / "reasoning"
        for folder, agent_id, role in (
            (first, "V8", "lead"),
            (first, "V8", "lead"),
            (first, "tree:Long_QT", "worker"),
            (second, "V8", "lead"),
        ):
            folder.mkdir(parents=True, exist_ok=True)
            with bound_agent(folder, agent_id=agent_id, role=role):
                llm.invoke([HumanMessage(content="Review the recording.")])
        # Outside any bound agent the client keeps the key it was built with.
        llm.invoke([HumanMessage(content="Review the recording.")])
        keys = [str(item.body.get("prompt_cache_key")) for item in server.requests]
    finally:
        server.close()
    assert keys[0] == keys[1] == f"reasoning:{run_route_suffix(first, 'lead')}"
    assert keys[2] == f"reasoning:{run_route_suffix(first, 'worker')}"
    assert keys[3] == f"reasoning:{run_route_suffix(second, 'lead')}"
    assert len({keys[0], keys[2], keys[3]}) == 3
    assert keys[4] == "reasoning"
    assert all(len(key) <= 256 for key in keys)


def test_retried_request_gets_the_same_cache_markers(
    tmp_path: Path, reasoning_llm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transport retry rebuilds the request; the rolling markers must not advance."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    from agent_harness.context_clear import assemble_cache_markers
    from agent_harness.prompt_cache import PROMPT_CACHE_MODE_EXPLICIT, enable_worker_tail_cache
    from reasoning.context_editing import REASONING_TASK_ID
    from reasoning.turn_loop import REASONING_SYSTEM_ID
    from run_records.context import bound_agent
    from tests.reasoning.chat_stub_server import HttpFailure

    monkeypatch.setattr("ecgpipeline.llm_resilience.time.sleep", lambda _seconds: None)
    fail_next = {"on": False}

    def responder(request: RecordedRequest):
        if fail_next["on"]:
            fail_next["on"] = False
            return HttpFailure(500)
        return stop_reply("ok")

    server = ChatStubServer(responder)
    try:
        llm = llm_settings.chat_openai(
            "diagnosis_reasoning",
            model="openai/gpt-stub",
            base_url=server.url,
            timeout=30,
            max_retries=3,
            prompt_cache=PROMPT_CACHE_MODE_EXPLICIT,
            prompt_cache_key="reasoning",
        )
        system = SystemMessage(content="Review one recording.", id=REASONING_SYSTEM_ID)
        task = HumanMessage(content="Write the diagnostic ECG report.", id=REASONING_TASK_ID)
        history = [system, task]

        def pair(index: int):
            return [
                AIMessage(
                    content="",
                    id=f"ai-{index}",
                    tool_calls=[{"name": "wait_for_workers", "id": f"c{index}", "args": {}, "type": "tool_call"}],
                ),
                ToolMessage(content=f"result {index}", name="wait_for_workers", tool_call_id=f"c{index}", id=f"tm-{index}"),
            ]

        with bound_agent(tmp_path / "run", agent_id="V8", role="lead"):
            enable_worker_tail_cache(assemble_cache_markers, prefix=[system, task])
            for index in range(3):
                history = history + pair(index)
                llm.invoke(history)
            history = history + pair(3)
            fail_next["on"] = True
            llm.invoke(history)
    finally:
        server.close()
    assert len(server.requests) == 5
    failed, retried = server.requests[3], server.requests[4]
    assert failed.raw == retried.raw
    assert b"cache_control" in retried.raw


def test_cost_summary_reports_the_leads_cache_hit_rate(tmp_path: Path, reasoning_llm) -> None:
    """The run's cost summary (what the app shows) carries the lead's cache reads."""
    from graph_building.cost import cost_breakdowns, load_step_cost_series
    from graph_building.workers import is_subagent_row

    server, state = run_lead(tmp_path, reasoning_llm, turns=12)
    lead = [request for request in server.requests if _is_lead(request)]
    rows = load_step_cost_series(state.run_dir)
    # Phase and worker calls carry no role at all in the real cost.jsonl
    # (233 of 365 non-subagent rows on the measured attempt). Add some.
    stray = [
        {
            "agent_id": agent_id,
            "prompt_tokens": 4000,
            "completion_tokens": 5,
            "cached_tokens": 0,
            "cache_write_tokens": 4000,
            "cost_usd": 0.001,
            "usd_source": "provider",
        }
        for agent_id in ("signal_check:signal_check", "qualifier_eval:acute_mi", "qualifier_eval:rbbb")
    ]
    assert all(not row.get("role") for row in stray)
    summary = cost_breakdowns([*rows, *stray])
    # The cache figures count the lead's own calls only (role "lead"), not the
    # signal-check phase calls or any worker's.
    lead_rows = [row for row in rows if row.get("role") == "lead"]
    assert len(lead_rows) == len(lead)
    assert len(lead_rows) < len([row for row in [*rows, *stray] if not is_subagent_row(row)]), (
        "the run must hold non-lead, non-worker rows for this to prove the scoping"
    )
    prompt = sum(int(row["prompt_tokens"]) for row in lead_rows)
    cached = sum(min(int(row.get("cached_tokens") or 0), int(row["prompt_tokens"])) for row in lead_rows)
    assert cached >= sum(min(request.cached_tokens, request.prompt_tokens) for request in lead)
    assert summary["lead_cached_tokens"] == cached > 0
    assert summary["lead_cache_hit_rate"] == round(cached / prompt, 4)
    # Whole-run cached tokens still include the workers' calls.
    assert summary["cached_tokens"] >= summary["lead_cached_tokens"]


def test_cache_figures_ignore_phase_and_worker_rows() -> None:
    from graph_building.cost import cost_breakdowns

    def row(role: str, agent_id: str, prompt: int, cached: int) -> dict:
        return {
            "role": role,
            "agent_id": agent_id,
            "prompt_tokens": prompt,
            "completion_tokens": 1,
            "cached_tokens": cached,
            "cache_write_tokens": prompt - cached,
            "cost_usd": 0.001,
            "usd_source": "provider",
        }

    summary = cost_breakdowns(
        [
            row("lead", "V8", 1000, 500),
            row("lead", "V8", 1000, 900),
            row("", "signal_check:signal_check", 400, 0),
            row("", "qualifier_eval:x", 600, 0),
            row("", "tree:A", 5000, 0),
            row("worker", "tree:B", 5000, 0),
        ]
    )
    assert summary["lead_cached_tokens"] == 1400
    assert summary["lead_cache_write_tokens"] == 600
    assert summary["lead_cache_hit_rate"] == 0.7


def test_cost_summary_without_lead_rows_has_no_rate() -> None:
    from graph_building.cost import cost_breakdowns

    summary = cost_breakdowns([])
    assert summary["lead_cached_tokens"] == 0
    assert summary["lead_cache_hit_rate"] is None
