"""STA-360: V7 wait_for_workers is blocking and compact; no busy polling."""

from __future__ import annotations

import json
import time
from pathlib import Path

import networkx as nx
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agent_harness.worker_pool import notify_first_request_started
from ecgpipeline.step_records import cost_rows as _read_cost_jsonl
from reasoning.harness import (
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    run_dry_v5,
)
from reasoning.lead_tools import make_worker_lead_tools
from reasoning.preclose import STATUS_OPEN
from reasoning.run_state import LEDGER_STORE, discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run
from reasoning.tool_catalog import lead_tool_names
from reasoning.turn_loop import load_package_config
from reasoning.workers import run_open_workers
from run_records.money import row_cost_usd
from tests.reasoning.test_reasoning_workers import _beats, _ecg_rule

ALPHA = "Alpha_Block"
BETA = "Beta_Block"
GAMMA = "Gamma_Block"
_DX = (ALPHA, BETA, GAMMA)


def _three_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("age", type="Patient")
    for name in _DX:
        graph.add_node(name, type="Diagnosis", Name=name.replace("_", " "))
        rule = f"{name}_rule"
        graph.add_node(rule, type="Rule", formula="age > 0")
        graph.add_edge("age", rule, relationship="triggers")
        graph.add_edge(rule, name, relationship="results_in")
    return graph


def _three_visualization(*, n: int = 3) -> list[dict]:
    return [
        _ecg_rule(
            f"{name}_rule",
            name,
            feature="age",
            formula="age > 0",
            values=[0.0] * n,
            flags=[False] * n,
        )
        for name in _DX
    ]


def _open_rows(state) -> None:
    with state.write("open-three") as tx:
        ledger = dict(state.read().payload(LEDGER_STORE))
        rows = dict(ledger.get("rows") or {})
        for name in _DX:
            row = dict(rows.get(name) or {})
            row["status"] = STATUS_OPEN
            rows[name] = row
        ledger["rows"] = rows
        tx.replace(LEDGER_STORE, ledger)


def _seed_three(tmp_path: Path):
    graph = _three_graph()
    state = seed_reasoning_run(
        tmp_path / "sta360",
        graph=graph,
        visualization=_three_visualization(),
        beats=_beats(),
        signal_id="uploaded:demo/sta360",
        slot_range="all",
        config=load_package_config("V8"),
        agent_name="V8",
        persist=True,
    )
    _open_rows(state)
    return state, graph


def _delayed_factory(delays: dict[str, float]):
    def factory(item: str):
        diagnosis = str(item)

        class Delayed(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                notify_first_request_started()
                time.sleep(float(delays.get(diagnosis, 0)))
                return super()._generate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                )

        return Delayed(
            responses=[
                ai_tool_call(
                    "return_result",
                    {
                        "verdict": "undetermined",
                        "reasoning": f"{diagnosis} stays open because age is missing.",
                        "concerns": [],
                        "report_snippet": f"{diagnosis} is undetermined.",
                    },
                    call_id=f"ret-{diagnosis}",
                ),
                ai_stop("done"),
            ]
        )

    return factory


class WaitingLead(ScriptedChatModel):
    """Lead that waits, then stops. Call count is the busy-poll signal."""

    wait_payloads: list[dict] = Field(default_factory=list)
    lead_calls: int = 0
    prompt_token_total: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        del stop, kwargs, run_manager
        self.captured_messages.append(list(messages))
        self.lead_calls += 1
        prompt = sum(len(str(getattr(item, "content", "") or "")) for item in messages)
        last = _last_wait_payload(messages)
        if last is not None:
            self.wait_payloads.append(last)
            if last.get("done") or last.get("start_error"):
                message: AIMessage = ai_stop("Workers that changed are in.")
            else:
                message = ai_tool_call(
                    "wait_for_workers",
                    {},
                    call_id=f"wait-{self.lead_calls}",
                )
        else:
            message = ai_tool_call(
                "wait_for_workers",
                {},
                call_id=f"wait-{self.lead_calls}",
            )
        cached = max(0, prompt - 40) if self.lead_calls > 1 else 0
        token_usage = {
            "prompt_tokens": prompt,
            "completion_tokens": 8,
            "cost": 0,
            "prompt_tokens_details": {
                "cached_tokens": cached,
                "cache_write_tokens": 0 if cached else min(prompt, 40),
            },
        }
        message = message.model_copy(
            update={"response_metadata": {"token_usage": token_usage}}
        )
        self.prompt_token_total += prompt
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )


def _last_wait_payload(messages) -> dict | None:
    for item in reversed(list(messages)):
        name = str(getattr(item, "name", "") or "")
        if name not in {"wait_for_workers", "worker_status"}:
            continue
        try:
            payload = json.loads(str(getattr(item, "content", "") or ""))
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None
    return None


def _assert_no_repeated_workers(payloads: list[dict]) -> None:
    seen: set[tuple[str, str, str]] = set()
    for payload in payloads:
        for row in payload.get("workers") or []:
            if not isinstance(row, dict):
                continue
            key = (
                str(row.get("id") or row.get("diagnosis") or ""),
                str(row.get("state") or ""),
                str(row.get("verdict") or ""),
            )
            assert key[0]
            assert key not in seen, f"unchanged worker repeated: {key}"
            seen.add(key)


def _run(
    tmp_path: Path,
    delays: dict[str, float],
    monkeypatch,
) -> WaitingLead:
    state, graph = _seed_three(tmp_path)
    lead = WaitingLead(responses=[AIMessage(content="unused")])
    real = run_open_workers

    def patched(state_arg, *, llm, **kwargs):
        del llm
        return real(state_arg, llm=_delayed_factory(delays), **kwargs)

    monkeypatch.setattr("reasoning.lead_tools.run_open_workers", patched)
    try:
        run_dry_v5(
            state,
            lead,
            via="package",
            agent_name="V8",
            config=load_package_config("V8"),
            graph=graph,
            recording_id="uploaded:demo/sta360",
        )
        return lead, state
    except Exception:
        discard_reasoning_run_state(state.run_dir)
        raise


def test_v8_mounts_wait_for_workers():
    names = lead_tool_names("V8")
    assert "wait_for_workers" in names
    assert "worker_status" in names


def test_v7_wait_for_workers_lead_calls_do_not_grow_with_duration(
    tmp_path: Path, monkeypatch
):
    short_delays = {ALPHA: 0.06, BETA: 0.12, GAMMA: 0.18}
    long_delays = {ALPHA: 0.25, BETA: 0.50, GAMMA: 0.75}

    short_lead, short_state = _run(tmp_path / "short", short_delays, monkeypatch)
    try:
        long_lead, long_state = _run(tmp_path / "long", long_delays, monkeypatch)
        try:
            assert short_lead.lead_calls <= 6
            assert long_lead.lead_calls <= 6
            assert long_lead.lead_calls <= short_lead.lead_calls + 1
            assert short_lead.wait_payloads
            assert long_lead.wait_payloads
            _assert_no_repeated_workers(short_lead.wait_payloads)
            _assert_no_repeated_workers(long_lead.wait_payloads)
            finished = {
                str(row.get("diagnosis") or "")
                for payload in long_lead.wait_payloads
                for row in payload.get("workers") or []
                if str(row.get("state") or "") == "done"
            }
            assert finished == set(_DX)
            rows = _read_cost_jsonl(long_state.run_dir)
            lead_rows = [row for row in rows if str(row.get("role") or "") == "lead"]
            assert lead_rows
            assert all("cached_tokens" in row for row in lead_rows)
            assert any(int(row.get("cached_tokens") or 0) > 0 for row in lead_rows[1:] or lead_rows)
            assert any(row_cost_usd(row) is not None for row in lead_rows)
        finally:
            discard_reasoning_run_state(long_state.run_dir)
    finally:
        discard_reasoning_run_state(short_state.run_dir)


def test_v7_worker_status_is_the_same_compact_wait(tmp_path: Path, monkeypatch):
    state, graph = _seed_three(tmp_path)
    real = run_open_workers

    def patched(state_arg, *, llm, **kwargs):
        del llm
        return real(
            state_arg,
            llm=_delayed_factory({ALPHA: 0.04, BETA: 0.08, GAMMA: 0.12}),
            **kwargs,
        )

    monkeypatch.setattr("reasoning.lead_tools.run_open_workers", patched)
    try:
        tools = {
            item.name: item
            for item in make_worker_lead_tools(
                state,
                llm=_delayed_factory({ALPHA: 0.04, BETA: 0.08, GAMMA: 0.12}),
                graph=graph,
                agent_name="V8",
                config=load_package_config("V8"),
            )
        }
        first = json.loads(tools["wait_for_workers"].invoke({}))
        assert first.get("workers")
        first_ids = {
            str(row.get("diagnosis") or "")
            for row in first["workers"]
            if isinstance(row, dict)
        }
        again = json.loads(tools["worker_status"].invoke({}))
        again_ids = {
            str(row.get("diagnosis") or "")
            for row in again.get("workers") or []
            if isinstance(row, dict)
        }
        assert first_ids.isdisjoint(again_ids) or again.get("done")
        if again.get("workers"):
            _assert_no_repeated_workers([first, again])
    finally:
        discard_reasoning_run_state(state.run_dir)
