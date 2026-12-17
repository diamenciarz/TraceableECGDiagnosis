"""STA-265: one model_call (one money row) per reasoning worker model call."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from graph_building.cost import RunCostCallback, cost_breakdowns, load_step_cost_series
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, seed_zero_beat_run
from reasoning.lead_worker import STATUS_FINISHED, LeadWorker, WorkerKind, WorkerOutcome
from reasoning.run_state import discard_reasoning_run_state
from reasoning.worker_log import load_worker_index
from run_records.context import bound_agent


PROMPT_PER_CALL = 777
COMPLETION_PER_CALL = 7
USD_PER_CALL = 0.0077


def _usage_message(message: AIMessage, *, prompt: int, completion: int, cost: float) -> AIMessage:
    meta = dict(getattr(message, "response_metadata", None) or {})
    meta["token_usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cost": cost,
    }
    return message.model_copy(update={"response_metadata": meta})


def _attach_cost_callback(llm: ScriptedChatModel, run_dir: Path, model_name: str) -> RunCostCallback:
    callback = RunCostCallback(run_dir, model_name, None, context_length=1_000_000)
    existing = list(getattr(llm, "callbacks", None) or [])
    if callback not in existing:
        llm.callbacks = existing + [callback]
    return callback


def _lead_cost_response(*, prompt: int, completion: int, cost: float) -> SimpleNamespace:
    token_usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cost": cost,
    }
    message = SimpleNamespace(tool_calls=[], usage_metadata={}, response_metadata={})
    return SimpleNamespace(
        llm_output={"token_usage": token_usage},
        generations=[[SimpleNamespace(message=message)]],
    )


def test_worker_model_calls_write_one_cost_row_each_with_shared_callback(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "sta265")
    try:
        lead_callback = RunCostCallback(state.run_dir, "scripted-fake", None, context_length=1_000_000)
        with bound_agent(state.run_dir, agent_id="V5", role="lead"):
            lead_callback.on_llm_end(
                _lead_cost_response(prompt=999, completion=9, cost=0.09),
            )

        def make_tools(_state, holder, **_):
            @tool("finish")
            def finish(note: str) -> str:
                """Finish this fake worker with a note."""
                holder["kind"] = "result"
                holder["payload"] = {"note": note}
                return note

            return [finish]

        def own_message(_state, item, **_):
            return HumanMessage(content=f"item={item}", id="fake-own")

        def prefix(_state, **_):
            return [
                SystemMessage(content="You are a fake worker.", id="fake-system"),
                HumanMessage(content="shared", id="fake-case"),
            ]

        def parse(holder, *, item, worker_id, wave, worker, **_):
            del wave, worker
            if holder.get("kind") != "result":
                return None
            note = str((holder.get("payload") or {}).get("note") or "")
            return WorkerOutcome(
                diagnosis=str(item),
                worker_id=worker_id,
                status=STATUS_FINISHED,
                argument=note,
            )

        kind = WorkerKind(
            name="fake",
            prompt_file="worker",
            skill_names=(),
            role="worker",
            system_id="fake-system",
            make_tools=make_tools,
            own_message=own_message,
            build_prefix=prefix,
            parse_outcome=parse,
            started_payload=lambda item, **_: {"diagnosis": str(item)},
            worker_id_for=lambda item: f"fake:{item}",
            no_result_error="fake returned no result",
        )

        responses = [
            _usage_message(
                ai_tool_call("finish", {"note": "first"}, call_id="f1"),
                prompt=PROMPT_PER_CALL,
                completion=COMPLETION_PER_CALL,
                cost=USD_PER_CALL,
            ),
            _usage_message(
                ai_stop("done"),
                prompt=PROMPT_PER_CALL,
                completion=COMPLETION_PER_CALL,
                cost=USD_PER_CALL,
            ),
        ]
        llm = ScriptedChatModel(responses=responses)
        _attach_cost_callback(llm, state.run_dir, "scripted-fake")

        outcome = LeadWorker(state, kind, llm, model_name="scripted-fake").start("alpha")
        assert outcome.status == STATUS_FINISHED

        rows = load_step_cost_series(state.run_dir)
        assert len(rows) == 3
        lead_rows = [row for row in rows if str(row.get("role") or "") != "worker"]
        worker_rows = [row for row in rows if str(row.get("role") or "") == "worker"]
        assert len(lead_rows) == 1
        assert lead_rows[0]["prompt_tokens"] == 999
        assert len(worker_rows) == 2
        assert {row["agent_id"] for row in worker_rows} == {"fake:alpha"}

        breakdown = cost_breakdowns(rows)
        assert breakdown["lead_prompt_tokens"] == 999
        assert breakdown["subagents_prompt_tokens"] == 2 * PROMPT_PER_CALL
        assert breakdown["prompt_tokens"] == 999 + 2 * PROMPT_PER_CALL

        index = load_worker_index(state.run_dir)
        totals = index["totals"]
        assert totals["prompt_tokens"] == 2 * PROMPT_PER_CALL
        assert totals["completion_tokens"] == 2 * COMPLETION_PER_CALL
    finally:
        discard_reasoning_run_state(state.run_dir)
