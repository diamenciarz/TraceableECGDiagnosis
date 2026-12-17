"""STA-319: V7 isolated workers opt in to rolling tail cache markers."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from graph_building.context_editing import assemble_cache_markers
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, seed_zero_beat_run
from reasoning.lead_worker import STATUS_FINISHED, LeadWorker, WorkerKind, WorkerOutcome
from reasoning.run_state import discard_reasoning_run_state


def _kind() -> WorkerKind:
    def make_tools(_state, holder, **_):
        @tool("finish")
        def finish(note: str) -> str:
            """Finish this fake worker with a note."""
            holder["kind"] = "result"
            holder["payload"] = {"note": note}
            return note

        return [finish]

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

    return WorkerKind(
        name="fake",
        prompt_file="worker",
        skill_names=(),
        role="worker",
        system_id="fake-system",
        make_tools=make_tools,
        own_message=lambda _state, item, **_: HumanMessage(content=f"item={item}", id="fake-own"),
        build_prefix=lambda _state, **_: [
            SystemMessage(content="You are a fake worker.", id="fake-system"),
            HumanMessage(content="shared case facts", id="fake-case"),
        ],
        parse_outcome=parse,
        started_payload=lambda item, **_: {"diagnosis": str(item)},
        worker_id_for=lambda item: f"fake:{item}",
        no_result_error="fake returned no result",
    )


def test_v7_isolated_worker_enables_rolling_tail_adapter(tmp_path: Path, monkeypatch) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "sta319")
    enabled: list[tuple] = []

    def fake_enable(assemble, prefix=None):
        enabled.append((assemble, list(prefix or ())))

    monkeypatch.setattr("reasoning.lead_worker.enable_worker_tail_cache", fake_enable)
    llm = ScriptedChatModel(
        responses=[
            ai_tool_call("finish", {"note": "done"}, call_id="f1"),
            ai_stop("done"),
        ]
    )
    object.__setattr__(llm, "_prompt_cache_isolate", True)
    try:
        outcome = LeadWorker(state, _kind(), llm, model_name="scripted-fake").start("alpha")
        assert outcome.status == STATUS_FINISHED
        assert len(enabled) == 1
        assemble, prefix = enabled[0]
        assert assemble is assemble_cache_markers
        assert [getattr(message, "id", None) for message in prefix] == [
            "fake-system",
            "fake-case",
        ]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v5_worker_does_not_enable_rolling_tail_adapter(tmp_path: Path, monkeypatch) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "sta319-v5")
    enabled: list[tuple] = []
    monkeypatch.setattr(
        "reasoning.lead_worker.enable_worker_tail_cache",
        lambda *args, **kwargs: enabled.append((args, kwargs)),
    )
    llm = ScriptedChatModel(
        responses=[
            ai_tool_call("finish", {"note": "done"}, call_id="f1"),
            ai_stop("done"),
        ]
    )
    try:
        outcome = LeadWorker(state, _kind(), llm, model_name="scripted-fake").start("alpha")
        assert outcome.status == STATUS_FINISHED
        assert enabled == []
    finally:
        discard_reasoning_run_state(state.run_dir)
