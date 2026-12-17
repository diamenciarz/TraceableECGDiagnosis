"""The reasoning lead stubs committed writes in any clear batch, a trim-only one included.

Real wiring, as in ``test_v8_lead_prefix_stable``: ``run_turn_loop`` with the V8 harness
middleware and the V8 lead tools; only the model is a local fake. A trim-only batch is one where the
billed prompt is over the high mark, ``clear_to_low_mark`` has no pair older than ``keep_pairs`` to
remove, and the kept results are over their budget, so they are trimmed.
"""

from __future__ import annotations

from pathlib import Path

from agent_harness.context import ContextEditingMiddleware
from agent_harness.tool_contracts import ToolContractSpec
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from reasoning.context_editing import reasoning_context_kwargs, reasoning_injections
from reasoning.harness import STEMI_ID, ai_stop, ai_tool_call, seed_zero_beat_run
from reasoning.run_state import discard_reasoning_run_state
from reasoning.turn_loop import load_package_config, package_extra_tools, run_turn_loop
from run_records.log import read_run_log
from tests.reasoning.test_v8_lead_prefix_stable import (
    WINDOW,
    RecordingLead,
    _decide,
    _reopen_all,
    _tool_result,
    _with_prompt,
)


def test_a_trim_only_clear_batch_stubs_the_committed_write(tmp_path: Path) -> None:
    config = load_package_config("V8")
    config["context_length"] = WINDOW
    config["max_iterations"] = 20
    config["context_editing"] = {
        **dict(config.get("context_editing") or {}),
        "clear_high_tokens": 50_000,
        "clear_low_tokens": 10,
        "keep_pairs": 30,  # no pair is old enough to remove: the batch can only trim
    }
    state, fixture = seed_zero_beat_run(tmp_path / "trim-run", config=config)
    _reopen_all(state)
    extras = package_extra_tools(
        state, agent_name="V8", config=config, llm=None, graph=fixture.graph,
        recording_id="uploaded:demo/zero_beat_039c", graph_label="run_x/Graph.graphml", slot_range="all",
    )
    handoff, panel, writes, closed = reasoning_injections(state, config=config)
    middleware = ContextEditingMiddleware(
        state.run_dir, handoff=handoff, state_panel=panel, committed_writes=writes, closed_work=closed,
        context_length=config.get("context_length"), **reasoning_context_kwargs(config),
    )
    script = [
        ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID]}, call_id="c-inspect"),
        _decide(STEMI_ID, "c-decide", "Close STEMI."),
        ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID]}, call_id="c-status-1"),
        # Billed prompt over the high mark: the next request is a trim-only batch.
        _with_prompt(ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID]}, call_id="c-status-2"), 60_000),
        ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID]}, call_id="c-status-3"),
        ai_stop("Done."),
    ]
    lead = RecordingLead(
        responses=script,
        serializer=ResilientChatOpenAI(model="openai/gpt-test", api_key="test"),
        run_dir=str(state.run_dir),
    )
    try:
        run_turn_loop(
            state, llm=lead, model_name="fake-test-model", agent_name="V8", config=config,
            extra_tools=extras, tool_contract=ToolContractSpec(), middleware=middleware,
            graph=fixture.graph, recording_id="uploaded:demo/zero_beat_039c",
            graph_label="run_x/Graph.graphml", slot_range="all",
        )
        cleared = [r for r in read_run_log(Path(state.run_dir)) if r.get("event") == "context_cleared"]
        assert cleared, 'no clear batch ran'
        before, after = lead.requests[3], lead.requests[4]  # the quiet turn, then the trim-only batch
        whole = _tool_result(before, "c-decide")
        assert not whole.startswith("Cleared"), whole
        stubbed = _tool_result(after, "c-decide")
        assert stubbed.startswith("Cleared decide"), stubbed
        # It was a trim-only batch: nothing was removed.
        assert not any(r.get("removed_tool_call_ids") for r in cleared if "stage" in r and r.get("stage") == 1)
    finally:
        discard_reasoning_run_state(state.run_dir)
