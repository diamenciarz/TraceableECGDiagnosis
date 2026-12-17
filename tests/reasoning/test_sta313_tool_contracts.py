"""STA-313: V8 reasoning opts into ToolContract."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage

from agent_harness.tool_contracts import ToolContractSpec, tool_json_schema
from ecgpipeline.paths import REPO_ROOT
from ecgpipeline.step_records import execution_rows
from reasoning.harness import ScriptedChatModel
from reasoning.run_state import discard_reasoning_run_state
from reasoning.tool_catalog import lead_tools_for_agent
from reasoning.turn_loop import load_package_config, run_turn_loop
from tests.reasoning.test_turn_loop import _seed_run

SNAPSHOT = (
    REPO_ROOT / "tests" / "reasoning" / "snapshots" / "v8_reasoning_bound_schemas.json"
)
V8 = REPO_ROOT / "data" / "reasoning_agents" / "V8"


def _dump(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def test_v8_reasoning_bound_schemas_match_snapshot() -> None:
    tools = lead_tools_for_agent("V8")
    live = {item.name: tool_json_schema(item) for item in tools}
    if not SNAPSHOT.is_file():
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(_dump(live), encoding="utf-8")
    assert _dump(live) == SNAPSHOT.read_text(encoding="utf-8")


def test_v8_reasoning_binds_through_tool_contract() -> None:
    source = (V8 / "run.py").read_text(encoding="utf-8")
    assert "ToolContract.apply" in source
    assert "tool_contract=" in source


def test_v8_scripted_turn_unknown_argument_is_contract_error(tmp_path: Path) -> None:
    state = _seed_run(tmp_path)
    try:
        fake = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="Check evaluability first.",
                    tool_calls=[
                        {
                            "name": "read_patient",
                            "args": {"fields": [], "bogus": 1},
                            "id": "call-read",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Nothing else to do this turn."),
            ]
        )
        config = load_package_config("V8")
        config["max_iterations"] = 5
        run_turn_loop(
            state,
            llm=fake,
            model_name="fake-test-model",
            agent_name="V8",
            config=config,
            tool_contract=ToolContractSpec(),
            recording_id="uploaded:demo/039c",
            graph_label="run_x/Graph.graphml",
            slot_range="0-10s",
        )
        rows = execution_rows(state.run_dir)
        results = [row for row in rows if row.get("kind") == "tool_result"]
        assert results
        body = str(results[0].get("body") or "")
        assert body.startswith("Error:")
        assert "bogus" in body
        assert "fields" in body
        assert '"available"' not in body
    finally:
        discard_reasoning_run_state(state.run_dir)
