"""The operator context cap is the window the agent is told."""

from __future__ import annotations

from tests.helpers.step_fixtures import write_builder_cost_rows

import json
from pathlib import Path

from langchain_core.messages import HumanMessage

from ecgpipeline.paths import AGENTS_DIR
from graph_building.context_offload import (
    CONTEXT_STEP_TOKENS,
    ContextOffloadMiddleware,
    agent_context_window,
    context_status_line,
    operator_context_cap,
)


def test_window_math_uses_a_token_cap_and_ignores_small_windows():
    assert agent_context_window(1_000_000, None) == (1_000_000, False)
    assert agent_context_window(1_000_000, 524_288) == (524_288, True)
    assert agent_context_window(1_000_000, 1_000_000) == (1_000_000, False)
    assert agent_context_window(1_000_000, 2_000_000) == (1_000_000, False)
    assert agent_context_window(1_048_576, 262_144) == (262_144, True)
    assert agent_context_window(None, 524_288) == (None, False)
    assert agent_context_window(1_000_000, 0) == (1_000_000, False)
    assert agent_context_window(1_000_000, -5) == (1_000_000, False)
    assert agent_context_window(1_000_000, True) == (1_000_000, False)
    assert agent_context_window(1_000_000, "nope") == (1_000_000, False)
    # At or below one step the stored cap is ignored and M is the full window.
    assert CONTEXT_STEP_TOKENS == 262_144
    assert agent_context_window(262_144, 1_000) == (262_144, False)
    assert agent_context_window(131_072, 524_288) == (131_072, False)
    assert agent_context_window(128_000, 50_000) == (128_000, False)
    assert agent_context_window(200_000, 50_000) == (200_000, False)
    assert agent_context_window(204_800, 100) == (204_800, False)
    assert context_status_line(100_000, 200_000) == "Context: 100000 of 200000 tokens."
    assert context_status_line(800_000, 1_000_000) == "Context: 800000 of 1000000 tokens."
    assert "offloaded" not in context_status_line(800_000, 1_000_000)


def test_cap_file_is_read_again_on_the_next_turn(tmp_path: Path):
    prefs = tmp_path / "ui_preferences.json"
    prefs.write_text(json.dumps({"builder_context_tokens": 200_000}), encoding="utf-8")
    write_builder_cost_rows(tmp_path, [{"prompt_tokens": 100_000, "context_length": 800_000}])
    middleware = ContextOffloadMiddleware(
        tmp_path,
        context_length=800_000,
        context_cap_path=prefs,
    )
    task = HumanMessage(content="build", id="human-task")

    def placed(update):
        assert update is not None
        return [item for item in update["messages"] if getattr(item, "id", None) != "__remove_all__"]

    first = placed(middleware.before_model({"messages": [task]}))
    assert first[-1].content == "Context: 100000 of 200000 tokens."

    prefs.write_text(json.dumps({"builder_context_tokens": 100_000}), encoding="utf-8")
    second = placed(middleware.before_model({"messages": first}))
    assert second[-1].content == "Context: 100000 of 100000 tokens."
    assert "offloaded" not in second[-1].content

    class Request:
        tool_call = {"name": "list_context", "id": "list-1", "args": {}}
        state = {"messages": second}

    listed = middleware.wrap_tool_call(Request(), lambda _request: None)
    assert listed.content.startswith("Last prompt: 100000 tokens. Window: 100000 tokens.")
    assert "offloaded" not in listed.content

    prefs.write_text(json.dumps({"builder_context_tokens": None}), encoding="utf-8")
    third = placed(middleware.before_model({"messages": second}))
    assert third[-1].content == "Context: 100000 of 800000 tokens."

    prefs.write_text(json.dumps({"builder_context_tokens": "nope"}), encoding="utf-8")
    write_builder_cost_rows(tmp_path, [{"prompt_tokens": 700_000, "context_length": 800_000}])
    fourth = placed(middleware.before_model({"messages": third}))
    assert fourth[-1].content == "Context: 700000 of 800000 tokens."

    # A window at or below 256k ignores the stored cap.
    prefs.write_text(json.dumps({"builder_context_tokens": 50_000}), encoding="utf-8")
    write_builder_cost_rows(tmp_path, [{"prompt_tokens": 40_000, "context_length": 200_000}])
    fifth = placed(middleware.before_model({"messages": fourth}))
    assert fifth[-1].content == "Context: 40000 of 200000 tokens."


def test_missing_cap_path_leaves_the_model_window(tmp_path: Path, monkeypatch):
    seen: list[Path | None] = []

    def record(path: Path | None, key: str = "builder_context_tokens") -> int | None:
        del key
        seen.append(path)
        return None

    monkeypatch.setattr("graph_building.context_offload.operator_context_cap", record)
    middleware = ContextOffloadMiddleware(tmp_path, context_length=1_050_000)
    update = middleware.before_model({"messages": [HumanMessage(content="build", id="human-task")]})
    assert update is not None
    message = [item for item in update["messages"] if getattr(item, "id", None) == "builder-context"][-1]
    assert message.content == "Context window: 1050000 tokens."
    assert seen == [None]


def test_operator_context_cap_reads_the_preferences_key(tmp_path: Path):
    path = tmp_path / "ui_preferences.json"
    assert operator_context_cap(path) is None
    path.write_text(
        json.dumps({"builder_context_tokens": 524_288, "builder_left_ratio": 0.2}),
        encoding="utf-8",
    )
    assert operator_context_cap(path) == 524_288
    path.write_text(json.dumps({"builder_context_eighths": 3}), encoding="utf-8")
    assert operator_context_cap(path) is None
    path.write_text(json.dumps({"builder_context_limit": 250_000}), encoding="utf-8")
    assert operator_context_cap(path) is None
    path.write_text(json.dumps({"builder_context_tokens": 0}), encoding="utf-8")
    assert operator_context_cap(path) is None
    path.write_text(json.dumps({"builder_context_tokens": 1.5}), encoding="utf-8")
    assert operator_context_cap(path) is None
    path.write_text(json.dumps({"builder_context_tokens": True}), encoding="utf-8")
    assert operator_context_cap(path) is None
    path.write_text("{", encoding="utf-8")
    assert operator_context_cap(path) is None


def test_operator_context_cap_reads_an_explicit_key(tmp_path: Path):
    from graph_building.context_offload import REASONING_CONTEXT_CAP_KEY

    path = tmp_path / "ui_preferences.json"
    path.write_text(
        json.dumps({
            "builder_context_tokens": 524_288,
            "reasoning_context_tokens": 786_432,
        }),
        encoding="utf-8",
    )
    assert operator_context_cap(path) == 524_288
    assert operator_context_cap(path, key=REASONING_CONTEXT_CAP_KEY) == 786_432
    path.write_text(json.dumps({"builder_context_tokens": 524_288}), encoding="utf-8")
    assert operator_context_cap(path, key=REASONING_CONTEXT_CAP_KEY) is None


def test_builder_runs_pass_the_preferences_file():
    for name in ("V2", "V3", "V4", "V5", "V7"):
        source = (AGENTS_DIR / name / "run.py").read_text(encoding="utf-8")
        assert "context_cap_path=PREFERENCES_PATH" in source
