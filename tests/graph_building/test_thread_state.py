from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from graph_building.control import RunStopped, request_stop
from graph_building.streaming import run_agent_streaming
from graph_building.thread_state import has_resumable_thread, load_messages, save_messages


def test_save_and_load_messages_roundtrip(tmp_path: Path):
    messages = [
        HumanMessage(content="Build the RCA tree."),
        AIMessage(content="I'll read the section."),
        ToolMessage(content="section body", tool_call_id="call-1", name="get_section"),
    ]
    path = save_messages(tmp_path, messages)
    assert path is not None
    assert not path.with_name("messages.json.tmp").exists()
    loaded = load_messages(tmp_path)
    assert loaded is not None
    assert [item.content for item in loaded] == [item.content for item in messages]
    assert has_resumable_thread(tmp_path)


def test_streaming_persists_thread_on_immediate_stop(tmp_path: Path):
    class Agent:
        def stream(self, _state, stream_mode="updates"):
            yield {"model": {"messages": [AIMessage(content="working on RCA")]}}
            request_stop(tmp_path, mode="immediate")
            yield {"model": {"messages": [AIMessage(content="should not land")]}}

    with pytest.raises(RunStopped):
        run_agent_streaming(Agent(), "task", run_path=tmp_path)

    loaded = load_messages(tmp_path)
    assert loaded is not None
    texts = [getattr(item, "content", "") for item in loaded]
    assert "working on RCA" in texts
    assert "should not land" not in texts
