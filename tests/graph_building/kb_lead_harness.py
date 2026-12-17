"""Drive the real V8 lead loop with a scripted transport. No model is called.

The lead is built the way ``data/graph_building/agents/V8/run.py`` builds it: the real
tools from ``build_tools``, the real ``build_editing`` middleware, a real ``create_agent``
loop and the real chat client. Only the HTTP transport is scripted: it answers each
request with the tool calls the script names and the usage the script reports, and it
records every outgoing request byte for byte.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage

from agent_harness.prompt_cache import configure_prompt_cache
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.corpus import SourceCatalog
from graph_building.cost import RunCostCallback
from graph_building.node_history import NodeHistoryLog
from graph_building.paths import BUILTIN_SOURCE_ID
from graph_building.run_state import AUDIT_FLAGS_STORE, RunState
from graph_building.runner import _load_agent_module
from graph_building.streaming import run_agent_streaming

MODEL = "openai/gpt-test"
V8 = AGENTS_DIR / "V8"


@dataclass
class Turn:
    """One scripted model reply: tool calls (name, args), and the reported usage."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    prompt_tokens: int = 1_000
    text: str = ""


Script = Callable[[int, list[dict[str, Any]]], Turn]


class Recorder:
    """Every outgoing request, as raw bytes and as parsed JSON."""

    def __init__(self, script: Script) -> None:
        self.script = script
        self.raw: list[bytes] = []
        self.bodies: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.raw.append(bytes(request.content))
        body = json.loads(request.content.decode("utf-8"))
        self.bodies.append(body)
        index = len(self.bodies) - 1
        turn = self.script(index, self.bodies)
        message: dict[str, Any] = {"role": "assistant", "content": turn.text or ("working" if turn.calls else "done")}
        if turn.calls:
            message["tool_calls"] = [
                {
                    "id": f"call_{index}_{n}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
                for n, (name, args) in enumerate(turn.calls)
            ]
        completion = {
            "id": f"chatcmpl-{index}",
            "object": "chat.completion",
            "created": 1,
            "model": MODEL,
            "choices": [
                {"index": 0, "message": message, "finish_reason": "tool_calls" if turn.calls else "stop"}
            ],
            "usage": {
                "prompt_tokens": turn.prompt_tokens,
                "completion_tokens": 10,
                "total_tokens": turn.prompt_tokens + 10,
                "prompt_tokens_details": {"cached_tokens": 0},
                "cost": 0.0,
            },
        }
        return httpx.Response(200, json=completion)


def call_id(turn: int, position: int = 0) -> str:
    return f"call_{turn}_{position}"


def tool_results(body: dict[str, Any]) -> dict[str, str]:
    """tool_call_id -> result text, for every tool message in one request."""
    out: dict[str, str] = {}
    for message in body.get("messages", []):
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
        out[str(message.get("tool_call_id"))] = str(content)
    return out


def assistant_calls(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """call id -> {"name", "arguments"} for every assistant tool call in one request."""
    out: dict[str, dict[str, Any]] = {}
    for message in body.get("messages", []):
        for call in message.get("tool_calls") or []:
            out[str(call["id"])] = {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}
    return out


def builder() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.set_formula_policy("v11")
    graph.set_patient_datatypes(("bool", "number", "enum"))
    graph.set_kb_checks(["formula_grouping", "signed_comparison_precondition", "number_provenance", "inferred_branch_stale"])
    return graph


def patients(graph: GraphBuilder, names: tuple[str, ...] = ("a", "b", "c")) -> None:
    for name in names:
        result = graph.define_patient_node(name, "bool", name.upper(), [BUILTIN_SOURCE_ID], Name=name.upper())
        assert not str(result).startswith("Error:"), result


class Lead:
    """The V8 lead, built from the real parts, with a scripted transport."""

    def __init__(
        self,
        run_path: Path,
        graph: GraphBuilder,
        script: Script,
        *,
        documents: list[dict[str, Any]] | None = None,
        context_length: int = 1_000_000,
        keep_pairs: int = 2,
        use_history: NodeHistoryLog | None = None,
        catalog: SourceCatalog | None = None,
        worker_runner: Any = None,
        seed_ledger: bool = False,
    ) -> None:
        self.run_path = Path(run_path)
        self.graph = graph
        self.documents = list(documents or [])
        self.recorder = Recorder(script)
        module = _load_agent_module("V8", V8)
        self.module = module
        self.history = use_history or NodeHistoryLog(self.run_path, agent_name="V8")
        RunState.for_run(self.run_path).enable_store(AUDIT_FLAGS_STORE)
        RunState.for_run(self.run_path).attach_graph(graph)
        checkpoints = CheckpointManager(
            run_path=self.run_path, kg_builder=graph, memory_file=self.run_path / "memory.json", agent_name="V8"
        )
        self.tools = module.build_tools(
            kg=graph,
            history=self.history,
            run_path=self.run_path,
            run_name=self.run_path,
            catalog=catalog if catalog is not None else SourceCatalog(documents_root=self.run_path, files=[]),
            documents=self.documents,
            file_status=None,
            checkpoint_manager=checkpoints,
            prefix_skills=[],
            worker_runner=worker_runner,
        )
        if seed_ledger:
            module.prepare_ledger(self.run_path, self.documents)
        config = {"context_length": context_length, "context_editing": {"keep_pairs": keep_pairs}}
        self.editing = module.build_editing(
            self.run_path,
            graph=graph,
            documents=self.documents,
            file_status=None,
            config=config,
            agent_path=V8,
            prefix_skills=[],
        )
        # (ids the lead had, ids it was sent) for every before_model turn.
        self.edits: list[tuple[list[str], list[str]]] = []
        original_before_model = self.editing.before_model

        def spy(state: Any, runtime: Any = None) -> Any:
            incoming = [str(getattr(m, "id", "") or "") for m in state["messages"]]
            update = original_before_model(state, runtime)
            if update is None:
                outgoing = list(incoming)
            else:
                outgoing = [str(getattr(m, "id", "") or "") for m in update["messages"][1:]]
            self.edits.append((incoming, outgoing))
            return update

        self.editing.before_model = spy  # type: ignore[method-assign]
        llm = ResilientChatOpenAI(
            model=MODEL,
            api_key="test",
            base_url="https://openrouter.test/api/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(self.recorder.handler)),
            callbacks=[RunCostCallback(self.run_path, MODEL, context_length=context_length)],
        )
        configure_prompt_cache(llm, "test-session", isolate=True)
        self.agent = create_agent(
            llm,
            self.tools,
            system_prompt=SystemMessage(content="You are the lead."),
            middleware=[self.editing],
        )

    def run(self, task: str = "Build the knowledge base.") -> dict[str, Any]:
        return run_agent_streaming(self.agent, task, run_path=self.run_path, checkpoint_stop_at_turn=True)

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return self.recorder.bodies

    @property
    def raw(self) -> list[bytes]:
        return self.recorder.raw
