"""STA-166 / L1: shared LeadWorker class, golden three-kind run, fake kind."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from ecgpipeline.step_records import cost_rows as _read_cost_jsonl
from graph_building.graph_saving import save_graphml
from reasoning.harness import (
    LONG_QT_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    idle_signal_check_script,
    run_dry_v5,
    seed_zero_beat_run,
    zero_beat_039c_fixture,
)
from ecgpipeline.worker_threads import worker_id_from_dir_name
from reasoning.lead_worker import (
    STATUS_FINISHED,
    LeadWorker,
    WorkerKind,
    WorkerOutcome,
    load_worker_thread,
)
from reasoning.run_state import LEDGER_STORE, QUALIFIER_FACTS_STORE, discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run
import app.reasoning_service  # bind app resolvers for isolated pytest
from reasoning.turn_loop import load_package_config
from reasoning.worker_spec import derived_worker_id
from reasoning.worker_log import (
    load_worker_events,
    load_worker_index,
    load_worker_messages,
    workers_root,
)

GOLDEN_PATH = Path(__file__).resolve().parent / "goldens" / "sta166_run_dir.json"
QID = "q_habitus"
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.I,
)
GRAPH_PATH_RE = re.compile(r"Graph: /\S+")
CASE_ID_RE = re.compile(r"case-[0-9a-f]{12}")
STABLE_IDS = {
    "reasoning-worker-system",
    "reasoning-worker-case",
    "reasoning-worker-own",
    "reasoning-qualifier-eval-system",
    "reasoning-qualifier-eval-own",
    "reasoning-signal-check-system",
    "reasoning-signal-check-table",
    "reasoning-system",
}


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in {"at"}:
                continue
            if key in {"id", "lc_id"} and isinstance(item, str) and (
                UUID_RE.match(item) or item.startswith("lc_run--")
            ):
                continue
            out[key] = _strip_volatile(item)
        return out
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    if isinstance(value, str):
        return CASE_ID_RE.sub("case-<id>", GRAPH_PATH_RE.sub("Graph: <graph>", value))
    return value


def _message_shape(message: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": str(getattr(message, "type", "") or ""),
        "name": str(getattr(message, "name", "") or ""),
        "content": getattr(message, "content", ""),
    }
    msg_id = getattr(message, "id", None)
    if isinstance(msg_id, str) and msg_id and msg_id in STABLE_IDS:
        payload["id"] = msg_id
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        payload["tool_calls"] = [
            {"name": call.get("name"), "args": call.get("args"), "id": call.get("id")}
            if isinstance(call, dict)
            else {"name": str(call)}
            for call in tool_calls
        ]
    return payload


def golden_fixture():
    base = zero_beat_039c_fixture()
    graph = base.graph.copy()
    graph.add_node(
        QID,
        type="Qualifier",
        text="Body habitus changes voltage.",
        targets=[LONG_QT_ID],
        effect={"kind": "interpret", "how": "treat low voltage as expected"},
        condition={"type": "text", "text": "Context names obesity."},
    )
    graph.add_edge(QID, LONG_QT_ID, relationship="qualifies")
    return replace(
        base,
        graph=graph,
        documents=[
            {
                "name": "referral_note",
                "link": "referral_note.txt",
                "text": "Obesity noted on the referral.",
            }
        ],
    )


def _open_tree_result(diagnosis: str, reasoning: str, snippet: str = ""):
    return ai_tool_call(
        "return_result",
        {
            "verdict": "undetermined",
            "reasoning": reasoning,
            "concerns": [],
            "report_snippet": snippet,
        },
        thought="Return the open tree.",
        call_id=f"ret-{diagnosis}",
    )


_ROUTE_INIT = threading.Lock()


class _RoutedLead(ScriptedChatModel):
    """One script per diagnosis. Open trees run concurrently and must not share a cursor."""

    def _routes(self) -> dict[str, ScriptedChatModel]:
        with _ROUTE_INIT:
            routes = getattr(self, "_route_models", None)
            if routes is not None:
                return routes
            routes = {
                "lead": ScriptedChatModel(responses=[
                    ai_tool_call("worker_status", {}, thought="Start open-row workers.", call_id="lead-status"),
                    ai_stop("Lead done."),
                ]),
                "Long_QT": ScriptedChatModel(responses=[
                    _open_tree_result(
                        "Long_QT",
                        "Long_QT stays open because age is missing.",
                        "QT cannot be settled on this window.",
                    ),
                    ai_stop("Returned."),
                ]),
                "Right_Bundle_Branch_Block": ScriptedChatModel(responses=[
                    _open_tree_result(
                        "Right_Bundle_Branch_Block",
                        "Right bundle branch block stays open because the rule value is unknown.",
                        "The conduction finding cannot be settled on this window.",
                    ),
                    ai_stop("Returned."),
                ]),
                "STEMI": ScriptedChatModel(responses=[
                    _open_tree_result(
                        "STEMI",
                        "The ST-elevation diagnosis stays open because the rule value is unknown.",
                        "The ST-elevation finding cannot be settled on this window.",
                    ),
                    ai_stop("Returned."),
                ]),
            }
            object.__setattr__(self, "_route_models", routes)
            return routes

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = "\n".join(str(getattr(message, "content", "") or "") for message in messages)
        key = "lead"
        for name in ("Long_QT", "Right_Bundle_Branch_Block", "STEMI"):
            if f"Your diagnosis is {name}." in text:
                key = name
                break
        model = self._routes()[key]
        return model._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def qualifier_script():
    return [
        ai_tool_call(
            "return_condition",
            {"outcome": "applies", "reason": "Referral note names obesity.", "evidence": ["doc:referral_note"]},
            thought="Condition holds.",
            call_id="qe-return",
        ),
        ai_stop("Recorded."),
    ]


def snapshot_run_dir(state) -> dict[str, Any]:
    run_dir = Path(state.run_dir)
    workers: dict[str, Any] = {}
    root = workers_root(run_dir)
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.is_dir():
                continue
            worker_id = worker_id_from_dir_name(path.name)
            thread = load_worker_thread(run_dir, worker_id)
            workers[worker_id] = {
                "events": _strip_volatile(load_worker_events(run_dir, worker_id)),
                "messages": _strip_volatile(load_worker_messages(run_dir, worker_id)),
                "thread": _strip_volatile([_message_shape(item) for item in thread]),
            }
    ledger = state.read().payload(LEDGER_STORE)
    facts = state.read().payload(QUALIFIER_FACTS_STORE)
    cost = _strip_volatile(_read_cost_jsonl(run_dir))
    index = load_worker_index(run_dir)
    return {
        "workers": workers,
        "index": _strip_volatile(index),
        "ledger_rows": {
            key: {
                "status": (row or {}).get("status"),
                "decided_by": (row or {}).get("decided_by"),
            }
            for key, row in ((ledger.get("rows") or {}) if isinstance(ledger, dict) else {}).items()
            if isinstance(row, dict)
        },
        "qualifier_facts": _strip_volatile(facts),
        "cost": [
            {
                "agent_id": row.get("agent_id"),
                "role": row.get("role"),
                "model": row.get("model"),
                "prompt_tokens": row.get("prompt_tokens"),
                "completion_tokens": row.get("completion_tokens"),
            }
            for row in cost
            if str(row.get("role") or row.get("worker_kind") or "") in {"worker", "qualifier_eval", "tree", "signal_check"}
            or str(row.get("agent_id") or "").startswith("qualifier")
            or str(row.get("agent_id") or "") in {
                "signal_check",
                derived_worker_id("signal_check", "signal_check"),
                LONG_QT_ID,
                derived_worker_id("tree", LONG_QT_ID),
            }
        ],
    }


def _run_three_kinds(run_dir: Path):
    fixture = golden_fixture()
    run_dir.mkdir(parents=True, exist_ok=True)
    graph_path = run_dir / "Graph.graphml"
    save_graphml(fixture.graph, graph_path)
    state = seed_reasoning_run(
        run_dir,
        graph=fixture.graph,
        visualization=fixture.visualization,
        beats=list(fixture.beats) if fixture.beats is not None else [],
        documents=fixture.documents,
        signal_id=fixture.signal_id,
        fs=fixture.fs,
        slot_range="all",
        graph_path=str(graph_path),
        config={**load_package_config(), "max_parallel_workers": 1},
        persist=True,
    )
    run_dry_v5(
        state,
        _RoutedLead(responses=[]),
        via="execute",
        recording_id=fixture.signal_id,
        slot_range="all",
        signal_check_llm=ScriptedChatModel(responses=idle_signal_check_script()),
        qualifier_eval_llm=ScriptedChatModel(responses=qualifier_script()),
        graph=fixture.graph,
    )
    return state


def test_fake_kind_start_and_resume(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "fake")

    def make_tools(state, holder, **_):
        del state

        @tool("finish")
        def finish(note: str) -> str:
            """Finish this fake worker with a note."""
            holder["kind"] = "result"
            holder["payload"] = {"note": note}
            return note

        return [finish]

    def own_message(state, item, **_):
        del state
        return HumanMessage(content=f"item={item}", id="fake-own")

    def prefix(state, **_):
        del state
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
    try:
        started = LeadWorker(
            state, kind, ScriptedChatModel(responses=[
                ai_tool_call("finish", {"note": "started"}, call_id="f1"),
                ai_stop("done"),
            ]),
            model_name="scripted-fake",
        ).start("alpha")
        assert started.status == STATUS_FINISHED
        assert started.argument == "started"
        assert started.worker_id == "fake:alpha"
        thread = load_worker_thread(state.run_dir, "fake:alpha")
        assert thread
        kinds = [row["kind"] for row in load_worker_events(state.run_dir, "fake:alpha")]
        assert "started" in kinds

        resumed = LeadWorker(
            state, kind, ScriptedChatModel(responses=[
                ai_tool_call("finish", {"note": "resumed"}, call_id="f2"),
                ai_stop("done"),
            ]),
            model_name="scripted-fake",
        ).resume("fake:alpha", "please continue", item="alpha")
        assert resumed.status == STATUS_FINISHED
        assert resumed.argument == "resumed"
        continued = load_worker_thread(state.run_dir, "fake:alpha")
        assert len(continued) > len(thread)
        after = [row["kind"] for row in load_worker_events(state.run_dir, "fake:alpha")]
        assert "resumed" in after
        assert "answer" in after
    finally:
        discard_reasoning_run_state(state.run_dir)


def _canonical(snapshot: dict) -> dict:
    """Sort only the order-unstable lists (wave-0 tree workers finish in a nondeterministic order)."""

    def dump(row) -> str:
        return json.dumps(row, sort_keys=True, ensure_ascii=False)

    out = dict(snapshot)
    index = dict(out["index"])
    index["workers"] = sorted(index["workers"], key=lambda r: (str(r.get("id")), dump(r)))
    out["index"] = index
    out["cost"] = sorted(
        out["cost"], key=lambda r: (str(r.get("agent_id")), str(r.get("role")), dump(r))
    )
    return out


def test_golden_run_dry_v5_three_kinds_matches_master(tmp_path: Path):
    expected = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    state = _run_three_kinds(tmp_path / "golden")
    try:
        actual = snapshot_run_dir(state)
        assert set(actual["workers"]) == {
            derived_worker_id("tree", "Long_QT"),
            derived_worker_id("tree", "Right_Bundle_Branch_Block"),
            derived_worker_id("tree", "STEMI"),
            derived_worker_id("signal_check", "signal_check"),
        }
        assert _canonical(actual) == _canonical(expected)
    finally:
        discard_reasoning_run_state(state.run_dir)
