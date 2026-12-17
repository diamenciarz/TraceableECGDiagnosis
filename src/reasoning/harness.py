"""Dry-run harness for diagnosis reasoning V5 (STA-126 / E1).

Drives ``run_turn_loop`` / ``execute_v5_turn_loop`` / ``data/reasoning_agents/V5/run.py``
with a scripted fake model. No network and no LLM provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from pydantic import Field

import networkx as nx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

from reasoning.packages import load_package_run
from reasoning.paths import REPORT_JSON_FILENAME, REPORT_MD_FILENAME
from reasoning.run_package import execute_v5_turn_loop
from reasoning.run_state import (
    LEDGER_STORE,
    ReasoningRunState,
    persist_reasoning_run,
)
from reasoning.seed import seed_reasoning_run
from reasoning.turn_loop import TurnLoopResult, load_package_config, package_extra_tools, run_turn_loop

ZERO_BEAT_SIGNAL_ID = "uploaded:demo/zero_beat_039c"
WINDOW_NOT_INTERPRETABLE = "cannot be interpreted"

# Synthetic graph ids for the 039c-shaped fixture. Not a real recording and not
# patient-report text.
STEMI_ID = "STEMI"
LONG_QT_ID = "Long_QT"
RBBB_ID = "Right_Bundle_Branch_Block"


class ScriptedChatModel(BaseChatModel):
    """Deterministic chat model for harness tests (no network)."""

    responses: list[BaseMessage]
    cursor: int = 0
    captured_messages: list[list[BaseMessage]] = Field(default_factory=list)
    captured_tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, kwargs
        self.captured_messages.append(list(messages))
        if not self.responses:
            message: BaseMessage = AIMessage(content="No scripted response.")
        else:
            index = min(self.cursor, len(self.responses) - 1)
            self.cursor += 1
            message = self.responses[index]
        usage_meta = getattr(message, "usage_metadata", None) or {}
        resp_meta = getattr(message, "response_metadata", None)
        if not isinstance(resp_meta, dict):
            resp_meta = {}
            message = message.model_copy(update={"response_metadata": resp_meta})
            resp_meta = message.response_metadata
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if not isinstance(token_usage, dict):
            token_usage = {}
            resp_meta["token_usage"] = token_usage
        prompt = int(usage_meta.get("input_tokens") or token_usage.get("prompt_tokens") or 120)
        completion = int(usage_meta.get("output_tokens") or token_usage.get("completion_tokens") or 12)
        token_usage.setdefault("prompt_tokens", prompt)
        token_usage.setdefault("completion_tokens", completion)
        if token_usage.get("cost") is None:
            token_usage["cost"] = 0
        del run_manager
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )

    def bind_tools(self, tools: Sequence[BaseTool | dict], **kwargs: Any) -> "ScriptedChatModel":
        del kwargs
        names: list[str] = []
        for item in tools:
            if isinstance(item, dict):
                name = str(item.get("name") or "").strip()
            else:
                name = str(getattr(item, "name", "") or "").strip()
            if name:
                names.append(name)
        self.captured_tool_names = names
        return self

    def with_config(self, config: dict | None = None, **kwargs: Any) -> "ScriptedChatModel":
        del config, kwargs
        return self


def ai_tool_call(
    name: str,
    args: Mapping[str, Any] | None = None,
    *,
    thought: str = "",
    call_id: str | None = None,
) -> AIMessage:
    """One scripted model turn that invokes a single tool."""
    call = str(call_id or f"call-{name}")
    return AIMessage(
        content=thought,
        tool_calls=[
            {
                "name": name,
                "args": dict(args or {}),
                "id": call,
                "type": "tool_call",
            }
        ],
    )


def ai_stop(thought: str = "Done.") -> AIMessage:
    """Final model turn with no tool calls, so the loop ends."""
    return AIMessage(content=thought)


@dataclass(frozen=True)
class ZeroBeatFixture:
    """039c-shaped case: zero analysable beats, no stored quotes, synthetic ids."""

    graph: nx.DiGraph
    visualization: list[dict[str, Any]]
    signal_id: str = ZERO_BEAT_SIGNAL_ID
    labels: dict[str, Any] | None = None
    documents: list[dict[str, Any]] | None = None
    node_history: Any = None
    diagnosis_ids: tuple[str, ...] = (STEMI_ID, LONG_QT_ID, RBBB_ID)
    open_diagnosis: str = LONG_QT_ID
    preclosed_diagnoses: tuple[str, ...] = (STEMI_ID, RBBB_ID)
    beats: list[dict[str, Any]] | None = None
    fs: int | None = None


BEATS_WINDOW_SIGNAL_ID = "uploaded:demo/beats_window"


def _ecg_rule(
    rule_name: str,
    diagnosis: str,
    *,
    feature: str,
    formula: str,
    n: int = 3,
) -> dict[str, Any]:
    """Synthetic rule payload. Values are placeholders; the window has no beats."""
    return {
        "rule_name": rule_name,
        "satisfied": False,
        "resulting_diagnoses": [diagnosis],
        "value": [False] * n,
        "beat_ids": list(range(n)),
        "formula": formula,
        "triggered_symptoms": [
            {
                "node_name": feature,
                "value": [0.0] * n,
                "beat_ids": list(range(n)),
                "components": [],
            }
        ],
    }


def zero_beat_039c_fixture() -> ZeroBeatFixture:
    """Build a synthetic zero-beat, no-quote case in the shape of recording 039c.

    ECG-only rows pre-close as undetermined (not absent). Long_QT stays open
    because a patient field the rule needs is missing — the same split the
    real 039c window had, without any patient-report text or stored quotes.
    """
    graph = nx.DiGraph()
    graph.add_node(STEMI_ID, type="Diagnosis", Name="Anterior ST elevation")
    graph.add_node(LONG_QT_ID, type="Diagnosis", Name="Long QT")
    graph.add_node(RBBB_ID, type="Diagnosis", Name="Right bundle branch block")
    graph.add_node("ST_deviation_J_point_lead_V3", type="ECG", unit="mm")
    graph.add_node("qt_interval_lead_V2", type="ECG", unit="ms")
    graph.add_node("qrs_duration_lead_V1", type="ECG", unit="ms")
    graph.add_node("stemi_rule", type="Rule", formula="ST_deviation_J_point_lead_V3 >= 1")
    graph.add_node("long_qt_rule", type="Rule", formula="qt_interval >= 480")
    graph.add_node("rbbb_rule", type="Rule", formula="qrs_duration >= 120")
    graph.add_node("age", type="Patient")
    graph.add_edge("ST_deviation_J_point_lead_V3", "stemi_rule", relationship="triggers")
    graph.add_edge("stemi_rule", STEMI_ID, relationship="results_in")
    graph.add_edge("qt_interval_lead_V2", "long_qt_rule", relationship="triggers")
    graph.add_edge("age", "long_qt_rule", relationship="triggers")
    graph.add_edge("long_qt_rule", LONG_QT_ID, relationship="results_in")
    graph.add_edge("qrs_duration_lead_V1", "rbbb_rule", relationship="triggers")
    graph.add_edge("rbbb_rule", RBBB_ID, relationship="results_in")
    visualization = [
        _ecg_rule(
            "stemi_rule",
            STEMI_ID,
            feature="ST_deviation_J_point_lead_V3",
            formula="ST_deviation_J_point_lead_V3 >= 1",
        ),
        _ecg_rule(
            "long_qt_rule",
            LONG_QT_ID,
            feature="qt_interval_lead_V2",
            formula="qt_interval >= 480",
        ),
        _ecg_rule(
            "rbbb_rule",
            RBBB_ID,
            feature="qrs_duration_lead_V1",
            formula="qrs_duration >= 120",
        ),
    ]
    return ZeroBeatFixture(graph=graph, visualization=visualization)


def beats_window_fixture(*, n: int = 3, fs: int = 500) -> ZeroBeatFixture:
    """Small synthetic window with analysable beats on the 039c-shaped graph.

    STEMI fires on every beat (pre-closes present). RBBB stays well below the
    cut-off (pre-closes absent). Long_QT stays open: age is missing.
    """
    base = zero_beat_039c_fixture()
    count = max(1, int(n))
    beats = [
        {
            "ordinal": index,
            "r_peak_sample": int(fs) * (index + 1),
            "time_s": float(index + 1),
            "slot_index": 0,
        }
        for index in range(count)
    ]
    visualization = [
        {
            "rule_name": "stemi_rule",
            "satisfied": True,
            "resulting_diagnoses": [STEMI_ID],
            "value": [True] * count,
            "beat_ids": list(range(count)),
            "formula": "ST_deviation_J_point_lead_V3 >= 1",
            "triggered_symptoms": [
                {
                    "node_name": "ST_deviation_J_point_lead_V3",
                    "value": [2.0] * count,
                    "beat_ids": list(range(count)),
                    "components": [],
                }
            ],
        },
        {
            "rule_name": "long_qt_rule",
            "satisfied": False,
            "resulting_diagnoses": [LONG_QT_ID],
            "value": [False] * count,
            "beat_ids": list(range(count)),
            "formula": "qt_interval >= 480",
            "triggered_symptoms": [
                {
                    "node_name": "qt_interval_lead_V2",
                    "value": [400.0] * count,
                    "beat_ids": list(range(count)),
                    "components": [],
                }
            ],
        },
        {
            "rule_name": "rbbb_rule",
            "satisfied": False,
            "resulting_diagnoses": [RBBB_ID],
            "value": [False] * count,
            "beat_ids": list(range(count)),
            "formula": "qrs_duration >= 120",
            "triggered_symptoms": [
                {
                    "node_name": "qrs_duration_lead_V1",
                    "value": [80.0] * count,
                    "beat_ids": list(range(count)),
                    "components": [],
                }
            ],
        },
    ]
    return ZeroBeatFixture(
        graph=base.graph,
        visualization=visualization,
        signal_id=BEATS_WINDOW_SIGNAL_ID,
        beats=beats,
        fs=int(fs),
        open_diagnosis=LONG_QT_ID,
        preclosed_diagnoses=(STEMI_ID, RBBB_ID),
    )


def seed_zero_beat_run(
    run_dir: Path,
    fixture: ZeroBeatFixture | None = None,
    *,
    config: Mapping[str, Any] | None = None,
) -> tuple[ReasoningRunState, ZeroBeatFixture]:
    """Write case + pre-close onto a new ``ReasoningRunState`` (0 beats, no quotes)."""
    fixture = fixture or zero_beat_039c_fixture()
    beats = list(fixture.beats) if fixture.beats is not None else []
    state = seed_reasoning_run(
        run_dir,
        graph=fixture.graph,
        visualization=fixture.visualization,
        beats=beats,
        labels=fixture.labels,
        documents=fixture.documents,
        node_history=fixture.node_history,
        signal_id=fixture.signal_id,
        fs=fixture.fs,
        slot_range="all",
        config=config if config is not None else load_package_config(),
        persist=True,
    )
    return state, fixture


def first_live_evidence_id(state: ReasoningRunState, diagnosis_id: str) -> str:
    """First non-retired evidence id on a ledger row (empty string if none)."""
    ledger = state.read().payload(LEDGER_STORE)
    rows = ledger.get("rows") if isinstance(ledger, dict) else {}
    row = rows.get(diagnosis_id) if isinstance(rows, dict) else None
    if not isinstance(row, dict):
        return ""
    for eid in row.get("evidence_ids") or []:
        text = str(eid).strip()
        if text:
            return text
    return ""


def mount_v5_tools(
    state: ReasoningRunState,
    *,
    extra_tools: Sequence[Any] = (),
    config: Mapping[str, Any] | None = None,
    llm: Any = None,
    model_name: str = "",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
    graph: Any = None,
) -> list[Any]:
    """Same tool list as the turn-loop package ``run.py``."""
    tools = list(extra_tools)
    mounted = {getattr(item, "name", None) for item in tools}
    cfg = config if config is not None else load_package_config(agent_name)
    for item in package_extra_tools(
        state,
        agent_name=agent_name,
        config=cfg,
        llm=llm,
        model_name=model_name,
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        graph=graph,
    ):
        name = getattr(item, "name", None)
        if name not in mounted:
            tools.append(item)
            mounted.add(name)
    return tools


def zero_beat_submit_script(
    *,
    open_diagnosis: str = LONG_QT_ID,
    inspect_diagnoses: Sequence[str] | None = None,
    missing_field: str = "age",
    context: str = "The tracing in this window is not interpretable from ECG.",
    conclusion: str = "The recording window cannot be interpreted from ECG.",
) -> list[BaseMessage]:
    """Scripted turns for the zero-beat trajectory in ``default_review``.

    Inspects, closes the open patient-gated row as undetermined, writes the
    interpretation note and Conclusion (one rejected write so checks run), then
    submits. Findings is code-built, so no row is present and nothing renders there.
    """
    diagnoses = list(inspect_diagnoses or (STEMI_ID, LONG_QT_ID, RBBB_ID))
    return [
        ai_tool_call(
            "inspect_diagnosis",
            {"diagnoses": diagnoses},
            thought="Read the open and pre-closed rows.",
            call_id="h-inspect",
        ),
        ai_tool_call(
            "missing_info",
            {"diagnosis": open_diagnosis},
            thought="See which patient field still changes the open row.",
            call_id="h-missing",
        ),
        ai_tool_call(
            "read_patient",
            {"fields": []},
            thought="Confirm which subject fields are present.",
            call_id="h-patient",
        ),
        ai_tool_call(
            "decide",
            {
                "diagnosis": open_diagnosis,
                "status": "undetermined",
                "missing": [missing_field],
            },
            thought="Leave the patient-gated row undetermined.",
            call_id="h-decide",
        ),
        ai_tool_call(
            "write_report",
            {"section": "conclusion", "markdown": "See [E999]."},
            thought="Cite a missing evidence id so the check rejects once.",
            call_id="h-write-bad",
        ),
        ai_tool_call(
            "write_interpretation",
            {"items": [{"diagnosis": "context", "text": context}]},
            thought="Write the case note; code builds the Findings lines.",
            call_id="h-findings",
        ),
        ai_tool_call(
            "write_report",
            {"section": "conclusion", "markdown": conclusion},
            thought="Write Conclusion.",
            call_id="h-conclusion",
        ),
        ai_tool_call(
            "view_report",
            {},
            thought="Confirm Technical quality from code.",
            call_id="h-view",
        ),
        ai_tool_call(
            "submit_report",
            {},
            thought="Commit after checks.",
            call_id="h-submit",
        ),
        ai_stop("Submitted."),
    ]


def zero_beat_idle_script(*, thought: str = "Stopping without submit_report.") -> list[BaseMessage]:
    """One turn, no tools: the loop ends and the ledger-only fallback runs."""
    return [ai_stop(thought)]


def idle_signal_check_script(*, summary: str = "No suspicious features.") -> list[BaseMessage]:
    """Scripted phase 0: finish with no fiducial or feature edits."""
    return [
        ai_tool_call(
            "finish_signal_check",
            {"summary": summary},
            thought="Features look consistent across leads.",
            call_id="sc-finish",
        ),
        ai_stop("Signal check finished."),
    ]


_UNSET = object()


def _attach_call_writer(llm: Any, run_dir: Path, model_name: str) -> None:
    """Give a scripted chat model the cost callback the lead gets, so its calls are booked once."""
    from reasoning.turn_loop import RunCostCallback

    if llm is None or not hasattr(llm, "_generate"):
        return
    existing = list(getattr(llm, "callbacks", None) or [])
    if any(isinstance(item, RunCostCallback) for item in existing):
        return
    try:
        llm.callbacks = existing + [RunCostCallback(run_dir, model_name, step_ledger=True)]
    except Exception:
        return


def run_dry_v5(
    state: ReasoningRunState,
    llm: Any,
    *,
    via: str = "package",
    model_name: str = "scripted-fake",
    agent_name: str = "V8",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    extra_tools: Sequence[Any] = (),
    config: Mapping[str, Any] | None = None,
    should_stop: Callable[..., bool] | None = None,
    persist: bool = True,
    signal_check_llm: Any = _UNSET,
    qualifier_eval_llm: Any = _UNSET,
    context_tabs_llm: Any = _UNSET,
    graph: Any = None,
) -> TurnLoopResult:
    """Run the V5 lead with a caller-supplied (usually scripted) model.

    ``via``:
    - ``package`` — ``data/reasoning_agents/V5/run.py`` (default; Stan's entry)
    - ``execute`` — ``execute_v5_turn_loop`` (fallback after the loop)
    - ``loop`` — ``run_turn_loop`` only (no fallback)
    """
    from reasoning.context_tabs import IdleContextTabsModel
    from reasoning.qualifier_eval import IdleQualifierEvalModel

    cfg = dict(config) if config is not None else None
    rec = recording_id or ZERO_BEAT_SIGNAL_ID
    # UNSET means the harness injects an idle phase model through the real
    # factory arguments. An explicit None uses the lead.
    sc_llm = (
        ScriptedChatModel(responses=idle_signal_check_script())
        if signal_check_llm is _UNSET
        else signal_check_llm
    )
    qe_llm = IdleQualifierEvalModel() if qualifier_eval_llm is _UNSET else qualifier_eval_llm
    # A scripted model is booked like a real one: by the per-call writer at call end (STA-469).
    for scripted in (sc_llm, qe_llm):
        _attach_call_writer(scripted, state.run_dir, model_name)
    tabs_llm = IdleContextTabsModel() if context_tabs_llm is _UNSET else context_tabs_llm
    if via == "package":
        run = load_package_run(agent_name)
        result = run(
            state=state,
            llm=llm,
            model_name=model_name,
            recording_id=rec,
            graph_label=graph_label,
            slot_range=slot_range or "all",
            operator_goal=operator_goal,
            extra_tools=tuple(extra_tools),
            should_stop=should_stop,
            signal_check_llm=sc_llm,
            qualifier_eval_llm=qe_llm,
            context_tabs_llm=tabs_llm,
            graph=graph,
        )
    elif via == "loop":
        tools = mount_v5_tools(
            state,
            extra_tools=extra_tools,
            config=cfg,
            agent_name=agent_name,
            graph=graph,
        )
        result = run_turn_loop(
            state,
            llm=llm,
            model_name=model_name,
            extra_tools=tools,
            agent_name=agent_name,
            config=cfg,
            recording_id=rec,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
            should_stop=should_stop,
            graph=graph,
        )
    elif via == "execute":
        tools = mount_v5_tools(
            state,
            extra_tools=extra_tools,
            config=cfg,
            agent_name=agent_name,
            graph=graph,
        )
        result = execute_v5_turn_loop(
            state,
            llm=llm,
            model_name=model_name,
            agent_name=agent_name,
            recording_id=rec,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
            extra_tools=tools,
            should_stop=should_stop,
            config=cfg,
            signal_check_llm=sc_llm,
            qualifier_eval_llm=qe_llm,
            context_tabs_llm=tabs_llm,
            graph=graph,
        )
    else:
        raise ValueError(f"via must be package, execute, or loop; got {via!r}")
    if persist:
        persist_reasoning_run(state.run_dir, label="dry_run")
    return result


def report_markdown(state: ReasoningRunState) -> str:
    path = Path(state.run_dir) / REPORT_MD_FILENAME
    if path.is_file():
        return path.read_text(encoding="utf-8")
    json_path = Path(state.run_dir) / REPORT_JSON_FILENAME
    if json_path.is_file():
        import json

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return str(payload.get("markdown") or "")
    return ""
