"""STA-472: scope-only "Always ..." qualifier conditions are satisfied by the run (prompt fix only).

Real loaders and builders (``judge_system_text``, ``judge_messages``, ``qualifier_tail``) over the real KB 160701
conditions and the real case B case store from the STA-457 rerun. A scripted model stands in only where a provider
call would happen. No paid call. The live comparison (AC4) reads Stan's next run, not this suite.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import networkx as nx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from kb.qualifier_context import node_payload
from reasoning.qualifier_judge import (
    TOOL_NAME,
    _converse,
    judge_messages,
    judge_system_text,
    qualifier_tail,
    return_condition,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
KB = FIXTURES / "caseB" / "real" / "kb160701_Graph.graphml"
RERUN = FIXTURES / "caseB_rerun"
PACKAGES = ("V9", "V10")

# The two-kind rule text that both packages must carry (pinned phrases, not the whole paragraph).
RULE_PHRASES = (
    "only names the interpretation task",
    "Return applies",
    "requires something to be present",
    'A leading "Always" does not decide which kind',
)

ALWAYS_SCOPE_ONLY = {
    "clinical_mi_biomarker_caveat",
    "lad_localization_caveat",
    "lad_occlusion_pattern_context",
    "reciprocal_st_context",
    "st_t_mimic_context",
    "stemi_threshold_caveat",
}
ALWAYS_REQUIRES_FACT = {"type_1_mi_criteria_context"}
SYNTHETIC = {
    "synthetic_when_prior_mi": "When a prior MI is documented, always consider the reinfarction criteria.",
    "synthetic_always_troponin": "Always show when a troponin result is being reviewed.",
}


def _graph() -> nx.DiGraph:
    return nx.read_graphml(KB)


def _case() -> dict[str, Any]:
    return json.loads((RERUN / "state" / "case.v000167.json").read_text(encoding="utf-8"))


def _condition_text(graph: nx.DiGraph, qid: str) -> str:
    cond = node_payload(graph, qid).get("condition")
    cond = json.loads(cond) if isinstance(cond, str) else (cond or {})
    return str(cond.get("text") or "")


def _text_conditions(graph: nx.DiGraph) -> dict[str, str]:
    out: dict[str, str] = {}
    for qid in graph.nodes:
        payload = node_payload(graph, qid)
        if payload.get("type") == "Qualifier" and payload.get("activation") == "text":
            out[str(qid)] = _condition_text(graph, str(qid))
    return out


def _tail_condition_text(tail: str) -> str:
    """The condition text as the judge reads it: the tail's JSON body, condition decoded."""
    body = json.loads(tail.split("\n", 1)[1].split("\n\n", 1)[0])
    cond = body["condition"]
    cond = json.loads(cond) if isinstance(cond, str) else cond
    return str(cond["text"])


def _baseline() -> dict[str, tuple[str, str]]:
    """qid -> (outcome, condition text) for the 52 rows of Grok Bot's judges.txt."""
    text = (RERUN / "judges.txt").read_text(encoding="utf-8")
    rows = re.findall(r"^## (\S+) \| (\S+) \|", text, re.M)
    graph = _graph()
    return {qid: (outcome, _condition_text(graph, qid)) for qid, outcome in rows}


# --- the two-kind rule, applied offline -------------------------------------------------------------------------

_LEAD = re.compile(r"^(?:always\s+(?:consider|apply|show)\s+)?(?:when|while)\s+", re.I)
_TASK = re.compile(
    r"^(?:a clinician or reviewer\s+)?(?:interpreting|evaluating|evaluates|assessing|applying)\b", re.I
)
# A clause that names a patient fact, history, document or clinical state: the condition then needs it.
_NEEDS_FACT = re.compile(
    r"\b(?:patient|after|following|post-|documented|present|suspected|available|serial|prior|evidence|"
    r"reviewed|reviewing|occur|reperfusion|fibrinolysis|PCI|CABG|pacing|LBBB|RBBB|bradycardia|"
    r"record|chart|angiograph\w*|autopsy)\b",
    re.I,
)


def classify(condition: str) -> str:
    """``scope-only`` or ``requires-fact``, by the rule the new prompt states."""
    rest = _LEAD.sub("", condition.strip(), count=1)
    if rest == condition.strip() or not _TASK.match(rest):
        return "requires-fact"
    return "requires-fact" if _NEEDS_FACT.search(rest) else "scope-only"


EXPECTED_SCOPE_ONLY_52 = ALWAYS_SCOPE_ONLY | {
    "acute_ischemia_grade_context",
    "acute_mi_assay_impact_context",
    "cabrera_limb_lead_display_note",
    "ecg_acute_ischemia_context",
    "inferoposterior_culprit_anatomy_context",
    "posterior_st_waveform_terminology_context",
    "sinus_node_supply_occlusion_context",
    "st_vector_site_area_context",
    "stemi_acquisition_timing",
}

# Every prompt where the new rule changes the expected outcome, other than baseline-undetermined scope-only rows.
# (qid -> one-line justification). Baseline `applies` rows that need a fact still follow from the rule: the note
# documents the fact the condition names.
JUSTIFIED_NON_SCOPE_FLIPS = {
    "type_1_mi_criteria_context": "needs Type 1 MI evidence; baseline applies cites documented chest discomfort and sweating, so it still follows",
    "type_2_mi_mechanism_context": "needs documented clinical context; baseline applies cites documented hypertension and smoking, so it still follows",
}


# --- scripted model ---------------------------------------------------------------------------------------------


class _Counting(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    calls: list = []
    lock: Any = None

    @property
    def _llm_type(self) -> str:
        return "sta472-counting"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        del stop, run_manager, kwargs
        with self.lock:
            self.calls.append(list(messages))
        msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": TOOL_NAME,
                    "args": {"outcome": "undetermined", "reason": "scripted", "evidence": []},
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self


def _with_synthetic(graph: nx.DiGraph) -> nx.DiGraph:
    for qid, text in SYNTHETIC.items():
        graph.add_node(qid, type="Qualifier", activation="text", text=text, condition=json.dumps({"type": "text", "text": text}))
    return graph


# --- AC2: deterministic pin -------------------------------------------------------------------------------------


@pytest.mark.parametrize("package", PACKAGES)
def test_system_text_carries_the_two_kind_rule(package: str) -> None:
    system = judge_system_text(package)
    missing = [phrase for phrase in RULE_PHRASES if phrase not in system]
    assert not missing, f"{package} qualifier_eval.txt lacks the two-kind rule text: {missing}"
    assert system.count("Example:") >= 4, f"{package}: the rule needs its generic worked examples"
    assert "No ECG findings provided" not in system, "the 'never no ECG findings provided' bullet belongs to STA-471"


def test_return_condition_docstring_states_the_rule() -> None:
    doc = return_condition.description
    assert "only names the interpretation task" in doc
    assert 'leading "Always"' in doc


@pytest.mark.parametrize("package", PACKAGES)
def test_every_real_and_synthetic_condition_reaches_the_model_once(package: str) -> None:
    graph = _with_synthetic(_graph())
    real = {qid: _condition_text(graph, qid) for qid in ALWAYS_SCOPE_ONLY | ALWAYS_REQUIRES_FACT}
    assert len(real) == 7 and all(text.startswith("Always") for text in real.values())
    conditions = {**real, **SYNTHETIC}
    case = _case()
    model = _Counting(calls=[], lock=threading.Lock())
    for qid, text in conditions.items():
        before = len(model.calls)
        messages, ids = judge_messages(case, graph, qid, agent_name=package)
        assert messages[0].content == judge_system_text(package)
        assert messages[2].content == qualifier_tail(graph, qid, case)
        assert _tail_condition_text(messages[2].content) == text, f"{qid}: condition not verbatim"
        answer, error = _converse(_NoState(), qid, model, list(messages), ids)
        assert error == "" and answer is not None
        assert len(model.calls) - before == 1, f"{qid}: expected exactly one model call"
    assert len(model.calls) == len(conditions)
    for call in model.calls:
        assert all(phrase in call[0].content for phrase in RULE_PHRASES), "rule missing from the system message"


class _NoState:
    """``_converse`` only passes ``state`` to the retry logger, which a valid answer never reaches."""


# --- AC3: offline check over all 52 judges ----------------------------------------------------------------------


def test_offline_judge_rule_changes_over_all_52() -> None:
    baseline = _baseline()
    assert len(baseline) == 52
    graph = _graph()
    assert sum(1 for q in ALWAYS_SCOPE_ONLY | ALWAYS_REQUIRES_FACT if q in baseline) == 7
    kinds = {qid: classify(text) for qid, (_, text) in baseline.items()}
    scope_only = {qid for qid, kind in kinds.items() if kind == "scope-only"}
    assert scope_only == EXPECTED_SCOPE_ONLY_52, sorted(scope_only ^ EXPECTED_SCOPE_ONLY_52)
    assert classify(SYNTHETIC["synthetic_when_prior_mi"]) == "requires-fact"
    assert classify(SYNTHETIC["synthetic_always_troponin"]) == "requires-fact"

    # Every prompt is built from the real loaders for both packages and carries its condition verbatim.
    case = _case()
    for package in PACKAGES:
        for qid, (_, text) in baseline.items():
            messages, _ = judge_messages(case, graph, qid, agent_name=package)
            assert _tail_condition_text(messages[2].content) == text

    changes = {qid: ("applies") for qid in scope_only if baseline[qid][0] != "applies"}
    held = {qid for qid in scope_only if baseline[qid][0] == "applies"}
    requires_applies = {qid for qid, kind in kinds.items() if kind == "requires-fact" and baseline[qid][0] == "applies"}
    # intended flips: scope-only rows that were not applies (undetermined, none was does_not_apply)
    assert {baseline[q][0] for q in changes} == {"undetermined"}
    assert set(changes) == EXPECTED_SCOPE_ONLY_52 - held
    assert len(changes) == 10 and held == {
        "clinical_mi_biomarker_caveat",
        "lad_occlusion_pattern_context",
        "st_t_mimic_context",
        "stemi_threshold_caveat",
        "cabrera_limb_lead_display_note",
    }
    # the only other prompts the rule touches: requires-fact rows with baseline applies, each justified
    assert requires_applies == set(JUSTIFIED_NON_SCOPE_FLIPS)
    for qid, why in JUSTIFIED_NON_SCOPE_FLIPS.items():
        assert why
