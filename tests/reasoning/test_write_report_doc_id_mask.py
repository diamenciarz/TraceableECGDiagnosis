"""write_report must not read digits inside a link target or a document id as measurements.

Demo 039c (1 Dec): ``(see [patient document](node:doc-b98210f10c3e70c167ae))`` made
``write_report`` report ``value: 8210`` and ``value: 67`` for numbers the model never typed.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.checks import cited_number_issues, literal_number_issues
from reasoning.preclose import STATUS_PRESENT
from reasoning.report_tools import make_report_tools, submit_report
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)
from tests.reasoning.test_read_tools import _beats, _ecg_rule

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "write_report_doc_id_run.json").read_text(encoding="utf-8")
)
PAYLOAD = FIXTURE["payload"]
CONCLUSION_PAYLOAD = {"section": "conclusion", "markdown": PAYLOAD["markdown"]}
LETTER_FIRST = "doc-b98210f10c3e70c167ae"
DIGIT_FIRST = "doc-3982104f10c3e70c16ae"


def _build_case() -> dict:
    graph = nx.DiGraph()
    visualization = []
    for row in FIXTURE["diagnoses"]:
        graph.add_node(row["name"], type="Diagnosis", Name=row["name"])
        graph.add_node(row["feature"], type="ECG", unit="ms")
        graph.add_node(row["rule"], type="Rule", formula="x >= 1")
        graph.add_edge(row["feature"], row["rule"], relationship="triggers")
        graph.add_edge(row["rule"], row["name"], relationship="results_in")
        visualization.append(
            _ecg_rule(
                row["rule"], row["name"], feature=row["feature"], formula="x >= 1",
                satisfied=True, values=[2.0, 2.0, 2.0], flags=[True] * 3, n=3,
            )
        )
    beats = _beats(3)
    docs = [FIXTURE["document"]]
    case = build_case_store(
        graph, visualization=visualization, beats=beats, labels={"patient_values": {}},
        documents=docs, node_history={"events": []}, signal_id="uploaded:demo/039c",
    )
    return attach_case_reads(
        case, graph, visualization=visualization, beats=beats,
        labels={"patient_values": {}}, documents=docs, node_history={"events": []}, slots=None,
    )


def _item(refs: list[str]) -> dict:
    return {
        "direction": "supports", "claim": "criterion evaluated", "refs": refs,
        "resolved": [{"ref": refs[0], "scheme": refs[0].split(":")[0]}], "source": "agent",
    }


def _state(tmp_path: Path) -> ReasoningRunState:
    state = ReasoningRunState.load(tmp_path / "doc_id")
    with state.write("case") as tx:
        tx.replace(CASE_STORE, _build_case())
    items = {}
    rows = {}
    for row in FIXTURE["diagnoses"]:
        items[row["evidence"]] = _item([f"rule:{row['rule']}@all"])
        rows[row["name"]] = {
            "status": STATUS_PRESENT, "decided_by": "agent", "evidence_ids": [row["evidence"]],
            "beats": "all", "missing_fields": [], "note": "",
        }
    items[FIXTURE["document_evidence"]["id"]] = _item([f"doc:{FIXTURE['document']['name']}"])
    with state.write("ledger") as tx:
        tx.replace(LEDGER_STORE, {"schema_version": 1, "rows": rows})
        tx.replace(EVIDENCE_STORE, {"schema_version": 1, "items": items})
    return state


def _tools(state: ReasoningRunState) -> dict:
    return {t.name: t for t in make_report_tools(state, agent_name="V10")}


def test_w1_verbatim_payload_is_saved_through_the_production_tool(tmp_path: Path):
    state = _state(tmp_path)
    try:
        tools = _tools(state)
        # Findings is code-built (STA-475), so the recorded text goes through the Conclusion.
        result = tools["write_report"].invoke(CONCLUSION_PAYLOAD)
        assert "Error:" not in result, result
        data = json.loads(result)
        assert data["section"] == "conclusion"
        assert data["unresolved_refs"] == []
        section = state.read().payload(REPORT_STORE)["sections"]["conclusion"]
        assert section["markdown"] == PAYLOAD["markdown"]
        view = json.loads(tools["view_report"].invoke({}))
        conclusion = next(item for item in view["sections"] if item["id"] == "conclusion")
        assert conclusion["owner"] == "model"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_w3_agent_text_survives_submit_report(tmp_path: Path):
    state = _state(tmp_path)
    try:
        tools = _tools(state)
        conclusion = PAYLOAD["markdown"] + "\n" + " ".join(
            f"[[{row['name']}]] [{row['evidence']}]." for row in FIXTURE["diagnoses"]
        )
        result = tools["write_report"].invoke({"section": "conclusion", "markdown": conclusion})
        assert not result.startswith("Error:"), result
        result = tools["submit_report"].invoke({})
        assert not result.startswith("Error:"), result
        report = state.read().payload(REPORT_STORE)
        assert report["submitted"] is True
        assert report["incomplete"] is False
        assert report["sections"]["conclusion"]["markdown"] == conclusion
        assert "Incomplete report (automated fallback)" not in json.dumps(report)
    finally:
        discard_reasoning_run_state(state.run_dir)


def _issues(text: str, case: dict) -> list[str]:
    cited = cited_number_issues(text, case=case, graph=None, strict_cited_numbers=True)
    return [i.error for i in cited] + [i.error for i in literal_number_issues(text, case=case)]


@pytest.fixture(scope="module")
def case() -> dict:
    return _build_case()


@pytest.mark.parametrize("doc_id", [LETTER_FIRST, DIGIT_FIRST, f"{DIGIT_FIRST}-3", f"{LETTER_FIRST}-3"])
@pytest.mark.parametrize("form", ["link", "plain"])
def test_w4_document_id_digits_are_not_numbers(case, doc_id, form):
    text = f"(see [d](node:{doc_id}))" if form == "link" else f"See {doc_id} now."
    assert _issues(text, case) == []


def test_w4_typed_number_beside_a_feature_link_still_fails(case):
    errors = _issues("QRS 8210 ms was seen [QRS](feature:qrs_duration_lead_V1).", case)
    assert any("8210" in e for e in errors)


def test_w4_number_in_link_label_is_still_scanned(case):
    errors = _issues("[QRS 150](feature:qrs_duration_lead_V1) was seen.", case)
    assert any("150" in e for e in errors)
    errors = _issues(f"See [patient 4242 document](node:{DIGIT_FIRST}).", case)
    assert any("4242" in e for e in errors)


def test_w4_wrong_number_in_prose_beside_a_document_link_still_fails(case):
    errors = _issues(f"Pain for 9999 minutes (see [d](node:{LETTER_FIRST})).", case)
    assert any("9999" in e for e in errors)


def test_w4_untouched_forms_still_pass(case):
    """Regression guard: the ``ecg:`` beats phrase already passed on master (not a bug reproduction)."""
    assert _issues("ST [ST](ecg:lead=V1&beats=2-5) up.", case) == []
    assert _issues("Wide QRS [E12].", case) == []


@pytest.mark.parametrize(
    "text",
    [
        "See [d](ecg:lead=II&t=3.5).",
        "See [x](https://example.org/a/2024).",
        "See [d](node:doc-B98210F10C3E70C167AE).",
    ],
)
def test_w4_digits_in_a_non_document_link_target_are_not_numbers(case, text):
    """Guards the link-target strip: without it the digits in the address are scanned."""
    assert _issues(text, case) == []


@pytest.mark.parametrize(
    "text",
    [
        "The QRS duration {{value lead=2}} was seen.",
        "The QRS duration {{value feature=12.5}} was seen.",
        "The QT interval {{trend feature=qt_interval range=0-8}} was seen.",
    ],
)
def test_w4_value_embed_with_digits_still_passes(case, text):
    """Guards the ``find_embeds`` masking in ``_prose_for_number_scan``.

    Each embed carries a bare number (``lead=2``, ``feature=12.5``, ``range=0-8``) that
    ``_NUMBER_RE`` would scan as typed prose if the embed were not masked out first.
    (``lead=V1`` does not bite: the digit follows a letter and is already skipped.)
    """
    assert _issues(text, case) == []


def test_w1_fixture_records_its_source_run():
    source = FIXTURE["source"]
    for key in ("run_folder", "setup_digest", "record", "attempt_id", "turn", "call_id", "agent"):
        assert source.get(key), key
    assert source["agent"] == "V10"
