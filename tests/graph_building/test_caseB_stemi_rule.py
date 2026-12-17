"""Case B / B2: the quoted branch that the STEMI rule never encoded.

The graph slice is a real nx.subgraph of build 1 (run_20261202_110209, see tests/fixtures/caseB/PROVENANCE.md); the source
text is the real allow-list text. Real check, real formula evaluator, real mapping path; only the
model is scripted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

if not (Path(__file__).resolve().parents[1] / "fixtures" / "caseB").is_dir():
    pytest.skip("needs private KB run fixtures tests/fixtures/caseB (not in the public release)", allow_module_level=True)

from app.patient_assignment import leaf_patient_nodes
from graph_building import kb_checks
from graph_building.kb_checks import BRANCH_CHECK, coverage_flags, is_tracked
from graph_building.sources import coerce_sources
from mapping.merge import merge_worker_results
from mapping.projection import project_evaluation_values
from mapping.worker import run_document_worker
from mapping.cache import MappingExtractionCache
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from symptom_detection.formula_engine import evaluate_formula
from tests.graph_building.caseB_builder_helpers import (
    FIXTURES,
    allowlist_sections,
    load_slice,
    quote_events,
)

RULE = "acute_ischemia_st_threshold_criteria"
REFERENCE = json.loads((FIXTURES / "stemi_reference_cases.json").read_text(encoding="utf-8"))
REPO = Path(__file__).resolve().parents[2]
CASE_B_CONTEXT = REPO / "data" / "datasets" / "demo" / "records" / "077c-t243" / "context.txt"


def _rule_quotes() -> list[dict[str, Any]]:
    """The rule cites its sources: the quoted spans are the real allow-list sections."""
    sections = allowlist_sections()
    graph = load_slice("kb_build1_stemi_slice.graphml")
    sources = coerce_sources(graph.G.nodes[RULE].get("sources"))
    return quote_events({RULE: [(sid, sections[sid]) for sid in sources if sid in sections]})


def _flags(formula: str | None = None) -> list[dict[str, Any]]:
    graph = load_slice("kb_build1_stemi_slice.graphml")
    if formula is not None:
        graph.G.nodes[RULE]["formula"] = formula
    return [row for row in coverage_flags(graph, _rule_quotes(), []) if row["check"] == BRANCH_CHECK]


def _variables(case: dict[str, Any]) -> dict[str, Any]:
    names = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
    values = {f"ST_deviation_J_point_lead_{name}": 0.0 for name in names}
    for name, mm in case["inputs"]["leads"].items():
        values[f"ST_deviation_J_point_lead_{name}"] = mm
    values["sex"] = case["inputs"]["sex"]
    values["age"] = case["inputs"]["age"]
    return values


def conformance_violations(formula: str) -> list[str]:
    """Ids of the reference rows a threshold formula gets wrong (empty = conforms)."""
    return [
        case["id"]
        for case in REFERENCE["cases"]
        if bool(evaluate_formula(formula, _variables(case))) is not case["expected"]
    ]


def test_reference_rows_cite_real_quotes():
    sections = allowlist_sections()
    for case in REFERENCE["cases"]:
        assert case["quote"] in sections[case["quote_section"]], case["id"]


def test_check_flags_current_stemi_rule():
    flags = _flags()
    issues = [row["issue"] for row in flags if row["item"] == RULE]
    # (a) the quote says the threshold value reached is abnormal (>=); the rule uses >
    for value in ("2 mm", "2.5 mm", "1.5 mm"):
        assert any(f"quoted {value} needs >= but the formula uses >" in text for text in issues), (value, issues)
    # (b) the 1 mm branch for all other leads is not encoded
    assert any('"all other leads" has no clause' in text for text in issues), issues
    assert any("quoted threshold 1 mm is not in the formula" in text for text in issues), issues
    assert {row["severity"] for row in flags} == {"high"}
    # the check replaced quoted_number_omitted: no hint, no exemption, and the new check is tracked
    source = Path(kb_checks.__file__).read_text(encoding="utf-8")
    assert "quoted_number_omitted" not in source
    assert not hasattr(kb_checks, "quoted_number_hints")
    assert is_tracked({"check": BRANCH_CHECK, "severity": "high"})
    assert is_tracked({"check": BRANCH_CHECK, "severity": ""})
    assert BRANCH_CHECK in kb_checks.TRACKED_CHECKS


def test_reference_rule_has_no_comparator_or_other_leads_flag():
    flags = _flags(REFERENCE["reference_rule"]["formula"])
    issues = [row["issue"] for row in flags if row["item"] == RULE]
    # no comparator complaint about the AHA09/6 threshold sentences (other flags come from unrelated
    # sentences of the whole sections fed here: ">2 mm T wave inversions", V3R/V4R, V7-V9)
    assert not any("needs" in text and "J-point elevation" in text for text in issues), issues
    assert not any("is not in the formula" in text and "all other leads" in text for text in issues), issues
    assert not any('"all other leads"' in text for text in issues)
    assert not any('"women"' in text or '"men"' in text for text in issues)


def test_current_rule_misclassifies_boundary():
    graph = load_slice("kb_build1_stemi_slice.graphml")
    build1 = str(graph.G.nodes[RULE]["formula"])
    boundary = next(case for case in REFERENCE["cases"] if case["id"] == "m61_v2v3_at_2.0")
    assert boundary["inputs"] == {"sex": "M", "age": 61, "leads": {"V2": 2.0, "V3": 2.0}}
    assert evaluate_formula(build1, _variables(boundary)) is False  # expected True per AHA09/6 item 1
    # Regression record: exactly these reference rows are wrong on the build-1 fixture.
    assert conformance_violations(build1) == [
        "m61_v2v3_at_2.0",
        "m35_v2v3_at_2.5",
        "f50_v2v3_at_1.5",
        "m61_other_leads_1.0",
        "m35_other_leads_1.0",
        "f50_other_leads_1.0",
    ]
    # The same function is the post-merge acceptance check on a rebuilt KB (violations must be empty).
    assert conformance_violations(REFERENCE["reference_rule"]["formula"]) == []


def _context(age: int, sex: str) -> str:
    text = CASE_B_CONTEXT.read_text(encoding="utf-8")
    assert text.startswith("age: 61\nsex: M\n")
    return text.replace("age: 61\nsex: M\n", f"age: {age}\nsex: {sex}\n", 1)


def _mapped_values(tmp_path: Path, text: str) -> dict[str, Any]:
    """Case B context -> real worker -> merge -> projection. The model only submits age and sex."""
    nodes = leaf_patient_nodes(FIXTURES / "kb_build1_stemi_slice.graphml")
    assert {row["node_name"] for row in nodes} == {"age", "sex", "chest_pain"}
    age_line, sex_line = text.splitlines()[0], text.splitlines()[1]
    document = {"name": "context", "link": "context", "text": text}
    model = ScriptedChatModel(
        responses=[
            ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="read"),
            ai_tool_call(
                "submit_value",
                {"node": "age", "value": int(age_line.split(": ")[1]), "polarity": "asserted", "quotes": [age_line]},
                call_id="age",
            ),
            ai_tool_call(
                "submit_value",
                {"node": "sex", "value": sex_line.split(": ")[1], "polarity": "asserted", "quotes": [sex_line]},
                call_id="sex",
            ),
            ai_stop("done"),
        ]
    )
    result = run_document_worker(
        document,
        nodes,
        model,
        page_chars=4000,
        model="scripted",
        patient_id="caseB",
        cache=MappingExtractionCache(tmp_path / "cache"),
        run_root=tmp_path / "runs",
    )
    merged = merge_worker_results([result], nodes, documents=[document])
    projection = project_evaluation_values(merged, nodes, workers_complete=True)
    return dict(projection["values"])


def _evaluate(formula: str, values: dict[str, Any], leads: dict[str, float]) -> Any:
    variables = {f"ST_deviation_J_point_lead_{n}": 0.0 for n in ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")}
    variables.update({f"ST_deviation_J_point_lead_{n}": mm for n, mm in leads.items()})
    variables.update({key: values[key] for key in ("sex", "age") if key in values})
    return evaluate_formula(formula, variables)


def test_joint_mapping_and_rule_select_cutoff(tmp_path: Path):
    """age and sex come ONLY through the mapping path (no hand-set age/sex); ST values are synthetic."""
    build1 = str(load_slice("kb_build1_stemi_slice.graphml").G.nodes[RULE]["formula"])
    reference = REFERENCE["reference_rule"]["formula"]

    man61 = _mapped_values(tmp_path / "m61", CASE_B_CONTEXT.read_text(encoding="utf-8"))
    assert man61 == {"age": 61, "sex": "M"}
    man35 = _mapped_values(tmp_path / "m35", _context(35, "M"))
    woman = _mapped_values(tmp_path / "f50", _context(50, "F"))
    assert man35 == {"age": 35, "sex": "M"} and woman == {"age": 50, "sex": "F"}

    table = [
        # (values, leads, expected on the reference rule)
        (man61, {"V2": 2.0, "V3": 2.0}, True),
        (man35, {"V2": 2.5, "V3": 2.5}, True),
        (man35, {"V2": 2.4, "V3": 2.4}, False),
        (woman, {"V2": 1.5, "V3": 1.5}, True),
        (man35, {"II": 1.0, "aVF": 1.0}, True),  # F4/38: 1 mm in other leads for every patient
    ]
    for values, leads, expected in table:
        assert _evaluate(reference, values, leads) is expected, (values, leads)
    # the build-1 `>` rule is wrong on every row that expects True: boundary and other-leads
    assert [_evaluate(build1, values, leads) for values, leads, _ in table] == [False, False, False, False, False]
    assert _evaluate(build1, man35, {"V2": 2.6, "V3": 2.6}) is True  # sanity: the old rule is not simply always false


@pytest.mark.parametrize("formula_key", ["reference"])
def test_reference_rule_formula_is_in_the_closed_grammar(formula_key: str):
    from symptom_detection.formula_engine import check_formula

    check_formula(REFERENCE["reference_rule"]["formula"])
