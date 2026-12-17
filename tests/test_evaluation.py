"""Evaluation checks that do not run the removed cell path.

Service calls are not made. Nothing here starts a builder, a model, or extraction.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from app.evaluation_service import check_result, list_tests
from reasoning.pack import build_case_pack


def _write_recording(root: Path, dataset: str, name: str, diagnoses: list[dict]) -> str:
    from evaluation.datasets import DATASETS_ROOT

    base = DATASETS_ROOT if Path(DATASETS_ROOT).is_dir() else root
    ds = base / dataset
    ds.mkdir(parents=True, exist_ok=True)
    rec = ds / "records" / name
    rec.mkdir(parents=True, exist_ok=True)
    np.save(rec / "signal.npy", np.arange(8, dtype=np.float64).reshape(1, 8))
    (rec / "label.json").write_text(
        json.dumps({
            "fs": 500,
            "n_samples": 8,
            "channels": ["II"],
            "dataset": dataset,
            "record_id": name,
            "subject": {"age": 41, "report": "kept context"},
            "diagnoses": diagnoses,
        }),
        encoding="utf-8",
    )
    (rec / "context.txt").write_text("age: 41\n", encoding="utf-8")
    csv = ds / "records.csv"
    existing = csv.read_text(encoding="utf-8") if csv.is_file() else "record_id,age,sex\n"
    if f"{name}," not in existing:
        csv.write_text(existing.rstrip() + f"\n{name},41,M\n", encoding="utf-8")
    manifest = ds / "dataset.json"
    if not manifest.is_file():
        manifest.write_text(
            json.dumps({"schema": 1, "name": dataset, "title": dataset, "patient_id_column": None, "split": None}),
            encoding="utf-8",
        )
    return f"dataset:{dataset}/{name}"


def _ranking(name: str, *, cited: bool = True, active: bool = True) -> dict:
    return {
        "diagnosis_ranking": [{
            "name": name,
            "active": active,
            "citations": [{"kind": "rule", "id": "R1"}] if cited else [],
        }],
        "rules": {
            "visualization": [{
                "rule_name": "R1",
                "satisfied": True,
                "resulting_diagnoses": [name],
            }] if cited else [],
        },
        "delineation_strategy": "ground_truth",
    }


def _reason(name: str, *, report: list | None = None, usd: float = 0.0, cited: bool = True) -> dict:
    if report is None:
        report = [{"type": "text", "markdown": "Stable."}]
    return {
        "id": f"job-{name}",
        "status": "committed",
        "log": {
            "status": "committed",
            "report": report,
            "cost": {"usd": usd, "total_tokens": 1},
            "diagnoses": [{
                "name": name,
                "overlay_active": True,
                "motivations": [{"citations": [{"kind": "node", "id": name}]}] if cited else [],
            }],
            "allowed_links": [],
            "window_ordinals": [0],
        },
        "events": [
            {"kind": "tool", "content": {"name": "read_rule", "args": {"rule": "R1"}}},
            {"kind": "tool_result", "content": {"name": "read_rule", "output": "ok"}},
        ],
        "diagnosis_ranking": _ranking(name, cited=cited)["diagnosis_ranking"],
    }



@pytest.mark.parametrize(
    ("mode", "expected", "result", "check", "passed"),
    [
        (
            "free",
            {"diagnoses": [{"label": "STEMI"}], "must_not_call": []},
            _ranking("STEMI"),
            "expected_present",
            True,
        ),
        (
            "free",
            {"diagnoses": [{"label": "STEMI"}], "must_not_call": []},
            _ranking("Flutter"),
            "expected_present",
            False,
        ),
        (
            "free",
            {"diagnoses": [{"label": "STEMI"}], "must_not_call": [{"label": "Flutter"}]},
            {
                "diagnosis_ranking": [
                    {"name": "STEMI", "active": True, "citations": [{"id": "R1"}]},
                    {"name": "Flutter", "active": False, "citations": []},
                ],
                "rules": {"visualization": [{
                    "rule_name": "R1",
                    "satisfied": True,
                    "resulting_diagnoses": ["STEMI"],
                }]},
            },
            "must_not_call_absent",
            True,
        ),
        (
            "free",
            {"diagnoses": [{"label": "STEMI"}], "must_not_call": [{"label": "Flutter"}]},
            {
                "diagnosis_ranking": [
                    {"name": "STEMI", "active": True, "citations": [{"id": "R1"}]},
                    {"name": "Flutter", "active": True, "citations": [{"id": "R2"}]},
                ],
                "rules": {"visualization": [
                    {"rule_name": "R1", "satisfied": True, "resulting_diagnoses": ["STEMI"]},
                    {"rule_name": "R2", "satisfied": True, "resulting_diagnoses": ["Flutter"]},
                ]},
            },
            "must_not_call_absent",
            False,
        ),
        (
            "free",
            {"diagnoses": [{"label": "STEMI"}], "must_not_call": []},
            _ranking("STEMI", cited=True),
            "every_call_cited",
            True,
        ),
        (
            "free",
            {"diagnoses": [{"label": "STEMI"}], "must_not_call": []},
            {"diagnosis_ranking": [{"name": "STEMI", "active": True, "citations": []}], "rules": {"visualization": []}},
            "every_call_cited",
            False,
        ),
        (
            "reasoning",
            {"diagnoses": [{"label": "STEMI"}], "must_not_call": []},
            _reason("STEMI"),
            "report_valid",
            True,
        ),
        (
            "reasoning",
            {"diagnoses": [{"label": "STEMI"}], "must_not_call": []},
            _reason("STEMI", report=[{"type": "wouldchange"}]),
            "report_valid",
            False,
        ),
    ],
)
def test_deterministic_checks(mode, expected, result, check, passed) -> None:
    checked = check_result(expected, result, mode=mode)
    assert checked["checks"][check]["pass"] is passed
    if mode == "free":
        assert "report_valid" not in checked["checks"]
    assert checked["verdict"] == ("pass" if passed and all(
        item["pass"] for item in checked["checks"].values()
    ) else checked["verdict"])


def test_expected_labels_never_reach_the_reasoning_case_file() -> None:
    labels = {
        "signal_id": "uploaded:ptb/one",
        "diagnoses": [
            {"label": "SecretDxLabel"},
            {"label": "ForbiddenCall", "group": "must_not_call"},
        ],
        "patient_values": {"age": 41, "sex": "female"},
        "documents": [{
            "name": "top-level-doc-secret.pdf",
            "text": "top-level-document-body-secret",
        }],
        "subject": {
            "id": "subject-only-id-secret",
            "age": 991,
            "report": "cardiologist-report-secret",
            "heart_axis": "axis-secret-horizontal",
            "human_validated": "validated-secret-token",
            "infarct_stage": "stage-secret-value",
            "diagnoses": "subject-diagnosis-secret",
            "delineation": "delineation-secret",
        },
    }
    pack = build_case_pack(
        nx.DiGraph(),
        visualization=[],
        labels=labels,
        signal_id="uploaded:ptb/one",
    )
    blob = " ".join([
        pack["case_file"],
        pack["patient_context"],
        json.dumps(pack["patient"]),
    ])
    assert "41" in blob
    assert "991" not in blob
    assert "SecretDxLabel" not in blob
    assert "ForbiddenCall" not in blob
    assert "stage-secret-value" not in blob
    assert "subject-diagnosis-secret" not in blob
    assert "delineation-secret" not in blob
    assert "infarct_stage" not in blob
    assert "cardiologist-report-secret" not in blob
    assert "axis-secret-horizontal" not in blob
    assert "validated-secret-token" not in blob
    assert "subject-only-id-secret" not in blob
    assert "top-level-document-body-secret" not in blob


def test_cost_limit_parse_allows_empty() -> None:
    from ecgpipeline.cli_eval import _parse_cost_limit, judge_requested_limit

    assert _parse_cost_limit("") is None
    assert _parse_cost_limit("2") == 2.0
    assert _parse_cost_limit("0.25") == 0.25
    with pytest.raises(ValueError, match="USD amount of 0 or more"):
        _parse_cost_limit("-1")
    assert judge_requested_limit("") == 2.0
    assert judge_requested_limit("1") == 1.0


def _evidence_result(node_quotes: dict | None) -> dict:
    payload = _reason("STEMI", report=[{"type": "evidence", "diagnosis": "STEMI"}])
    payload["log"]["allowed_links"] = [{"scheme": "node", "id": "STEMI"}]
    if node_quotes is not None:
        payload["log"]["node_quotes"] = node_quotes
    return payload


def test_report_check_uses_quotes_stored_in_the_reasoning_log() -> None:
    expected = {"diagnoses": [{"label": "STEMI"}]}
    quoted = _evidence_result({"STEMI": [{"source_id": "S1", "sentence": "A stored sentence."}]})
    unquoted = _evidence_result(None)

    ok = check_result(expected, quoted, mode="reasoning")["checks"]["report_valid"]
    bad = check_result(expected, unquoted, mode="reasoning")["checks"]["report_valid"]

    assert ok["pass"] is True, ok["errors"]
    assert bad["pass"] is False
    assert any("has no stored quote" in error for error in bad["errors"])


def _v5_check_result(
    *,
    findings: str,
    conclusion: str,
) -> dict:
    from tests.reasoning.test_checks import _closed_ledger
    from tests.reasoning.test_read_tools import _case

    rows, items = _closed_ledger()
    return {
        "case": _case(),
        "ledger": {"schema_version": 1, "rows": rows},
        "evidence": {"schema_version": 1, "items": items},
        "report": {
            "schema_version": 1,
            "sections": {
                "findings": {"markdown": findings},
                "conclusion": {"markdown": conclusion},
            },
        },
    }


def test_check_result_v5_accepts_valid_links_and_embeds() -> None:
    expected = {"diagnoses": [{"label": "Right_Bundle_Branch_Block"}]}
    result = _v5_check_result(
        findings="QRS duration {{value feature=qrs_duration lead=V1}}.",
        conclusion="[[Right_Bundle_Branch_Block]].",
    )
    checked = check_result(expected, result, mode="reasoning")
    assert checked["called"] == ["Right_Bundle_Branch_Block"]
    assert checked["checks"]["expected_present"]["pass"] is True
    assert checked["checks"]["every_call_cited"]["pass"] is True
    assert checked["checks"]["report_valid"]["pass"] is True, checked["checks"]["report_valid"]
    assert checked["verdict"] == "pass"


def test_check_result_v5_rejects_a_bad_embed() -> None:
    expected = {"diagnoses": [{"label": "Right_Bundle_Branch_Block"}]}
    result = _v5_check_result(
        findings="Check {{gauge feature=qrs_widht lead=V1}}.",
        conclusion="[[Right_Bundle_Branch_Block]].",
    )
    checked = check_result(expected, result, mode="reasoning")
    assert checked["called"] == ["Right_Bundle_Branch_Block"]
    assert checked["checks"]["expected_present"]["pass"] is True
    assert checked["checks"]["every_call_cited"]["pass"] is True
    assert checked["checks"]["report_valid"]["pass"] is False
    assert checked["checks"]["report_valid"]["errors"]
    assert checked["verdict"] == "fail"


def _subtype_graph() -> nx.DiGraph:
    """STEMI family. Edges point from the more specific diagnosis to the parent."""
    graph = nx.DiGraph()
    for name in ("STEMI", "inferior STEMI", "anterior STEMI", "septal STEMI", "Flutter"):
        graph.add_node(name, type="Diagnosis", Name=name)
    graph.add_node("inferior_stemi_alias", type="Diagnosis", Name="Inferior wall STEMI")
    graph.add_edge("inferior STEMI", "STEMI", relationship="subtype_of", relation="subtype_of")
    graph.add_edge("anterior STEMI", "STEMI", relationship="subtype_of", relation="subtype_of")
    graph.add_edge("septal STEMI", "anterior STEMI", relationship="subtype_of", relation="subtype_of")
    graph.add_edge("inferior_stemi_alias", "STEMI", relationship="subtype_of", relation="subtype_of")
    return graph


def _write_kb(root: Path) -> None:
    from graph_building.GraphBuilder import GraphBuilder
    from graph_building.run_state import RunState, discard_run_state, persist_run

    run = root / "demo"
    run.mkdir(parents=True, exist_ok=True)
    gb = GraphBuilder()
    gb.G = _subtype_graph()
    state = RunState.load(run)
    state.attach_graph(gb)
    persist_run(run)
    discard_run_state(run)


def _diagnosis_row(checked: dict, expected: str) -> dict:
    rows = checked["checks"]["expected_present"]["diagnoses"]
    return next(row for row in rows if row["expected"] == expected)


def test_subtype_match_semi_sibling_and_unrelated() -> None:
    graph = _subtype_graph()
    descendant = check_result(
        {"diagnoses": [{"label": "STEMI"}]},
        _ranking("inferior STEMI"),
        mode="free",
        graph=graph,
    )
    assert descendant["verdict"] == "pass"
    assert _diagnosis_row(descendant, "STEMI") == {
        "expected": "STEMI",
        "group": "",
        "dataset": "",
        "status": "match",
        "via": "inferior STEMI",
    }

    grandchild = check_result(
        {"diagnoses": [{"label": "STEMI"}]},
        _ranking("septal STEMI"),
        mode="free",
        graph=graph,
    )
    assert _diagnosis_row(grandchild, "STEMI")["status"] == "match"
    assert _diagnosis_row(grandchild, "STEMI")["via"] == "septal STEMI"

    closest = check_result(
        {"diagnoses": [{"label": "STEMI"}]},
        {
            "diagnosis_ranking": [
                {"name": "septal STEMI", "active": True, "citations": [{"id": "R1"}]},
                {"name": "inferior STEMI", "active": True, "citations": [{"id": "R2"}]},
                {"name": "STEMI", "active": True, "citations": [{"id": "R3"}]},
            ],
            "rules": {"visualization": [
                {"rule_name": "R1", "satisfied": True, "resulting_diagnoses": ["septal STEMI"]},
                {"rule_name": "R2", "satisfied": True, "resulting_diagnoses": ["inferior STEMI"]},
                {"rule_name": "R3", "satisfied": True, "resulting_diagnoses": ["STEMI"]},
            ]},
        },
        mode="free",
        graph=graph,
    )
    assert _diagnosis_row(closest, "STEMI")["via"] == "STEMI"

    semi = check_result(
        {"diagnoses": [{"label": "inferior STEMI"}]},
        _ranking("STEMI"),
        mode="free",
        graph=graph,
    )
    assert semi["verdict"] == "fail"
    assert semi["checks"]["expected_present"]["pass"] is False
    assert _diagnosis_row(semi, "inferior STEMI") == {
        "expected": "inferior STEMI",
        "group": "",
        "dataset": "",
        "status": "semi-match",
        "via": "STEMI",
    }

    sibling = check_result(
        {"diagnoses": [{"label": "inferior STEMI"}]},
        _ranking("anterior STEMI"),
        mode="free",
        graph=graph,
    )
    assert sibling["checks"]["expected_present"]["pass"] is False
    assert _diagnosis_row(sibling, "inferior STEMI") == {
        "expected": "inferior STEMI",
        "group": "",
        "dataset": "",
        "status": "miss",
        "via": None,
    }

    unrelated = check_result(
        {"diagnoses": [{"label": "inferior STEMI"}]},
        _ranking("Flutter"),
        mode="free",
        graph=graph,
    )
    assert _diagnosis_row(unrelated, "inferior STEMI")["status"] == "miss"
    assert _diagnosis_row(unrelated, "inferior STEMI")["via"] is None

    without_graph = check_result(
        {"diagnoses": [{"label": "STEMI"}]},
        _ranking("inferior STEMI"),
        mode="free",
    )
    assert _diagnosis_row(without_graph, "STEMI")["status"] == "miss"

    reasoned = check_result(
        {"diagnoses": [{"label": "STEMI"}]},
        _reason("inferior STEMI"),
        mode="reasoning",
        graph=graph,
    )
    assert reasoned["checks"]["expected_present"]["pass"] is True
    assert reasoned["checks"]["report_valid"]["pass"] is True
    assert _diagnosis_row(reasoned, "STEMI")["status"] == "match"

    alias = check_result(
        {"diagnoses": [{"label": "Inferior wall STEMI"}]},
        _ranking("inferior_stemi_alias"),
        mode="free",
        graph=graph,
    )
    assert _diagnosis_row(alias, "Inferior wall STEMI")["status"] == "match"

    blocked = check_result(
        {"diagnoses": [{"label": "Flutter"}], "must_not_call": [{"label": "STEMI"}]},
        {
            "diagnosis_ranking": [
                {"name": "Flutter", "active": True, "citations": [{"id": "R1"}]},
                {"name": "inferior STEMI", "active": True, "citations": [{"id": "R2"}]},
            ],
            "rules": {"visualization": [
                {"rule_name": "R1", "satisfied": True, "resulting_diagnoses": ["Flutter"]},
                {"rule_name": "R2", "satisfied": True, "resulting_diagnoses": ["inferior STEMI"]},
            ]},
        },
        mode="free",
        graph=graph,
    )
    assert blocked["checks"]["must_not_call_absent"]["pass"] is True
    assert blocked["checks"]["must_not_call_absent"]["present"] == []
    assert blocked["verdict"] == "pass"


def test_list_tests_dataset_records_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)
    labelled = _write_recording(datasets, "ptb", "one", [{"label": "STEMI"}])
    _write_recording(datasets, "ptb", "bare", [])
    dataset = _write_recording(datasets, "ptb", "held", [{"label": "Flutter", "group": "must_not_call"}])
    payload = list_tests(datasets_root=datasets)
    ids = [item["signal_id"] for item in payload["tests"]]
    assert labelled in ids
    assert dataset in ids
    assert all(item.startswith("dataset:") for item in ids)
    by_id = {item["signal_id"]: item for item in payload["tests"]}
    assert by_id[labelled]["ground_truth"]["diagnoses"][0]["label"] == "STEMI"
    assert by_id[labelled]["record_hash"]
