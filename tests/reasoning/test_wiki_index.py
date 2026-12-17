"""STA-180 / W5: wiki page index for search and pending UI."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from app.case_session import clear_case_sessions, start_case_session
from app.main import app
from reasoning.wiki_index import build_wiki_index
from tests.reasoning.test_read_tools import _case, _graph

client = TestClient(app)


def _queued_stages() -> dict[str, dict[str, str]]:
    return {
        "signal": {"state": "queued"},
        "delineation": {"state": "queued"},
        "mapping": {"state": "queued"},
        "context": {"state": "queued"},
        "math": {"state": "queued"},
        "reasoning": {"state": "queued"},
        "report": {"state": "queued"},
    }


def test_wiki_index_maps_ecg_nodes_to_feature_pages():
    """Graph type ECG is a wiki feature page, not a page type named ecg."""
    graph = nx.DiGraph()
    graph.add_node("qrs_duration", type="ECG", Name="QRS duration")
    graph.add_node("wide_qrs", type="Rule")
    rows = build_wiki_index(graph)
    kinds = {(row["type"], row["id"]) for row in rows}
    assert ("feature", "qrs_duration") in kinds
    assert ("ecg", "qrs_duration") not in kinds
    feature = next(row for row in rows if row["id"] == "qrs_duration")
    assert "ecg" in [alias.casefold() for alias in feature["aliases"]]


def test_graph_type_to_wiki_matches_shared_fixture():
    fixture_path = Path(__file__).resolve().parents[2] / "fixtures" / "graph_type_to_wiki.json"
    expected = json.loads(fixture_path.read_text(encoding="utf-8"))
    from reasoning import wiki_index

    assert wiki_index._GRAPH_TYPE_TO_WIKI == expected


def test_wiki_index_error_stage_counts_as_ready():
    graph = _graph()
    stages = _queued_stages()
    stages["math"]["state"] = "error"
    rows = build_wiki_index(graph, stages=stages)
    diagnosis = next(row for row in rows if row["type"] == "diagnosis")
    assert diagnosis["status"] == "ready"
    assert "stage" not in diagnosis


def test_wiki_index_lists_fixture_kb_pages_and_sections():
    graph = _graph()
    rows = build_wiki_index(graph)
    by_key = {(row["type"], row["id"]): row for row in rows}
    assert by_key[("diagnosis", "Right_Bundle_Branch_Block")]["status"] == "ready"
    assert by_key[("feature", "qrs_duration_lead_V1")]["title"]
    assert by_key[("source", "Guide/V1/3")]["status"] == "ready"
    assert by_key[("section", "findings")]["title"] == "Findings"
    assert any(row["type"] == "section" for row in rows)


def test_wiki_index_marks_case_pages_pending_until_stage_done():
    graph = _graph()
    stages = _queued_stages()
    rows = build_wiki_index(
        graph,
        case=_case(),
        stages=stages,
        patient_values={"troponin": 1.0},
    )
    by_key = {(row["type"], row["id"]): row for row in rows}
    assert by_key[("patient", "age")]["status"] == "pending"
    assert by_key[("patient", "age")]["stage"] == "mapping"
    assert by_key[("signal", "signal")]["stage"] == "delineation"
    assert by_key[("diagnosis", "Right_Bundle_Branch_Block")]["stage"] == "math"
    assert by_key[("section", "findings")]["stage"] == "reasoning"
    assert by_key[("section", "measurements")]["stage"] == "math"

    stages["mapping"]["state"] = "done"
    refreshed = build_wiki_index(graph, case=_case(), stages=stages, patient_values={"troponin": 1.0})
    patient = next(row for row in refreshed if row["type"] == "patient" and row["id"] == "age")
    assert patient["status"] == "ready"
    assert "stage" not in patient


def test_http_wiki_index_for_fixture_graph_and_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    clear_case_sessions()
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    graph_file = graphs / "tiny.graphml"
    graph_file.write_text(
        "\n".join(
            [
                '<?xml version="1.0" encoding="UTF-8"?>',
                '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
                '<key id="type" for="node" attr.name="type" attr.type="string"/>',
                '<graph edgedefault="directed">',
                '<node id="Right_Bundle_Branch_Block"><data key="type">Diagnosis</data></node>',
                "</graph></graphml>",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("app.config.settings.graph_root", graphs)
    monkeypatch.setattr("app.wiki_service.settings.graph_root", graphs)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = start_case_session(
        patient_id="p1",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=graphs,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=lambda _s: {"sampling_rate": 100, "n_samples": 200},
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        synchronous=True,
    )
    missing = client.get("/api/wiki/index")
    assert missing.status_code == 422 or missing.status_code == 400
    ok = client.get("/api/wiki/index", params={"graph": "tiny.graphml", "session": session.id})
    assert ok.status_code == 200
    body = ok.json()
    assert isinstance(body, list)
    assert any(row["type"] == "diagnosis" for row in body)
    assert any(row["type"] == "section" for row in body)
    session.stages["math"]["state"] = "done"
    session.stages["reasoning"]["state"] = "done"
    refreshed = build_wiki_index(
        nx.read_graphml(graph_file),
        case=session.case,
        stages=session.stages,
        patient_values=session.patient_values,
        signal_id=session.signal_id,
    )
    findings = next(row for row in refreshed if row["type"] == "section" and row["id"] == "findings")
    assert findings["status"] == "ready"
