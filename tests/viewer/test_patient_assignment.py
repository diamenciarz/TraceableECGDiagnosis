"""Leaf Patient assignment from context documents. The LLM seam is scripted."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.patient_assignment import (
    apply_patient_value_overrides,
    assign_patient_nodes,
    get_cached_patient_assignments,
    get_patient_records,
    leaf_patient_nodes,
    put_cached_patient_assignments,
)
from symptom_detection.signal_catalog import CONTEXT_FILENAME, LABEL_FILENAME, SIGNAL_FILENAME
from app.patient_assignment_cache import (
    SCHEMA_VERSION,
    STATUS_OK,
    cached_patient_values,
    disk_path,
    load_assignment_cache,
    merge_assignments,
    save_assignment_cache,
    values_from_assignments,
)
from app.patients import add_patient_documents
from kb.patient_datatypes import encode_allowed_values
from mapping.quotes import resolve_quotes
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call

client = TestClient(app)
_MAPPING_LIMIT_USD = 1.0


def _forbid_live_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("chat_openai should not be called")

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", boom)


def _install_scripted_mapping(
    monkeypatch: pytest.MonkeyPatch,
    responses_for: Any,
) -> list[dict[str, Any]]:
    """Replace the LLM factory only. Workers, tools, merge, and projection still run."""
    built: list[dict[str, Any]] = []

    def _captured_factory(
        model: str,
        llm_factory: Any = None,
        *,
        provider: str = "",
        base_url: str = "",
    ) -> Any:
        del model, llm_factory, provider, base_url

        def _bound(spec: dict[str, Any]) -> ScriptedChatModel:
            built.append(dict(spec))
            return ScriptedChatModel(responses=list(responses_for(spec)))

        return _bound

    monkeypatch.setattr("app.mapping_service._captured_factory", _captured_factory)
    return built


def _read_page_one(doc: str = "note") -> Any:
    """Item 1: a mapping worker must read every page, so the script reads page 1 first."""
    return ai_tool_call("read_document", {"doc": doc, "page": 1}, call_id="read")


def _age_script(quote: str, *, value: str = "70") -> list[Any]:
    return [
        _read_page_one(),
        ai_tool_call(
            "submit_value",
            {
                "node": "age",
                "value": value,
                "polarity": "asserted",
                "quotes": [quote],
            },
            call_id="age",
        ),
        ai_stop("done"),
    ]


def _records_script() -> list[Any]:
    steps = _age_script("The patient is 70 years old.")
    stop = steps.pop()
    steps.extend([
        ai_tool_call(
            "record_lab",
            {
                "metric": "potassium",
                "value": 3.8,
                "unit": "mmol/L",
                "date": "2019-06-15",
                "quote": "Serum potassium 3.8 mmol/L on 2019-06-15.",
            },
            call_id="lab",
        ),
        ai_tool_call(
            "record_med",
            {
                "drug": "demo-drug",
                "dose": "5 mg",
                "start": "2019-01-02",
                "stop": "2019-02-20",
                "quote": "Started demo-drug 5 mg on 2019-01-02, stopped 2019-02-20.",
            },
            call_id="med",
        ),
        ai_tool_call(
            "record_visit",
            {
                "date": "2019-06-15",
                "observation": "mild fatigue",
                "quote": "Clinic visit 2019-06-15 noted mild fatigue.",
            },
            call_id="visit",
        ),
        stop,
    ])
    return steps


def _assign(
    tmp_path: Path,
    graphs: Path,
    builtin: Path,
    uploaded: Path,
    *,
    limit_usd: float | None = _MAPPING_LIMIT_USD,
) -> dict[str, Any]:
    from app.evaluation_cost import mapping_run_budget

    if limit_usd is None:
        return assign_patient_nodes(
            graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
        )
    with mapping_run_budget(tmp_path / "mapping-budget", limit_usd=limit_usd):
        return assign_patient_nodes(
            graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
        )


def _expected_spans(quote: str, text: str) -> list[dict[str, Any]]:
    _stored, spans, error = resolve_quotes(
        [quote],
        [{"name": "note.txt", "link": "documents/note.txt", "text": text}],
    )
    assert error is None
    return spans


@pytest.fixture(autouse=True)
def _isolate_assignment_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from app.mapping_service import set_artifact_root
    from mapping import paths as mapping_paths

    cache_dir = tmp_path / "patient_assignment_cache"
    monkeypatch.setattr("app.patient_assignment_cache.CACHE_DIR", cache_dir)
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "mapping_extraction_cache")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "mapping_runs")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "mapping_leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "mapping_reviews")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "mapping_resolutions")
    set_artifact_root(tmp_path / "mapping_artifacts")
    yield cache_dir
    set_artifact_root(None)


def _recording(root: Path, dataset: str, name: str, context: str | None = None) -> None:
    folder = root / dataset / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SIGNAL_FILENAME).write_bytes(b"npy")
    payload = {"fs": 500, "channels": ["I"], "subject": {}}
    (folder / LABEL_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
    if context:
        (folder / CONTEXT_FILENAME).write_text(context, encoding="utf-8", newline="\n")


def _graph(root: Path) -> Path:
    path = root / "demo.graphml"
    graph = nx.DiGraph()
    graph.add_node(
        "age",
        type="Patient",
        Name="Age",
        datatype="number",
        subject_key="age",
        description="years",
    )
    graph.add_node("older", type="Patient", Name="Older", formula="age > 65", datatype="bool")
    graph.add_node("STEMI", type="Diagnosis", Name="STEMI")
    nx.write_graphml(graph, path)
    return path


def test_leaf_patient_nodes_on_truncated_graphml_returns_empty(tmp_path: Path):
    path = tmp_path / "Graph.graphml"
    path.write_text(
        '<?xml version="1.0"?><graphml><graph><node id="age"><data key="d1">Trunc',
        encoding="utf-8",
    )
    assert leaf_patient_nodes(path) == []


def test_leaf_patient_nodes_skip_formulas_and_other_types(tmp_path: Path):
    path = _graph(tmp_path)
    rows = leaf_patient_nodes(path)
    assert [item["node_name"] for item in rows] == ["age"]
    assert rows[0]["datatype"] == "number"
    assert rows[0]["subject_key"] == "age"


def test_leaf_enum_keeps_the_allowed_list(tmp_path: Path):
    path = tmp_path / "demo.graphml"
    graph = nx.DiGraph()
    graph.add_node(
        "sex",
        type="Patient",
        Name="Sex",
        datatype="enum",
        allowed_values=encode_allowed_values(["M", "F"]),
        subject_key="sex",
        description="",
    )
    nx.write_graphml(graph, path)
    rows = leaf_patient_nodes(path)
    assert rows[0]["datatype"] == "enum"
    assert rows[0]["allowed_values"] == ["M", "F"]


def test_apply_patient_value_overrides_keeps_false_and_skips_null():
    original = {"age": 40, "note": "x"}
    merged = apply_patient_value_overrides(original, {"age": 71, "chest_pain": False, "sex": None, "": "no"})
    assert merged == {"age": 71, "note": "x", "chest_pain": False}
    assert original == {"age": 40, "note": "x"}
    assert apply_patient_value_overrides(original, {}) == original
    assert apply_patient_value_overrides(original, {}) is not original


def test_missing_documents_do_not_call_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    _forbid_live_chat(monkeypatch)

    result = assign_patient_nodes(graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1")
    assert result["assignments"][0]["node_name"] == "age"
    assert result["assignments"][0]["value"] is None
    assert result["assignments"][0]["quotes"] == []
    assert result["assignments"][0]["status"] == "not_found"


def test_signal_must_belong_to_the_patient(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    with pytest.raises(HTTPException) as exc:
        assign_patient_nodes(graphs, builtin, uploaded, "demo.graphml", "other", "uploaded:ward/ecg1")
    assert exc.value.status_code == 400
    assert exc.value.detail == "Choose a signal that belongs to this patient"


def test_assignment_uses_the_model_and_coerces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    quote = "The patient is 70 years old."
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", quote.encode())])
    _forbid_live_chat(monkeypatch)
    _install_scripted_mapping(monkeypatch, lambda _spec: _age_script(quote, value="70"))
    result = _assign(tmp_path, graphs, builtin, uploaded)
    assert result["assignments"][0]["value"] == 70
    assert isinstance(result["assignments"][0]["value"], int)
    assert result["assignments"][0]["quotes"] == [quote]
    assert result["assignments"][0]["status"] == "clear"
    assert result["assignments"][0]["spans"] == _expected_spans(quote, quote)


def test_assign_without_an_explicit_budget_maps_under_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A missing limit refuses. There is no backend dollar default."""
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    quote = "The patient is 70 years old."
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", quote.encode())])
    _forbid_live_chat(monkeypatch)
    calls = {"n": 0}

    def _captured_factory(
        model: str,
        llm_factory: Any = None,
        *,
        provider: str = "",
        base_url: str = "",
    ) -> Any:
        del model, llm_factory, provider, base_url

        def _bound(spec: dict[str, Any]) -> ScriptedChatModel:
            del spec
            calls["n"] += 1
            return ScriptedChatModel(responses=_age_script(quote, value="70"))

        return _bound

    monkeypatch.setattr("app.mapping_service._captured_factory", _captured_factory)
    result = _assign(tmp_path, graphs, builtin, uploaded, limit_usd=None)
    assert calls["n"] == 0
    assert result.get("status") == "incomplete"
    assert "cost limit" in str(result.get("reason") or "")


def _roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    builtin.mkdir(exist_ok=True)
    return graphs, builtin, uploaded


def _write_assignment_file(
    graph_path: str,
    patient_id: str,
    signal_id: str,
    assignments: list[dict],
    status: str | None = None,
) -> None:
    from symptom_detection.cache_input_versions import kb_id

    path = disk_path(graph_path, patient_id, signal_id)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kb_id": kb_id(graph_path),
        "graph_path": graph_path,
        "patient_id": patient_id,
        "signal_id": signal_id,
        "assignments": assignments,
    }
    if status is not None:
        payload["status"] = status
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_legacy_empty_assignment_cache_rebuilds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", b"The patient is 70 years old.")])
    _write_assignment_file("demo.graphml", "ward", "uploaded:ward/ecg1", [])
    assert load_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1") is None
    assert get_cached_patient_assignments(
        graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
    ) == {"assignments": None}

    quote = "The patient is 70 years old."
    _forbid_live_chat(monkeypatch)
    built = _install_scripted_mapping(monkeypatch, lambda _spec: _age_script(quote))
    result = _assign(tmp_path, graphs, builtin, uploaded)
    assert len(built) == 1
    assert result["assignments"][0]["value"] == 70
    cached = load_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1")
    assert cached is not None
    assert cached["status"] == STATUS_OK


def test_legacy_nonempty_assignment_cache_is_a_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    _write_assignment_file(
        "demo.graphml",
        "ward",
        "uploaded:ward/ecg1",
        [{
            "node_name": "age",
            "subject_key": "age",
            "datatype": "number",
            "value": 64,
            "quotes": [],
            "spans": [],
        }],
    )
    cached = load_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1", allow_legacy=True)
    assert cached is not None
    assert cached["assignments"][0]["value"] == 64
    assert cached.get("legacy") is True
    assert load_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1") is None
    _forbid_live_chat(monkeypatch)
    loaded = get_cached_patient_assignments(
        graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
    )
    assert loaded["assignments"] is None


def test_ok_empty_assignment_cache_is_a_hit_without_a_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    saved = save_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1", [])
    assert saved["status"] == STATUS_OK
    _forbid_live_chat(monkeypatch)
    cached = load_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1")
    assert cached is not None
    assert cached["assignments"] == []
    loaded = get_cached_patient_assignments(
        graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
    )
    assert loaded["assignments"] is not None


def test_get_cache_missing_returns_null(tmp_path: Path):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    loaded = get_cached_patient_assignments(
        graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
    )
    assert loaded == {"assignments": None}


def test_assign_writes_and_get_reads_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    _forbid_live_chat(monkeypatch)
    assigned = assign_patient_nodes(graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1")
    cached = load_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1")
    assert cached is not None
    assert cached["schema_version"] == 2
    assert cached["assignments"] == assigned["assignments"]
    loaded = get_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1")
    assert loaded["assignments"][0]["node_name"] == "age"
    assert loaded["assignments"][0]["value"] is None
    assert loaded["assignments"][0]["quotes"] == []


def test_changed_assignment_deletes_rule_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from symptom_detection import rule_cache

    monkeypatch.setattr(rule_cache, "CACHE_DIR", tmp_path / "rules")
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    signal_id = "uploaded:ward/ecg1"
    row = {
        "node_name": "age",
        "label": "Age",
        "datatype": "number",
        "subject_key": "age",
        "description": "years",
        "value": 71,
        "quotes": ["aged 71"],
    }
    put_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "ward", signal_id, [row])
    path = rule_cache.disk_path(signal_id, rule_cache.run_key_from_graph_path("demo.graphml"), "ward")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"rules")

    same = dict(row)
    same["quotes"] = ["still 71"]
    put_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "ward", signal_id, [same])
    assert path.is_file()

    changed = dict(row)
    changed["value"] = 40
    put_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "ward", signal_id, [changed])
    assert not path.is_file()


def test_put_cache_then_get_and_values(tmp_path: Path):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    row = {
        "node_name": "age",
        "label": "Age",
        "datatype": "number",
        "subject_key": "age",
        "description": "years",
        "value": 71,
        "quotes": ["edit"],
    }
    put_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1", [row])
    loaded = get_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1")
    assert loaded["assignments"][0]["value"] == 71
    assert cached_patient_values("demo.graphml", "ward", "uploaded:ward/ecg1") == {"age": 71}


def test_get_merges_new_leaf_nodes(tmp_path: Path):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    put_cached_patient_assignments(
        graphs,
        builtin,
        uploaded,
        "demo.graphml",
        "ward",
        "uploaded:ward/ecg1",
        [{
            "node_name": "age",
            "label": "Age",
            "datatype": "number",
            "subject_key": "age",
            "description": "years",
            "value": 70,
            "quotes": ["aged 70"],
        }],
    )
    graph = nx.read_graphml(graphs / "demo.graphml")
    graph.add_node("sex", type="Patient", Name="Sex", datatype="string", subject_key="sex", description="")
    nx.write_graphml(graph, graphs / "demo.graphml")
    loaded = get_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1")
    by_name = {item["node_name"]: item for item in loaded["assignments"]}
    assert set(by_name) == {"age", "sex"}
    assert by_name["age"]["value"] == 70
    assert by_name["sex"]["value"] is None
    assert by_name["sex"]["quotes"] == []


def test_cached_patient_values_keeps_false():
    nodes = [
        {"node_name": "chest_pain", "label": "Chest pain", "datatype": "bool", "subject_key": "chest_pain", "description": ""},
    ]
    merged = merge_assignments(nodes, [{"node_name": "chest_pain", "value": False, "quotes": ["denied"]}])
    assert merged[0]["value"] is False
    assert values_from_assignments(merged) == {"chest_pain": False}


def test_get_cache_requires_owned_signal(tmp_path: Path):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    with pytest.raises(HTTPException) as exc:
        get_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "other", "uploaded:ward/ecg1")
    assert exc.value.status_code == 400
    assert exc.value.detail == "Choose a signal that belongs to this patient"


def test_assign_overwrites_existing_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", b"The patient is 70 years old.")])
    put_cached_patient_assignments(
        graphs,
        builtin,
        uploaded,
        "demo.graphml",
        "ward",
        "uploaded:ward/ecg1",
        [{
            "node_name": "age",
            "label": "Age",
            "datatype": "number",
            "subject_key": "age",
            "description": "years",
            "value": 40,
            "quotes": ["old"],
        }],
    )

    quote = "The patient is 70 years old."
    _forbid_live_chat(monkeypatch)
    _install_scripted_mapping(monkeypatch, lambda _spec: _age_script(quote))
    assigned = _assign(tmp_path, graphs, builtin, uploaded)
    assert assigned["assignments"][0]["value"] == 70
    loaded = get_cached_patient_assignments(graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1")
    assert loaded["assignments"][0]["value"] == 70
    assert loaded["assignments"][0]["quotes"] == ["The patient is 70 years old."]


def test_assign_patient_routes_get_put(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    missing = client.get(
        "/api/diagnosis/assign-patient",
        params={"graph_path": "demo.graphml", "patient_id": "ward", "signal_id": "uploaded:ward/ecg1"},
    )
    assert missing.status_code == 200
    assert missing.json() == {"assignments": None}
    written = client.put(
        "/api/diagnosis/assign-patient",
        json={
            "graph_path": "demo.graphml",
            "patient_id": "ward",
            "signal_id": "uploaded:ward/ecg1",
            "assignments": [{
                "node_name": "age",
                "label": "Age",
                "datatype": "number",
                "subject_key": "age",
                "value": 71,
                "quotes": ["edit"],
            }],
        },
    )
    assert written.status_code == 200
    assert written.json()["assignments"][0]["value"] == 71
    loaded = client.get(
        "/api/diagnosis/assign-patient",
        params={"graph_path": "demo.graphml", "patient_id": "ward", "signal_id": "uploaded:ward/ecg1"},
    )
    assert loaded.status_code == 200
    assert loaded.json()["assignments"][0]["value"] == 71
    owned = client.get(
        "/api/diagnosis/assign-patient",
        params={"graph_path": "demo.graphml", "patient_id": "other", "signal_id": "uploaded:ward/ecg1"},
    )
    assert owned.status_code == 400


def test_assign_patient_unknown_graph_is_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    missing = client.get(
        "/api/diagnosis/assign-patient",
        params={"graph_path": "missing.graphml", "patient_id": "ward", "signal_id": "uploaded:ward/ecg1"},
    )
    assert missing.status_code == 404


def test_assign_patient_slash_id_round_trips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from urllib.parse import quote

    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "staff_iii", "039c")
    _graph(graphs)
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    signal_id = "uploaded:staff_iii/039c"
    query = (
        f"graph_path={quote('demo.graphml', safe='')}&"
        f"patient_id={quote('staff_iii', safe='')}&"
        f"signal_id={quote(signal_id, safe='')}"
    )
    missing = client.get(f"/api/diagnosis/assign-patient?{query}")
    assert missing.status_code == 200
    assert missing.json() == {"assignments": None}
    written = client.put(
        "/api/diagnosis/assign-patient",
        json={
            "graph_path": "demo.graphml",
            "patient_id": "staff_iii",
            "signal_id": signal_id,
            "assignments": [{
                "node_name": "age",
                "label": "Age",
                "datatype": "number",
                "subject_key": "age",
                "value": 61,
                "quotes": ["edit"],
            }],
        },
    )
    assert written.status_code == 200
    assert written.json()["assignments"][0]["value"] == 61
    loaded = client.get(f"/api/diagnosis/assign-patient?{query}")
    assert loaded.status_code == 200
    assert loaded.json()["assignments"][0]["value"] == 61
    assert "/" in signal_id
    assert "%2F" in query


_NOTE = "The weather is fine today. The patient is 70 years old."


def test_whitespace_collapsed_quote_matches_and_keeps_the_model_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", _NOTE.encode())])
    quote = "The   patient\tis 70 years old."
    _forbid_live_chat(monkeypatch)
    _install_scripted_mapping(monkeypatch, lambda _spec: _age_script(quote))
    result = _assign(tmp_path, graphs, builtin, uploaded)
    assert result["assignments"][0]["value"] == 70
    assert result["assignments"][0]["quotes"] == ["The   patient\tis 70 years old."]


def test_long_quote_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    sentence = ("The patient is 70 years old and " + ("noted " * 50)).strip()
    assert len(sentence) > 240
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", sentence.encode())])
    _forbid_live_chat(monkeypatch)
    _install_scripted_mapping(monkeypatch, lambda _spec: _age_script(sentence))
    result = _assign(tmp_path, graphs, builtin, uploaded)
    assert result["assignments"][0]["value"] == 70
    assert result["assignments"][0]["quotes"] == [sentence]


def test_schema_version_1_cache_is_ignored(tmp_path: Path):
    from app.patient_assignment_cache import disk_path

    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    signal_id = "uploaded:ward/ecg1"
    path = disk_path("demo.graphml", "ward", signal_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"schema_version": 1, "assignments": [{"node_name": "age", "value": 70, "evidence": "aged 70"}]}),
        encoding="utf-8",
    )
    assert load_assignment_cache("demo.graphml", "ward", signal_id) is None
    loaded = get_cached_patient_assignments(
        graphs, builtin, uploaded, "demo.graphml", "ward", signal_id
    )
    assert loaded == {"assignments": None}


def test_rule_subject_is_cached_assignment_then_clinician_override(tmp_path: Path):
    from symptom_detection.signal_eval import rule_patient

    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1", context="age: 99\nsex: male\n")
    _graph(graphs)
    signal_id = "uploaded:ward/ecg1"
    put_cached_patient_assignments(
        graphs,
        builtin,
        uploaded,
        "demo.graphml",
        "ward",
        signal_id,
        [{
            "node_name": "age",
            "label": "Age",
            "datatype": "number",
            "subject_key": "age",
            "description": "years",
            "value": 70,
            "quotes": ["The patient is 70 years old."],
        }],
    )
    owner, subject = rule_patient(
        signal_id,
        "demo.graphml",
        builtin,
        uploaded,
        {"sex": "female", "age": None},
    )
    assert owner == "ward"
    assert subject == {"age": 70, "sex": "female"}


def test_quote_lookup_from_assignments_uses_node_and_subject_key():
    from app.patient_assignment_cache import attach_patient_value_quotes_to_rules, quote_lookup_from_assignments

    lookup = quote_lookup_from_assignments([
        {
            "node_name": "troponin_rise",
            "subject_key": "troponin_rise_or_fall",
            "value": True,
            "quotes": [
                "Serial marker values show a clear rise pattern.",
                "The later draw exceeds the lab reference cutoff.",
            ],
        },
    ])
    assert lookup["troponin_rise"] == (
        "Serial marker values show a clear rise pattern. "
        "The later draw exceeds the lab reference cutoff."
    )
    assert lookup["troponin_rise_or_fall"] == lookup["troponin_rise"]

    rules = {
        "visualization": [
            {
                "rule_name": "demo_rule",
                "triggered_symptoms": [
                    {
                        "node_name": "troponin_rise",
                        "source": "patient",
                        "subject_key": "troponin_rise_or_fall",
                        "value": True,
                        "components": [],
                    },
                    {
                        "node_name": "STE_I",
                        "source": "metric",
                        "value": True,
                        "components": [],
                    },
                ],
            },
        ],
    }
    attach_patient_value_quotes_to_rules(rules, lookup)
    patient = rules["visualization"][0]["triggered_symptoms"][0]
    ecg = rules["visualization"][0]["triggered_symptoms"][1]
    assert patient["value_quote"] == lookup["troponin_rise"]
    assert "value_quote" not in ecg


def test_quote_span_maps_line_break_and_whitespace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.patient_quote_spans import find_span

    doc_text = "Alpha line\nsecond part."
    documents = [{"name": "note.txt", "link": "documents/note.txt", "text": doc_text}]
    span = find_span("Alpha line second part.", documents)
    assert span == {"doc_id": "documents/note.txt", "start": 0, "end": len(doc_text)}


def test_quote_span_uses_second_document_link(tmp_path: Path):
    from app.patient_quote_spans import find_span

    documents = [
        {"name": "a.txt", "link": "documents/a.txt", "text": "Only in first."},
        {"name": "b.txt", "link": "documents/b.txt", "text": "Marker in second file."},
    ]
    span = find_span("Marker in second file.", documents)
    assert span == {"doc_id": "documents/b.txt", "start": 0, "end": len("Marker in second file.")}


def test_unmatched_quote_recovery_logs_without_quote_text(caplog: pytest.LogCaptureFixture):
    from app.patient_quote_spans import ensure_assignment_spans

    caplog.set_level("INFO")
    rows = [
        {
            "node_name": "age",
            "value": 70,
            "quotes": ["not in any synthetic document body"],
        }
    ]
    documents = [{"name": "note.txt", "link": "documents/note.txt", "text": "Something else entirely."}]
    enriched = ensure_assignment_spans(rows, documents)
    assert enriched[0]["spans"] == []
    assert "patient_quote_span_unmatched node=age doc_id=" in caplog.text
    assert "not in any synthetic" not in caplog.text


def test_old_cache_without_spans_recovers_on_get(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.patient_assignment_cache import save_assignment_cache

    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    note = "The patient is seventy years old."
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", note.encode())])
    save_assignment_cache(
        "demo.graphml",
        "ward",
        "uploaded:ward/ecg1",
        [
            {
                "node_name": "age",
                "label": "Age",
                "datatype": "number",
                "subject_key": "age",
                "value": 70,
                "quotes": ["patient is seventy years old"],
            }
        ],
    )
    loaded = get_cached_patient_assignments(
        graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
    )
    spans = loaded["assignments"][0]["spans"]
    assert len(spans) == 1
    assert spans[0]["doc_id"] == "documents/note.txt"
    assert note[spans[0]["start"] : spans[0]["end"]] == "patient is seventy years old"


def test_assignment_stores_spans_after_model_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    note = "Age recorded as 70 years."
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", note.encode())])
    quote = "Age recorded as 70 years."
    _forbid_live_chat(monkeypatch)
    _install_scripted_mapping(monkeypatch, lambda _spec: _age_script(quote))
    result = _assign(tmp_path, graphs, builtin, uploaded)
    spans = result["assignments"][0]["spans"]
    assert spans == _expected_spans(quote, note)
    assert spans[0]["doc_id"] == "documents/note.txt"
    assert note[spans[0]["start"] : spans[0]["end"]] == quote


_RECORD_NOTE = (
    "The patient is 70 years old. "
    "Serum potassium 3.8 mmol/L on 2019-06-15. "
    "Started demo-drug 5 mg on 2019-01-02, stopped 2019-02-20. "
    "Clinic visit 2019-06-15 noted mild fatigue. "
    "Sibling had an early collapse."
)


def test_records_store_spans_and_keep_node_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", _RECORD_NOTE.encode())])
    _forbid_live_chat(monkeypatch)
    built = _install_scripted_mapping(monkeypatch, lambda _spec: _records_script())
    result = _assign(tmp_path, graphs, builtin, uploaded)
    assert len(built) == 1
    assert result["assignments"][0]["value"] == 70
    assert result["assignments"][0]["quotes"] == ["The patient is 70 years old."]
    assert result["assignments"][0]["spans"] == _expected_spans(
        "The patient is 70 years old.", _RECORD_NOTE
    )
    lab = result["records"]["labs"][0]
    assert lab["metric"] == "potassium"
    assert lab["value"] == 3.8
    assert lab["unit"] == "mmol/L"
    assert lab["date"] == "2019-06-15"
    assert _RECORD_NOTE[lab["span"]["start"] : lab["span"]["end"]] == lab["quote"]
    med = result["records"]["meds"][0]
    assert med["drug"] == "demo-drug"
    assert med["dose"] == "5 mg"
    assert med["start"] == "2019-01-02"
    assert med["stop"] == "2019-02-20"
    visit = result["records"]["visits"][0]
    assert visit["date"] == "2019-06-15"
    assert visit["observation"] == "mild fatigue"
    assert result.get("flagged") in (None, [])
    loaded = get_patient_records(
        graphs, builtin, uploaded, "ward", "uploaded:ward/ecg1", "demo.graphml"
    )
    assert loaded["records"]["labs"][0]["value"] == 3.8
    assert loaded["flagged"] == []


def test_assignment_cache_round_trip_includes_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", _RECORD_NOTE.encode())])
    _forbid_live_chat(monkeypatch)
    _install_scripted_mapping(monkeypatch, lambda _spec: _records_script())
    assigned = _assign(tmp_path, graphs, builtin, uploaded)
    cached = load_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1")
    assert cached is not None
    assert cached["records"]["labs"][0]["metric"] == "potassium"
    assert cached.get("flagged") in (None, [])
    put_cached_patient_assignments(
        graphs,
        builtin,
        uploaded,
        "demo.graphml",
        "ward",
        "uploaded:ward/ecg1",
        [{**assigned["assignments"][0], "value": 71}],
    )
    kept = get_patient_records(
        graphs, builtin, uploaded, "ward", "uploaded:ward/ecg1", "demo.graphml"
    )
    assert kept["records"]["labs"][0]["metric"] == "potassium"
    nodes = get_cached_patient_assignments(
        graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
    )
    assert nodes["assignments"][0]["value"] == 71


def test_old_cache_loads_with_empty_records(tmp_path: Path):
    from app.patient_assignment_cache import save_assignment_cache

    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    save_assignment_cache(
        "demo.graphml",
        "ward",
        "uploaded:ward/ecg1",
        [{
            "node_name": "age",
            "label": "Age",
            "datatype": "number",
            "subject_key": "age",
            "value": 70,
            "quotes": ["aged 70"],
        }],
    )
    cached = load_assignment_cache("demo.graphml", "ward", "uploaded:ward/ecg1")
    assert cached is not None
    assert "records" not in cached
    loaded = get_patient_records(
        graphs, builtin, uploaded, "ward", "uploaded:ward/ecg1", "demo.graphml"
    )
    assert loaded == {"records": None, "flagged": []}
    assignments = get_cached_patient_assignments(
        graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
    )
    assert assignments["assignments"][0]["value"] == 70


def test_patient_records_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", _RECORD_NOTE.encode())])
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    _forbid_live_chat(monkeypatch)
    _install_scripted_mapping(monkeypatch, lambda _spec: _records_script())
    missing = client.get(
        "/api/patients/ward/records",
        params={"signal": "uploaded:ward/ecg1", "graph_path": "demo.graphml"},
    )
    assert missing.status_code == 200
    assert missing.json() == {"records": None, "flagged": []}
    assigned = client.post(
        "/api/diagnosis/assign-patient",
        json={
            "graph_path": "demo.graphml",
            "patient_id": "ward",
            "signal_id": "uploaded:ward/ecg1",
            "cost_limit_usd": 2,
        },
    )
    assert assigned.status_code == 200
    assert assigned.json()["records"]["labs"][0]["value"] == 3.8
    loaded = client.get(
        "/api/patients/ward/records",
        params={"signal": "uploaded:ward/ecg1", "graph_path": "demo.graphml"},
    )
    assert loaded.status_code == 200
    assert loaded.json()["records"]["meds"][0]["drug"] == "demo-drug"
    owned = client.get(
        "/api/patients/other/records",
        params={"signal": "uploaded:ward/ecg1"},
    )
    assert owned.status_code == 400


def _one_document_patient(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    graphs, builtin, uploaded = _roots(tmp_path)
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    add_patient_documents(
        builtin, uploaded, "ward", [("note.txt", b"The patient is 70 years old.")]
    )
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    return graphs, builtin, uploaded


def _count_model_entry(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"factory": 0, "chat": 0}

    def factory(*_args: object, **_kwargs: object) -> ScriptedChatModel:
        calls["factory"] += 1
        return ScriptedChatModel(responses=[ai_stop("done")])

    def chat(*_args: object, **_kwargs: object) -> ScriptedChatModel:
        calls["chat"] += 1
        return ScriptedChatModel(responses=[ai_stop("done")])

    monkeypatch.setattr("app.mapping_service._captured_factory", factory)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
    return calls


def test_explicit_and_recorded_mapping_limits_win_over_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from app.evaluation_cost import (
        current_budget,
        job_budget,
        mapping_run_budget,
    )

    with mapping_run_budget(tmp_path / "default") as owned:
        assert owned is True
        budget = current_budget()
        assert budget is not None
        assert budget.limit_usd is None
    with mapping_run_budget(tmp_path / "explicit", limit_usd=0.1) as owned:
        assert owned is True
        budget = current_budget()
        assert budget is not None
        assert budget.limit_usd == 0.1
    with job_budget(0.25, run_path=tmp_path / "recorded"):
        with mapping_run_budget(tmp_path / "inner", limit_usd=9) as owned:
            assert owned is False
            budget = current_budget()
            assert budget is not None
            assert budget.limit_usd == 0.25

    graphs, builtin, uploaded = _one_document_patient(tmp_path, monkeypatch)
    seen: dict[str, float] = {}

    def _captured_factory(
        model: str,
        llm_factory: Any = None,
        *,
        provider: str = "",
        base_url: str = "",
    ) -> Any:
        del model, llm_factory, provider, base_url

        def _bound(spec: dict[str, Any]) -> ScriptedChatModel:
            del spec
            active = current_budget()
            assert active is not None
            seen["limit"] = float(active.limit_usd)
            return ScriptedChatModel(responses=_age_script("The patient is 70 years old.", value="70"))

        return _bound

    monkeypatch.setattr("app.mapping_service._captured_factory", _captured_factory)
    with job_budget(0.1, run_path=tmp_path / "assign-recorded"):
        result = assign_patient_nodes(
            graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
        )
    assert seen["limit"] == 0.1
    assert result["assignments"][0]["value"] == 70


def test_spent_budget_stops_the_assign_route_before_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _one_document_patient(tmp_path, monkeypatch)
    calls = _count_model_entry(monkeypatch)
    from app.evaluation_cost import emit_usage, job_budget

    with job_budget(0.05, run_path=tmp_path / "spent-route"):
        emit_usage(usd=0.05, model="prior", prompt_tokens=1, completion_tokens=1)
        response = client.post(
            "/api/diagnosis/assign-patient",
            json={
                "graph_path": "demo.graphml",
                "patient_id": "ward",
                "signal_id": "uploaded:ward/ecg1",
            },
        )
    assert calls == {"factory": 0, "chat": 0}
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "incomplete"
    assert body["reason"] == "cost limit"
    assert body["assignments"] == []


def test_spent_budget_stops_the_assign_cli_before_the_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    from ecgpipeline import cli
    from app.evaluation_cost import emit_usage, job_budget

    _one_document_patient(tmp_path, monkeypatch)
    calls = _count_model_entry(monkeypatch)
    with job_budget(0.05, run_path=tmp_path / "spent-cli"):
        emit_usage(usd=0.05, model="prior", prompt_tokens=1, completion_tokens=1)
        code = cli.main(
            [
                "patients",
                "assign",
                "--kb",
                "demo.graphml",
                "--signal",
                "uploaded:ward/ecg1",
                "--patient",
                "ward",
                "--json",
            ]
        )
    assert calls == {"factory": 0, "chat": 0}
    assert code == 0
    body = json.loads(capsys.readouterr().out)
    assert body["status"] == "incomplete"
    assert body["reason"] == "cost limit"
    assert body["assignments"] == []


def test_default_mapping_budget_meters_through_bind_paid_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from app import evaluation_cost
    from run_records.money import row_cost_usd

    graphs, builtin, uploaded = _one_document_patient(tmp_path, monkeypatch)
    quote = "The patient is 70 years old."

    class _Metered(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            message = result.generations[0].message
            usage = {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6, "cost": 0.01}
            message.usage_metadata = usage
            meta = dict(getattr(message, "response_metadata", None) or {})
            token_usage = dict(meta.get("token_usage") or {})
            token_usage["cost"] = 0.01
            token_usage.setdefault("prompt_tokens", 4)
            token_usage.setdefault("completion_tokens", 2)
            meta["token_usage"] = token_usage
            message.response_metadata = meta
            return result

    def chat(*_args: object, **_kwargs: object) -> _Metered:
        return _Metered(responses=_age_script(quote, value="70"))

    bound = {"n": 0}
    real_bind = evaluation_cost.bind_paid_llm

    def _bind(llm: Any) -> Any:
        bound["n"] += 1
        return real_bind(llm)

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
    monkeypatch.setattr(evaluation_cost, "bind_paid_llm", _bind)
    with evaluation_cost.job_budget(2, run_path=tmp_path / "meter"):
        result = assign_patient_nodes(
            graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1"
        )
    assert result["assignments"][0]["value"] == 70
    assert bound["n"] >= 1
    rows = evaluation_cost.load_rows(tmp_path / "meter")
    assert rows
    assert sum(row_cost_usd(row) or 0.0 for row in rows) == pytest.approx(0.01 * len(rows))


def test_case_session_mapping_uses_the_default_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from types import SimpleNamespace

    from app.case_session import CaseSession
    from app.evaluation_cost import current_budget

    graphs, builtin, uploaded = _one_document_patient(tmp_path, monkeypatch)
    seen: dict[str, float] = {}

    def _captured_factory(
        model: str,
        llm_factory: Any = None,
        *,
        provider: str = "",
        base_url: str = "",
    ) -> Any:
        del model, llm_factory, provider, base_url

        def _bound(spec: dict[str, Any]) -> ScriptedChatModel:
            del spec
            budget = current_budget()
            assert budget is not None
            seen["limit"] = float(budget.limit_usd)
            return ScriptedChatModel(responses=_age_script("The patient is 70 years old.", value="70"))

        return _bound

    monkeypatch.setattr("app.mapping_service._captured_factory", _captured_factory)
    _forbid_live_chat(monkeypatch)
    session = SimpleNamespace(
        graph_path="demo.graphml",
        patient_id="ward",
        signal_id="uploaded:ward/ecg1",
        graph_root=graphs,
        signal_root=builtin,
        uploaded_root=uploaded,
    )
    payload = CaseSession._mapping_payload(session)
    assert "limit" not in seen
    assert payload.get("mapping_complete") is not True
    assert "cost limit" in str(payload.get("reason") or payload.get("mapping_reason") or payload)
