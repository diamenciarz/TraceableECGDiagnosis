import io
import json
import os
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

# Set test roots before importing the app module.
os.environ["GRAPH_ROOT"] = str(Path(__file__).parent / "data")
os.environ["ECG_SIGNAL_ROOT"] = str(
    Path(__file__).resolve().parents[2] / "data" / "evaluation" / "processed"
)

from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402
from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME  # noqa: E402

client = TestClient(app)


def test_graphs_endpoint_lists_files():
    response = client.get("/api/graphs")
    assert response.status_code == 200
    data = response.json()
    assert "graphs" in data
    assert "sample.graphml" in data["graphs"]


def test_graph_endpoint_happy_path():
    response = client.get("/api/graph", params={"path": "sample.graphml"})
    assert response.status_code == 200
    data = response.json()
    assert data["meta"]["path"] == "sample.graphml"
    assert len(data["nodes"]) == 2
    assert len(data["edges"]) == 1


def test_graph_endpoint_invalid_path():
    response = client.get("/api/graph", params={"path": "../"})
    assert response.status_code == 400


def test_graph_endpoint_missing_file():
    response = client.get("/api/graph", params={"path": "missing.graphml"})
    assert response.status_code == 404


def test_signal_analysis_status_endpoint():
    response = client.get("/api/signals/dataset:ptb_xl/00400_hr/analysis")
    assert response.status_code == 200
    data = response.json()
    assert data["signal_id"] == "dataset:ptb_xl/00400_hr"
    assert "covered_ranges" in data
    assert "done" in data
    assert isinstance(data["covered_ranges"], list)
    assert isinstance(data["done"], bool)


def test_signal_evaluation_endpoint_uses_default_signal():
    response = client.post(
        "/api/signals/evaluate",
        json={"graph_path": "sample.graphml", "signal_id": "dataset:ptb_xl/00400_hr"},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["graph_path"] == "sample.graphml"
    assert data["signal"]["signal_id"] == "dataset:ptb_xl/00400_hr"
    assert "window" in data["signal"]
    assert data["signal"]["window"]["start_sample"] == 0
    assert data["signal"]["window"]["end_sample"] > 0
    assert "heartbeat_boundaries" in data["signal"]
    assert isinstance(data["signal"]["heartbeat_boundaries"], list)
    assert data["rules"]["visualization"] == [] or isinstance(
        data["rules"]["visualization"], list
    )


def test_signal_endpoint_includes_unified_fields():
    response = client.get(
        "/api/signal",
        params={"signal_id": "dataset:ptb_xl/00400_hr"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["signal_id"] == "dataset:ptb_xl/00400_hr"
    assert "data" in data and isinstance(data["data"], dict)
    assert "lead_order" in data and isinstance(data["lead_order"], list)
    assert "heartbeat_boundaries" in data
    assert data["heartbeat_boundaries"] == []


def test_signal_evaluation_endpoint_handles_nan_and_infinity():
    """Regression test for NaN/Infinity values breaking JSON serialization.

    Triggered rules can produce np.nan / np.inf when R-peaks are insufficient.
    The endpoint must return valid JSON (nulls) instead of raising 500.
    """
    from symptom_detection.provenance import _to_json_value

    assert _to_json_value(float("nan")) is None
    assert _to_json_value(float("inf")) is None
    assert _to_json_value(float("-inf")) is None
    assert _to_json_value(3.14) == 3.14
    assert _to_json_value(True) is True
    assert _to_json_value(float("nan")) is None

    response = client.post(
        "/api/signals/evaluate",
        json={"graph_path": "sample.graphml", "signal_id": "dataset:ptb_xl/00400_hr"},
    )
    assert response.status_code == 200
    assert response.json() is not None


def _preferred_catalog_id(data: dict) -> str:
    ids = {item["signal_id"] for item in data["signals"]}
    for candidate in ("dataset:ptb_xl/00400_hr", "uploaded:ptb_xl/00400_hr"):
        if candidate in ids:
            return candidate
    raise AssertionError("ptb_xl/00400_hr is not in the signal catalog")


def test_signals_catalog_lists_uploaded_default():
    response = client.get("/api/signals")
    assert response.status_code == 200
    data = response.json()
    kinds = [root["kind"] for root in data["roots"]]
    assert "uploaded" in kinds
    preferred = _preferred_catalog_id(data)
    assert data["default_signal_id"] == preferred
    assert preferred in {item["signal_id"] for item in data["signals"]}


def test_delineate_endpoint_rejects_unknown_strategy():
    response = client.post(
        "/api/signals/delineate",
        json={
            "signal_id": "uploaded:ptb_xl/00400_hr",
            "delineation_strategy": "NotARealStrategy",
        },
    )
    assert response.status_code == 400


def test_reset_cache_unknown_signal_404():
    response = client.post(
        "/api/signals/reset-cache",
        params={"signal_id": "builtin:ptb_xl/missing"},
    )
    assert response.status_code == 404


def test_reset_cache_deletes_generated_files(tmp_path, monkeypatch):
    from app import reasoning_cache
    from symptom_detection import delineation_cache, rule_cache

    monkeypatch.setattr(delineation_cache, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_cache, "CACHE_DIR", tmp_path / "rules")
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", tmp_path / "reasoning")
    signal_id = _preferred_catalog_id(client.get("/api/signals").json())
    import pickle

    delineation_file = delineation_cache.disk_path(signal_id, "NeurokitDwt")
    rule_file = rule_cache.CACHE_DIR / "reset_rules.pkl"
    reasoning_file = reasoning_cache.CACHE_DIR / "reset_reason.pkl"
    delineation_file.parent.mkdir(parents=True, exist_ok=True)
    rule_file.parent.mkdir(parents=True, exist_ok=True)
    reasoning_file.parent.mkdir(parents=True, exist_ok=True)
    with delineation_file.open("wb") as handle:
        pickle.dump({"signal_id": signal_id, "beats": []}, handle)
    with rule_file.open("wb") as handle:
        pickle.dump({"signal_id": signal_id, "snapshots": {}}, handle)
    with reasoning_file.open("wb") as handle:
        pickle.dump({"signal_id": signal_id, "log": {}, "cache_version": 2}, handle)

    response = client.post("/api/signals/reset-cache", params={"signal_id": signal_id})
    assert response.status_code == 200
    payload = response.json()
    assert payload["deleted_delineation"] == 1
    assert payload["deleted_rules"] == 1
    assert payload["deleted_reasoning"] == 1
    assert not delineation_file.exists()
    assert not rule_file.exists()
    assert not reasoning_file.exists()


def test_reason_log_reads_generated_cache(tmp_path, monkeypatch):
    from app import reasoning_cache

    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", tmp_path / "reasoning")
    reasoning_cache.clear_reasoning_cache()
    signal_id = "uploaded:ptb_xl/00400_hr"
    from symptom_detection.cache_input_versions import kb_dir

    run_key = kb_dir("sample.graphml")
    from tests.reasoning_cache_helpers import keyed_entry

    entry = keyed_entry(
        signal_id,
        "sample.graphml",
        log={
            "status": "committed",
            "events": [{"kind": "thought", "content": {"text": "cached"}}],
        }
    )
    reasoning_cache.save_reasoning_cache(signal_id, run_key, entry)
    response = client.get(
        "/api/reasoning/runs/latest",
        params={"graph_path": "sample.graphml", "recording_id": signal_id},
    )
    assert response.status_code == 200
    assert response.json() is None


def test_signals_catalog_marks_cached_recordings(tmp_path, monkeypatch):
    from symptom_detection import rule_cache
    from symptom_detection import delineation_cache

    monkeypatch.setattr(delineation_cache, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_cache, "CACHE_DIR", tmp_path / "rules")
    delineation_cache.clear_cache()
    rule_cache.clear_rule_cache()
    signal_id = _preferred_catalog_id(client.get("/api/signals").json())
    import pickle

    delineation_file = delineation_cache.disk_path(signal_id, "NeurokitDwt")
    delineation_file.parent.mkdir(parents=True, exist_ok=True)
    with delineation_file.open("wb") as handle:
        pickle.dump({"signal_id": signal_id, "beats": []}, handle)

    response = client.get("/api/signals")
    assert response.status_code == 200
    data = response.json()
    records = [
        record
        for root in data["roots"]
        for dataset in root["datasets"]
        for record in dataset["records"]
        if record.get("signal_id") == signal_id
    ]
    assert records
    assert records[0]["has_cache"] is True
    uncached = [
        record
        for root in data["roots"]
        for dataset in root["datasets"]
        for record in dataset["records"]
        if record.get("signal_id") and record["signal_id"] != signal_id
    ]
    assert uncached
    assert all(record["has_cache"] is False for record in uncached)


def test_upload_writes_dataset_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path)
    created = client.post("/api/patients", json={"name": "mine"})
    assert created.status_code == 200
    patient_id = created.json()["id"]
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((12, 40), dtype=np.float32))
    response = client.post(
        "/api/signals/upload",
        params={"patient_id": patient_id},
        files={
            "file": ("rec.npy", buffer.getvalue(), "application/octet-stream"),
            "metadata": (
                "rec.json",
                json.dumps({"fs": 500, "channels": leads}),
                "application/json",
            ),
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["signal_id"] == f"uploaded:{patient_id}/rec"
    assert (tmp_path / patient_id / "rec" / SIGNAL_FILENAME).is_file()
    assert (tmp_path / patient_id / "rec" / LABEL_FILENAME).is_file()
    registry = json.loads((tmp_path / "patients.json").read_text(encoding="utf-8"))
    mine = next(item for item in registry["patients"] if item["id"] == patient_id)
    assert data["signal_id"] in mine["signal_ids"]
    rejected = client.post(
        "/api/signals/upload",
        params={"patient_id": "evaluation"},
        files={
            "file": ("rec.npy", buffer.getvalue(), "application/octet-stream"),
            "metadata": (
                "rec.json",
                json.dumps({"fs": 500, "channels": leads}),
                "application/json",
            ),
        },
    )
    assert rejected.status_code == 404


def test_upload_route_rejects_empty_file_and_non_json_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path)
    created = client.post("/api/patients", json={"name": "mine"})
    assert created.status_code == 200
    patient_id = created.json()["id"]
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    meta = json.dumps({"fs": 500, "channels": leads})
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((12, 40), dtype=np.float32))
    raw = buffer.getvalue()
    empty = client.post(
        "/api/signals/upload",
        params={"patient_id": patient_id},
        files={
            "file": ("rec.npy", b"", "application/octet-stream"),
            "metadata": ("rec.json", meta, "application/json"),
        },
    )
    assert empty.status_code == 400
    assert empty.json()["detail"] == "Uploaded file is empty"
    bad_name = client.post(
        "/api/signals/upload",
        params={"patient_id": patient_id},
        files={
            "file": ("rec.npy", raw, "application/octet-stream"),
            "metadata": ("rec.txt", meta, "text/plain"),
        },
    )
    assert bad_name.status_code == 400
    assert bad_name.json()["detail"] == "Metadata upload must be a .json file"
    empty_meta = client.post(
        "/api/signals/upload",
        params={"patient_id": patient_id},
        files={
            "file": ("rec.npy", raw, "application/octet-stream"),
            "metadata": ("rec.json", b"", "application/json"),
        },
    )
    assert empty_meta.status_code == 400
    assert empty_meta.json()["detail"] == "Uploaded metadata file is empty"
    assert not (tmp_path / patient_id / "rec").exists()
