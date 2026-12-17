"""STA-271: clinician annotations are agent context and never scored."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.annotations import (
    annotations_document_for_signal,
    annotations_hash,
    empty_payload,
    render_annotations_document,
)
from app.cache_keys import build_patient_values_inputs, patient_values_key_hash
from app.cache_resolve import patient_documents_for, reasoning_documents_for
from app.config import settings
from app.main import app
from app.patients import create_patient, documents_for_signal
from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME
from symptom_detection.signal_eval import reasoning_label_opt_in, session_documents
from ecgpipeline.content_hash import documents_content_hash
from kb.qualifier_context import REASONING_LABEL_KEYS
from reasoning.pack import build_case_pack

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
N_SAMPLES = 50000


def _write_recording(
    uploaded: Path,
    patient: str,
    name: str,
    *,
    n_samples: int = N_SAMPLES,
    extra_label: dict | None = None,
) -> Path:
    folder = uploaded / patient / name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / SIGNAL_FILENAME, np.zeros((12, min(n_samples, 64)), dtype=np.float32))
    payload = {
        "fs": FS,
        "n_samples": n_samples,
        "channels": LEADS,
    }
    if extra_label:
        payload.update(extra_label)
    (folder / LABEL_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
    return folder


def _clinician_items() -> dict:
    return {
        "schema": 1,
        "diagnoses": [{"label": "chest pain on admission"}],
        "events": [{"label": "blood test taken", "sample": 6200}],
        "ranges": [{
            "label": "patient laid down",
            "start_sample": 15000,
            "end_sample": 47500,
        }],
        "updated_at": "2026-11-02T12:00:00Z",
    }


def _expected_document_text() -> str:
    return (
        "Clinician annotations (times in seconds from the start of this recording)\n"
        "Labels: chest pain on admission\n"
        "Events:\n"
        "- 12.40 s (sample 6200): blood test taken\n"
        "Ranges:\n"
        "- 30.00–95.00 s (samples 15000–47500), all leads: patient laid down"
    )


@pytest.fixture
def isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    uploaded.mkdir()
    builtin.mkdir()
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    monkeypatch.setattr(settings, "signal_root", builtin)
    return {"uploaded": uploaded, "builtin": builtin}


def test_render_annotations_document_times_and_empty() -> None:
    text = _expected_document_text()
    doc = render_annotations_document({**_clinician_items(), "link": "ward/ecg/annotations.json"}, FS)
    assert doc is not None
    assert doc["name"] == "annotations"
    assert doc["source"] == "annotations"
    assert doc["link"] == "ward/ecg/annotations.json"
    assert doc["text"] == text
    assert "updated_at" not in doc["text"]
    assert render_annotations_document(empty_payload(), FS) is None
    assert render_annotations_document(_clinician_items(), 0) is None


def test_render_annotations_document_reads_nothing_from_label_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    label = tmp_path / "label.json"
    label.write_text(
        json.dumps({
            "diagnoses": [{"label": "SENTINELFROM_LABEL_DX"}],
            "ground_truth": {"report": "SENTINELFROM_LABEL_GT"},
        }),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    reads: list[Path] = []
    real_read = Path.read_text

    def wrapped(self: Path, *args: object, **kwargs: object) -> str:
        reads.append(self)
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", wrapped)
    doc = render_annotations_document(
        {**_clinician_items(), "link": "p/s/annotations.json"},
        FS,
    )
    assert doc is not None
    assert "SENTINELFROM_LABEL_DX" not in doc["text"]
    assert "SENTINELFROM_LABEL_GT" not in doc["text"]
    assert "chest pain on admission" in doc["text"]
    assert label not in reads


def test_agent_sees_annotations_document_pack_and_tool(isolation: dict[str, Path]) -> None:
    uploaded = isolation["uploaded"]
    builtin = isolation["builtin"]
    created = create_patient(builtin, uploaded, "Ward")
    folder = _write_recording(uploaded, created["id"], "ecg")
    (folder / "annotations.json").write_text(json.dumps(_clinician_items()), encoding="utf-8")
    from app.patients import assign_signal

    signal_id = f"uploaded:{created['id']}/ecg"
    assign_signal(builtin, uploaded, created["id"], signal_id)
    docs = session_documents(signal_id, builtin, uploaded)
    names = [item["name"] for item in docs]
    assert "annotations" in names
    ann = next(item for item in docs if item["name"] == "annotations")
    assert ann["text"] == _expected_document_text()
    assert ann["text"].count("12.40 s (sample 6200)") == 1
    assert "30.00–95.00 s (samples 15000–47500)" in ann["text"]
    graph = nx.DiGraph()
    pack = build_case_pack(
        graph,
        visualization=[],
        labels=reasoning_label_opt_in(signal_id, builtin, uploaded),
        documents=docs,
        signal_id=signal_id,
        fs=FS,
    )
    assert "Documents: " in pack["case_file"]
    assert "annotations" in pack["case_file"]


def test_dataset_signal_never_gets_annotations_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolation: dict[str, Path]
) -> None:
    datasets = tmp_path / "datasets"
    record_dir = datasets / "tiny" / "records" / "rec-a"
    record_dir.mkdir(parents=True)
    np.save(record_dir / "signal.npy", np.zeros((12, 8), dtype=np.float32))
    (record_dir / "label.json").write_text(
        json.dumps({"fs": FS, "n_samples": 8, "channels": LEADS, "dataset": "tiny", "record_id": "rec-a"}),
        encoding="utf-8",
    )
    (datasets / "tiny" / "dataset.json").write_text(
        json.dumps({"schema": 1, "name": "tiny", "title": "Tiny"}),
        encoding="utf-8",
    )
    (datasets / "tiny" / "records.csv").write_text("record_id\nrec-a\n", encoding="utf-8")
    (record_dir / "annotations.json").write_text(json.dumps(_clinician_items()), encoding="utf-8")
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    sid = "dataset:tiny/rec-a"
    docs = session_documents(sid, isolation["builtin"], isolation["uploaded"])
    assert all(item.get("name") != "annotations" for item in docs)
    assert annotations_document_for_signal(sid, isolation["builtin"], isolation["uploaded"]) is None


def test_no_document_when_no_items(isolation: dict[str, Path]) -> None:
    uploaded = isolation["uploaded"]
    builtin = isolation["builtin"]
    created = create_patient(builtin, uploaded, "Ward")
    folder = _write_recording(uploaded, created["id"], "ecg")
    (folder / "annotations.json").write_text(
        json.dumps({"schema": 1, "diagnoses": [], "events": [], "ranges": []}),
        encoding="utf-8",
    )
    signal_id = f"uploaded:{created['id']}/ecg"
    assert annotations_document_for_signal(signal_id, builtin, uploaded) is None
    assert all(
        item.get("name") != "annotations"
        for item in session_documents(signal_id, builtin, uploaded)
    )


def test_editing_changes_reasoning_hash_not_patient_values(isolation: dict[str, Path]) -> None:
    uploaded = isolation["uploaded"]
    builtin = isolation["builtin"]
    created = create_patient(builtin, uploaded, "Ward")
    folder = _write_recording(uploaded, created["id"], "ecg")
    sid = f"uploaded:{created['id']}/ecg"
    before_r = documents_content_hash(reasoning_documents_for(sid, builtin, uploaded))
    before_p = patient_documents_for(sid, builtin, uploaded)
    before_pv = patient_values_key_hash(
        build_patient_values_inputs(
            signal_content="sh1:x",
            documents=before_p,
            nodes=[{"node_name": "age"}],
            model_id="m",
            prompt_version="v1",
        )
    )
    (folder / "annotations.json").write_text(json.dumps(_clinician_items()), encoding="utf-8")
    after_r = documents_content_hash(reasoning_documents_for(sid, builtin, uploaded))
    after_p = patient_documents_for(sid, builtin, uploaded)
    after_pv = patient_values_key_hash(
        build_patient_values_inputs(
            signal_content="sh1:x",
            documents=after_p,
            nodes=[{"node_name": "age"}],
            model_id="m",
            prompt_version="v1",
        )
    )
    assert after_r != before_r
    assert after_p == before_p
    assert after_pv == before_pv
    edited = dict(_clinician_items())
    edited["events"] = [{"label": "blood test taken", "sample": 6300}]
    (folder / "annotations.json").write_text(json.dumps(edited), encoding="utf-8")
    edited_hash = documents_content_hash(reasoning_documents_for(sid, builtin, uploaded))
    assert edited_hash != after_r
    (folder / "annotations.json").unlink()
    removed = documents_content_hash(reasoning_documents_for(sid, builtin, uploaded))
    assert removed == before_r
    assert documents_for_signal(sid, builtin, uploaded) == after_p


def test_put_does_not_clear_patient_values_or_context_tabs(
    isolation: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    uploaded = isolation["uploaded"]
    builtin = isolation["builtin"]
    created = create_patient(builtin, uploaded, "Ward")
    _write_recording(uploaded, created["id"], "ecg")
    from app.patients import assign_signal

    signal_id = f"uploaded:{created['id']}/ecg"
    assign_signal(builtin, uploaded, created["id"], signal_id)
    called: list[str] = []
    monkeypatch.setattr(
        "app.cache_inputs.signal_context_changed",
        lambda *a, **k: called.append("signal_context_changed") or {},
    )
    monkeypatch.setattr(
        "app.patient_assignment_cache.clear_for_signal_context",
        lambda *a, **k: called.append("patient_values") or 0,
    )
    monkeypatch.setattr(
        "app.context_tabs_cache.clear_for_signal_context",
        lambda *a, **k: called.append("context_tabs") or 0,
    )
    client = TestClient(app)
    empty_hash = annotations_hash(empty_payload())
    response = client.put(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": empty_hash,
            "diagnoses": [{"label": "chest pain on admission"}],
            "events": [],
            "ranges": [],
        },
    )
    assert response.status_code == 200
    assert called == []


def test_put_source_or_agent_visible_is_422(isolation: dict[str, Path]) -> None:
    uploaded = isolation["uploaded"]
    builtin = isolation["builtin"]
    created = create_patient(builtin, uploaded, "Ward")
    _write_recording(uploaded, created["id"], "ecg")
    from app.patients import assign_signal

    signal_id = f"uploaded:{created['id']}/ecg"
    assign_signal(builtin, uploaded, created["id"], signal_id)
    client = TestClient(app)
    empty_hash = annotations_hash(empty_payload())
    for extra in (
        {"source": "imported"},
        {"agent_visible": False},
    ):
        body = {
            "base_hash": empty_hash,
            "diagnoses": [{"label": "x"}],
            "events": [],
            "ranges": [],
            **extra,
        }
        response = client.put(
            f"/api/patients/{created['id']}/signals/annotations",
            params={"signal_id": signal_id},
            json=body,
        )
        assert response.status_code == 422, extra
    nested = client.put(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": empty_hash,
            "diagnoses": [{"label": "x", "source": "imported"}],
            "events": [],
            "ranges": [],
        },
    )
    assert nested.status_code == 422


def test_dataset_id_is_400_on_both_routes(isolation: dict[str, Path]) -> None:
    uploaded = isolation["uploaded"]
    builtin = isolation["builtin"]
    created = create_patient(builtin, uploaded, "Ward")
    client = TestClient(app)
    sid = "dataset:ludb/1"
    got = client.get(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": sid},
    )
    assert got.status_code == 400
    put = client.put(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": sid},
        json={
            "base_hash": annotations_hash(empty_payload()),
            "diagnoses": [],
            "events": [],
            "ranges": [],
        },
    )
    assert put.status_code == 400


def test_get_put_conflict_and_validation(isolation: dict[str, Path]) -> None:
    uploaded = isolation["uploaded"]
    builtin = isolation["builtin"]
    created = create_patient(builtin, uploaded, "Ward")
    _write_recording(uploaded, created["id"], "ecg")
    from app.patients import assign_signal

    signal_id = f"uploaded:{created['id']}/ecg"
    assign_signal(builtin, uploaded, created["id"], signal_id)
    client = TestClient(app)
    got = client.get(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": signal_id},
    )
    assert got.status_code == 200
    body = got.json()
    assert body["diagnoses"] == []
    assert body["n_samples"] == N_SAMPLES
    assert body["channels"] == LEADS
    first = client.put(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": body["base_hash"],
            "diagnoses": [{"label": "chest pain on admission"}],
            "events": [{"label": "blood test taken", "sample": 6200}],
            "ranges": [{
                "label": "patient laid down",
                "start_sample": 15000,
                "end_sample": 47500,
            }],
        },
    )
    assert first.status_code == 200
    stale = client.put(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": body["base_hash"],
            "diagnoses": [{"label": "other"}],
            "events": [],
            "ranges": [],
        },
    )
    assert stale.status_code == 409
    beyond = client.put(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": first.json()["base_hash"],
            "diagnoses": [],
            "events": [{"label": "late", "sample": N_SAMPLES}],
            "ranges": [],
        },
    )
    assert beyond.status_code == 422
    lead = client.put(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": first.json()["base_hash"],
            "diagnoses": [],
            "events": [],
            "ranges": [{
                "label": "bad lead",
                "start_sample": 1,
                "end_sample": 2,
                "leads": ["XX"],
            }],
        },
    )
    assert lead.status_code == 422
    order = client.put(
        f"/api/patients/{created['id']}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": first.json()["base_hash"],
            "diagnoses": [],
            "events": [],
            "ranges": [{
                "label": "backwards",
                "start_sample": 20,
                "end_sample": 10,
            }],
        },
    )
    assert order.status_code == 422


def test_reasoning_opt_in_stays_metadata_only(isolation: dict[str, Path]) -> None:
    uploaded = isolation["uploaded"]
    builtin = isolation["builtin"]
    created = create_patient(builtin, uploaded, "Ward")
    _write_recording(
        uploaded,
        created["id"],
        "ecg",
        extra_label={
            "diagnoses": [{"label": "should-not-leak"}],
            "ground_truth": {"report": "should-not-leak-gt"},
        },
    )
    opt = reasoning_label_opt_in(f"uploaded:{created['id']}/ecg", builtin, uploaded)
    assert set(opt) <= set(REASONING_LABEL_KEYS)
    assert "diagnoses" not in opt
    assert "ground_truth" not in opt
