import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from literature.extractor import versions as version_ops

client = TestClient(app)


def _package(root: Path, name: str, versions: list[str]) -> Path:
    package = root / name
    package.mkdir(parents=True)
    (package / "original.pdf").write_bytes(b"%PDF-1.4 dummy")
    for version in versions:
        path = package / "generated_documents" / version
        path.mkdir(parents=True)
        (path / "note.txt").write_text(version, encoding="utf-8")
    return package


def test_version_rename_create_and_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.extractor_service.LITERATURE_ROOT", tmp_path)
    monkeypatch.setattr(version_ops, "RUNS_DIR", tmp_path / "runs")
    _package(tmp_path, "Demo", ["V1", "V2"])

    usage = client.get("/api/extractor/sources/Demo/versions/V2/usage")
    assert usage.status_code == 200
    assert usage.json()["used"] is False

    renamed = client.post(
        "/api/extractor/sources/Demo/versions/V2/rename",
        json={"label": "draft"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["version"] == "V2_draft"
    assert "V2_draft" in renamed.json()["versions"]

    created = client.post(
        "/api/extractor/sources/Demo/versions",
        json={"mode": "copy", "copy_from": "V2_draft", "name": "V5"},
    )
    assert created.status_code == 200
    assert created.json()["created_version"] == "V5"

    empty = client.post("/api/extractor/sources/Demo/versions", json={"mode": "empty"})
    assert empty.status_code == 200
    assert empty.json()["created_version"] == "V6"


def test_version_cost_reads_cached_provider_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.extractor_service.LITERATURE_ROOT", tmp_path)
    monkeypatch.setattr(version_ops, "RUNS_DIR", tmp_path / "runs")
    package = _package(tmp_path, "Demo", ["V1"])
    cost_path = package / "generated_documents" / "V1" / "extraction" / "cost.jsonl"
    cost_path.parent.mkdir(parents=True)
    cost_path.write_text(
        "\n".join(
            [
                json.dumps({
                    "prompt_tokens": 3000,
                    "completion_tokens": 90,
                    "usd": 0.8,
                    "input_usd_per_million": 0.2,
                    "output_usd_per_million": 1.2,
                    "phase": "page-1",
                }),
                json.dumps({
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "usd": 0.01,
                    "usd_source": "provider",
                    "phase": "page-1",
                }),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    payload = client.get("/api/extractor/sources/Demo/versions/V1/cost")
    assert payload.status_code == 200
    body = payload.json()
    assert body["version"] == "V1"
    assert body["cost_known"] is True
    assert body["total_usd"] == 0.01
    assert body["prompt_tokens"] == 100
    assert body["completion_tokens"] == 10


def test_used_version_cannot_be_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr("app.extractor_service.LITERATURE_ROOT", tmp_path)
    monkeypatch.setattr(version_ops, "RUNS_DIR", runs)
    _package(tmp_path, "Demo", ["V1"])
    run_dir = runs / "run_used"
    run_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "agent_name": "V9",
                "document_overview": [{"file_name": "Demo", "version": "V1"}],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")

    usage = client.get("/api/extractor/sources/Demo/versions/V1/usage")
    assert usage.status_code == 200
    assert usage.json()["used"] is True
    blocked = client.delete("/api/extractor/sources/Demo/versions/V1")
    assert blocked.status_code == 409
    assert "used by 1 graphs" in blocked.json()["detail"]
