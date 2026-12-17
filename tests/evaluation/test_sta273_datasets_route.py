"""STA-273 GET /api/evaluation/datasets (missing from STA-272; needed by the panel)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from evaluation.datasets import summarize_datasets
from tests.evaluation.test_datasets import write_tiny_dataset


def test_summarize_lists_counts_and_invalid_problems(tmp_path: Path) -> None:
    write_tiny_dataset(tmp_path)
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "dataset.json").write_text(
        '{"schema":1,"name":"broken","title":"Broken","source_url":"https://ex","license":"CC"}',
        encoding="utf-8",
    )
    rows = summarize_datasets(tmp_path)
    by_name = {row["name"]: row for row in rows}
    tiny = by_name["tiny"]
    assert tiny["records"] == 2
    assert tiny["patients"] == 2
    assert tiny["status"] == "ok"
    assert tiny["problems"] == []
    assert "age" in tiny["columns"]
    broken_row = by_name["broken"]
    assert broken_row["status"] == "invalid"
    assert any("records.csv" in item for item in broken_row["problems"])
    assert broken_row["source_url"] == "https://ex"
    assert broken_row["license"] == "CC"


def test_http_datasets_route(tmp_path: Path, monkeypatch) -> None:
    from app.main import app

    write_tiny_dataset(tmp_path)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", tmp_path)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", tmp_path)
    client = TestClient(app)
    response = client.get("/api/evaluation/datasets")
    assert response.status_code == 200
    payload = response.json()
    assert "datasets" in payload
    names = [row["name"] for row in payload["datasets"]]
    assert "tiny" in names
    tiny = next(row for row in payload["datasets"] if row["name"] == "tiny")
    assert tiny["records"] == 2
    assert tiny["status"] == "ok"
