"""STA-383: record context and one published test are readable over HTTP."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.evaluation_service import test_dir_name as folder_for_signal
from tests.evaluation.test_datasets import write_tiny_dataset


def test_context_and_test_payload_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app

    datasets = tmp_path / "datasets"
    write_tiny_dataset(datasets)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    eval_root = tmp_path / "evaluation"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    signal_id = "dataset:tiny/rec-a"
    test_dir = eval_root / "run1" / "tests" / folder_for_signal(signal_id)
    test_dir.mkdir(parents=True)
    (eval_root / "run1" / "evaluation.json").write_text(
        json.dumps({"schema_version": "es2", "tests": [{"signal_id": signal_id}]}),
        encoding="utf-8",
    )
    (test_dir / "free.json").write_text(json.dumps({"verdict": "pass"}), encoding="utf-8")
    (test_dir / "expected.json").write_text(
        json.dumps({"diagnoses": ["STEMI"]}),
        encoding="utf-8",
    )

    client = TestClient(app)
    ctx = client.get(
        "/api/evaluation/records/context",
        params={"signal_id": "dataset:tiny/rec-b"},
    )
    assert ctx.status_code == 200
    body = ctx.json()
    assert "age" not in body["metadata"]
    assert body["metadata"]["sex"] == {"known": True, "value": "F"}
    assert "sex: F" in body["context_text"]

    opened = client.get(
        "/api/evaluation/runs/test",
        params={"folder": "run1", "signal_id": signal_id},
    )
    assert opened.status_code == 200
    payload = opened.json()
    assert payload["free"]["verdict"] == "pass"
    assert payload["expected"]["diagnoses"] == ["STEMI"]
    assert "sex: M" in payload["context_text"]
    assert payload["metadata"]["age"]["known"] is True
