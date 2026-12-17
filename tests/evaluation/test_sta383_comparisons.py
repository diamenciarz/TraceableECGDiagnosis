"""STA-383: es2 comparisons are listed and shown by a relative name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _summary(folder: Path, *, schema: str | None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "kb": "demo/Graph.graphml",
        "tests": [{"signal_id": "dataset:tiny/r1"}],
        "metadata": {},
    }
    if schema is not None:
        payload["schema_version"] = schema
    (folder / "evaluation.json").write_text(json.dumps(payload), encoding="utf-8")


def test_compare_kb_is_found_by_http_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ecgpipeline import paths

    stand_in = tmp_path / "stand_in_real_generated"
    decoy = stand_in / "evaluation_setups" / "runs" / "decoy"
    decoy.mkdir(parents=True)
    (decoy / "evaluation.json").write_text(
        json.dumps(
            {
                "schema_version": "es2",
                "kb": "demo/Graph.graphml",
                "tests": [{"signal_id": "dataset:tiny/decoy"}],
            }
        ),
        encoding="utf-8",
    )
    generated = tmp_path / "generated"
    (generated / "evaluation_setups" / "runs").mkdir(parents=True)
    eval_root = tmp_path / "evaluation"
    monkeypatch.setattr(paths, "EVAL_DATA", eval_root)
    monkeypatch.setattr(paths, "GENERATED_ROOT", stand_in)
    monkeypatch.setattr(paths, "GENERATED_ROOT", generated)
    _run_compare_kb_isolation(eval_root, capsys)


def _run_compare_kb_isolation(eval_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from fastapi.testclient import TestClient

    from app.main import app
    from ecgpipeline.cli import main

    _summary(eval_root / "left", schema="es2")
    _summary(eval_root / "right", schema="es2")
    _summary(eval_root / "comparisons" / "old", schema=None)

    client = TestClient(app)
    created = client.post(
        "/api/evaluation/compare-kb",
        json={"left": "left", "right": "right", "out_dir": "cmp1"},
    )
    assert created.status_code == 200
    assert created.json()["schema_version"] == "es2"
    assert created.json()["kind"] == "comparison"
    assert (eval_root / "comparisons" / "cmp1" / "evaluation.json").is_file()

    listed = client.get("/api/evaluation/runs", params={"kb": "demo/Graph.graphml"})
    assert listed.status_code == 200
    folders = [row["folder"] for row in listed.json()["evaluations"]]
    assert folders == ["comparisons/cmp1"]
    assert client.get("/api/evaluation/runs/show", params={"folder": "comparisons/old"}).status_code == 404
    assert client.get("/api/evaluation/runs/show", params={"folder": "old"}).status_code == 404

    for name in ("comparisons/cmp1", "cmp1"):
        shown = client.get("/api/evaluation/runs/show", params={"folder": name})
        assert shown.status_code == 200, name
        body = shown.json()
        assert body["schema_version"] == "es2"
        assert body["kind"] == "comparison"
        assert body["folder"] == "comparisons/cmp1"

    assert main(["evaluate", "list", "--json"]) == 0
    cli_list = json.loads(capsys.readouterr().out)
    assert [row["folder"] for row in cli_list["evaluations"]] == ["comparisons/cmp1"]
    assert main(["evaluate", "show", "comparisons/cmp1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "comparison"
    assert main(["evaluate", "show", "cmp1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["folder"] == "comparisons/cmp1"
