"""STA-383: a stored non-es2 setup cannot run, and the old surfaces are gone."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.evaluation_job import list_cells, list_public_evaluations, plan_request, put_setup, show_public_evaluation, start_job
from app.models import UiPreferencesUpdate
from app.ui_preferences import save_ui_preferences

REPO = Path(__file__).resolve().parents[2]
_GONE = re.compile(
    r"run_planned_job|plan_cells|step_keys|_legacy_cell_keys|accept_setup|setup_id_for|"
    r"is_legacy_setup|evaluation_store|rerun_reasoning|list_evaluations\b|show_evaluation\b|"
    r"plan_run\b|maybe_evaluate_after_build|/api/evaluation/rerun"
)


def _graph(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "graphs"
    run = root / "demo"
    run.mkdir(parents=True)
    (run / "Graph.graphml").write_text(
        '<?xml version="1.0"?><graphml xmlns="http://graphml.graphdrawing.org/xmlns">'
        '<graph edgedefault="directed"><node id="STEMI"/></graph></graphml>\n',
        encoding="utf-8",
    )
    return root, "demo/Graph.graphml"


def _store_old_setup(kb_hash: str, prefs: Path) -> None:
    save_ui_preferences(
        {
            "evaluation_setup": {
                kb_hash: {
                    "setup_id": "old-setup",
                    "schema_version": "su1",
                    "kb_hash": kb_hash,
                    "agents": {},
                }
            }
        },
        prefs,
    )


def test_legacy_names_are_gone_from_src_scripts_and_docs() -> None:
    roots = [REPO / "src", REPO / "scripts", REPO / "docs"]
    hits: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or "egg-info" in path.parts or path.suffix not in {".py", ".md", ".ts", ".tsx"}:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if _GONE.search(line):
                    hits.append(f"{path.relative_to(REPO)}:{number}:{line.strip()}")
    assert hits == []


def test_non_es2_setup_is_refused_before_a_model_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.cache_resolve import kb_hash_for

    graph, kb = _graph(tmp_path)
    prefs = tmp_path / "ui_preferences.json"
    monkeypatch.setattr("app.ui_preferences.PREFERENCES_PATH", prefs)
    ident = kb_hash_for(kb, graph)
    _store_old_setup(ident, prefs)
    calls = {"n": 0}

    def boom(*_args, **_kwargs):
        calls["n"] += 1
        raise AssertionError("model call")

    monkeypatch.setattr("app.evaluation_job.compute_rules", boom)
    monkeypatch.setattr("app.evaluation_job.compute_reasoning", boom)
    monkeypatch.setattr("app.evaluation_job._start_experiment_job", boom)
    cells = [{"signal_id": "dataset:tiny/r1", "step": "rules"}]
    for call in (
        lambda: start_job(cells, setup_id=None, delineator=None, cost_limit_usd=None, splits=None, kb=kb, graph_root=graph, signal_root=tmp_path, uploaded_root=tmp_path),
        lambda: list_cells(kb=kb, graph_root=graph),
        lambda: plan_request(cells, kb=kb, graph_root=graph),
    ):
        with pytest.raises(HTTPException) as caught:
            call()
        assert caught.value.status_code == 409
        assert caught.value.detail == "confirm an experiment first"
    assert calls["n"] == 0
    assert not (tmp_path / "evaluation").exists()


def test_setup_without_delineator_and_cohort_stores_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graph, kb = _graph(tmp_path)
    prefs = tmp_path / "ui_preferences.json"
    monkeypatch.setattr("app.ui_preferences.PREFERENCES_PATH", prefs)
    before = prefs.read_text(encoding="utf-8") if prefs.is_file() else ""
    with pytest.raises(HTTPException) as caught:
        put_setup({}, kb=kb, graph_root=graph, delineator=None, cohort_record_ids=None)
    assert caught.value.status_code == 400
    assert caught.value.detail == "delineator and cohort are required"
    after = prefs.read_text(encoding="utf-8") if prefs.is_file() else ""
    assert after == before
    assert "evaluation_setup" not in after


def test_old_evaluation_folder_is_not_listed_and_stays_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    generated = tmp_path / "generated"
    generated.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    old = tmp_path / "data" / "evaluation" / "run-1"
    old.mkdir(parents=True)
    (old / "evaluation.json").write_text(
        json.dumps({"kb": "demo/Graph.graphml", "tests": [{"signal_id": "dataset:tiny/r1"}], "text": "kept"}) + "\n",
        encoding="utf-8",
    )
    listed = list_public_evaluations()
    assert listed["evaluations"] == []
    assert (old / "evaluation.json").is_file()
    from ecgpipeline.portable_paths import OutsideFolderPath

    with pytest.raises(OutsideFolderPath, match="Evaluation folder is outside the allowed folders."):
        show_public_evaluation(str(old))
    assert (old / "evaluation.json").is_file()


def test_rerun_route_is_gone() -> None:
    from app.main import app

    response = TestClient(app).post("/api/evaluation/rerun", json={"folder": "x", "test_id": "y"})
    assert response.status_code == 404


def test_evaluate_after_build_preference_is_gone() -> None:
    assert "evaluate_after_build" not in UiPreferencesUpdate.model_fields
    builder = (REPO / "src" / "app" / "builder_service.py").read_text(encoding="utf-8")
    assert "maybe_evaluate_after_build" not in builder
    viewer = REPO / "apps" / "viewer" / "src"
    hits = [
        str(path.relative_to(REPO))
        for path in viewer.rglob("*")
        if path.is_file() and path.suffix in {".ts", ".tsx"} and "EvaluateAfterBuild" in path.read_text(encoding="utf-8")
    ]
    assert hits == []
