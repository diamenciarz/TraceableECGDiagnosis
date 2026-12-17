"""STA-425: an evaluation reasoning run opens read-only in the app's reasoning window.

Real wiring: a real ``run_record`` attempt, the real ``compute_reasoning`` /
``_run_v5_reasoning`` seed and origin stamp, the real ``_publish_public_run``,
and the real routes through ``TestClient(app)``. Only the paid reasoning driver
(``_execute_run``) is stubbed.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from app.main import app

from tests.evaluation import test_sta385_identity_followups as gt
from tests.evaluation.test_sta429_confine import FilesystemSpy

READ_ROUTES = (
    "/api/reasoning/history",
    "/api/reasoning/turn-context",
    "/api/reasoning/memory",
    "/api/reasoning/coverage",
    "/api/reasoning/decision-changes",
    "/api/reasoning/case",
    "/api/reasoning/report",
    "/api/reasoning/workers",
)


def _tree(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _finish_run(run_dir: Path, *, agent_name: str, **_kwargs: Any) -> None:
    from graph_building.continuation import write_continuation

    write_continuation(run_dir, status="completed", agent_name=agent_name)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from reasoning.seed import WindowInputs

    generated = tmp_path / "generated"
    setups = generated / "evaluation_setups"
    runs = tmp_path / "reasoning_runs"
    for folder in (setups, runs):
        folder.mkdir(parents=True)
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    monkeypatch.setattr("app.evaluation_service.evaluation_root", lambda: generated / "evaluation")
    monkeypatch.setattr("app.inspector_service.reasoning_runs_root", lambda: runs)
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.evaluation_job.record_context", lambda _signal_id: {"metadata": {}, "context_text": None})
    monkeypatch.setattr("app.reasoning_service._execute_run", _finish_run)
    monkeypatch.setattr("app.reasoning_service._stamp_run_kb_hash", lambda *_a, **_k: None)
    graph = nx.DiGraph()
    graph.add_node("Dx", type="Diagnosis")
    monkeypatch.setattr(
        "reasoning.seed.load_window_inputs",
        lambda **_k: WindowInputs(
            graph=graph, beats=[], documents=[], signal_id=gt._GT_RECORD, graph_path="g/Graph.graphml",
            graph_file=tmp_path / "Graph.graphml", slot_range="all",
        ),
    )
    manifest = gt._confirm_gt_fixture(setups)
    return SimpleNamespace(tmp=tmp_path, setups=setups, runs=runs, manifest=manifest, http=TestClient(app))


def _provider(world, calls: list[str]):
    from app.evaluation_job import compute_reasoning

    def produce(**kwargs: Any) -> dict[str, Any]:
        calls.append(str(kwargs["reasoning_work"]))
        return compute_reasoning(
            kb="g/Graph.graphml",
            signal_id=gt._GT_RECORD,
            graph_root=world.tmp / "graphs",
            signal_root=world.tmp / "signals",
            uploaded_root=world.tmp / "uploaded",
            strategy=None,
            agent_name="V10",
            **kwargs,
        )

    return produce


def _run(world, produce_reasoning, *, steps=("delineation", "mapping", "rules", "reasoning")) -> dict:
    from app.experiment_run import run_record

    return run_record(
        world.setups,
        world.manifest,
        dataset_namespace="fixture",
        record_id=gt._GT_RECORD,
        actual_kb_hash="kb-gt-fixture",
        waveform_digest="wave-gt-fixture",
        fs=500,
        lead_order=["II"],
        produce_delineation=lambda **_k: gt._gt_output(gt._GT_STAMP),
        produce_mapping=gt._mapping,
        produce_rules=gt._rules,
        produce_reasoning=produce_reasoning,
        produce_judge=gt._judge,
        scripts_hash="scripts-gt-fixture",
        requested_stages=list(steps),
        labels_digest="lb1:test",
    )


def _publish(world, outcome: dict, job: str) -> Path:
    from app.evaluation_job import _public_attempt_row, _publish_public_run
    from evaluation.attempt_store import record_dir

    attempt = record_dir(
        world.setups, str(world.manifest["setup_digest"]), dataset_namespace="fixture", record_id=gt._GT_RECORD,
    ) / "attempts" / str(outcome["attempt_id"])
    row = _public_attempt_row(gt._GT_RECORD, outcome, order=0, folder=str(attempt), manifest=world.manifest)
    run_dir = world.setups / "runs" / job
    _publish_public_run(
        [row], world.manifest, kb="g/Graph.graphml", kb_hash="kb-gt-fixture", run_dir=run_dir,
        graph_root=world.tmp / "graphs",
    )
    return run_dir


def _test_payload(world, run_dir: Path) -> dict:
    shown = world.http.get(
        "/api/evaluation/runs/test", params={"folder": str(run_dir), "signal_id": gt._GT_RECORD},
    )
    assert shown.status_code == 200, shown.text
    return shown.json()


@pytest.fixture
def published(world):
    calls: list[str] = []
    outcome = _run(world, _provider(world, calls))
    run_dir = _publish(world, outcome, "job-1")
    payload = _test_payload(world, run_dir)
    work = Path(outcome["result"]["stages"]["reasoning"]["output"]["id"])
    return SimpleNamespace(outcome=outcome, run_dir=run_dir, payload=payload, work=work, calls=calls)


def test_payload_carries_the_inspector_id_and_no_snapshot_path(world, published) -> None:
    run_id = published.payload["reasoning_run_id"]
    relative = published.work.resolve().relative_to(world.setups.resolve()).as_posix()
    assert run_id == f"evaluation:{relative}"
    assert run_id.startswith("evaluation:by-digest/")
    assert run_id.endswith("/work/reasoning")
    assert "snapshot_path" not in published.payload
    stored = json.loads((published.run_dir / "tests" / "dataset_fixture__gt1" / "report.json").read_text("utf-8"))
    assert stored["run_id"] == run_id


def test_every_read_endpoint_serves_the_evaluation_run(world, published) -> None:
    run_id = published.payload["reasoning_run_id"]
    for route in READ_ROUTES:
        shown = world.http.get(route, params={"path": run_id})
        assert shown.status_code == 200, (route, shown.text)
    status = world.http.get(f"/api/reasoning/runs/{run_id}")
    assert status.status_code == 200, status.text
    assert status.json()["origin"] == "evaluation"
    assert status.json()["status"] == "completed"
    assert status.json()["agent"] == "V10"
    report = world.http.get("/api/reasoning/report", params={"path": run_id})
    assert report.json()["origin"] == "evaluation"
    case = world.http.get("/api/reasoning/case", params={"path": run_id}).json()
    assert [row["id"] for row in case["candidates"]] == ["Dx"]


def test_agent_docs_resolve_the_evaluation_run(world, published) -> None:
    from app.reasoning_service import viewable_run_dir

    assert viewable_run_dir(published.payload["reasoning_run_id"]) == published.work.resolve()


def test_continue_and_stop_refuse_an_evaluation_id_and_change_nothing(world, published) -> None:
    run_id = published.payload["reasoning_run_id"]
    before = _tree(world.setups)
    for action in ("continue", "stop"):
        shown = world.http.post(f"/api/reasoning/runs/{run_id}/{action}", json={})
        assert shown.status_code == 400, (action, shown.text)
    assert _tree(world.setups) == before


def _plant(world, name: str, scope: dict | None) -> str:
    folder = world.setups / "planted" / name
    folder.mkdir(parents=True)
    (folder / "note.txt").write_text("x", encoding="utf-8")
    if scope is not None:
        (folder / "run_scope.json").write_text(json.dumps(scope), encoding="utf-8")
    return f"evaluation:planted/{name}"


def test_a_folder_without_an_evaluation_origin_is_unknown(world, published) -> None:
    ids = [_plant(world, "app", {"origin": "app"}), _plant(world, "bare", None), _plant(world, "mapping", {})]
    for run_id in ids:
        for route in READ_ROUTES:
            assert world.http.get(route, params={"path": run_id}).status_code == 404, (route, run_id)
        assert world.http.get(f"/api/reasoning/runs/{run_id}").status_code == 404
        assert world.http.get(f"/api/reasoning/runs/{run_id}/agent").status_code == 404


def test_unsafe_evaluation_ids_are_refused_before_any_filesystem_call(world, monkeypatch) -> None:
    token = "zzsta425token"
    spy = FilesystemSpy(monkeypatch, token)
    for unsafe in (f"evaluation:..\\{token}", f"evaluation:C:/{token}", f"evaluation://srv/share/{token}", f"evaluation:{token}."):
        for route in READ_ROUTES:
            assert world.http.get(route, params={"path": unsafe}).status_code == 400, (route, unsafe)
        assert world.http.get(f"/api/reasoning/runs/{unsafe}").status_code == 400, unsafe
    spy.assert_clean()


def test_a_symlink_leaving_the_evaluation_root_is_refused_on_every_read_route(world) -> None:
    outside = world.tmp / "outside_root" / "lookalike"
    outside.mkdir(parents=True)
    (outside / "run_scope.json").write_text(json.dumps({"origin": "evaluation"}), encoding="utf-8")
    link = world.setups / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks cannot be created here")
    run_id = "evaluation:escape"
    for route in READ_ROUTES:
        assert world.http.get(route, params={"path": run_id}).status_code == 400, route
    assert world.http.get(f"/api/reasoning/runs/{run_id}").status_code == 400


def test_reading_an_evaluation_run_changes_nothing_and_creates_no_app_state(world, published) -> None:
    run_id = published.payload["reasoning_run_id"]
    before = _tree(world.setups)
    cache_before = _tree(world.tmp)
    for route in READ_ROUTES:
        assert world.http.get(route, params={"path": run_id}).status_code == 200, route
    assert world.http.get(f"/api/reasoning/runs/{run_id}").status_code == 200
    assert _tree(world.setups) == before
    assert _tree(world.tmp) == cache_before
    assert list(world.runs.iterdir()) == []


def test_evaluation_runs_never_appear_as_app_runs(world, published) -> None:
    from app.reasoning_service import latest_reasoning_run, list_reasoning_runs

    assert list_reasoning_runs() == {"runs": []}
    assert latest_reasoning_run(graph_path="g/Graph.graphml", recording_id=gt._GT_RECORD) is None


def test_a_stage_cache_hit_points_at_the_producing_attempt(world, published) -> None:
    calls: list[str] = []
    second = _run(world, _provider(world, calls))
    assert calls == []
    assert second["attempt_id"] != published.outcome["attempt_id"]
    run_dir = _publish(world, second, "job-2")
    assert _test_payload(world, run_dir)["reasoning_run_id"] == published.payload["reasoning_run_id"]
    assert world.http.get("/api/reasoning/report", params={"path": published.payload["reasoning_run_id"]}).status_code == 200


def test_pruned_rules_only_and_old_runs_have_no_run_id(world, published) -> None:
    import shutil

    shutil.rmtree(published.work)
    pruned = _publish(world, published.outcome, "job-pruned")
    assert _test_payload(world, pruned)["reasoning_run_id"] is None

    rules_only = _run(world, None, steps=("delineation", "mapping", "rules"))
    rules_dir = _publish(world, rules_only, "job-rules")
    assert _test_payload(world, rules_dir)["reasoning_run_id"] is None

    old = world.setups / "runs" / "job-old"
    shutil.copytree(published.run_dir, old)
    report_file = old / "tests" / "dataset_fixture__gt1" / "report.json"
    report_file.write_text(json.dumps({"report": "old"}), encoding="utf-8")
    assert _test_payload(world, old)["reasoning_run_id"] is None


def test_the_snapshot_concept_is_gone() -> None:
    root = Path(__file__).resolve().parents[2]
    names = ("evaluation_snapshot_dir", "snapshot_path", "_resolve_run_dir")
    for folder in ("src", "tests", "apps/viewer/src", "apps/viewer/tests"):
        for path in (root / folder).rglob("*"):
            if path.suffix not in {".py", ".ts", ".tsx"} or path == Path(__file__) or "node_modules" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for name in names:
                assert name not in text, (name, path)
