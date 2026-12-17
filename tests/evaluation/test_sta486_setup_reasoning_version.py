"""STA-486: a setup freezes the behavior of its own reasoning agent, not V8's.

Real wiring: the job confirm path (``put_setup``) and the CLI ``evaluate confirm`` command
both write the setup; ``compute_reasoning`` then persists ``effective_run_config.json`` from it.
Related STA-467 is untouched.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pytest

from reasoning.run_config import RUN_CONFIG_NAME
from reasoning.turn_loop import load_package_config

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO = REPO_ROOT / "data" / "datasets" / "demo"
RECORD = "077c-t243"
SIGNAL_ID = f"dataset:demo/{RECORD}"
GRAPH_SRC = REPO_ROOT / "data" / "graph_building" / "runs" / "run_20261028_175641" / "Graph.graphml"


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    import ecgpipeline.paths as paths
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    record = datasets / "demo" / "records" / RECORD
    record.mkdir(parents=True)
    for name in ("signal.npy", "label.json", "context.txt"):
        shutil.copyfile(DEMO / "records" / RECORD / name, record / name)
    shutil.copyfile(DEMO / "dataset.json", datasets / "demo" / "dataset.json")
    (datasets / "demo" / "records.csv").write_text(f"record_id\n{RECORD}\n", encoding="utf-8")
    graph_root = tmp_path / "graphs"
    (graph_root / "kb").mkdir(parents=True)
    shutil.copyfile(GRAPH_SRC, graph_root / "kb" / "Graph.graphml")
    monkeypatch.setattr(paths, "GENERATED_ROOT", tmp_path / "generated")
    monkeypatch.setattr(paths, "DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
    monkeypatch.setattr("app.config.settings.graph_root", str(graph_root), raising=False)
    saved = save_split("demo", [RECORD], [])
    return {"tmp": tmp_path, "graph_root": graph_root, "split": saved}


def _effective_config(tmp_path: Path, manifest: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Run the evaluation reasoning entry up to the point the run config is persisted."""
    import app.evaluation_service as service
    from app.evaluation_job import compute_reasoning
    from reasoning.run_config import load_effective_config

    work = tmp_path / "work"

    def persist_only(**kwargs):
        load_effective_config(
            Path(kwargs["run_dir"]),
            kwargs["agent_name"],
            kwargs["config"],
            initialize=True,
        )
        return {}

    monkeypatch.setattr(service, "_run_v5_reasoning", persist_only)
    compute_reasoning(
        kb="kb/Graph.graphml",
        signal_id=SIGNAL_ID,
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        strategy=None,
        agent_name=manifest["agents"]["reasoning"]["version"],
        setup=manifest,
        reasoning_work=str(work),
    )
    return json.loads((work / RUN_CONFIG_NAME).read_text(encoding="utf-8"))


def _assert_v9_pools(effective: dict) -> None:
    v9 = load_package_config("V9")
    assert v9["worker_pool"] == {"start_width": 16, "max_width": 32}
    assert load_package_config("V8")["worker_pool"] == {"start_width": 4, "max_width": 16}
    assert effective["worker_pool"] == v9["worker_pool"]
    assert effective["worker_pool"] != {"start_width": 4, "max_width": 16}
    assert effective["qualifier_judge"]["max_in_flight"] == v9["qualifier_judge"]["max_in_flight"] == 32


def test_job_confirm_path_freezes_v9_pools(world: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup

    manifest = put_setup(
        {
            "patient_values": {"version": "V2", "model": "fake-map"},
            "reasoning": {"version": "V9", "model": "fake-reason"},
            "judge": {"version": "v1", "model": "fake-judge"},
        },
        kb="kb/Graph.graphml",
        graph_root=world["graph_root"],
        delineator="NeurokitDwt",
        reasoning=True,
        preclose_enabled=False,
        dataset_namespace="demo",
        cohort_record_ids=[SIGNAL_ID],
        split_id=world["split"]["version"],
        signal_root=world["tmp"] / "signals",
        uploaded_root=world["tmp"] / "uploaded",
    )
    assert manifest["captured_config"]["worker_pool"] == {"start_width": 16, "max_width": 32}
    _assert_v9_pools(_effective_config(world["tmp"], manifest, monkeypatch))


def test_cli_evaluate_confirm_freezes_v9_pools(
    world: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from ecgpipeline.cli_eval import cmd_evaluate_confirm
    from evaluation.splits import load_split  # noqa: F401

    split = world["split"]
    monkeypatch.setattr("app.config.settings.signal_root", str(world["tmp"] / "signals"), raising=False)
    args = argparse.Namespace(
        kb="kb/Graph.graphml",
        delineator="NeurokitDwt",
        reasoning=True,
        preclose="off",
        dataset="demo",
        record=[SIGNAL_ID],
        patient_version="V2",
        patient_model="fake-map",
        reasoning_version="V9",
        reasoning_model="fake-reason",
        judge_model="fake-judge",
        profile="standard",
        split_id=split["version"],
        split_fingerprint="",
        json=True,
    )
    from app.evaluation_job import get_setup

    monkeypatch.setattr(
        "app.evaluation_job.kb_info_for",
        _kb_info(world["graph_root"]),
    )
    assert cmd_evaluate_confirm(args) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["agents"]["reasoning"]["version"] == "V9"
    assert manifest["captured_config"]["worker_pool"] == {"start_width": 16, "max_width": 32}
    _assert_v9_pools(_effective_config(world["tmp"], manifest, monkeypatch))
    assert get_setup is not None


def _kb_info(graph_root: Path):
    from app import evaluation_job as job

    real = job.kb_info_for

    def wrapped(kb, root=None):
        return real(kb, root if root is not None else graph_root)

    return wrapped
