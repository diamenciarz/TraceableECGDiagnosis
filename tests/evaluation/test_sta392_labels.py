"""STA-392: a diagnosis edit is re-scored on read, in the matrix and in every view of a run.

Real wiring: ``_list_es2_cells``, the app's routes through the test client, the
``evaluate`` commands and ``rescored_run``. The delineator and the model are stubs
that count their calls: a re-score is $0 and delineates nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.evaluation.test_sta375_f_review import (
    LEADS,
    SIGNAL,
    _confirm,
    _label,
    _mapper,
    _NamedAlgo,
    _record,
    _run,
)
from tests.evaluation.test_sta375_foundation import _isolate

KB = "demo.graphml"
NEW_LABELS: list[dict] = []
OLD_LABELS = [{"id": "dx", "label": "N"}]


@pytest.fixture(autouse=True)
def _fresh_state():
    from app.evaluation_status import reset_state
    from symptom_detection.delineation_cache import CACHE, _SIGNAL_FOR_KEY

    CACHE.clear()
    _SIGNAL_FOR_KEY.clear()
    reset_state()
    yield
    reset_state()
    CACHE.clear()
    _SIGNAL_FOR_KEY.clear()


class Env:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from app.config import settings

        self.tmp_path = tmp_path
        self.datasets = tmp_path / "datasets"
        _isolate(monkeypatch, tmp_path, self.datasets)
        self.record = _record(self.datasets, diagnoses=OLD_LABELS)
        self.manifest = _confirm(tmp_path, self.datasets)
        self.graph = tmp_path / "graphs" / KB
        monkeypatch.setattr(settings, "graph_root", tmp_path / "graphs")
        self.algo = _NamedAlgo()
        self.chats = 0
        monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (self.algo, name))

        def chat(*_a, **_k):
            self.chats += 1
            return _mapper()

        monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
        monkeypatch.setattr(
            "app.routes.evaluation.active_kb_info",
            lambda: {"kb": KB, "kb_hash": self.manifest["kb_hash"]},
        )
        evaluations = tmp_path / "evaluations"
        monkeypatch.setattr(
            "app.evaluation_service.evaluation_root",
            lambda root=None: Path(root) if root is not None else evaluations,
        )
        self.evaluations = evaluations
        from app.main import app

        self.client = TestClient(app)

    def run(self) -> dict:
        outcome = _run(self.tmp_path, self.manifest, [{"signal_id": SIGNAL, "step": "rules"}])
        assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
        return outcome

    def edit(self, diagnoses: list[dict]) -> None:
        (self.record / "label.json").write_text(_label(500, LEADS, diagnoses), encoding="utf-8")

    def cells(self) -> dict:
        from app.evaluation_job import list_cells

        return list_cells(kb=KB, graph_root=self.tmp_path / "graphs")

    def cells_at_run_hash(self) -> dict:
        """Cells with the KB hash the run used, whatever the graph file holds now."""
        from app.evaluation_job import _list_es2_cells

        return _list_es2_cells(
            self.manifest, KB, self.manifest["kb_hash"], graph_root=self.tmp_path / "graphs"
        )

    def views(self, folder: str) -> dict:
        """The run through every endpoint the design names: HTTP and CLI."""
        from ecgpipeline.cli_eval import cmd_evaluate_list, cmd_evaluate_show

        listed = self.client.get("/api/evaluation/runs", params={"kb": KB}).json()
        run_row = next(item for item in listed["evaluations"] if item["folder"] == folder)
        shown = self.client.get("/api/evaluation/runs/show", params={"folder": folder}).json()
        test = self.client.get(
            "/api/evaluation/runs/test", params={"folder": folder, "signal_id": SIGNAL}
        ).json()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cmd_evaluate_list(argparse.Namespace(kb=KB, json=True)) == 0
        cli_list = next(
            item for item in json.loads(out.getvalue())["evaluations"] if item["folder"] == folder
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cmd_evaluate_show(argparse.Namespace(folder=folder, json=True)) == 0
        cli_show = json.loads(out.getvalue())
        return {
            "runs": run_row,
            "show": shown,
            "test": test,
            "cli_list": cli_list,
            "cli_show": cli_show,
        }


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    return Env(tmp_path, monkeypatch)


def _rows(view: dict) -> list:
    return [(row["signal_id"], row["free"], row["reasoning"]) for row in view["tests"]]


def _stable_totals(totals: dict) -> dict:
    """Totals without the fields that describe the spend of one publish."""
    return {
        key: value
        for key, value in totals.items()
        if key not in {"spent_usd", "avg_usd_per_fresh_test", "reused_note"}
    }


# --- the matrix ---------------------------------------------------------------


def test_a_diagnosis_edit_is_rescored_with_no_model_call(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import _label_path, score_from_label_file
    from app.evaluation_status import RESCORED_NOTE
    from app.experiment_run import _load_shared_stage
    from ecgpipeline.paths import GENERATED_ROOT

    outcome = env.run()
    assert outcome["tests"][0]["free"]["verdict"] == "fail"
    calls, chats = env.algo.calls, env.chats
    before = env.cells()["status"][SIGNAL]
    assert before["scores"] == "done" and before["rules"] == "done"
    env.edit(NEW_LABELS)
    listed = env.cells()
    row = listed["status"][SIGNAL]
    assert row["scores"] == "done"
    assert row["rules"] == "done" and row["delineation"] == "done"
    assert listed["notes"][SIGNAL]["scores"] == RESCORED_NOTE
    assert (env.algo.calls, env.chats) == (calls, chats)

    # The saved score is a fresh score of the stored outputs against the labels on disk.
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir

    folder = record_dir(
        GENERATED_ROOT / "evaluation_setups", env.manifest["setup_digest"],
        dataset_namespace="synth", record_id=SIGNAL,
    )
    selected = read_json(folder / "index.json")["selected_attempt"]
    stages = read_json(folder / "attempts" / selected / "result.json")["result"]["stages"]
    fresh = score_from_label_file(
        _label_path(SIGNAL, env.tmp_path / "signals", env.tmp_path / "uploaded"),
        stages["rules"]["output"],
        graph_path=KB,
        graph_root=env.tmp_path / "graphs",
    )
    assert fresh["free"]["verdict"] == "pass"
    from app.evaluation_job import _label_fingerprint
    from evaluation.setup import score_dependencies, stage_key

    fingerprint = _label_fingerprint(SIGNAL, env.tmp_path / "signals", env.tmp_path / "uploaded")
    key = stage_key(score_dependencies(
        prediction_digests={"rules": stages["rules"]["digest"]},
        label_fingerprint=fingerprint,
        label_map_digest=str(env.manifest.get("label_map_digest") or ""),
        cohort_fingerprint=str(env.manifest["split_fingerprint"]),
        split_fingerprint=str(env.manifest["split_fingerprint"]),
    ))
    saved = _load_shared_stage(GENERATED_ROOT / "evaluation_setups", key)
    assert saved is not None
    assert saved["output"]["free"] == fresh["free"]
    assert saved["output"]["label_fingerprint"] == fingerprint

    # A second look reads the saved score: nothing is scored again.
    import app.evaluation_job as job

    def refuse(*_a, **_k):
        raise AssertionError("the saved score was scored again")

    monkeypatch.setattr(job, "score_from_label_file", refuse)
    again = env.cells()
    assert again["status"][SIGNAL]["scores"] == "done"
    assert again["notes"][SIGNAL]["scores"] == RESCORED_NOTE
    assert (env.algo.calls, env.chats) == (calls, chats)


def test_the_rescored_cell_is_the_score_a_job_publishes(env: Env) -> None:
    env.run()
    env.edit(NEW_LABELS)
    assert env.cells()["status"][SIGNAL]["scores"] == "done"
    published = env.run()
    assert published["tests"][0]["free"]["verdict"] == "pass"
    assert env.algo.calls == 1


def test_a_missing_graph_makes_the_scores_cell_unavailable(env: Env) -> None:
    from app.evaluation_status import KB_CHANGED

    env.run()
    env.edit(NEW_LABELS)
    env.graph.unlink()
    listed = env.cells_at_run_hash()
    row = listed["status"][SIGNAL]
    assert row["scores"] == "unavailable"
    assert row["rules"] == "done"
    assert listed["notes"][SIGNAL]["scores"] == KB_CHANGED


def test_a_changed_graph_makes_the_scores_cell_unavailable(env: Env) -> None:
    import networkx as nx

    from app.evaluation_status import KB_CHANGED

    env.run()
    env.edit(NEW_LABELS)
    graph = nx.read_graphml(env.graph)
    graph.add_node("extra", type="Patient", datatype="number", Name="Extra")
    nx.write_graphml(graph, env.graph)
    listed = env.cells_at_run_hash()
    assert listed["status"][SIGNAL]["scores"] == "unavailable"
    assert listed["notes"][SIGNAL]["scores"] == KB_CHANGED


def test_an_unchanged_label_is_not_rescored(env: Env) -> None:
    from ecgpipeline.paths import GENERATED_ROOT

    env.run()
    stages = GENERATED_ROOT / "evaluation_setups" / "stages"
    files = sorted(stages.rglob("*.json"))
    listed = env.cells()
    assert listed["status"][SIGNAL]["scores"] == "done"
    assert SIGNAL not in listed["notes"]
    assert sorted(stages.rglob("*.json")) == files


# --- published runs -----------------------------------------------------------


def test_every_view_of_a_run_shows_the_rescored_rows_and_totals(env: Env) -> None:
    env.run()
    outcome = env.run()
    stored_totals = dict(outcome["totals"])
    assert stored_totals["free_fail"] == 1
    env.edit(NEW_LABELS)
    folder = outcome["folder"]
    views = env.views(folder)
    for name in ("runs", "show", "cli_list", "cli_show"):
        assert views[name]["tests"][0]["free"]["verdict"] == "pass", name
        assert views[name]["totals"]["free_pass"] == 1 and views[name]["totals"]["free_fail"] == 0, name
        assert views[name]["tests"][0]["score_note"] == "re-scored against current labels", name
    assert views["test"]["free"]["verdict"] == "pass"
    rows = _rows(views["show"])
    for name in ("runs", "cli_list", "cli_show"):
        assert _rows(views[name]) == rows
        assert views[name]["totals"] == views["show"]["totals"]

    # Equal to a re-publish with the current labels.
    republished = env.run()
    assert republished["folder"] != folder
    assert _rows(republished) == [(r[0], r[1], r[2]) for r in rows]
    assert _stable_totals(republished["totals"]) == _stable_totals(views["show"]["totals"])
    assert env.algo.calls == 1 and env.chats == 1


def test_rows_gain_the_label_fingerprint_when_published(env: Env) -> None:
    from app.evaluation_job import _label_fingerprint

    outcome = env.run()
    stored = json.loads((Path(outcome["folder"]) / "evaluation.json").read_text(encoding="utf-8"))
    assert stored["tests"][0]["label_fingerprint"] == _label_fingerprint(
        SIGNAL, env.tmp_path / "signals", env.tmp_path / "uploaded"
    )


def test_a_row_without_a_fingerprint_is_rescored(env: Env) -> None:
    outcome = env.run()
    path = Path(outcome["folder"]) / "evaluation.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["tests"][0].pop("label_fingerprint")
    path.write_text(json.dumps(stored), encoding="utf-8")
    shown = env.client.get("/api/evaluation/runs/show", params={"folder": outcome["folder"]}).json()
    assert shown["tests"][0]["score_note"] == "re-scored against current labels"
    assert shown["tests"][0]["free"]["verdict"] == "fail"


def test_unchanged_labels_show_the_stored_run_untouched(env: Env) -> None:
    outcome = env.run()
    shown = env.client.get("/api/evaluation/runs/show", params={"folder": outcome["folder"]}).json()
    assert "score_note" not in shown["tests"][0]
    assert shown["totals"] == outcome["totals"]


def test_rescore_is_memoised_per_run_and_labels(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.evaluation_status as status

    outcome = env.run()
    env.edit(NEW_LABELS)
    calls = []
    real = status.rescore_attempt

    def counting(**kwargs):
        calls.append(kwargs["record_id"])
        return real(**kwargs)

    monkeypatch.setattr(status, "rescore_attempt", counting)
    for _ in range(3):
        env.client.get("/api/evaluation/runs/show", params={"folder": outcome["folder"]})
    assert calls == [SIGNAL]
    env.edit(OLD_LABELS)
    env.client.get("/api/evaluation/runs/show", params={"folder": outcome["folder"]})
    assert calls == [SIGNAL]
    env.edit([{"id": "dx", "label": "Other"}])
    env.client.get("/api/evaluation/runs/show", params={"folder": outcome["folder"]})
    assert calls == [SIGNAL, SIGNAL]


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_a_run_whose_graph_is_gone_is_unavailable_everywhere(env: Env, damage: str) -> None:
    import networkx as nx

    from app.evaluation_status import KB_CHANGED

    outcome = env.run()
    folder = outcome["folder"]
    env.edit(NEW_LABELS)
    if damage == "missing":
        env.graph.unlink()
    else:
        graph = nx.read_graphml(env.graph)
        graph.add_node("extra", type="Patient", datatype="number", Name="Extra")
        nx.write_graphml(graph, env.graph)
    views = env.views(folder)
    for name in ("runs", "show", "cli_list", "cli_show"):
        row = views[name]["tests"][0]
        assert row["free"]["unavailable"] == KB_CHANGED, name
        assert row["free"]["verdict"] is None and row["rescored"] == "unavailable", name
        totals = views[name]["totals"]
        assert totals["unavailable"] == KB_CHANGED, name
        assert "free_pass" not in totals and "free_fail" not in totals, name
        assert totals != outcome["totals"], name
    assert views["test"]["free"]["unavailable"] == KB_CHANGED
    assert views["test"]["free"]["verdict"] is None


def test_an_unavailable_run_is_not_compared(env: Env) -> None:
    outcome = env.run()
    env.edit(NEW_LABELS)
    env.graph.unlink()
    from app.evaluation_job import compare_kb_public

    with pytest.raises(ValueError, match="unavailable: KB changed since the run"):
        compare_kb_public(outcome["folder"], outcome["folder"], "never-written")
    assert not (env.evaluations / "comparisons" / "never-written").exists()


def _park(env: Env, name: str, folder: str) -> str:
    dest = env.evaluations / name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "evaluation.json").write_bytes((Path(folder) / "evaluation.json").read_bytes())
    return name


def test_a_new_compare_uses_current_labels_and_a_saved_one_is_byte_identical(env: Env) -> None:
    from app.evaluation_job import compare_kb_public
    from app.routes.evaluation import evaluation_compare_kb
    from app.models import EvaluationCompareKbRequest
    from ecgpipeline.cli_eval import cmd_evaluate_compare_kb

    outcome = env.run()
    left, right = _park(env, "left-run", outcome["folder"]), _park(env, "right-run", outcome["folder"])
    saved = compare_kb_public(left, right, "before-edit")
    saved_path = env.evaluations / "comparisons" / "before-edit" / "evaluation.json"
    before = saved_path.read_bytes()
    assert saved["tests"][0]["free"]["verdict"] == "fail"

    env.edit(NEW_LABELS)
    # Every read of the saved comparison leaves it as it was published.
    listed = env.client.get("/api/evaluation/runs", params={"kb": KB}).json()["evaluations"]
    comparison = next(item for item in listed if item.get("kind") == "comparison")
    assert comparison["tests"][0]["free"]["verdict"] == "fail"
    shown = env.client.get("/api/evaluation/runs/show", params={"folder": "comparisons/before-edit"}).json()
    assert shown["kind"] == "comparison" and shown["tests"][0]["free"]["verdict"] == "fail"
    assert saved_path.read_bytes() == before

    http = evaluation_compare_kb(EvaluationCompareKbRequest(left=left, right=right, out_dir="http-after"))
    assert http["tests"][0]["free"]["verdict"] == "pass"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert cmd_evaluate_compare_kb(argparse.Namespace(left=left, right=right, out="cli-after", json=True)) in {0, 2}
    assert json.loads(out.getvalue())["tests"][0]["free"]["verdict"] == "pass"
    assert saved_path.read_bytes() == before


def test_judge_rows_and_cost_are_not_rescored(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.evaluation_status as status

    outcome = env.run()
    env.edit(NEW_LABELS)
    seen: list = []
    real = status.rescored_run
    monkeypatch.setattr(
        status, "rescored_run", lambda payload, *a, **k: seen.append(payload.get("kind")) or real(payload, *a, **k)
    )
    judge_dir = Path(outcome["folder"]).parent / "judged"
    judge_dir.mkdir()
    (judge_dir / "judge.json").write_text(
        json.dumps({"tests": [{"signal_id": SIGNAL, "free": "judge"}]}), encoding="utf-8"
    )
    shown = env.client.get("/api/evaluation/runs/show", params={"folder": str(judge_dir)}).json()
    assert shown["kind"] == "judge"
    assert shown["tests"][0]["free"] == "judge"
    assert env.client.get("/api/evaluation/judge", params={"folder": str(judge_dir)}).status_code in {200, 404}
    assert env.client.get("/api/evaluation/cost").status_code == 200
    assert seen == []
    env.client.get("/api/evaluation/runs/show", params={"folder": outcome["folder"]})
    assert seen == [None]


def test_no_endpoint_but_the_status_reader_writes_a_score_stage(env: Env) -> None:
    from ecgpipeline.paths import GENERATED_ROOT

    outcome = env.run()
    stages = GENERATED_ROOT / "evaluation_setups" / "stages"
    before = sorted(path.name for path in stages.rglob("*.json"))
    env.client.get("/api/evaluation/runs", params={"kb": KB})
    env.client.get("/api/evaluation/runs/show", params={"folder": outcome["folder"]})
    assert sorted(path.name for path in stages.rglob("*.json")) == before
    env.edit(NEW_LABELS)
    env.client.get("/api/evaluation/runs/show", params={"folder": outcome["folder"]})
    after = sorted(path.name for path in stages.rglob("*.json"))
    assert len(after) == len(before) + 1
    for name in set(after) - set(before):
        payload = json.loads(next(stages.rglob(name)).read_text(encoding="utf-8"))
        assert payload["output"]["label_fingerprint"]
        assert "free" in payload["output"]


def test_an_opened_attempt_takes_its_status_from_the_status_reader(env: Env) -> None:
    from app.evaluation_job import show_public_evaluation

    outcome = env.run()
    attempt = Path(outcome["tests"][0]["folder"])
    env.edit(NEW_LABELS)
    shown = show_public_evaluation(str(attempt / "result.json"))
    assert shown["cell_status"]["scores"] == "done"
    assert shown["notes"]["scores"] == "re-scored against current labels"
    assert shown["tests"][0]["free"]["verdict"] == "pass"
    env.graph.unlink()
    from app.evaluation_status import KB_CHANGED

    gone = show_public_evaluation(str(attempt / "result.json"))
    assert gone["cell_status"]["scores"] == "unavailable"
    assert gone["notes"]["scores"] == KB_CHANGED
    assert gone["tests"][0]["free"]["unavailable"] == KB_CHANGED
