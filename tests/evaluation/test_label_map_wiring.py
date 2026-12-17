"""Label-map wiring through the real app functions (round 2: MF6, MF7, MF8).

Real boundaries: ``put_setup`` -> ``confirm_experiment``, ``start_job`` -> ``_run_locked``,
``rescore_attempt``, ``_kb_observations`` / ``_run_totals`` on real dataset ``label.json``
files, and ``list_evaluation_coverage`` with the ``/api/evaluation/coverage`` route. The
maps are written for the test graph (see ``label_map_support``). No model is called.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from evaluation import label_map as LM
from evaluation.label_map import load_label_map
from tests.evaluation.label_map_support import (
    ANTERIOR,
    DATASETS,
    NEGATIVE_NODES,
    POSTEROLATERAL,
    STEMI,
    fires,
    install_map,
    v8_graph,
)
from tests.evaluation.test_sta291_expert_fiducials import SIGNAL_ID, _block, _Env, _set_label

MAPPED = [{"id": "Ischemia: anterior wall", "label": "anterior wall", "group": "Ischemia"}]
STAFF_NEGATIVE = "no myocardial ischaemia (balloon baseline or post-occlusion recording)"


# --- MF6: the map a score uses is the map the setup confirmed ---------------------


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Env:
    found = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    _set_label(found, _block(), diagnoses=MAPPED)
    return found


def _map_path(env: _Env) -> Path:
    return env.tmp_path / "label-maps" / "map.json"


def _change_map(env: _Env) -> str:
    """Another map for the same KB and graph: one entry's relation flipped. Returns its digest."""
    path = _map_path(env)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["entries"][0]["relation"] = "exact"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return LM.stamp(path)


def _stages(row: dict[str, Any]) -> dict[str, Any]:
    from ecgpipeline.store_writer import read_json

    return read_json(Path(row["folder"]) / "result.json")["result"]["stages"]


def _score_key(env: _Env, stages: dict[str, Any], *, label_map_digest: str) -> str:
    from app.evaluation_job import _label_fingerprint
    from evaluation.setup import score_dependencies, stage_key

    split = str(env.setup["split_fingerprint"])
    fingerprint = _label_fingerprint(SIGNAL_ID, env.tmp_path / "signals", env.tmp_path / "uploaded")
    return stage_key(score_dependencies(
        prediction_digests={"rules": stages["rules"]["digest"]},
        label_fingerprint=str(fingerprint),
        label_map_digest=label_map_digest,
        cohort_fingerprint=split,
        split_fingerprint=split,
    ))


def test_confirm_stores_the_digest_of_the_map_on_disk(env: _Env) -> None:
    digest = load_label_map(env.setup["kb_hash"]).digest  # type: ignore[union-attr]
    assert digest and env.setup["label_map_digest"] == digest
    row = env.run()
    assert row["status"] == "complete", row.get("failure")
    output = _stages(row)["scores"]["output"]
    assert output["status"] == "complete" and output["label_map_digest"] == digest
    assert row["free"]["checks"]["expected_present"]["diagnoses"][0]["status"] == "semi-match"


def test_the_score_is_stored_under_a_key_that_contains_the_map_digest(env: _Env) -> None:
    from app.experiment_run import _load_shared_stage

    digest = env.setup["label_map_digest"]
    row = env.run()
    stages = _stages(row)
    key = _score_key(env, stages, label_map_digest=digest)
    assert stages["scores"]["key"] == key
    assert _load_shared_stage(env.root, key) is not None
    # The same score is not stored, or found, under the key of another map.
    assert _score_key(env, stages, label_map_digest="") != key
    assert _score_key(env, stages, label_map_digest="f" * 64) != key
    assert _load_shared_stage(env.root, _score_key(env, stages, label_map_digest="")) is None


def test_a_map_changed_since_confirm_is_refused_and_the_run_says_so(env: _Env) -> None:
    from app.experiment_run import _load_shared_stage

    confirmed = env.setup["label_map_digest"]
    changed = _change_map(env)
    assert changed != confirmed
    row = env.run()
    assert row["status"] == "complete", row.get("failure")
    assert row["free"]["verdict"] is None and row["free"]["reason"] == LM.UNAVAILABLE_CHANGED
    stages = _stages(row)
    output = stages["scores"]["output"]
    assert output["status"] == "unknown" and output["label_map_digest"] == changed
    # The refusal is keyed on the map that was found, never on the one the setup captured.
    assert stages["scores"]["key"] == _score_key(env, stages, label_map_digest=changed)
    assert _load_shared_stage(env.root, _score_key(env, stages, label_map_digest=confirmed)) is None


def _rescore(env: _Env, stages: dict[str, Any]):
    from app.evaluation_status import rescore_attempt

    return rescore_attempt(
        root=env.root,
        manifest=env.setup,
        stages=stages,
        record_id=SIGNAL_ID,
        signal_root=env.tmp_path / "signals",
        uploaded_root=env.tmp_path / "uploaded",
        kb_locator="demo.graphml",
        kb_hash=str(env.setup["kb_hash"]),
        graph_root=env.tmp_path / "graphs",
    )


def test_a_rescore_keys_on_the_map_found_and_refuses_a_changed_map(env: _Env) -> None:
    from app.experiment_run import _load_shared_stage

    confirmed = env.setup["label_map_digest"]
    row = env.run()
    stages = _stages(row)
    # A label edit is re-scored with the confirmed map and saved under its key.
    _set_label(env, _block(), diagnoses=MAPPED + [{"id": "Ischemia: lateral wall", "label": "lateral wall", "group": "Ischemia"}])
    first = _rescore(env, stages)
    assert first.output is not None and first.output["status"] == "complete"
    assert first.output["label_map_digest"] == confirmed
    assert _load_shared_stage(env.root, _score_key(env, stages, label_map_digest=confirmed)) is not None
    # The map changes: the saved score of the old map is not reused, and nothing is scored with the new one.
    _change_map(env)
    refused = _rescore(env, stages)
    assert refused.output is None and refused.unavailable == LM.UNAVAILABLE_CHANGED


def test_the_cell_status_says_the_map_changed(env: _Env) -> None:
    from app.evaluation_job import list_cells

    env.run()
    _set_label(env, _block(), diagnoses=MAPPED + [{"id": "Ischemia: lateral wall", "label": "lateral wall", "group": "Ischemia"}])
    _change_map(env)
    listed = list_cells(kb="demo.graphml", graph_root=env.tmp_path / "graphs")
    assert listed["status"][SIGNAL_ID]["scores"] == "unavailable"
    assert listed["notes"][SIGNAL_ID]["scores"] == LM.UNAVAILABLE_CHANGED


def test_the_published_run_names_the_map_and_its_refusal(env: _Env) -> None:
    from evaluation.diagnosis_metrics import SCHEMA
    from tests.evaluation.test_sta377_378 import _run

    _change_map(env)
    outcome = _run(env.tmp_path, env.setup, [{"signal_id": SIGNAL_ID, "step": "rules"}])
    # The score is refused, the totals say so, and so does the KB-quality section.
    assert outcome["tests"][0]["free"]["reason"] == LM.UNAVAILABLE_CHANGED
    assert outcome["totals"]["label_map"] == {"status": LM.UNAVAILABLE_CHANGED, "digest": ""}
    assert outcome["totals"]["kb_quality"]["schema"] == SCHEMA
    assert outcome["totals"]["kb_quality"]["status"] == LM.UNAVAILABLE_CHANGED
    assert outcome["totals"]["kb_quality"]["diagnoses"] == []
    assert LM.UNAVAILABLE_CHANGED in outcome["text"]


def test_a_run_with_the_confirmed_map_publishes_its_digest(env: _Env) -> None:
    from tests.evaluation.test_sta377_378 import _run

    outcome = _run(env.tmp_path, env.setup, [{"signal_id": SIGNAL_ID, "step": "rules"}])
    assert outcome["totals"]["label_map"] == {"status": "ok", "digest": env.setup["label_map_digest"]}
    assert outcome["metadata"]["label_map_digest"] == env.setup["label_map_digest"]


# --- MF8: observations and totals from real dataset label.json files --------------


class _Kb:
    """A V8 diagnosis graph on disk, real dataset records under ``datasets`` and one stored rules output."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, with_map: bool) -> None:
        import app.evaluation_job as job
        from tests.evaluation.test_sta375_foundation import _isolate

        self.tmp_path = tmp_path
        self.datasets = tmp_path / "datasets"
        _isolate(monkeypatch, tmp_path, self.datasets)
        self.graph_root = tmp_path / "graphs"
        self.graph_root.mkdir()
        nx.write_graphml(v8_graph(), self.graph_root / "v8.graphml")
        job._GRAPHS.clear()
        job._KB_HASHES.clear()
        self.digest = ""
        if with_map:
            self.digest = install_map(monkeypatch, tmp_path / "maps", self.graph_root / "v8.graphml")["digest"]
        else:
            monkeypatch.setattr(LM, "LABEL_MAP_DIR", tmp_path / "no-maps")
        self.signal_root = tmp_path / "signals"
        self.uploaded_root = tmp_path / "uploaded"

    def add(self, dataset: str, record_id: str, *, diagnoses: list[dict[str, str]] | None = None) -> str:
        """Copy a real record's label.json (own ``dataset`` field and shape), optionally with other diagnoses."""
        folder = self.datasets / dataset / "records" / record_id
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DATASETS / dataset / "records" / record_id / "label.json", folder / "label.json")
        if diagnoses is not None:
            raw = json.loads((folder / "label.json").read_text(encoding="utf-8"))
            raw["diagnoses"] = diagnoses
            (folder / "label.json").write_text(json.dumps(raw), encoding="utf-8")
        np.save(folder / "signal.npy", np.zeros((12, 8), dtype=np.float32))
        return f"dataset:{dataset}/{record_id}"

    def observations(self, signal_id: str, rules: dict[str, Any], *, digest: str | None = None) -> list[dict[str, Any]]:
        from app.evaluation_job import _kb_observations

        attempt = self.tmp_path / "attempts" / signal_id.replace(":", "_").replace("/", "_")
        attempt.mkdir(parents=True, exist_ok=True)
        (attempt / "result.json").write_text(
            json.dumps({"result": {"stages": {"rules": {"output": rules}}}}), encoding="utf-8"
        )
        return _kb_observations(
            attempt, signal_id, self.signal_root, self.uploaded_root, "v8.graphml", self.graph_root,
            label_map_digest=self.digest if digest is None else digest,
        )

    def totals(self, rows: list[dict[str, Any]], *, free: dict[str, Any] | None = None) -> dict[str, Any]:
        from app.evaluation_job import _run_totals, _score_index

        tests = [{
            "signal_id": "s", "status": "complete", "kb_observations": rows,
            "free": free if free is not None else {"verdict": "fail", "called": [], "checks": {}},
        }]
        totals, _status = _run_totals(
            tests, run_dir=self.tmp_path, index=_score_index("v8.graphml", self.graph_root, self.digest)
        )
        return totals


@pytest.fixture
def kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Kb:
    return _Kb(tmp_path, monkeypatch, with_map=True)


@pytest.fixture
def no_map_kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Kb:
    return _Kb(tmp_path, monkeypatch, with_map=False)


def _by_node(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["diagnosis"]: row for row in rows}


def _quality(totals: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in totals["kb_quality"]["diagnoses"]}


def test_a_ludb_record_reaches_the_kb_quality_table_through_the_map(kb: _Kb) -> None:
    signal = kb.add("ludb", "21")
    rows = kb.observations(signal, fires(STEMI))
    mapped = _by_node(rows)
    assert mapped[STEMI]["relation"] == "exact" and mapped[STEMI]["prediction"] == "present"
    assert mapped[ANTERIOR]["relation"] == "broader" and mapped[ANTERIOR]["prediction"] == "uncovered"
    assert len([row for row in rows if row["diagnosis"] == STEMI]) == 1
    stemi = _quality(kb.totals(rows))[STEMI]
    assert stemi["positive_support"] == 1
    assert stemi["strict"]["tp"] == stemi["lenient"]["tp"] == 1
    assert stemi["strict"]["fn"] == stemi["lenient"]["fn"] == 0
    totals = kb.totals(rows)
    assert totals["label_map"] == {"status": "ok", "digest": kb.digest}
    assert totals["kb_quality"]["label_map_digest"] == kb.digest


def test_a_ptb_xl_record_reaches_the_kb_quality_table_through_the_map(kb: _Kb) -> None:
    # A real PTB-XL label.json (its own shape and dataset field) carrying two in-scope SCP statements.
    signal = kb.add("ptb_xl", "19388_hr", diagnoses=[
        {"id": "ISCAN", "label": "ischemic in anterior leads", "group": "STTC"},
        {"id": "INJLA", "label": "subendocardial injury in lateral leads", "group": "MI"},
        {"id": "AFIB", "label": "atrial fibrillation", "group": "rhythm"},
    ])
    rows = kb.observations(signal, fires(ANTERIOR, POSTEROLATERAL))
    mapped = _by_node(rows)
    assert mapped[ANTERIOR]["relation"] == mapped[POSTEROLATERAL]["relation"] == "broader"
    assert mapped[ANTERIOR]["prediction"] == mapped[POSTEROLATERAL]["prediction"] == "present"
    assert mapped["atrial fibrillation"]["prediction"] == "uncovered" and mapped["atrial fibrillation"]["unmapped"]
    quality = _quality(kb.totals(rows))
    for node in (ANTERIOR, POSTEROLATERAL):
        assert quality[node]["strict"]["tp"] == 0 and quality[node]["lenient"]["tp"] == 1


def test_staff_records_reach_the_kb_quality_table_positive_and_negative(kb: _Kb) -> None:
    lad = kb.add("staff_iii", "039d")
    base = kb.add("staff_iii", "001a")
    positive = kb.observations(lad, fires(ANTERIOR))
    assert _by_node(positive)[ANTERIOR]["truth"] == "positive" and _by_node(positive)[ANTERIOR]["relation"] == "broader"
    negative = kb.observations(base, fires(ANTERIOR, "prior_or_silent_mi"))
    assert sorted(row["diagnosis"] for row in negative) == sorted(NEGATIVE_NODES)
    assert all(row["truth"] == "negative" and row["relation"] == "exact" for row in negative)
    quality = _quality(kb.totals(positive + negative))
    assert quality[ANTERIOR]["strict"]["fp"] == quality[ANTERIOR]["lenient"]["fp"] == 1
    assert quality[ANTERIOR]["positive_support"] == 1
    assert quality[ANTERIOR]["strict"]["tp"] == 0 and quality[ANTERIOR]["lenient"]["tp"] == 1
    assert "prior_or_silent_mi" not in quality


@pytest.mark.parametrize("record_id", ("001c", "005c", "077c", "089c"))
def test_an_rca_occlusion_record_is_an_uncovered_positive_and_never_a_false_positive(kb: _Kb, record_id: str) -> None:
    signal = kb.add("staff_iii", record_id)
    rows = kb.observations(signal, fires(*NEGATIVE_NODES))
    assert len(rows) == 1
    [row] = rows
    assert row["diagnosis"] == "myocardial ischaemia during balloon occlusion: RCA"
    assert row["truth"] == "positive" and row["prediction"] == "uncovered" and row["unmapped"] is True
    assert not [item for item in rows if item["diagnosis"] in NEGATIVE_NODES or item["truth"] == "negative"]
    totals = kb.totals(rows)
    quality = _quality(totals)
    assert set(quality) == {row["diagnosis"]}
    only = quality[row["diagnosis"]]
    assert only["positive_support"] == 1 and only["uncovered_positive"] == 1
    for reading in ("strict", "lenient"):
        assert only[reading]["fp"] == only[reading]["tp"] == only[reading]["fn"] == 0


def test_a_kb_without_a_map_has_no_observations_and_an_unavailable_table(no_map_kb: _Kb) -> None:
    from evaluation.diagnosis_metrics import SCHEMA

    for dataset, record in (("ludb", "21"), ("staff_iii", "039d")):
        signal = no_map_kb.add(dataset, record)
        assert no_map_kb.observations(signal, fires(STEMI, ANTERIOR)) == []
    signal = no_map_kb.add("ptb_xl", "19388_hr", diagnoses=[
        {"id": "ISCAN", "label": "ischemic in anterior leads", "group": "STTC"},
    ])
    assert no_map_kb.observations(signal, fires(ANTERIOR)) == []
    refused = {"verdict": None, "reason": LM.UNAVAILABLE_NO_MAP}
    totals = no_map_kb.totals([], free=refused)
    assert totals["label_map"] == {"status": LM.UNAVAILABLE_NO_MAP, "digest": ""}
    assert totals["kb_quality"] == {
        "schema": SCHEMA, "status": LM.UNAVAILABLE_NO_MAP, "label_map_digest": "",
        "pooled_metric_name": "semi_as_match", "diagnoses": [],
    }


def test_a_changed_map_has_no_observations_and_the_table_says_so(kb: _Kb) -> None:
    signal = kb.add("ludb", "21")
    assert kb.observations(signal, fires(STEMI), digest="0" * 64) == []
    from app.evaluation_job import _score_index

    index = _score_index("v8.graphml", kb.graph_root, "0" * 64)
    assert index.label_map is None and index.label_map_status == LM.UNAVAILABLE_CHANGED
    from app.evaluation_job import _run_totals

    refused = {"verdict": None, "reason": LM.UNAVAILABLE_CHANGED}
    totals, _status = _run_totals(
        [{"signal_id": "s", "status": "complete", "free": refused}], run_dir=kb.tmp_path, index=index
    )
    assert totals["label_map"] == {"status": LM.UNAVAILABLE_CHANGED, "digest": ""}
    assert totals["kb_quality"]["status"] == LM.UNAVAILABLE_CHANGED


# --- MF7: coverage goes through the same map -----------------------------------------


def _write_dataset(root: Path, name: str, records: list[tuple[str, Path | list[dict[str, str]]]]) -> None:
    folder = root / name
    (folder / "records").mkdir(parents=True, exist_ok=True)
    (folder / "dataset.json").write_text(json.dumps({"schema": 1, "name": name}), encoding="utf-8")
    (folder / "records.csv").write_text("record_id,age,sex\n" + "".join(f"{rid},50,M\n" for rid, _ in records), encoding="utf-8")
    for record_id, source in records:
        record = folder / "records" / record_id
        record.mkdir(parents=True, exist_ok=True)
        np.save(record / "signal.npy", np.zeros((2, 8), dtype=np.float64))
        if isinstance(source, Path):
            shutil.copyfile(source / "label.json", record / "label.json")
        else:
            body = {
                "fs": 100, "n_samples": 8, "channels": ["I", "II"], "dataset": name, "record_id": record_id,
                "diagnoses": source, "delineation": {"I": {"p": [1]}},
            }
            (record / "label.json").write_text(json.dumps(body), encoding="utf-8")


class _Coverage:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, with_map: bool) -> None:
        from app.config import settings

        self.graphs = tmp_path / "graphs"
        self.datasets = tmp_path / "datasets"
        (self.graphs / "v8").mkdir(parents=True)
        self.datasets.mkdir()
        nx.write_graphml(v8_graph(), self.graphs / "v8" / "Graph.graphml")
        self.kb = "v8/Graph.graphml"
        if with_map:
            install_map(monkeypatch, tmp_path / "maps", self.graphs / "v8" / "Graph.graphml")
        else:
            monkeypatch.setattr(LM, "LABEL_MAP_DIR", tmp_path / "no-maps")
        monkeypatch.setattr(settings, "graph_root", self.graphs)
        monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", self.datasets)
        monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", self.datasets)
        real = DATASETS
        _write_dataset(self.datasets, "ludb", [(r, real / "ludb" / "records" / r) for r in ("21", "100", "109", "129")])
        _write_dataset(self.datasets, "staff_iii", [(r, real / "staff_iii" / "records" / r) for r in ("039d", "001c", "001a")])
        _write_dataset(self.datasets, "ptb_xl", [("a", [
            {"id": "ISCAN", "label": "ischemic in anterior leads", "group": "STTC"},
            {"id": "ASMI", "label": "anteroseptal myocardial infarction", "group": "MI"},
        ])])
        _write_dataset(self.datasets, "tiny", [("r1", [{"label": STEMI}]), ("r2", [{"label": "LBBB"}])])

    def report(self, *names: str) -> dict[str, Any]:
        from app.evaluation_service import list_evaluation_coverage

        return list_evaluation_coverage(self.kb, list(names), graph_root=self.graphs, datasets_root=self.datasets)


def _rows(report: dict[str, Any], key: str) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(row["dataset"], row["group"], row["diagnosis"]): row for row in report[key]}


def test_coverage_is_strict_and_lenient_by_dataset_group_and_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coverage = _Coverage(tmp_path, monkeypatch, with_map=True)
    report = coverage.report("ludb", "staff_iii", "ptb_xl", "tiny")
    covered, uncovered = _rows(report, "covered"), _rows(report, "uncovered")
    assert report["label_map"]["status"] == "ok" and "unavailable" not in report

    stemi = covered[("ludb", "Ischemia", "STEMI: anterior wall")]
    # STEMI -> the STEMI node is exact, so it is also covered strictly.
    assert stemi["covered_lenient"] is True and stemi["covered_strict"] is True and stemi["record_count"] == 1
    scar = covered[("ludb", "Ischemia", "Scar formation: anterior wall")]
    assert scar["covered_lenient"] is True and scar["covered_strict"] is True
    # A broader-only label is covered leniently, not strictly.
    wall = covered[("ludb", "Ischemia", "anterior wall")]
    assert wall["covered_lenient"] is True and wall["covered_strict"] is False
    assert covered[("ludb", "Ischemia", "anterior wall")]["record_count"] == 1
    assert covered[("ptb_xl", "STTC", "ischemic in anterior leads")]["covered_lenient"] is True
    assert covered[("staff_iii", "balloon occlusion", "myocardial ischaemia during balloon occlusion: LAD")]["covered_lenient"]
    # Reviewed without a match, or never in scope: the group is kept and the label is uncovered.
    undefined = covered[("ludb", "Ischemia", "Undefined ischemia/scar/supp.NSTEMI: anterior wall")]
    assert undefined["covered_lenient"] is True and undefined["covered_strict"] is False
    for key in (
        ("ludb", "Ischemia", "Undefined ischemia/scar/supp.NSTEMI: lateral wall"),
        ("ludb", "Electric axis of the heart", "normal"),
        ("ptb_xl", "MI", "anteroseptal myocardial infarction"),
        ("staff_iii", "balloon occlusion", "myocardial ischaemia during balloon occlusion: RCA"),
    ):
        assert key in uncovered, key
        assert uncovered[key]["covered_strict"] is False and uncovered[key]["covered_lenient"] is False
    # A label of a user's own dataset names a KB diagnosis directly; it has no group.
    assert covered[("tiny", "", STEMI)]["covered_strict"] is True
    assert ("tiny", "", "LBBB") in uncovered
    # The negative STAFF label is not an expected diagnosis, so it is not counted as a label to cover.
    assert not [key for key in (*covered, *uncovered) if key[2] == STAFF_NEGATIVE]


def test_a_labels_group_is_part_of_its_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coverage = _Coverage(tmp_path, monkeypatch, with_map=True)
    _write_dataset(coverage.datasets, "ludb", [
        ("x", [{"id": "a", "label": "lateral wall", "group": "Ischemia"},
               {"id": "b", "label": "lateral wall", "group": "Non-specific repolarization abnormalities"}]),
    ])
    report = coverage.report("ludb")
    assert _rows(report, "covered")[("ludb", "Ischemia", "lateral wall")]["covered_lenient"] is True
    assert ("ludb", "Non-specific repolarization abnormalities", "lateral wall") in _rows(report, "uncovered")


def test_coverage_without_a_map_says_so_and_lists_no_dataset_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coverage = _Coverage(tmp_path, monkeypatch, with_map=False)
    report = coverage.report("ludb", "staff_iii", "ptb_xl", "tiny")
    assert report["unavailable"] == "unavailable: no label map for this KB" == LM.UNAVAILABLE_NO_MAP
    assert report["label_map"] == {"status": LM.UNAVAILABLE_NO_MAP, "digest": ""}
    datasets = {row["dataset"] for row in (*report["covered"], *report["uncovered"])}
    assert datasets == {"tiny"}
    # A KB that needs no map (a user's dataset only) has nothing to report as unavailable.
    assert "unavailable" not in coverage.report("tiny")


def test_coverage_with_another_graph_refuses_the_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coverage = _Coverage(tmp_path, monkeypatch, with_map=True)
    graph = nx.read_graphml(coverage.graphs / "v8" / "Graph.graphml")
    graph.add_node("extra", type="Diagnosis", Name="Extra", label="extra")
    nx.write_graphml(graph, coverage.graphs / "v8" / "Graph.graphml")
    import app.evaluation_job as job

    job._GRAPHS.clear()
    job._KB_HASHES.clear()
    report = coverage.report("ludb")
    assert report["unavailable"] in {LM.UNAVAILABLE_NO_MAP, LM.UNAVAILABLE_WRONG_GRAPH}
    assert report["covered"] == [] and report["uncovered"] == []


def test_the_coverage_route_returns_the_same_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app

    coverage = _Coverage(tmp_path, monkeypatch, with_map=True)
    response = TestClient(app).get("/api/evaluation/coverage", params={"kb": coverage.kb, "datasets": "ludb,ptb_xl"})
    assert response.status_code == 200
    served = response.json()
    assert served == coverage.report("ludb", "ptb_xl")
    assert served["label_map"]["digest"] == load_label_map(coverage_kb_hash(coverage)).digest  # type: ignore[union-attr]


def test_the_coverage_route_says_when_the_kb_has_no_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app

    bare = _Coverage(tmp_path, monkeypatch, with_map=False)
    refused = TestClient(app).get("/api/evaluation/coverage", params={"kb": bare.kb, "datasets": "ludb"})
    assert refused.status_code == 200 and refused.json()["unavailable"] == LM.UNAVAILABLE_NO_MAP


def coverage_kb_hash(coverage: _Coverage) -> str:
    from app.kb_identity import kb_hash_for_graph

    return kb_hash_for_graph(coverage.graphs / "v8" / "Graph.graphml")
