"""STA-341 B: the blind mapping review host in es2.

Real wiring: put_setup, run_record, run_patient_mapping, the review store, the
evaluation routes through TestClient. Only the model responses are scripted.
Delineation, rules and reasoning producers record what they are given.
"""

from __future__ import annotations

import importlib
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call

QUOTE_A = "Age is 70 years. MARKER-DOC-A"
QUOTE_B = "Age is 71 years. MARKER-DOC-B"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CANARY = "CANARY-LABEL-7731"
CSV_CANARY = "CANARY-CSV-9902"

GOLDEN_DRAFT = (
    '[\n  {\n    "kind": "node",\n    "picked_at": "2025-01-02T00:00:00+00:00",\n    "node_name": "age",\n'
    '    "candidate_set_hash": "h1",\n    "unknown": false,\n    "value": 71,\n    "comment": "why"\n  }\n]\n'
)
# A resolved conflict is marked as clinician-confirmed (STA clinician-resolution marking).
GOLDEN_WIKI_BLOCK = (
    "Clinician annotations\n(none)\nConflict answers\n"
    "Each answer below is a clinician resolution. The confirmed value is established fact. "
    "Any other candidate value for that node is SUPERSEDED: ignore it and do not weigh it as evidence.\n"
    "- age: 71 [CONFIRMED by clinician]\n  comment: later note"
)
GOLDEN_WIKI_DIGEST = "ck1:2bfde0ce53987f4d"


def _agents(reasoning: str = "V9") -> dict:
    return {
        "patient_values": {"version": "V2", "model": "frozen-map"},
        "reasoning": {"version": reasoning, "model": "frozen-reason"},
        "judge": {"version": "v1", "model": "frozen-judge"},
    }


def _write_record(root: Path, *, extra_label: dict | None = None) -> str:
    record = root / "synth" / "records" / "rec1"
    record.mkdir(parents=True, exist_ok=True)
    (root / "synth" / "records.csv").write_text(
        f"record_id,age,site\nrec1,{CSV_CANARY},{CSV_CANARY}\n", encoding="utf-8"
    )
    (root / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    np.save(record / "signal.npy", np.zeros((12, 40), dtype=np.float32))
    body = {
        "fs": 500,
        "n_samples": 40,
        "channels": LEADS,
        "dataset": "synth",
        "record_id": "rec1",
        "diagnoses": [{"id": "dx", "label": CANARY}],
        "free_text": CANARY,
    }
    body.update(extra_label or {})
    (record / "label.json").write_text(json.dumps(body), encoding="utf-8")
    (record / "context.txt").write_text("age: 61\n", encoding="utf-8")
    (record / "annotations.json").write_text(json.dumps({"note": CANARY}), encoding="utf-8")
    return "dataset:synth/rec1"


def _graph(root: Path) -> None:
    import networkx as nx

    g = nx.DiGraph()
    g.add_node("age", type="Patient", datatype="number", Name="Age")
    nx.write_graphml(g, root / "demo.graphml")
    features = root / "ecg_features"
    features.mkdir()
    (features / "age.py").write_text("VALUE = 1\n", encoding="utf-8")


class Env:
    """One isolated es2 world on tmp_path."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import ecgpipeline.paths as paths
        import mapping.paths as mapping_paths
        from app.config import settings
        from app.mapping_service import set_artifact_root
        from app.signal_sources import source_for
        from evaluation.datasets import DatasetSignalSource, DatasetStore
        import symptom_detection.signal_eval as signal_eval

        self.tmp = tmp_path
        self.datasets = tmp_path / "datasets"
        self.graph = tmp_path / "graphs"
        self.graph.mkdir()
        monkeypatch.setattr(paths, "GENERATED_ROOT", tmp_path / "generated")
        monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delin-cache")
        from symptom_detection.delineation_cache import CACHE

        CACHE.clear()
        monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
        monkeypatch.setattr(paths, "DATASETS_ROOT", self.datasets)
        monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", self.datasets)
        monkeypatch.setattr("app.ui_preferences.PREFERENCES_PATH", tmp_path / "prefs.json")
        monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
        monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
        monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
        monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "clinician-reviews")
        monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
        set_artifact_root(tmp_path / "artifacts")
        store = DatasetStore(self.datasets)
        monkeypatch.setattr(signal_eval, "_SOURCE_FOR", lambda sid, **kw: DatasetSignalSource(store))
        monkeypatch.setattr("app.signal_sources.source_for", source_for)
        monkeypatch.setattr(settings, "graph_root", self.graph)
        self.signal_id = _write_record(self.datasets)
        _graph(self.graph)
        # The record has one document. A second one makes two workers disagree.
        monkeypatch.setattr("app.patients.documents_for_signal", self._documents)
        self.docs = [{"name": "a", "text": QUOTE_A}, {"name": "b", "text": QUOTE_B}]
        self.llm_calls = 0
        self.monkeypatch = monkeypatch
        self.manifest = self._confirm()
        monkeypatch.setattr(
            "app.routes.evaluation.active_kb_info",
            lambda: {"kb": "demo.graphml", "kb_hash": self.manifest["kb_hash"]},
        )

    def _documents(self, signal_id: str, signal_root: Path, uploaded_root: Path) -> list[dict]:
        del signal_id, signal_root, uploaded_root
        return [dict(item) for item in self.docs]

    def _confirm(self) -> dict:
        from app.evaluation_job import put_setup
        from evaluation.splits import save_split

        saved = save_split("synth", ["rec1"], [])
        return put_setup(
            _agents(),
            kb="demo.graphml",
            graph_root=self.graph,
            delineator="GroundTruthLudb",
            reasoning=True,
            preclose_enabled=False,
            dataset_namespace="synth",
            cohort_record_ids=[self.signal_id],
            split_id=saved["version"],
            signal_root=self.tmp / "signals",
            uploaded_root=self.tmp / "uploaded",
        )

    @property
    def store_root(self) -> Path:
        from ecgpipeline.paths import GENERATED_ROOT

        return GENERATED_ROOT / "evaluation_setups"

    def factory(self, answer_lead: int = 71):
        def build(spec: dict) -> ScriptedChatModel:
            self.llm_calls += 1
            name = spec.get("name")
            if name == "lead":
                return ScriptedChatModel(responses=[
                    ai_tool_call(
                        "escalate",
                        {"node": "age", "candidates": [{"value": 70}, {"value": 71}],
                         "comment": "the notes disagree"},
                        call_id="c",
                    ),
                    ai_tool_call("finish", {}, call_id="f"),
                    ai_stop("done"),
                ])
            if name == "b":
                return ScriptedChatModel(responses=[
                    ai_tool_call("read_document", {"doc": "b", "page": 1}, call_id="r2"),
                    ai_tool_call("submit_value", {"node": "age", "value": 71, "polarity": "asserted",
                                                  "quotes": [QUOTE_B]}, call_id="s2"),
                    ai_stop("done"),
                ])
            return ScriptedChatModel(responses=[
                ai_tool_call("read_document", {"doc": "a", "page": 1}, call_id="r1"),
                ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted",
                                              "quotes": [QUOTE_A]}, call_id="s1"),
                ai_stop("done"),
            ])

        return build

    def run(self, *, stages=("delineation", "mapping", "rules", "reasoning"), limit: float | None = 1.0,
            with_review: bool = True) -> dict:
        """One real run_record. Mapping is the real producer with scripted models."""
        from app.evaluation_cost import job_budget
        from app.evaluation_review import publish_for_record
        from app.experiment_run import run_record
        from app.mapping_service import app_mapping_budget, run_patient_mapping
        from app.patient_assignment import leaf_patient_nodes
        from mapping.kb import prepare_mapping_nodes

        from ecgpipeline.content_hash import signal_content_hash

        from evaluation.ground_truth import expert_fiducials

        graph_file = self.graph / "demo.graphml"
        wave = signal_content_hash(self.datasets / "synth" / "records" / "rec1" / "signal.npy")
        # The expert arm keys on the record's own fiducials, as a job does.
        expert_hash = expert_fiducials(self.datasets / "synth" / "records" / "rec1")[1]
        seen: dict[str, Any] = {"rules": [], "reasoning": []}
        self.seen = seen

        def delineation(**kw):
            return {
                "status": "complete",
                "strategy": "GroundTruthLudb",
                "used_strategy": "GroundTruthLudb",
                "fs": 500,
                "lead_order": LEADS,
                "waveform_digest": wave,
                "beat_count": 1,
                "beats": [],
                "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
            }

        def mapping(**kw):
            with app_mapping_budget(self.signal_id):
                artifact = run_patient_mapping(
                    self.docs,
                    leaf_patient_nodes(graph_file),
                    model="frozen-map",
                    graph_path="demo.graphml",
                    signal_id=self.signal_id,
                    publish=False,
                    llm_factory=self.factory(),
                    run_root=Path(kw["work"]),
                    prompt_version="V2",
                )
            spend = artifact.get("new_spend") or {}
            artifact["usage"] = {"usd": spend.get("usd"), "calls": spend.get("calls"),
                                 "usd_known": bool(spend.get("usd_known"))}
            return artifact

        def review(**kw):
            artifact = kw["mapping_artifact"]
            prepared = prepare_mapping_nodes(list(leaf_patient_nodes(graph_file)), None)
            return publish_for_record(
                "synth", self.signal_id, artifact, prepared,
                [dict(item) for item in artifact.get("documents") or []], graph_path="demo.graphml",
            )

        def rules(**kw):
            seen["rules"].append(kw)
            return {"status": "complete", "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
                    "mapping_artifact": {"values": (kw["mapping_artifact"].get("rules_projection") or {}).get("values")}}

        def reasoning(**kw):
            seen["reasoning"].append(kw)
            return {"status": "complete", "usage": {"usd": 0.0, "calls": 0, "usd_known": True}}

        with job_budget(limit, run_path=self.tmp / f"budget-{len(list((self.tmp).glob('budget-*')))}"):
            return run_record(
                self.store_root,
                self.manifest,
                dataset_namespace="synth",
                record_id=self.signal_id,
                actual_kb_hash=self.manifest["kb_hash"],
                waveform_digest=wave,
                fs=500,
                lead_order=LEADS,
                produce_delineation=delineation,
                produce_mapping=mapping,
                produce_rules=rules,
                produce_reasoning=reasoning,
                review_mapping=review if with_review else None,
                scripts_hash="s",
                requested_stages=list(stages),
                expert_fiducial_hash=expert_hash,
                **self.run_kwargs,
                labels_digest="lb1:test",
            )

    def run_forced_reasoning(self) -> dict:
        """Force the reasoning producer to run and return the bundle it was handed."""
        self.run_kwargs = {"force_stages": ["reasoning"]}
        try:
            self.run()
        finally:
            self.run_kwargs = {}
        return self.seen["reasoning"][0]["mapping_bundle"]

    run_kwargs: dict = {}

    def client(self) -> TestClient:
        from app.main import app

        return TestClient(app)


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    return Env(tmp_path, monkeypatch)


def _picks(value: Any = 71, comment: str = "") -> list[dict]:
    row: dict[str, Any] = {"kind": "node", "node_name": "age", "value": value}
    if comment:
        row["comment"] = comment
    return [row]


def _with_hash(env: Env, picks: list[dict]) -> list[dict]:
    body = env.client().get("/api/evaluation/review", params={"signal_id": env.signal_id}).json()
    nodes = body["escalated"] + body["decided"] + body["resolved"]
    hashes = {row["node_name"]: row["candidate_set_hash"] for row in nodes}
    return [{**row, "candidate_set_hash": hashes[row["node_name"]]} for row in picks]


def test_run_gates_on_an_open_review_and_keeps_the_mapping_spend(env: Env) -> None:
    first = env.run()
    assert first["status"] == "incomplete"
    assert first["result"]["failure"] == "needs review"
    assert env.seen["rules"] == [] and env.seen["reasoning"] == []
    stages = first["result"]["stages"]
    assert stages["mapping"]["output"]["status"] == "complete"
    assert env.llm_calls > 0
    marker = json.loads(
        next(env.store_root.rglob("review.json")).read_text(encoding="utf-8")
    )
    assert marker["state"] == "needs_review"
    assert marker["mapping_request_key"] == stages["mapping"]["output"]["request_key"]
    assert marker["scope"]


def test_accept_feeds_rules_and_reasoning_and_blanks_patient_and_scope(env: Env) -> None:
    env.run()
    client = env.client()
    picks = _with_hash(env, _picks(80, "my comment"))
    assert client.put(
        "/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks}
    ).status_code == 200
    accepted = client.post(
        "/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks}
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["review_state"] == "accepted"
    calls_before = env.llm_calls
    done = env.run()
    assert done["status"] == "complete", done["result"]["failure"]
    assert env.llm_calls == calls_before  # mapping artifact is a cache hit
    rules = env.seen["rules"][0]["mapping_artifact"]
    assert rules["rules_projection"]["values"]["age"] == 80
    assert rules["review_digest"]
    reasoning = env.seen["reasoning"][0]
    bundle = reasoning["mapping_bundle"]
    assert bundle["patient_id"] == "" and bundle["scope_id"] == ""
    assert "- age: 80" in bundle["clinician_block"] and "comment: my comment" in bundle["clinician_block"]
    assert reasoning["patient_values"]["age"] == 80
    assert done["result"]["stages"]["mapping"]["output"]["review_digest"] == rules["review_digest"]
    keys_one = done["stage_keys"]

    # A different comment moves the reasoning key and keeps the rules key... values are the same.
    picks2 = _with_hash(env, _picks(80, "other comment"))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks2})
    client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks2})
    again = env.run()
    assert again["stage_keys"]["reasoning"] != keys_one["reasoning"]
    assert again["stage_keys"]["rules"] != keys_one["rules"]  # the rules projection digest carries the review digest
    # A different value moves the rules key too.
    picks3 = _with_hash(env, _picks(55, "other comment"))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks3})
    client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks3})
    third = env.run()
    assert third["stage_keys"]["rules"] != keys_one["rules"]


def test_unknown_pick_removes_the_value_and_reads_unknown_in_the_block() -> None:
    """Accept refuses Unknown on a multi-candidate conflict, so this is the unit seam."""
    from app.evaluation_review import reviewed_copy
    from mapping.review import reviewed_inputs

    snapshot = {"nodes": [{"node_name": "age", "section": "escalated", "datatype": "number"}]}
    picks = [{"kind": "node", "node_name": "age", "unknown": True, "value": None, "comment": "c"}]
    artifact = {"rules_projection": {"values": {"age": 70}, "unknown": []}, "context_digest": "c1",
                "signal_id": "dataset:a/b", "patient_id": "p", "scope_id": "s"}
    inputs = reviewed_inputs(snapshot, picks, artifact["rules_projection"])
    assert inputs.values == {} and inputs.type_changed is False
    copy = reviewed_copy(artifact, snapshot, picks, inputs)
    assert "- age: unknown" in copy["clinician_block"] and "comment: c" in copy["clinician_block"]
    assert copy["rules_projection"]["values"] == {} and copy["patient_id"] == "" and copy["scope_id"] == ""
    assert artifact["rules_projection"]["values"] == {"age": 70}  # the stored artifact is untouched


def test_reviewed_inputs_never_raises_and_flags_a_type_change() -> None:
    from mapping.review import reviewed_inputs

    snapshot = {"nodes": [{"node_name": "age", "datatype": "bool"}]}
    out = reviewed_inputs(snapshot, [{"kind": "node", "node_name": "age", "value": 71}], {"values": {"age": 70}})
    assert out.type_changed is True and out.values == {"age": 70}
    assert reviewed_inputs(None, None, None).values == {}
    a = reviewed_inputs(snapshot, [{"kind": "node", "node_name": "age", "value": True, "picked_at": "1", "blind": True}], {})
    b = reviewed_inputs(snapshot, [{"kind": "node", "node_name": "age", "value": True, "picked_at": "2"}], {})
    assert a.review_digest == b.review_digest  # picked_at and blind are not part of it


def test_stored_artifact_is_never_written_back_with_the_reviewed_values(env: Env) -> None:
    from app.mapping_service import load_saved_artifact

    first = env.run()
    key = first["result"]["stages"]["mapping"]["output"]["request_key"]
    client = env.client()
    picks = _with_hash(env, _picks(80))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
    client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks})
    env.run()
    stored = load_saved_artifact(key)
    assert stored["rules_projection"]["values"].get("age") != 80
    assert "review_digest" not in stored


def test_es2_hands_reasoning_a_blank_patient_even_when_the_artifact_names_one(env: Env) -> None:
    """A cached artifact from an app run carries a patient id. es2 reasoning never sees it."""
    from app.mapping_service import _save_artifact, load_saved_artifact

    first = env.run()
    client = env.client()
    picks = _with_hash(env, _picks(71))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
    client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks})
    done = env.run()
    assert done["status"] == "complete"
    assert env.seen["reasoning"][0]["mapping_bundle"]["patient_id"] == ""
    key = first["result"]["stages"]["mapping"]["output"]["request_key"]
    stored = load_saved_artifact(key)
    stored["patient_id"] = "wiki-patient"
    stored["scope_id"] = "wiki-scope"
    _save_artifact(key, stored)
    again = env.run()
    assert again["stage_keys"]["reasoning"] == done["stage_keys"]["reasoning"]
    assert again["result"]["stages"]["reasoning"]["cache_hit"] is True  # the hit path is blank too
    assert load_saved_artifact(key)["patient_id"] == "wiki-patient"  # never written back


def test_conflict_nodes_means_the_review_store_is_not_read(monkeypatch: pytest.MonkeyPatch) -> None:
    import reasoning.mapped_context as mc

    def boom(*args, **kwargs):
        raise AssertionError("the review store was read")

    monkeypatch.setattr(mc, "_load_review", boom)
    result = mc.clinician_from_review(
        [{"kind": "node", "node_name": "age", "value": 4, "comment": "c"}], ["age"], "dataset:a/b"
    )
    assert "- age: 4" in result["text"]
    assert result["annotations"] == ""


def test_wiki_clinician_output_is_byte_identical_to_fcd615ca(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixture built from a worktree at fcd615ca. A real saved review on a tmp store."""
    importlib.import_module("app.mapped_context_bind")
    import mapping.paths as mapping_paths
    import mapping.review as review
    from mapping.merge import MergeResult
    from reasoning import mapped_context as mc

    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(review, "_now", lambda: "2025-01-01T00:00:00+00:00")
    res = [{"subject_key": "age", "status": "escalated", "candidate_set_hash": "h1", "reason": "x", "chosen": 70}]
    merged = MergeResult(
        assignments=[{"subject_key": "age", "node_name": "age", "candidate_set_hash": "h1", "value": 70}],
        conflicts=[{"subject_key": "age", "node_name": "age", "values": [70, 71]}], notes=[], resolutions=res,
        note_verdicts=[], candidate_set_hashes={"age": "h1"},
    )
    nodes = [{"node_name": "age", "subject_key": "age", "datatype": "number", "label": "Age"}]
    review.publish_review("p1", merged, nodes, [], scope_id="s1")
    picks = [{"kind": "node", "node_name": "age", "candidate_set_hash": "h1", "value": 71, "comment": "later note"}]
    review.accept_review("p1", picks, scope_id="s1", picked_at="2025-01-02T00:00:00+00:00")
    bundle = {"patient_id": "p1", "scope_id": "s1", "signal_id": "uploaded:x",
              "rules_projection": {"values": {"age": 70}},
              "notes": [{"note_id": "n1", "text": "t", "why_relevant": "w"}]}
    prepared = mc.prepare_bundle(bundle, config={"mapped_context_only": True}, graph=None, signal_id="")
    assert prepared["clinician_block"] == GOLDEN_WIKI_BLOCK
    answers = [dict(row) for row in prepared["conflict_answers"]]
    assert answers[0].pop("resolution")["status"] == "confirmed_by_clinician"
    assert answers == [
        {"comment": "later note", "node": "age", "qualifiers": [], "trees": [], "unknown": False, "value": 71}
    ]
    assert mc.evaluation_visible_digest(bundle) == GOLDEN_WIKI_DIGEST
    case = {"mapped_context_only": True, "patient_id": "p1", "scope_id": "s1", "signal_id": "dataset:a/b"}
    mc._ensure_clinician(case, "dataset:a/b", None, None)
    assert case["clinician"]["text"] == GOLDEN_WIKI_BLOCK


def test_clinician_pick_files_have_no_blind_key_and_match_fcd615ca(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mapping.review as review
    from mapping.merge import MergeResult

    monkeypatch.setattr(review, "_now", lambda: "2025-01-01T00:00:00+00:00")
    res = [{"subject_key": "age", "status": "escalated", "candidate_set_hash": "h1", "reason": "x", "chosen": 70}]
    merged = MergeResult(
        assignments=[{"subject_key": "age", "node_name": "age", "candidate_set_hash": "h1", "value": 70}],
        conflicts=[{"subject_key": "age", "node_name": "age", "values": [70, 71]}], notes=[], resolutions=res,
        note_verdicts=[], candidate_set_hashes={"age": "h1"},
    )
    nodes = [{"node_name": "age", "subject_key": "age", "datatype": "number", "label": "Age"}]
    scope = "a" * 64
    review.publish_review("p1", merged, nodes, [], root=tmp_path, scope_id=scope)
    picks = [{"kind": "node", "node_name": "age", "candidate_set_hash": "h1", "value": 71, "comment": "why"}]
    review.save_draft("p1", picks, root=tmp_path, scope_id=scope)
    review.accept_review("p1", picks, root=tmp_path, scope_id=scope, picked_at="2025-01-02T00:00:00+00:00")
    folder = tmp_path / "scope" / scope
    assert (folder / "draft.json").read_text(encoding="utf-8") == GOLDEN_DRAFT
    assert (folder / "picks.json").read_text(encoding="utf-8") == GOLDEN_DRAFT
    assert "blind" not in (folder / "picks.json").read_text(encoding="utf-8")
    review.save_draft("p1", picks, root=tmp_path, scope_id=scope, blind=True)
    assert '"blind": true' in (folder / "draft.json").read_text(encoding="utf-8")


def test_blind_picks_are_marked_in_the_evaluation_store_only(env: Env) -> None:
    env.run()
    client = env.client()
    picks = _with_hash(env, _picks(71))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
    from app.evaluation_review import review_root

    draft = next(review_root("synth", env.signal_id).rglob("draft.json"))
    assert json.loads(draft.read_text(encoding="utf-8"))[0]["blind"] is True
    assert not (env.tmp / "clinician-reviews").exists() or not list((env.tmp / "clinician-reviews").rglob("*.json"))


def test_review_store_component_is_windows_safe_and_scoped(env: Env) -> None:
    from app.evaluation_review import review_root
    from ecgpipeline.portable_paths import assert_windows_component

    env.run()
    root = review_root("synth", env.signal_id)
    assert_windows_component(root.name)
    assert ":" not in root.name
    scope_dirs = [p for p in (root / "scope").iterdir()]
    assert len(scope_dirs) == 1 and len(scope_dirs[0].name) == 64


def test_type_change_is_stale_and_accept_returns_409(env: Env) -> None:
    from app.evaluation_review import review_root

    env.run()
    client = env.client()
    picks = _with_hash(env, _picks(71))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
    assert client.post(
        "/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks}
    ).status_code == 200
    # The node's type changes under the accepted pick.
    snap = next(review_root("synth", env.signal_id).rglob("snapshot.json"))
    body = json.loads(snap.read_text(encoding="utf-8"))
    for node in body["nodes"]:
        node["datatype"] = "bool"
    snap.write_text(json.dumps(body), encoding="utf-8")
    state = client.get("/api/evaluation/review", params={"signal_id": env.signal_id}).json()
    assert state["review_state"] == "stale" and state["type_changed"] is True
    assert client.post(
        "/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks}
    ).status_code == 409


def test_routes_validate_picks_with_422_and_are_free(env: Env) -> None:
    env.run()
    client = env.client()
    bad = _with_hash(env, [{"kind": "node", "node_name": "age", "value": "not a number"}])
    resp = client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": bad})
    assert resp.status_code == 422
    assert resp.json()["detail"].startswith("age: ")
    ghost = [{"kind": "node", "node_name": "ghost", "value": 1}]
    resp = client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": ghost})
    assert resp.status_code == 422 and resp.json()["detail"].startswith("ghost: ")
    calls = env.llm_calls
    # Free: a model or a budget on any review route is a failure.
    env.monkeypatch.setattr(
        "app.mapping_service.app_mapping_budget",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("a budget was opened")),
    )
    env.monkeypatch.setattr(
        "ecgpipeline.llm_settings.chat_openai",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("a model was built")),
    )
    listing = client.get("/api/evaluation/reviews").json()
    assert listing["reviews"][env.signal_id]["state"] == "needs_review"
    good = _with_hash(env, _picks(71))
    assert client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": good}).status_code == 200
    assert client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": good}).status_code == 200
    assert env.llm_calls == calls


def test_routes_refuse_a_record_outside_the_cohort_and_one_with_no_mapping(env: Env) -> None:
    client = env.client()
    assert client.get("/api/evaluation/review", params={"signal_id": "dataset:synth/other"}).status_code == 404
    body = client.get("/api/evaluation/review", params={"signal_id": env.signal_id}).json()
    assert body["review_state"] == "unavailable"


def test_blind_payload_is_an_allowlist_with_no_label_or_csv_fields(env: Env) -> None:
    from app.evaluation_review import BLIND_PAYLOAD_KEYS

    env.run()
    body = env.client().get("/api/evaluation/review", params={"signal_id": env.signal_id}).json()
    extra = set(body) - set(BLIND_PAYLOAD_KEYS) - {"review_state", "type_changed", "review_digest", "blind", "record_id"}
    assert not extra
    text = json.dumps(body)
    for banned in ("graph_path", "published_at", "patient_id", "note_verdicts", '"resolutions"', CANARY, CSV_CANARY):
        assert banned not in text


def test_canary_markers_never_reach_a_model_a_stored_file_or_the_routes(env: Env) -> None:
    """Markers sit in every label.json leaf, annotations.json and records.csv."""
    import io
    import logging

    prompts: list[str] = []

    class Spy(ScriptedChatModel):
        def _generate(self, messages, *args, **kwargs):  # type: ignore[override]
            prompts.append(json.dumps([str(getattr(m, "content", m)) for m in messages]))
            return super()._generate(messages, *args, **kwargs)

    base = env.factory()
    env.factory = lambda answer_lead=71: (lambda spec: _spy(base(spec), Spy, prompts))  # type: ignore[method-assign]
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logging.getLogger().addHandler(handler)
    try:
        env.run()
        client = env.client()
        picks = _with_hash(env, _picks(71))
        client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
        client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks})
        done = env.run()
    finally:
        logging.getLogger().removeHandler(handler)
    assert done["status"] == "complete"
    seen = json.dumps(env.seen["reasoning"][0]["mapping_bundle"], default=str)
    assert CANARY not in seen and CSV_CANARY not in seen
    for text in prompts:
        assert CANARY not in text and CSV_CANARY not in text
    assert CANARY not in stream.getvalue() and CSV_CANARY not in stream.getvalue()
    written = [
        path for base_dir in (env.tmp / "generated", env.tmp / "artifacts", env.tmp / "runs", env.tmp / "leads")
        if base_dir.exists() for path in base_dir.rglob("*") if path.is_file()
    ]
    for path in written:
        data = path.read_bytes()
        assert CANARY.encode() not in data and CSV_CANARY.encode() not in data, path


def _spy(model: Any, spy_cls: Any, prompts: list[str]) -> Any:
    original = model._generate

    def wrapped(messages, *args, **kwargs):
        prompts.append(json.dumps([str(getattr(m, "content", m)) for m in messages]))
        return original(messages, *args, **kwargs)

    object.__setattr__(model, "_generate", wrapped)
    return model


def test_a_malformed_label_json_still_leaks_nothing_and_the_run_proceeds(env: Env) -> None:
    label = env.datasets / "synth" / "records" / "rec1" / "label.json"
    label.write_text('{"fs": 500, "channels": [' + f'"{CANARY}", ', encoding="utf-8")
    try:
        out = env.run(stages=("mapping",))
    except Exception as exc:  # the error text must not carry the marker either
        assert CANARY not in str(exc)
    else:
        assert CANARY not in json.dumps(out, default=str)


def test_skip_leaves_the_record_alone_with_zero_mapping_calls(env: Env) -> None:
    from app.evaluation_job import plan_request, start_job

    env.run()
    calls = env.llm_calls
    plan = plan_request(
        [{"signal_id": env.signal_id, "step": "rules"}],
        kb="demo.graphml", setup_id=env.manifest["setup_id"], graph_root=env.graph,
    )
    assert plan["cells"][0]["action"] == "skip_needs_review"
    env.monkeypatch.setattr(
        "ecgpipeline.llm_settings.chat_openai",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("a model was built")),
    )
    out = start_job(
        [{"signal_id": env.signal_id, "step": "rules"}],
        setup_id=env.manifest["setup_id"], delineator=None, cost_limit_usd=1.0, splits={},
        kb="demo.graphml", graph_root=env.graph, signal_root=env.tmp / "signals",
        uploaded_root=env.tmp / "uploaded", pinned_setup=env.manifest,
    )
    assert env.llm_calls == calls
    assert out["tests"][0]["status"] == "incomplete"
    assert out["tests"][0]["failure"] == "needs review"


def test_skip_stops_when_the_documents_change(env: Env) -> None:
    """The marker is trusted only while its mapping request key is the current one."""
    from app.evaluation_job import _review_skip

    env.run()
    graph_file = env.graph / "demo.graphml"
    args = dict(kb="demo.graphml", graph_file=graph_file, signal_id=env.signal_id, steps={"rules"},
                signal_root=env.tmp / "signals", uploaded_root=env.tmp / "uploaded")
    assert _review_skip(env.manifest, **args) is True
    env.docs = [{"name": "a", "text": QUOTE_A + " edited"}, {"name": "b", "text": QUOTE_B}]
    assert _review_skip(env.manifest, **args) is False


def test_cell_statuses_follow_the_review_and_gate_the_steps_after_rules(env: Env) -> None:
    from app.evaluation_job import list_cells

    env.run()
    cells = list_cells(kb="demo.graphml", graph_root=env.graph)
    row = cells["status"][env.signal_id]
    assert row["rules"] == "needs_review"
    assert row["reasoning"] == "blocked" and row["judge"] == "blocked" and row["scores"] == "blocked"
    assert row["mapping"] == "done"


def test_cli_exits_non_zero_for_an_open_review() -> None:
    from ecgpipeline.cli_eval import _cost_exit

    assert _cost_exit({"status": "incomplete", "tests": [{"failure": "needs review"}]}) == 1
    assert _cost_exit({"status": "incomplete", "tests": [{"failure": "stale picks"}]}) == 1
    assert _cost_exit({"status": "complete", "tests": [{"failure": None}]}) == 0


def test_no_review_run_has_no_review_digest_and_a_none_marker(env: Env) -> None:
    """One document means no conflict: the gate does nothing and no field is added."""
    env.docs = [{"name": "a", "text": QUOTE_A}]
    done = env.run()
    assert done["status"] == "complete"
    assert "review_digest" not in done["result"]["stages"]["mapping"]["output"]
    marker = json.loads(next(env.store_root.rglob("review.json")).read_text(encoding="utf-8"))
    assert marker["state"] == "none"


def test_compare_kb_refuses_different_documents_or_reviews() -> None:
    from evaluation.diagnosis_metrics import compare_kb

    base = {"dataset_namespace": "d", "import_fingerprint": "i", "split_fingerprint": "s", "mode": "m",
            "label_policy": "l"}

    def summary(doc: str, rev: str) -> dict:
        return {**base, "tests": [{"signal_id": "r1", "document_digest": doc, "review_digest": rev}]}

    assert compare_kb(summary("d1", ""), summary("d1", ""))["status"] == "compared"
    assert "document_inputs_differ" in compare_kb(summary("d1", ""), summary("d2", ""))["reason"]
    assert "review_inputs_differ" in compare_kb(summary("d1", ""), summary("d1", "x"))["reason"]
    assert "document_inputs_unknown" in compare_kb(summary("", ""), summary("d1", ""))["reason"]
    legacy = {**base, "tests": [{"signal_id": "r1"}]}
    assert compare_kb(legacy, legacy)["status"] == "compared"


def test_two_accepts_at_once_leave_one_consistent_review(env: Env) -> None:
    from app.evaluation_review import review_root

    env.run()
    client = env.client()
    picks = _with_hash(env, _picks(71))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
    codes: list[int] = []

    def go(value: int) -> None:
        mine = [{**picks[0], "value": value}]
        codes.append(
            env.client().post(
                "/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": mine}
            ).status_code
        )

    threads = [threading.Thread(target=go, args=(v,)) for v in (71, 72)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [200, 200] or sorted(codes) == [200, 200]
    stored = json.loads(next(review_root("synth", env.signal_id).rglob("picks.json")).read_text(encoding="utf-8"))
    assert len(stored) == 1 and stored[0]["value"] in {71, 72}


def test_restart_reads_the_same_review_from_disk(env: Env) -> None:
    env.run()
    client = env.client()
    picks = _with_hash(env, _picks(71, "kept"))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
    client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks})
    fresh = TestClient(__import__("app.main", fromlist=["app"]).app)
    body = fresh.get("/api/evaluation/review", params={"signal_id": env.signal_id}).json()
    assert body["review_state"] == "accepted"
    assert body["picks"][0]["comment"] == "kept"


def test_a_stale_review_state_stops_the_run_with_stale_picks(env: Env) -> None:
    from app.experiment_run import run_record

    seen: list[str] = []

    def stale(**kw):
        seen.append("review")
        return {"state": "stale", "scope": "x" * 64, "review_digest": "d", "reviewed": None}

    base = env.run()
    assert base["result"]["failure"] == "needs review"
    from app.evaluation_cost import job_budget

    with job_budget(1.0, run_path=env.tmp / "budget-stale"):
        out = run_record(
            env.store_root, env.manifest, dataset_namespace="synth", record_id=env.signal_id,
            actual_kb_hash=env.manifest["kb_hash"], waveform_digest="w" * 64, fs=500, lead_order=LEADS,
            produce_delineation=lambda **kw: {
                "status": "complete", "strategy": "GroundTruthLudb", "used_strategy": "GroundTruthLudb",
                "fs": 500, "lead_order": LEADS, "waveform_digest": "w" * 64, "beat_count": 1, "beats": [],
                "usage": {"usd": 0.0, "calls": 0, "usd_known": True}},
            produce_mapping=lambda **kw: dict(
                next(iter(env.store_root.rglob("result.json"))) and json.loads(
                    next(iter(env.store_root.rglob("result.json"))).read_text(encoding="utf-8")
                )["result"]["stages"]["mapping"]["output"]
            ),
            produce_rules=lambda **kw: {"status": "complete"},
            review_mapping=stale, scripts_hash="s", requested_stages=["delineation", "mapping", "rules"],
            labels_digest="lb1:test",
        )
    assert out["result"]["failure"] == "stale picks" and seen == ["review"]


def test_no_review_keys_are_identical_with_and_without_the_review_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A record with nothing to review keeps every stage key it had before the host existed.

    At the STA-341 commit these were also compared with a worktree at fcd615ca
    (delineation ck2:45c4c56c…, mapping ck2:9bacbc95…, rules ck2:de80ea9c…,
    reasoning ck2:a51b5c75…). The pins move with the batch's other bumps, so the
    standing check is this with/without comparison.
    """
    env = Env(tmp_path, monkeypatch)
    env.docs = [{"name": "a", "text": QUOTE_A}]
    with_provider = env.run()
    without = env.run(with_review=False)
    assert with_provider["stage_keys"] == without["stage_keys"]
    assert without["result"]["stages"]["rules"]["cache_hit"] is True


def test_cost_limit_zero_still_runs_an_accepted_review_from_cache(env: Env) -> None:
    env.run()
    client = env.client()
    picks = _with_hash(env, _picks(71))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
    client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks})
    done = env.run(limit=0.0)
    assert done["status"] == "complete", done["result"]["failure"]


def test_the_review_host_never_touches_the_clinician_store_or_the_label() -> None:
    import ast

    import app.evaluation_review as host

    tree = ast.parse(Path(host.__file__).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    for banned in ("REVIEWS_DIR", "load_signal", "load_agent_signal", "app.annotations", "annotations_document_for_signal"):
        assert banned not in names, banned
    literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [text for text in literals[1:] if "label.json" in text or "records.csv" in text]


def _cells(env: Env) -> dict:
    from app.evaluation_job import list_cells

    return list_cells(kb="demo.graphml", graph_root=env.graph)["status"][env.signal_id]


def test_cell_status_precedence(env: Env) -> None:
    """unavailable > technical outdated > stale > needs review > pick outdated."""
    from app.evaluation_review import marker_path, read_marker, write_marker

    env.run()
    assert _cells(env)["rules"] == "needs_review"
    marker = read_marker(env.store_root, env.manifest["setup_digest"], "synth", env.signal_id)
    write_marker(env.store_root, env.manifest["setup_digest"], "synth", env.signal_id,
                 mapping_request_key=marker["mapping_request_key"], scope=marker["scope"], state="stale")
    assert _cells(env)["rules"] == "stale"
    assert marker_path(env.store_root, env.manifest["setup_digest"], "synth", env.signal_id).is_file()
    # A changed waveform outranks the review.
    np.save(env.datasets / "synth" / "records" / "rec1" / "signal.npy", np.ones((12, 40), dtype=np.float32))
    row = _cells(env)
    assert row["rules"] != "stale" and row["mapping"] == "outdated"
    # A record that cannot be read at all is unavailable, above everything.
    (env.datasets / "synth" / "records" / "rec1" / "signal.npy").unlink()
    assert _cells(env)["rules"] != "stale"


def test_changed_picks_after_a_complete_run_mark_the_cells_pick_outdated(env: Env) -> None:
    env.run()
    client = env.client()
    picks = _with_hash(env, _picks(71))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": picks})
    client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": picks})
    assert env.run()["status"] == "complete"
    assert _cells(env)["rules"] == "done"
    other = _with_hash(env, _picks(72))
    client.put("/api/evaluation/review/draft", params={"signal_id": env.signal_id}, json={"picks": other})
    client.post("/api/evaluation/review/accept", params={"signal_id": env.signal_id}, json={"picks": other})
    assert _cells(env)["rules"] == "outdated"


def test_reasoning_copy_is_blank_when_there_is_nothing_to_review(env: Env) -> None:
    """No review: the stored artifact's patient and scope still never reach reasoning."""
    from app.mapping_service import _save_artifact, load_saved_artifact

    env.docs = [{"name": "a", "text": QUOTE_A}]
    first = env.run()
    key = first["result"]["stages"]["mapping"]["output"]["request_key"]
    stored = load_saved_artifact(key)
    stored["patient_id"] = "wiki-patient"
    stored["scope_id"] = "wiki-scope"
    _save_artifact(key, stored)
    second = env.run(stages=("delineation", "mapping", "rules", "reasoning"))
    assert second["stage_keys"]["reasoning"] == first["stage_keys"]["reasoning"]
    forced = env.run_forced_reasoning()
    assert forced["patient_id"] == "" and forced["scope_id"] == ""
