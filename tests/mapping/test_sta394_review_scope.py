"""STA-394: clinician review scope follows candidates, not the mapping artifact.

Drives ``run_patient_mapping`` and the real review save/load path. All writes
stay under the pytest temp directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ecgpipeline.portable_paths import assert_windows_component
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call

AGE_70 = "Age is 70 years."
AGE_71 = "Age is 71 years."
SEX_FEMALE = "Sex is female."
SEX_MALE = "Sex is male."
PATIENT = "p1"


@pytest.fixture
def review_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import mapping.paths as mapping_paths
    from app.mapping_service import set_artifact_root

    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    set_artifact_root(tmp_path / "artifacts")
    yield tmp_path
    set_artifact_root(None)


def _nodes() -> list[dict[str, Any]]:
    return [
        {
            "node_name": "age",
            "label": "Age",
            "datatype": "number",
            "subject_key": "age",
            "description": "",
            "unit": "years",
        },
        {
            "node_name": "sex",
            "label": "Sex",
            "datatype": "enum",
            "subject_key": "sex",
            "description": "",
            "unit": "",
            "allowed_values": ["female", "male"],
        },
    ]


def _docs(sex_text: str) -> list[dict[str, str]]:
    return [
        {"name": "age-70", "text": AGE_70},
        {"name": "age-71", "text": AGE_71},
        {"name": "sex", "text": sex_text},
    ]


def _factory(sex_text: str, note_text: str = ""):
    sex_value = "male" if sex_text == SEX_MALE else "female"

    def factory(spec: dict[str, Any]) -> ScriptedChatModel:
        if spec.get("name") == "lead":
            return ScriptedChatModel(
                responses=[
                    ai_tool_call(
                        "resolve_conflict",
                        {
                            "node": "age",
                            "chosen": 71,
                            "candidates": [{"value": 70}, {"value": 71}],
                            "reason": "later note",
                        },
                        call_id="lead-resolve",
                    ),
                    ai_tool_call("finish", {}, call_id="lead-finish"),
                    ai_stop("done"),
                ]
            )
        name = str(spec.get("name") or "")
        if name == "age-71":
            return ScriptedChatModel(
                responses=[
                    ai_tool_call("read_document", {"doc": "age-71", "page": 1}, call_id="read-71"),
                    ai_tool_call(
                        "submit_value",
                        {"node": "age", "value": 71, "polarity": "asserted", "quotes": [AGE_71]},
                        call_id="submit-71",
                    ),
                    ai_stop("done"),
                ]
            )
        if name == "sex":
            return ScriptedChatModel(
                responses=[
                    ai_tool_call("read_document", {"doc": "sex", "page": 1}, call_id="read-sex"),
                    ai_tool_call(
                        "submit_value",
                        {
                            "node": "sex",
                            "value": sex_value,
                            "polarity": "asserted",
                            "quotes": [sex_text],
                        },
                        call_id="submit-sex",
                    ),
                    ai_stop("done"),
                ]
            )
        steps = [
            ai_tool_call("read_document", {"doc": "age-70", "page": 1}, call_id="read-70"),
            ai_tool_call(
                "submit_value",
                {"node": "age", "value": 70, "polarity": "asserted", "quotes": [AGE_70]},
                call_id="submit-70",
            ),
        ]
        if note_text:
            steps.append(
                ai_tool_call(
                    "submit_context_note",
                    {"text": note_text, "quotes": [AGE_70], "nodes": ["age"]},
                    call_id="note-70",
                )
            )
        steps.append(ai_stop("done"))
        return ScriptedChatModel(responses=steps)

    return factory


def _map(
    root: Path,
    *,
    label: str,
    model: str,
    signal_id: str,
    sex_text: str = SEX_FEMALE,
    prompt_version: str = "V2",
    config: dict[str, Any] | None = None,
    patient_id: str = PATIENT,
    note_text: str = "",
) -> dict[str, Any]:
    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping

    with job_budget(1.0, run_path=root / "budgets" / label):
        artifact = run_patient_mapping(
            _docs(sex_text),
            _nodes(),
            model=model,
            patient_id=patient_id,
            signal_id=signal_id,
            publish=True,
            llm_factory=_factory(sex_text, note_text),
            graph_path="kb-a",
            run_root=root / "work" / label,
            prompt_version=prompt_version,
            config=config,
        )
    assert artifact["status"] == "complete", artifact.get("reason") or artifact.get("lead_stopped_reason")
    scope = str(artifact.get("scope_id") or "")
    assert scope
    assert_windows_component(scope)
    assert (root / "reviews" / "scope" / scope / "snapshot.json").is_file()
    return artifact


def _assignment_hash(artifact: dict[str, Any], node_name: str) -> str:
    for row in artifact.get("assignments") or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("subject_key") or row.get("node_name") or "") == node_name:
            return str(row.get("candidate_set_hash") or "")
    raise AssertionError(f"{node_name} missing from assignments")


def _age_pick(scope_id: str, patient_id: str = PATIENT) -> dict[str, Any] | None:
    from mapping.review import review_payload

    payload = review_payload(patient_id, scope_id=scope_id)
    for row in payload.get("picks") or []:
        if isinstance(row, dict) and row.get("node_name") == "age":
            return row
    return None


def _accept_age(scope_id: str, patient_id: str = PATIENT) -> None:
    from mapping.review import accept_review, review_payload

    payload = review_payload(patient_id, scope_id=scope_id)
    digest = ""
    for section in ("decided", "escalated", "resolved"):
        for node in payload.get(section) or []:
            if isinstance(node, dict) and node.get("node_name") == "age":
                digest = str(node.get("candidate_set_hash") or "")
    assert digest
    accepted = accept_review(
        patient_id,
        [
            {
                "kind": "node",
                "node_name": "age",
                "value": 80,
                "candidate_set_hash": digest,
            }
        ],
        scope_id=scope_id,
    )
    assert accepted.get("error") in {None, ""}
    assert accepted["accepted"] is True
    assert accepted["stale"] is False
    saved = _age_pick(scope_id, patient_id)
    assert saved is not None
    assert saved["value"] == 80
    assert saved["stale"] is False


def _assert_same_picks(artifact: dict[str, Any], scope_id: str) -> None:
    from mapping.review import review_payload

    assert artifact["scope_id"] == scope_id
    loaded = review_payload(PATIENT, scope_id=str(artifact["scope_id"]))
    assert loaded["stale"] is False
    assert loaded["accepted"] is True
    saved = _age_pick(str(artifact["scope_id"]))
    assert saved is not None
    assert saved["value"] == 80
    assert saved["stale"] is False
    assert saved["candidate_set_hash"]


def test_model_prompt_and_config_changes_keep_picks(review_root: Path) -> None:
    """Identical candidates keep the saved pick across model, prompt, and config."""
    first = _map(review_root, label="base", model="model-a", signal_id="sig-a")
    scope = str(first["scope_id"])
    _accept_age(scope)

    changed_model = _map(review_root, label="model-b", model="model-b", signal_id="sig-a")
    assert changed_model["request_key"] != first["request_key"]
    assert changed_model["model"] == "model-b"
    assert changed_model.get("cache_hit") is not True
    _assert_same_picks(changed_model, scope)

    model_hit = _map(review_root, label="model-b-hit", model="model-b", signal_id="sig-a")
    assert model_hit["cache_hit"] is True
    assert model_hit["request_key"] == changed_model["request_key"]
    _assert_same_picks(model_hit, scope)

    changed_prompt = _map(
        review_root,
        label="prompt-v1",
        model="model-b",
        signal_id="sig-a",
        prompt_version="V1",
    )
    assert changed_prompt["request_key"] != changed_model["request_key"]
    assert changed_prompt["version"] == "V1"
    _assert_same_picks(changed_prompt, scope)

    changed_config = _map(
        review_root,
        label="config",
        model="model-b",
        signal_id="sig-a",
        prompt_version="V1",
        config={"sta394_marker": "changed"},
    )
    assert changed_config["request_key"] != changed_prompt["request_key"]
    assert changed_config["config_digest"] != changed_prompt["config_digest"]
    _assert_same_picks(changed_config, scope)

    config_hit = _map(
        review_root,
        label="config-hit",
        model="model-b",
        signal_id="sig-a",
        prompt_version="V1",
        config={"sta394_marker": "changed"},
    )
    assert config_hit["cache_hit"] is True
    assert config_hit["config_digest"] == changed_config["config_digest"]
    _assert_same_picks(config_hit, scope)


def test_one_node_candidate_change_opens_a_new_scope(review_root: Path) -> None:
    """Changing one node's candidates selects a new folder.

    The unchanged node's candidate_set_hash still matches the saved pick, so
    the per-pick stale check is not what drops it. The new scope is empty.
    """
    first = _map(review_root, label="female", model="model-a", signal_id="sig-a")
    scope = str(first["scope_id"])
    _accept_age(scope)

    changed = _map(
        review_root,
        label="male",
        model="model-a",
        signal_id="sig-a",
        sex_text=SEX_MALE,
    )
    assert _assignment_hash(first, "age") == _assignment_hash(changed, "age")
    assert _assignment_hash(first, "sex") != _assignment_hash(changed, "sex")
    assert changed["scope_id"] != scope

    from mapping.review import review_payload

    fresh = review_payload(PATIENT, scope_id=str(changed["scope_id"]))
    assert (review_root / "reviews" / "scope" / str(changed["scope_id"]) / "snapshot.json").is_file()
    assert fresh["picks"] == []
    assert fresh["stale"] is False
    kept = _age_pick(scope)
    assert kept is not None
    assert kept["value"] == 80
    assert kept["stale"] is False


def test_two_signals_never_share_a_scope(review_root: Path) -> None:
    first = _map(review_root, label="sig-a", model="model-a", signal_id="sig-a")
    scope = str(first["scope_id"])
    _accept_age(scope)

    other = _map(review_root, label="sig-b", model="model-a", signal_id="sig-b")
    assert other["cache_hit"] is True
    assert other["request_key"] == first["request_key"]
    assert other["scope_id"] != scope
    assert _assignment_hash(first, "age") == _assignment_hash(other, "age")
    assert _assignment_hash(first, "sex") == _assignment_hash(other, "sex")
    assert _age_pick(str(other["scope_id"])) is None
    kept = _age_pick(scope)
    assert kept is not None
    assert kept["value"] == 80

    left = review_root / "reviews" / "scope" / scope
    right = review_root / "reviews" / "scope" / str(other["scope_id"])
    assert left.is_dir() and right.is_dir()
    assert left != right


def _note_hashes(artifact: dict[str, Any]) -> list[str]:
    return sorted(
        str(row.get("note_hash") or "")
        for row in artifact.get("notes") or []
        if isinstance(row, dict) and str(row.get("note_hash") or "")
    )


def test_note_change_with_the_same_candidates_opens_a_new_scope(review_root: Path) -> None:
    """A note-hash change moves the scope while every candidate set stays put."""
    first = _map(
        review_root,
        label="note-a",
        model="model-a",
        signal_id="sig-a",
        note_text="Earlier reading, not current proof.",
    )
    changed = _map(
        review_root,
        label="note-b",
        model="model-b",
        signal_id="sig-a",
        note_text="Family mention, not a current value.",
    )
    assert changed.get("cache_hit") is not True
    assert _assignment_hash(first, "age") == _assignment_hash(changed, "age")
    assert _assignment_hash(first, "sex") == _assignment_hash(changed, "sex")
    first_notes = _note_hashes(first)
    changed_notes = _note_hashes(changed)
    assert len(first_notes) == 1
    assert len(changed_notes) == 1
    assert first_notes != changed_notes
    assert changed["scope_id"] != first["scope_id"]


def test_two_patients_never_share_a_scope(review_root: Path) -> None:
    first = _map(review_root, label="patient-a", model="model-a", signal_id="sig-a", patient_id="p1")
    other = _map(review_root, label="patient-b", model="model-a", signal_id="sig-a", patient_id="p2")
    assert other["cache_hit"] is True
    assert other["request_key"] == first["request_key"]
    assert _assignment_hash(first, "age") == _assignment_hash(other, "age")
    assert _assignment_hash(first, "sex") == _assignment_hash(other, "sex")
    assert other["scope_id"] != first["scope_id"]


def test_empty_input_fallback_matches_the_candidate_scope_key(review_root: Path) -> None:
    """Empty input never reaches the publisher. Its scope is still the candidate key."""
    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping
    from mapping.kb import prepare_mapping_nodes
    from mapping.merge import merge_worker_results
    from mapping.review import review_scope_key

    def refuse(_spec: dict[str, Any]) -> ScriptedChatModel:
        raise AssertionError("empty input must not call the model")

    nodes = _nodes()
    with job_budget(1.0, run_path=review_root / "budgets" / "empty"):
        first = run_patient_mapping(
            [],
            nodes,
            model="model-a",
            patient_id="p-empty",
            signal_id="sig-empty",
            publish=True,
            llm_factory=refuse,
            prompt_version="V2",
            run_root=review_root / "work" / "empty",
        )
    assert first.get("empty_input") is True
    assert first.get("cache_hit") is not True
    prepared = prepare_mapping_nodes(nodes, None)
    merged = merge_worker_results([], prepared, documents=[], graph=None, content_only=False)
    assert merged.candidate_set_hashes.get("age")
    assert merged.candidate_set_hashes.get("sex")
    expected = review_scope_key(patient_id="p-empty", signal_id="sig-empty", merged=merged)
    assert_windows_component(str(first["scope_id"]))
    assert first["scope_id"] == expected

    with job_budget(1.0, run_path=review_root / "budgets" / "empty-hit"):
        hit = run_patient_mapping(
            [],
            nodes,
            model="model-a",
            patient_id="p-empty",
            signal_id="sig-empty",
            publish=True,
            llm_factory=refuse,
            prompt_version="V2",
            run_root=review_root / "work" / "empty-hit",
        )
    assert hit["cache_hit"] is True
    assert hit["scope_id"] == expected


def test_candidate_set_hash_order_does_not_change_the_scope() -> None:
    from mapping.merge import MergeResult
    from mapping.review import review_scope_key

    age_first = MergeResult(
        assignments=[],
        conflicts=[],
        notes=[],
        candidate_set_hashes={"age": "csh1:aaaa", "sex": "csh1:bbbb"},
    )
    sex_first = MergeResult(
        assignments=[],
        conflicts=[],
        notes=[],
        candidate_set_hashes={"sex": "csh1:bbbb", "age": "csh1:aaaa"},
    )
    assert review_scope_key(patient_id="p1", signal_id="sig-a", merged=age_first) == review_scope_key(
        patient_id="p1", signal_id="sig-a", merged=sex_first
    )


def test_cached_artifact_without_the_new_scope_serves_reasoning_and_picks(review_root: Path) -> None:
    """A pre-change artifact still sends reasoning to the folder the picks use.

    The cache hit publishes into ``review_scope_key`` and writes that id back.
    Reasoning reads the stored id, so the two stay on one folder.
    """
    from app.mapping_service import _load_artifact, _path_for, _save_artifact, artifact_for_signal
    from app.reasoning_cache import _reasoning_inputs
    from ecgpipeline.store_writer import read_json
    from reasoning.mapped_context import cache_view, values_rendered

    signal = "uploaded:p1/sig-a"
    first = _map(review_root, label="stored-scope", model="model-a", signal_id=signal)
    scope = str(first["scope_id"])
    _accept_age(scope)
    stored = _load_artifact(str(first["request_key"]))
    assert stored is not None
    assert stored["scope_id"] == scope
    spend = dict(stored.get("new_spend") or {})
    stale = "pre-sta394-old-scope"
    assert_windows_component(stale)
    stored["scope_id"] = stale
    _save_artifact(str(first["request_key"]), stored)
    assert read_json(_path_for(str(first["request_key"])))["scope_id"] == stale
    assert artifact_for_signal(signal)["scope_id"] == stale
    assert _age_pick(stale) is None

    hit = _map(review_root, label="stored-scope-hit", model="model-a", signal_id=signal)
    assert hit["cache_hit"] is True
    assert hit["scope_id"] == scope
    on_disk = read_json(_path_for(str(first["request_key"])))
    assert on_disk["scope_id"] == scope
    assert on_disk.get("cache_hit") is not True
    assert on_disk.get("new_spend") == spend

    loaded = artifact_for_signal(signal)
    assert loaded is not None
    assert loaded["scope_id"] == scope
    assert _age_pick(str(loaded["scope_id"]))["value"] == 80
    assert _age_pick(stale) is None
    picks_dir = review_root / "reviews" / "scope" / scope
    assert (picks_dir / "picks.json").is_file()
    assert not (review_root / "reviews" / "scope" / stale).exists()

    values, _items, _block = cache_view(signal, "", scope_id=str(loaded["scope_id"]), artifact=loaded)
    assert values.get("age") == 80
    stale_values, _, _ = cache_view(signal, "", scope_id=stale, artifact=loaded)
    assert stale_values.get("age") != 80
    inputs = _reasoning_inputs(signal, "kb-a", agent_version="V10", strategy="NeurokitDwt")
    assert inputs["values_rendered"] == values_rendered(values)


def _map_graph(
    root: Path,
    label: str,
    signal_id: str,
    graph_path: str,
    *,
    model: str = "model-a",
) -> dict[str, Any]:
    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping

    with job_budget(1.0, run_path=root / "budgets" / label):
        artifact = run_patient_mapping(
            _docs(SEX_FEMALE),
            _nodes(),
            model=model,
            patient_id=PATIENT,
            signal_id=signal_id,
            publish=True,
            llm_factory=_factory(SEX_FEMALE),
            graph_path=graph_path,
            run_root=root / "work" / label,
            prompt_version="V2",
        )
    assert artifact["status"] == "complete", artifact.get("reason") or artifact.get("lead_stopped_reason")
    return artifact


def test_stamp_records_only_the_current_graphs_path(review_root: Path) -> None:
    """A finished run records that graph's path, and a second graph keeps its own."""
    from app.mapping_service import _path_for, artifact_for_signal
    from ecgpipeline.store_writer import read_json

    signal = "uploaded:p1/sig-own"
    first = _map_graph(review_root, "own-a", signal, "kb/A.graphml")
    assert first.get("cache_hit") is not True
    assert first["graph_path"] == "kb/A.graphml"
    again = _map_graph(review_root, "own-a-hit", signal, "kb/A.graphml")
    assert again["cache_hit"] is True
    assert again["graph_path"] == "kb/A.graphml"
    other = _map_graph(review_root, "own-b", signal, "kb/B.graphml")
    assert other.get("cache_hit") is not True
    assert other["graph_path"] == "kb/B.graphml"
    assert other["request_key"] != first["request_key"]
    assert read_json(_path_for(str(first["request_key"])))["graph_path"] == "kb/A.graphml"
    assert read_json(_path_for(str(other["request_key"])))["graph_path"] == "kb/B.graphml"
    found_a = artifact_for_signal(signal, patient_id=PATIENT, graph_path="kb/A.graphml")
    found_b = artifact_for_signal(signal, patient_id=PATIENT, graph_path="kb/B.graphml")
    assert found_a is not None and found_a["graph_path"] == "kb/A.graphml"
    assert found_b is not None and found_b["graph_path"] == "kb/B.graphml"


def test_shared_legacy_hit_does_not_take_another_graphs_path(review_root: Path) -> None:
    """A pre-change artifact has no graph in its key. A hit must not stamp the caller."""
    from app.mapping_service import _load_artifact, _path_for, _save_artifact, artifact_for_signal
    from ecgpipeline.store_writer import read_json

    signal = "uploaded:p1/sig-legacy"
    legacy = _map_graph(review_root, "legacy", signal, "", model="model-legacy")
    key = str(legacy["request_key"])
    stored = _load_artifact(key)
    assert stored is not None
    stored.pop("graph_path", None)
    _save_artifact(key, stored)
    assert not str(read_json(_path_for(key)).get("graph_path") or "").strip()
    fingerprint = str(stored.get("document_digest") or stored.get("context_fingerprint") or "")
    hit = _map_graph(review_root, "legacy-hit", signal, "kb/B.graphml", model="model-legacy")
    assert hit["cache_hit"] is True
    assert hit["request_key"] == key
    assert not str(hit.get("graph_path") or "").strip()
    healed = read_json(_path_for(key))
    assert not str(healed.get("graph_path") or "").strip()
    for graph in ("kb/A.graphml", "kb/B.graphml"):
        found = artifact_for_signal(
            signal,
            patient_id=PATIENT,
            graph_path=graph,
            document_fingerprint=fingerprint,
        )
        assert found is not None
        assert not str(found.get("graph_path") or "").strip()
