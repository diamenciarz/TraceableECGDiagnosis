"""STA-291: score key, stage-key goldens, app keys, Windows writes, KB comparison."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from tests.evaluation.test_sta291_expert_fiducials import (
    SIGNAL_ID,
    _block,
    _delete_label_after_identity,
    _Env,
    _set_label,
    _write_ludb,
)
from tests.evaluation.test_sta377_378 import _run
from tests.viewer import test_sta422_loading_key as _loading
from tests.viewer.test_sta422_loading_key import _keys, _label, _reasoning_fields

# The shared fixture is re-exported by assignment so pytest finds it here.
env = _loading.env

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
REPO = Path(__file__).resolve().parents[2]


# -- AC1: honest score key ---------------------------------------------------


def _stages(env_: _Env, row: dict) -> dict:
    from ecgpipeline.store_writer import read_json

    return read_json(Path(row["folder"]) / "result.json")["result"]["stages"]


def test_score_reads_the_label_once(tmp_path, monkeypatch):
    from app.evaluation_job import score_from_label_file

    label = _write_ludb(tmp_path, _block())
    reads: list[str] = []
    original = Path.read_text

    def spy(self, *args, **kwargs):
        if self.name == "label.json":
            reads.append(str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    scored = score_from_label_file(label, {"status": "complete", "rules": []})
    assert scored["status"] in {"complete", "unknown", "incomplete"}
    assert len(reads) == 1


def test_score_key_follows_the_label_the_score_read(tmp_path, monkeypatch):
    import app.evaluation_job as job
    from evaluation.setup import score_dependencies, stage_key

    env_ = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    real = job._label_fingerprint

    def racing(*args, **kwargs):
        found = real(*args, **kwargs)
        _set_label(env_, _block(), diagnoses=[{"id": "1", "label": "DxTrue"}, {"id": "2", "label": "DxFalse"}])
        return found

    monkeypatch.setattr(job, "_label_fingerprint", racing)
    row = env_.run()
    assert row["status"] == "complete", row.get("failure")
    stages = _stages(env_, row)
    output = stages["scores"]["output"]
    read_fp = output["label_fingerprint"]
    assert read_fp
    prediction = {name: stages[name]["digest"] for name in ("rules",) if stages.get(name, {}).get("digest")}
    manifest = env_.setup
    expected = stage_key(score_dependencies(
        prediction_digests=prediction,
        label_fingerprint=read_fp,
        label_map_digest=str(manifest.get("label_map_digest") or ""),
        cohort_fingerprint=str(manifest.get("split_fingerprint") or ""),
        split_fingerprint=str(manifest.get("split_fingerprint") or ""),
    ))
    assert stages["scores"]["key"] == expected


def test_planted_score_with_another_fingerprint_is_a_miss(tmp_path, monkeypatch):
    import app.evaluation_job as job
    from app.experiment_run import _save_shared_stage
    from evaluation.setup import artifact_digest

    env_ = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    calls: list[int] = []
    original = job.score_from_label_file

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(job, "score_from_label_file", counting)
    row = env_.run()
    assert row["status"] == "complete" and len(calls) == 1
    key = _stages(env_, row)["scores"]["key"]
    assert env_.run()["status"] == "complete" and len(calls) == 1  # a clean entry is a hit
    stored = _stages(env_, row)["scores"]["output"]
    planted = {**{k: v for k, v in stored.items() if k != "cache_hit"}, "label_fingerprint": "sha256:planted"}
    _save_shared_stage(env_.root, key, planted, artifact_digest(planted))
    assert env_.run()["status"] == "complete"
    assert len(calls) == 2


# -- AC4: stage-key goldens --------------------------------------------------


def _golden() -> dict:
    return json.loads((FIXTURES / "sta291_stage_keys_master.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", sorted(_golden()))
def test_non_gt_stage_keys_equal_master(case):
    from evaluation.setup import delineation_stage_key

    row = _golden()[case]
    found = delineation_stage_key(**row["inputs"])
    assert found.key == row["key"]
    assert found.master_key == row["master_key"]
    assert "expert_fiducial_hash" not in found.dependencies


@pytest.mark.parametrize("strategy", ["GroundTruthLudb", "ground_truth"])
@pytest.mark.parametrize("pinned", [False, True])
def test_gt_stage_keys_carry_the_hash_in_both_keys(strategy, pinned):
    from evaluation.setup import delineation_stage_key

    inputs = dict(_golden()["NeurokitDwt/pinned" if pinned else "NeurokitDwt/unpinned"]["inputs"], strategy=strategy)
    blind = delineation_stage_key(**inputs)
    one = delineation_stage_key(**inputs, expert_fiducial_hash="gt1:aaaa")
    two = delineation_stage_key(**inputs, expert_fiducial_hash="gt1:bbbb")
    assert len({blind.key, one.key, two.key}) == 3
    assert len({blind.master_key, one.master_key, two.master_key}) == 3
    assert one.dependencies["expert_fiducial_hash"] == "gt1:aaaa"


def test_run_record_stores_under_the_factored_key(tmp_path, monkeypatch):
    env_ = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    row = env_.run()
    found = env_.stage_keys[0][1]
    assert _stages(env_, row)["delineation"]["key"] == found.key
    assert found.key != found.master_key


# -- AC3: app keys -----------------------------------------------------------


GT_STRATEGIES = ["GroundTruthLudb", "ground_truth"]


def _gt_label(env: dict, onset: int) -> None:
    _label(env["label"], delineation={"II": {"R_onsets": [onset], "R_peaks": [80], "R_offsets": [90]}})


@pytest.mark.parametrize("strategy", GT_STRATEGIES)
def test_app_keys_follow_the_block_and_not_loading(env, strategy):
    from symptom_detection import delineation_cache as dc
    from evaluation.ground_truth import expert_fiducials
    from ecgpipeline.content_hash import ground_truth_delineation_hash

    _gt_label(env, 70)
    before = _keys(env, strategy)
    resolved_before = dc._resolve_key("uploaded:demo/rec", strategy)
    assert before["delineation_key_for"] == before["cache_key"]
    assert resolved_before["inputs"]["ground_truth_hash"] == ground_truth_delineation_hash(
        expert_fiducials(env["label"].parent)[0]
    )
    assert resolved_before["ground_truth_block"] == expert_fiducials(env["label"].parent)[0]
    fields_before = _reasoning_fields(env, strategy)
    _gt_label(env, 71)
    after = _keys(env, strategy)
    resolved_after = dc._resolve_key("uploaded:demo/rec", strategy)
    assert after["cache_key"] != before["cache_key"]
    assert after["delineation_key_for"] == after["cache_key"]
    assert after["rule_key"] != before["rule_key"]
    assert _reasoning_fields(env, strategy)["delineation_key"] != fields_before["delineation_key"]
    assert _reasoning_fields(env, strategy)["rules_key"] != fields_before["rules_key"]
    assert resolved_after["loading"] == resolved_before["loading"]


def test_other_strategies_ignore_the_block(env):
    _gt_label(env, 70)
    before = _keys(env, "NeurokitDwt")
    _gt_label(env, 71)
    assert _keys(env, "NeurokitDwt") == before


def test_explicit_block_wins_in_the_resolver(env):
    from symptom_detection import delineation_cache as dc

    _gt_label(env, 70)
    explicit = {"II": {"R_onsets": [99]}}
    on_disk = dc._resolve_key("uploaded:demo/rec", "GroundTruthLudb")
    given = dc._resolve_key("uploaded:demo/rec", "GroundTruthLudb", ground_truth_block=explicit)
    assert given["key"] != on_disk["key"]
    assert given["loading"] == on_disk["loading"]
    # A non-object block reads as the empty block.
    assert dc._resolve_key("uploaded:demo/rec", "GroundTruthLudb", ground_truth_block=[])["key"] == dc._resolve_key(
        "uploaded:demo/rec", "GroundTruthLudb", ground_truth_block={}
    )["key"]


def test_reasoning_cache_format_is_unchanged():
    from app.cache_keys import APP_REASONING_INPUT_FIELDS
    from app.reasoning_cache import REASONING_CACHE_VERSION

    assert REASONING_CACHE_VERSION == 3
    assert APP_REASONING_INPUT_FIELDS == (
        "signal_content", "documents_hash", "kb_hash", "model_id", "prompt_version",
        "delineation_key", "values_key", "rules_key", "labels_digest", "annotations_hash",
    )


# -- AC6: Windows ------------------------------------------------------------


def test_expert_fiducials_with_spaces_and_non_ascii(tmp_path):
    from evaluation.ground_truth import expert_fiducials, load_label

    folder = tmp_path / "récord 96 ü ж"
    folder.mkdir()
    (folder / "label.json").write_text(json.dumps({"delineation": {"II": {"R_peaks": [1]}}, "note": "ü"}, ensure_ascii=False), encoding="utf-8")
    block, digest = expert_fiducials(folder)
    assert block == {"II": {"R_peaks": [1]}} and digest.startswith("gt1:")
    assert load_label(folder)["note"] == "ü"


def test_label_path_resolves_a_backslash_id(tmp_path, monkeypatch):
    from app.evaluation_job import _label_path

    env_ = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    forward = _label_path(SIGNAL_ID, tmp_path / "signals", tmp_path / "uploaded")
    backslash = _label_path("dataset:ludb\\96", tmp_path / "signals", tmp_path / "uploaded")
    assert forward == backslash == env_.label


def test_save_label_json_retries_a_denied_replace(tmp_path, monkeypatch):
    from ecgpipeline import atomic_io
    from evaluation.common import save_label_json

    monkeypatch.setattr(atomic_io, "_REPLACE_WAIT_S", 0.0)
    target = tmp_path / "ü space" / "label.json"
    target.parent.mkdir()
    target.write_text("{}", encoding="utf-8")
    real = os.replace
    calls: list[int] = []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError("denied")
        return real(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", flaky)
    payload = {"name": "ü", "delineation": {"II": {"R_peaks": [1, 2]}}}
    save_label_json(target, payload)
    assert len(calls) == 3
    assert target.read_bytes() == (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    assert list(target.parent.glob("*.tmp")) == []


# -- AC7: KB comparison ------------------------------------------------------


def _summary(env_: _Env) -> dict:
    return _run(env_.tmp_path, env_.setup, [{"signal_id": SIGNAL_ID, "step": "rules"}])


def _publish(left: dict, right: dict, tmp_path: Path) -> dict:
    from app.evaluation_job import publish_kb_comparison

    out = publish_kb_comparison(left, right, run_dir=tmp_path / "cmp")
    return out["totals"]["kb_delta"]


def test_compare_kb_refuses_mixed_fiducials_and_unknown_inputs(tmp_path, monkeypatch):
    env_ = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    left = _summary(env_)
    same = _summary(env_)
    _set_label(env_, _block(71))
    moved = _summary(env_)
    assert left["tests"][0]["cells"]["delineation"]["cache_key"]

    compared = _publish(left, same, tmp_path)
    assert compared["status"] == "compared" and "skipped_records" not in compared
    stripped_l, stripped_r = copy.deepcopy(left), copy.deepcopy(same)
    for summary in (stripped_l, stripped_r):
        for row in summary["tests"]:
            row.pop("cells", None)
    from evaluation.diagnosis_metrics import compare_kb

    master_like = compare_kb(stripped_l, stripped_r)
    assert compared["deltas"] == master_like["deltas"]
    assert compared["changed_rules"] == master_like["changed_rules"]

    refused = _publish(left, moved, tmp_path)
    assert refused["status"] == "refused" and refused["reason"].startswith("delineation_inputs_differ")

    no_cells = copy.deepcopy(same)
    no_cells["tests"][0].pop("cells")
    unknown = _publish(left, no_cells, tmp_path)
    assert unknown["status"] == "refused" and unknown["reason"].startswith("delineation_inputs_unknown")

    empty_key = copy.deepcopy(same)
    empty_key["tests"][0]["cells"]["delineation"]["cache_key"] = ""
    assert _publish(left, empty_key, tmp_path)["reason"].startswith("delineation_inputs_unknown")

    # differ wins over unknown across two shared ids.
    pair_l, pair_r = copy.deepcopy(left), copy.deepcopy(moved)
    extra_l = copy.deepcopy(left["tests"][0])
    extra_r = copy.deepcopy(moved["tests"][0])
    extra_l["signal_id"] = extra_l["id"] = extra_r["signal_id"] = extra_r["id"] = "dataset:ludb/aaa"
    extra_r.pop("cells")
    pair_l["tests"].insert(0, extra_l)
    pair_r["tests"].insert(0, extra_r)
    assert _publish(pair_l, pair_r, tmp_path)["reason"].startswith("delineation_inputs_differ")

    # Empty ``cells`` counts as having cells, with no delineation cell: a skip.
    empty_l, empty_r = copy.deepcopy(left), copy.deepcopy(same)
    empty_l["tests"][0]["cells"] = {}
    empty_r["tests"][0]["cells"] = {}
    skipped = _publish(empty_l, empty_r, tmp_path)
    assert skipped["status"] == "compared"
    assert [item["id"] for item in skipped["skipped_records"]] == [SIGNAL_ID]


def test_compare_kb_skips_a_side_whose_label_vanished(tmp_path, monkeypatch):
    env_ = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    left = _summary(env_)
    _delete_label_after_identity(env_, monkeypatch)
    right = _summary(env_)
    assert right["tests"][0]["cells"] == {}
    compared = _publish(left, right, tmp_path)
    assert compared["status"] == "compared", compared["reason"]
    assert compared["skipped_records"] == [
        {"id": SIGNAL_ID, "reason": "delineation did not complete on the right side"}
    ]


# -- AC8: fingerprint golden -------------------------------------------------


def test_fingerprint_matches_master_for_every_tracked_label():
    from app.evaluation_job import _label_fingerprint_at
    from fastapi import HTTPException

    golden = json.loads((FIXTURES / "sta291_label_fingerprints_master.json").read_text(encoding="utf-8"))
    assert len(golden) == 260
    for rel, expected in golden.items():
        path = REPO / rel
        try:
            found = _label_fingerprint_at("x", path)
        except HTTPException as exc:
            assert exc.status_code == 409
            found = "409"
        assert found == expected, rel


def test_fingerprint_synthetic_labels(tmp_path):
    from app.evaluation_job import _label_fingerprint_at
    from ecgpipeline.portable_paths import full_digest
    from fastapi import HTTPException

    for name, text, expected in (
        ("meta", json.dumps({"fs": 500}), full_digest({"diagnostic": False})),
        ("dx", json.dumps({"diagnoses": [{"id": "1", "label": "A"}]}), None),
    ):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "label.json").write_text(text, encoding="utf-8")
        found = _label_fingerprint_at("x", folder / "label.json")
        assert found == (expected or found)
    for name, text in (("list", "[]"), ("bad", "{nope"), ("null", "null")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "label.json").write_text(text, encoding="utf-8")
        with pytest.raises(HTTPException) as info:
            _label_fingerprint_at("x", folder / "label.json")
        assert info.value.status_code == 409
