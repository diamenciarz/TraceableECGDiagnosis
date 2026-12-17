"""STA-468: the evaluation delineation stamp carries the identity digest and Measurements read the consumed artifact.

Two digests, never mixed up:
  IDENTITY digest = output.delineator_identity.digest (59952216...): which delineator produced the beats.
  STAGE digest    = stage artifact digest (cac09299...): which stage artifact the run consumed.
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import pytest

if not (Path(__file__).resolve().parents[1] / "fixtures" / "caseB_rerun").is_dir():
    pytest.skip("needs private KB run fixtures tests/fixtures/caseB_rerun (not in the public release)", allow_module_level=True)

from reasoning.seed import seed_reasoning_run
from reasoning.report_measurements import build_measurement_sections, collect_measurement_rows
from reasoning.run_state import CASE_STORE
from reasoning.turn_loop import load_package_config
from symptom_detection.delineation_cache import clear_cache

ROOT = Path(__file__).resolve().parents[1] / "fixtures"
STAGE = json.loads((ROOT / "caseB_rerun" / "delineation_stage.json").read_text(encoding="utf-8"))
SIGNAL_ID = "dataset:demo/077c-t243"
IDENTITY_DIGEST = "59952216d54c245072e045e7207ae8609be870f46adf18ce48f7016ecfb4c31a"
STAGE_DIGEST = "cac09299b4c4d34d6b334c4bd5aae10ea43067e20d7a6bd0b574bd6dd5fb6cfd"
EMPTY_IDENTITY_KEY = "dk1:fbb00e9a9ae54509"
MEASURED = ("rate", "rhythm", "PR", "QRS", "QT", "QTc", "axis")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delineation")
    monkeypatch.setattr("symptom_detection.rule_cache.CACHE_DIR", tmp_path / "rules")
    clear_cache()
    yield
    clear_cache()


def _selected(output: dict[str, Any] | None = None) -> dict[str, Any]:
    selected = copy.deepcopy(output if output is not None else STAGE["output"])
    selected["digest"] = STAGE["digest"]
    return selected


def _seed(tmp_path: Path, selected: dict[str, Any], name: str = "run"):
    return seed_reasoning_run(
        tmp_path / name,
        graph_path="kb160701_Graph.graphml",
        graph_run_key="kb160701",
        recording_id=SIGNAL_ID,
        graph_root=ROOT / "caseB" / "real",
        config=load_package_config(),
        selected_delineation=selected,
        persist=False,
    )


def _mf9(run_dir: Path) -> dict[str, Any]:
    for line in (run_dir / "steps" / "delineation" / "record.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("digest") is not None or row.get("n_beats") is not None:
            return row
    raise AssertionError("no delineation step record")


def test_fixture_digests_are_what_the_spec_says():
    assert STAGE["output"]["delineator_identity"]["digest"] == IDENTITY_DIGEST, "identity digest of the artifact"
    assert STAGE["digest"] == STAGE_DIGEST, "stage digest of the artifact"


def test_ac1_stamp_mf9_and_measurements_on_real_artifact(tmp_path, caplog):
    caplog.set_level(logging.ERROR)
    state = _seed(tmp_path, _selected())
    case = state.read().payload(CASE_STORE)
    stamp = case["delineation_stamp"]
    assert stamp["delineator_identity_digest"] == IDENTITY_DIGEST, "identity digest in the stamp"
    assert stamp["delineation_key"] and stamp["delineation_key"] != EMPTY_IDENTITY_KEY, "key derives from the identity digest"
    assert stamp["n_samples"] == 10000
    assert _mf9(state.run_dir)["digest"] == IDENTITY_DIGEST, "MF9 carries the identity digest, not the stage digest"
    assert case["selected_delineation"]["digest"] == STAGE_DIGEST, "stage digest recorded in the case"
    rows = collect_measurement_rows(case)
    by_id = {row["id"]: row for row in rows}
    for ident in MEASURED:
        row = by_id[ident]
        assert row["display"] and "delineation stamp missing" not in row["display"], (ident, row["display"])
        assert row["status"] != "not_computed", (ident, row)
    _wnl, measurements = build_measurement_sections(case, beats=11)
    assert "delineation stamp missing" not in json.dumps(measurements)
    assert not [r for r in caplog.records if "no delineation stamp" in r.getMessage()]
    # Beats came from the consumed artifact (stage digest), not a cache.
    assert case["selected_delineation"]["digest"] == STAGE_DIGEST


def test_ac2_measurements_do_not_depend_on_the_global_cache(tmp_path, monkeypatch):
    state = _seed(tmp_path, _selected())
    clear_cache()
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "empty_cache")
    rows = {row["id"]: row for row in collect_measurement_rows(state.read().payload(CASE_STORE))}
    for ident in MEASURED:
        assert rows[ident]["status"] != "not_computed", (ident, rows[ident])
        assert "stamp missing" not in rows[ident]["display"], ident


def test_ac3_artifacts_differing_only_in_identity_digest_get_different_keys(tmp_path):
    other = copy.deepcopy(STAGE["output"])
    other["delineator_identity"]["digest"] = "ab" * 32
    key_a = _seed(tmp_path, _selected(), "a").read().payload(CASE_STORE)["delineation_stamp"]["delineation_key"]
    key_b = _seed(tmp_path, _selected(other), "b").read().payload(CASE_STORE)["delineation_stamp"]["delineation_key"]
    assert key_a != key_b, "keys must differ when only the identity digest differs"


def test_ac4_artifact_without_identity_digest_raises_on_evaluation_path(tmp_path):
    broken = copy.deepcopy(STAGE["output"])
    broken["delineator_identity"].pop("digest")
    with pytest.raises(ValueError, match="identity digest"):
        _seed(tmp_path, _selected(broken))
