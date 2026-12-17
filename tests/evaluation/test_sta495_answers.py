"""STA-495: headless answers for ``evaluate rerun``. Rules-only; no model, no network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from app.rerun_answers import AnswersError, apply_answers, load_answers, requested_digest, resolve_answers_path

ABOVE = "troponin_above_99th_percentile_url"
RISE = "troponin_rising_or_falling"
LEAVES = [ABOVE, RISE, "age"]


def _write(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_only_present_keys_apply_and_the_stamp_is_a_digest() -> None:
    values, stamp = apply_answers({"age": 61}, {ABOVE: True})
    assert values == {"age": 61, ABOVE: True}  # RISE absent from the file: unchanged
    assert stamp["answered"] is True
    assert stamp["answers_applied"] == [ABOVE]
    assert len(stamp["answers_digest"]) == 64
    assert stamp["answers_digest"] == apply_answers({"age": 61}, {ABOVE: True})[1]["answers_digest"]


def test_mapped_field_is_skipped_and_reported_by_default() -> None:
    values, stamp = apply_answers({ABOVE: False}, {ABOVE: True, RISE: True})
    assert values == {ABOVE: False, RISE: True}
    assert stamp["answers_applied"] == [RISE]
    assert stamp["answers_skipped"] == [{"field": ABOVE, "reason": "already_mapped", "mapped": False, "answered": True}]
    assert stamp["answers_overridden"] == []


def test_override_mapped_applies_and_records_old_and_new() -> None:
    values, stamp = apply_answers({ABOVE: False}, {ABOVE: True}, override_mapped=True)
    assert values == {ABOVE: True}
    assert stamp["answers_overridden"] == [{"field": ABOVE, "mapped": False, "answered": True}]
    assert stamp["answers_skipped"] == []


def test_non_bool_and_unknown_names_are_refused_whole(tmp_path: Path) -> None:
    for payload, needle in (
        ({"values": {ABOVE: "yes"}}, "true or false"),
        ({"values": {ABOVE: 1}}, "true or false"),
        ({"values": {ABOVE: True, "not_a_node": True}}, "unknown Patient node"),
        ({"answers": {}}, "values"),
    ):
        with pytest.raises(AnswersError, match=needle):
            load_answers(str(_write(tmp_path / "a.json", payload)), LEAVES)
    assert load_answers(str(_write(tmp_path / "ok.json", {"values": {ABOVE: True}})), LEAVES) == {ABOVE: True}


def test_windows_style_path_arguments_are_accepted(tmp_path: Path) -> None:
    f = _write(tmp_path / "answers.json", {"values": {RISE: True}})
    backslashed = str(f).replace("/", "\\")  # \tmp\...\answers.json
    assert resolve_answers_path(backslashed) == f
    assert resolve_answers_path("C:" + backslashed) == f
    assert resolve_answers_path('"C:' + backslashed + '"') == f
    assert resolve_answers_path("C:\\runs\\a.json", windows=True).name == "a.json"
    assert load_answers("C:" + backslashed, LEAVES) == {RISE: True}
    # A BOM from PowerShell does not break the read.
    f.write_bytes(b"\xef\xbb\xbf" + json.dumps({"values": {RISE: True}}).encode())
    assert load_answers(str(f), LEAVES) == {RISE: True}


def test_rerun_validates_before_any_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ecgpipeline import cli_eval

    started: list[Any] = []
    monkeypatch.setattr(cli_eval, "_show_es2", lambda folder: {"setup": {"setup_id": "s", "kb": "kb.graphml"}})
    monkeypatch.setattr("app.evaluation_job.start_job", lambda *a, **k: started.append(k) or {"folder": "f"})
    monkeypatch.setattr(cli_eval, "_print", lambda *a, **k: None)
    monkeypatch.setattr("app.graph_service.validate_graph_path", lambda kb, root: kb)
    monkeypatch.setattr("app.patient_assignment.leaf_patient_nodes", lambda path: [{"node_name": n} for n in LEAVES])
    monkeypatch.setattr("ecgpipeline.cli_app._roots", lambda: (tmp_path, tmp_path, tmp_path))

    def args(path: str, override: bool = False) -> argparse.Namespace:
        return argparse.Namespace(folder="x", test="077c-t243", cost_limit=None, json=False, answers=path, override_mapped=override)

    bad = _write(tmp_path / "bad.json", {"values": {ABOVE: "true"}})
    with pytest.raises(ValueError, match="true or false"):
        cli_eval.cmd_evaluate_rerun(args(str(bad)))
    assert started == []  # nothing ran, nothing partially applied

    good = _write(tmp_path / "good.json", {"values": {ABOVE: True, RISE: True}})
    cli_eval.cmd_evaluate_rerun(args("C:" + str(good).replace("/", "\\"), override=True))
    (kw,) = started
    assert kw["answers"] == {"values": {ABOVE: True, RISE: True}, "override_mapped": True}


def test_answers_change_the_rules_stage_key() -> None:
    from evaluation.setup import rules_dependencies, stage_key

    base = dict(delineation_output_digest="d", mapping_projection_digest="m", kb_hash="k", scripts_hash="s")
    plain = stage_key(rules_dependencies(**base))
    answered = stage_key(rules_dependencies(**base, answers_digest=requested_digest({ABOVE: True}, False)))
    assert plain != answered
    assert "answers_digest" not in rules_dependencies(**base)


def test_answered_rows_are_stamped_and_excluded_from_totals(tmp_path: Path) -> None:
    from app.evaluation_job import _public_attempt_row, _run_totals

    stamp = apply_answers({}, {ABOVE: True, RISE: True})[1]
    outcome = {
        "status": "complete",
        "attempt_id": "a1",
        "result": {"stages": {"rules": {"output": {"status": "complete", **stamp}}, "scores": {"output": {}}}},
    }
    row = _public_attempt_row("077c-t243", outcome)
    assert row["answered"] is True
    assert row["answers_digest"] == stamp["answers_digest"]
    assert row["answers_applied"] == sorted([ABOVE, RISE])
    plain = _public_attempt_row("other", {**outcome, "result": {"stages": {"rules": {"output": {"status": "complete"}}}}})
    assert "answered" not in plain

    from app.evaluation_service import SubtypeIndex

    passed = {"verdict": "pass", "called": [], "checks": {}}
    rows = [
        {**row, "status": "complete", "free": passed, "set": "tune"},
        {"signal_id": "other", "status": "complete", "free": passed, "set": "tune"},
    ]
    totals, _ = _run_totals(rows, run_dir=tmp_path, index=SubtypeIndex())
    assert totals["free_pass"] == 1  # the answered STEMI is not counted as model recall
    assert totals["answered_excluded"] == ["077c-t243"]


def _answered_stage_payload(answered: bool, attempt_id: str) -> dict[str, Any]:
    rule = {"value": True, "resulting_diagnoses": ["stemi"]}
    out: dict[str, Any] = {"status": "complete", "rules": {"visualization": [rule]}}
    if answered:
        out.update(apply_answers({}, {ABOVE: True, RISE: True})[1])
    return {"attempt_id": attempt_id, "status": "complete", "result": {"stages": {"rules": {"output": out}}}}


def test_answered_attempt_is_not_auto_selected_and_stays_out_of_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A doctor-answered STEMI must not count as model output. Removing either exclusion fails this."""
    from evaluation import attempt_store
    from evaluation.arm_agreement import compare_selected_arms

    # (a) auto-selection: the finish_attempt call in experiment_run passes select=False for an answered result.
    answered = _answered_stage_payload(True, "a1")
    plain = _answered_stage_payload(False, "a2")
    assert attempt_store.attempt_is_answered(answered) is True
    assert attempt_store.attempt_is_answered(plain) is False
    from app.experiment_run import should_auto_select

    assert should_auto_select("complete", plain["result"]) is True
    assert should_auto_select("complete", answered["result"]) is False
    assert should_auto_select("failed", plain["result"]) is False

    # (b) agreement: the answered "other" attempt is left out of the numbers and reported.
    shared = {
        "dataset_namespace": "ludb", "cohort_record_ids": ["r1"], "import_fingerprint": "fp",
        "split_fingerprint": "sp", "kb_hash": "kb", "kb_locator": "demo.graphml", "mode": "rules_only",
        "agents": {"reasoning": {"version": "V9", "model": "frozen"}}, "preclose": {"enabled": False},
        "execution_profile": "standard",
    }
    expert = {**shared, "setup_id": "gt", "setup_digest": "d-gt", "arm": "GroundTruthLudb",
              "delineator": {"strategy": "GroundTruthLudb", "package_version": "beat-ir-2", "adapter_revision": "beat-ir-2"}}
    other = {**shared, "setup_id": "oe", "setup_digest": "d-oe", "arm": "OpenEcg",
             "delineator": {"strategy": "OpenEcg", "package_version": "0.11.0"}}

    def run(other_payload: dict[str, Any]) -> dict[str, Any]:
        def fake(root: Any, digest: str, **kw: Any) -> dict[str, Any]:
            return _answered_stage_payload(False, "gt-a") if digest == "d-gt" else other_payload

        monkeypatch.setattr(attempt_store, "selected_attempt", fake)
        return compare_selected_arms(tmp_path, [expert, other])

    counted = run(plain)
    assert [r["both_present"] for r in counted["rows"]] == [1]
    assert counted["answered_excluded"] == []

    excluded = run(answered)
    assert excluded["rows"] == []  # nothing scored: the answered STEMI is not model output
    assert excluded["answered_excluded"] == [{"setup_id": "oe", "record_id": "r1", "side": "other"}]



def test_compute_rules_stamps_the_payload_with_the_answer_stamp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The stamp reaches the stored rules payload; without payload.update(answer_stamp) this fails."""
    import app.evaluation_job as job

    seen: dict[str, Any] = {}

    def fake_eval(**kw: Any) -> dict[str, Any]:
        seen["values"] = kw["patient_values"]
        return {"rules": {"visualization": []}}

    monkeypatch.setattr("app.graph_service.validate_graph_path", lambda kb, root: tmp_path / "kb.graphml")
    monkeypatch.setattr("app.patient_assignment.leaf_patient_nodes", lambda path: [{"node_name": n} for n in LEAVES])
    monkeypatch.setattr("app.patients.documents_for_signal", lambda *a, **k: [])
    monkeypatch.setattr("app.signal_service.evaluate_signal_against_graph", fake_eval)
    monkeypatch.setattr("ecgpipeline.llm_settings.connection_for", lambda name: argparse.Namespace(model="m"))
    artifact = {"status": "complete", "rules_projection": {"values": {"age": 61}}}
    common = dict(kb="kb.graphml", signal_id="s", graph_root=tmp_path, signal_root=tmp_path, uploaded_root=tmp_path,
                  strategy=None, mapping_artifact=artifact)
    payload = job.compute_rules(**common, answers={"values": {ABOVE: True}})
    assert payload["answered"] is True
    assert len(payload["answers_digest"]) == 64
    assert seen["values"][ABOVE] is True
    plain = job.compute_rules(**common)
    assert "answered" not in plain and "answers_digest" not in plain
