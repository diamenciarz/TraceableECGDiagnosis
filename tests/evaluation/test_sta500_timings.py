"""STA-500: ``timings.jsonl`` on the real evaluation wiring (scripted transport, no paid model)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ecgpipeline import step_records
from tests.evaluation.test_caseB_step_records import _run_job

KEYS = {"step", "parent", "record_id", "start", "end", "duration_s", "status", "cache_hit"}


def _timings(job_dir: Path) -> list[dict]:
    path = job_dir / "timings.jsonl"
    assert path.is_file(), "the job wrote no timings.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture()
def run(tmp_path: Path, monkeypatch):
    return _run_job(tmp_path, monkeypatch)


def test_job_timings_have_every_step_nested_and_ordered(run) -> None:
    job_dir, _attempt = run
    rows = _timings(job_dir)
    assert all(set(row) == KEYS for row in rows)
    by_step: dict[str, list[dict]] = {}
    for row in rows:
        by_step.setdefault(row["step"], []).append(row)
    present = set(by_step)
    expected = {
        "mapping",
        "delineation",
        "rules",
        "open_questions_ready",
        "reasoning",
        "qualifier_phase",
        "context_tabs",
        "lead",
        "signal_flags",
        "signal_check_agent",
        "report_generation",
        "fallback_report",
        "judge",
    }
    assert expected <= present, sorted(expected - present)
    # the no-op timers are gone
    assert "report" not in present
    for row in rows:
        assert row["start"] <= row["end"] and row["duration_s"] >= 0
        assert row["status"] in {"ok", "error"}
        assert row["record_id"] == "dataset:synth/rec1"
    for name in ("mapping", "delineation", "rules", "reasoning", "judge"):
        assert by_step[name][0]["parent"] is None
    for name in (
        "qualifier_phase",
        "context_tabs",
        "lead",
        "signal_flags",
        "signal_check_agent",
        "report_generation",
        "fallback_report",
    ):
        assert {row["parent"] for row in by_step[name]} == {"reasoning"}, name
    # a child span sits inside its phase's window
    phase = by_step["reasoning"][0]
    for name in ("lead", "context_tabs", "qualifier_phase", "report_generation"):
        for row in by_step[name]:
            assert phase["start"] <= row["start"] and row["end"] <= phase["end"], name
    # report_generation is the write_report .. submit span, never the post-loop scaffold write
    # This scripted lead never submits, so the report was started and not accepted: it closes as an error.
    report = by_step["report_generation"][0]
    assert report["status"] == "error"
    # stage order
    order = [row["step"] for row in rows if row["step"] in {"mapping", "delineation", "rules", "open_questions_ready", "reasoning", "judge"}]
    assert order.index("rules") < order.index("open_questions_ready") < order.index("reasoning") < order.index("judge")


def test_open_questions_ready_is_one_zero_length_mark_after_rules_before_reasoning(run) -> None:
    job_dir, _ = run
    rows = _timings(job_dir)
    marks = [row for row in rows if row["step"] == "open_questions_ready"]
    assert len(marks) == 1
    mark = marks[0]
    assert mark["start"] == mark["end"] and mark["duration_s"] == 0
    rules = next(row for row in rows if row["step"] == "rules")
    reasoning = next(row for row in rows if row["step"] == "reasoning")
    mapping = next(row for row in rows if row["step"] == "mapping")
    assert rules["end"] <= mark["start"] <= reasoning["start"]
    assert mapping["end"] <= rules["start"]
    assert mark["start"] != mapping["end"]  # never at mapping end
    assert rows.index(mark) > rows.index(rules)
    assert rows.index(mark) < rows.index(reasoning)  # the reasoning row closes last


def test_delineation_cache_hit_is_real(run, tmp_path: Path, monkeypatch) -> None:
    job_dir, _ = run
    rows = _timings(job_dir)
    delineation = next(row for row in rows if row["step"] == "delineation")
    # The fixture's window cache covers the analysis window and nothing is forced: a hit.
    assert delineation["cache_hit"] is True


def test_failed_span_still_closes_with_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        with step_records.timings_scope(tmp_path, record_id="r"):
            with step_records.timed("outer", parent=None):
                with step_records.timed("inner"):
                    raise RuntimeError("boom")
    rows = [json.loads(line) for line in (tmp_path / "timings.jsonl").read_text().splitlines()]
    assert [(row["step"], row["parent"], row["status"]) for row in rows] == [
        ("inner", "outer", "error"),
        ("outer", None, "error"),
    ]
    assert all(set(row) == KEYS for row in rows)


def test_cancelled_span_closes_with_error(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        with step_records.timed("work", parent=None, folder=tmp_path):
            raise KeyboardInterrupt
    (row,) = step_records.read_timings(tmp_path)
    assert row["status"] == "error" and row["end"] >= row["start"]


def _raise_on_timing_write(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise OSError("sharing violation")

    monkeypatch.setattr(step_records, "append_text", boom)


def test_timing_write_error_does_not_abort_successful_step(tmp_path: Path, monkeypatch) -> None:
    _raise_on_timing_write(monkeypatch)

    def step() -> str:
        with step_records.timed("work", parent=None, folder=tmp_path):
            return "ok"

    assert step() == "ok"
    assert not (tmp_path / "timings.jsonl").exists()


def test_timing_write_error_does_not_replace_original_exception(tmp_path: Path, monkeypatch) -> None:
    _raise_on_timing_write(monkeypatch)

    def step() -> None:
        with step_records.timed("work", parent=None, folder=tmp_path):
            raise RuntimeError("original")

    with pytest.raises(RuntimeError, match="original") as caught:
        step()
    assert type(caught.value) is RuntimeError
    assert not isinstance(caught.value, OSError)
    assert "sharing violation" not in str(caught.value)


def test_timing_write_error_does_not_abort_mark(tmp_path: Path, monkeypatch) -> None:
    _raise_on_timing_write(monkeypatch)
    step_records.mark("open_questions_ready", parent="rules", folder=tmp_path)
    assert not (tmp_path / "timings.jsonl").exists()


# --- reasoning sub-stages on the real wiring (scripted models only) -------------


def _read(folder: Path) -> list[dict]:
    return step_records.read_timings(folder)


def test_report_generation_spans_first_write_report_to_accepted_submit(tmp_path: Path) -> None:
    from reasoning.harness import ScriptedChatModel, run_dry_v5, seed_zero_beat_run, zero_beat_submit_script
    from reasoning.run_state import discard_reasoning_run_state
    from reasoning.run_state import REPORT_STORE

    state, _fixture = seed_zero_beat_run(tmp_path / "run")
    folder = tmp_path / "timings"
    try:
        with step_records.timings_scope(folder, record_id="r1"):
            with step_records.timed("reasoning", parent=None):
                run_dry_v5(
                    state,
                    ScriptedChatModel(responses=zero_beat_submit_script()),
                    via="package",
                    agent_name="V8",
                    recording_id="uploaded:demo/zero_beat_039c",
                )
        assert state.read().payload(REPORT_STORE).get("submitted") is True
        rows = _read(folder)
        by = {row["step"]: row for row in rows}
        assert {"reasoning", "signal_flags", "signal_check_agent", "qualifier_phase", "context_tabs", "lead", "report_generation", "fallback_report"} <= set(by)
        assert by["report_generation"]["status"] == "ok"
        lead, report = by["lead"], by["report_generation"]
        assert lead["start"] <= report["start"] and report["end"] <= lead["end"]
        # it starts at the first report-writing call, so it is shorter than the lead
        assert report["duration_s"] < lead["duration_s"]
        assert all(row["parent"] == "reasoning" for row in rows if row["step"] != "reasoning")
        assert [row["step"] for row in rows].index("report_generation") < [row["step"] for row in rows].index("reasoning")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_tree_workers_each_get_a_span_under_reasoning(tmp_path: Path, monkeypatch) -> None:
    from reasoning.run_state import discard_reasoning_run_state
    from tests.reasoning.test_sta360_wait_for_workers import _run

    folder = tmp_path / "timings"
    with step_records.timings_scope(folder, record_id="r1"):
        with step_records.timed("reasoning", parent=None):
            _lead, state = _run(tmp_path / "w", {"Alpha_Block": 0.02, "Beta_Block": 0.02, "Gamma_Block": 0.02}, monkeypatch)
    try:
        trees = [row for row in _read(folder) if row["step"] == "tree_worker"]
        assert len(trees) >= 3
        assert {row["parent"] for row in trees} == {"reasoning"}
        assert all(row["start"] <= row["end"] for row in trees)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_qualifier_judges_inherit_the_qualifier_phase_across_pool_threads(tmp_path: Path) -> None:
    from reasoning.run_state import discard_reasoning_run_state
    from tests.reasoning.test_caseB_qualifier_judge import _answer, _judge, _phase, _setup

    graph, state = _setup(tmp_path / "q", ["q_a", "q_b", "q_c"])
    folder = tmp_path / "timings"
    try:
        with step_records.timings_scope(folder, record_id="r1"):
            with step_records.timed("reasoning", parent=None):
                with step_records.timed("qualifier_phase"):
                    _phase(state, graph, _judge(lambda _m: _answer("applies", "Judged.", ["doc:referral_note"])))
        rows = _read(folder)
        judges = [row for row in rows if row["step"] == "qualifier_judge"]
        assert len(judges) == 3
        assert {row["parent"] for row in judges} == {"qualifier_phase"}
        phase = next(row for row in rows if row["step"] == "qualifier_phase")
        assert phase["parent"] == "reasoning"
        assert all(phase["start"] <= row["start"] and row["end"] <= phase["end"] for row in judges)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_forced_uncached_run_logs_delineation_cache_hit_false(tmp_path: Path, monkeypatch) -> None:
    job_dir, _ = _run_job(tmp_path, monkeypatch, extra_cells=[{"step": "delineation", "force": True}])
    delineation = next(row for row in _timings(job_dir) if row["step"] == "delineation")
    assert delineation["cache_hit"] is False
    # the forced run delineates in memory: the (monkeypatched) on-disk cache dir stays empty
    assert not (tmp_path / "delin-cache").exists() or not any((tmp_path / "delin-cache").iterdir())


def test_rerun_flag_adds_a_forced_delineation_cell(monkeypatch) -> None:
    import argparse

    import app.evaluation_job as jobmod
    from ecgpipeline import cli_eval

    seen: dict = {}
    monkeypatch.setattr(cli_eval, "_show_es2", lambda folder: {"setup": {"setup_id": "s", "kb": "k", "mode": "rules"}})
    monkeypatch.setattr(jobmod, "start_job", lambda cells, **kw: seen.update(cells=cells) or {"folder": "f"})
    monkeypatch.setattr(cli_eval, "_print", lambda *a, **k: None)
    args = argparse.Namespace(folder="x", test="dataset:synth/rec1", cost_limit=None, answers=None, override_mapped=False, json=False, fresh_delineation=True)
    assert cli_eval.cmd_evaluate_rerun(args) == 0
    assert {"signal_id": "dataset:synth/rec1", "step": "delineation", "force": True} in seen["cells"]
    args.fresh_delineation = False
    cli_eval.cmd_evaluate_rerun(args)
    assert all(cell["step"] != "delineation" for cell in seen["cells"])


def test_live_case_session_stages_get_start_end_pairs(monkeypatch, tmp_path: Path) -> None:
    from app.case_session import CaseSession
    from app.case_session_records import close_session_record, start_session_record
    from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME
    from tests.app.test_sta388_part2_locks import _isolate

    _isolate(monkeypatch, tmp_path)
    uploaded = tmp_path / "uploaded"
    patient = uploaded / "ward" / "ecg1"
    patient.mkdir(parents=True)
    (patient / SIGNAL_FILENAME).write_bytes(b"npy")
    (patient / LABEL_FILENAME).write_text("{}", encoding="utf-8")
    session = CaseSession(
        "ward", "uploaded:ward/ecg1", "tiny.graphml", graph_root=tmp_path, signal_root=tmp_path, uploaded_root=uploaded
    )
    start_session_record(session)
    session._emit("signal", "running")
    session._emit("signal", "done")
    session._emit("delineation", "running")
    session._emit("delineation", "running", progress=0.5)  # a repeat does not open a second span
    session._emit("delineation", "done")
    session._emit("mapping", "running")
    close_session_record(session)  # a stage still open at close ends as an error
    rows = _read(Path(session.record_dir))
    assert [(row["step"], row["status"]) for row in rows] == [
        ("signal", "ok"),
        ("delineation", "ok"),
        ("mapping", "error"),
    ]
    assert all(set(row) == KEYS and row["start"] <= row["end"] for row in rows)
    assert all(row["record_id"] == "uploaded:ward/ecg1" for row in rows)
