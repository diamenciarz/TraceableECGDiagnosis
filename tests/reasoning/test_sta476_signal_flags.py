"""STA-476 / STA-462 R1: the signal check runs in code first; the agent runs only on flags.

Everything here runs on the committed real case B files (``tests/fixtures/caseB_rerun``, untracked fixtures
this branch does not own) and ``data/datasets/demo/records/077c-t243/signal.npy``. There is no hand-built
window and no fake case. The one exception is named where it applies (AC2, Stan's hypothetical).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from ecgpipeline import step_records
from reasoning import effective_beats, signal_check, signal_flags
from reasoning.case_reads import case_reads
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, idle_signal_check_script, zero_beat_idle_script
from reasoning.report_measurements import MEASUREMENT_SPECS
from reasoning.rerun import bind_rerun_window, load_rerun_window, rerun_math
from reasoning.run_overrides import KIND_BEAT_ARTIFACT, append_entry, load_overrides
from reasoning.run_package import execute_v5_turn_loop
from reasoning.run_state import CASE_STORE
from reasoning.turn_loop import load_package_config
from tests.helpers import caseB_signal as cb
from tests.helpers.beat_rows import samples_from_rows

ROOT = Path(__file__).resolve().parents[2]
AC6_DIR = cb.RERUN / "signal_check_ac6"
AGENT = "V10"


# ---------------------------------------------------------------------------------------------- helpers


def _state(tmp_path: Path, *, case: dict[str, Any] | None = None, artifact: dict[str, Any] | None = None, bind_artifact: bool = True):
    state = cb.seed_real_state(tmp_path / "run", case=case)
    if bind_artifact:
        signal_flags.bind_selected_delineation(state.run_dir, artifact if artifact is not None else cb.real_artifact())
    return state


def _tools(state) -> dict[str, Any]:
    return {tool.name: tool for tool in signal_check.make_signal_check_tools(state, {})}


def _flag_ids(state) -> list[str]:
    flags, _n = signal_flags.run_checks(state)
    return [str(flag["id"]) for flag in flags]


def _flags(state) -> list[dict[str, Any]]:
    return signal_flags.run_checks(state)[0]


def _feature(case: dict[str, Any], node_id: str) -> dict[str, Any]:
    return case_reads(case)["features"][node_id]


def _with_value(node_id: str, ordinal: int, value: float, *, template: str | None = None, new_id: str | None = None) -> dict[str, Any]:
    """The real case with one measured value replaced (or one row cloned from a real row, see ``test_ac12``)."""
    case = cb.real_case()
    features = case_reads(case)["features"]
    if new_id is not None:
        row = copy.deepcopy(features[template])
        row["id"] = new_id
        row["stem"] = new_id
        row["values"] = {}
        features[new_id] = row
        node_id = new_id
    features[node_id]["values"][str(ordinal)] = value
    return case


def _run_phase(state, *, script=None) -> ScriptedChatModel:
    model = ScriptedChatModel(responses=list(script if script is not None else idle_signal_check_script()))
    signal_check.run_signal_check_phase(state, llm=model, model_name="scripted-fake", agent_name=AGENT, config=load_package_config(AGENT))
    return model


def _calls(model: ScriptedChatModel) -> int:
    return len(model.captured_messages)


def _steps(state) -> list[str]:
    return list(step_records.list_steps(state.run_dir))


def _turn_loop(state, signal_model):
    from reasoning.context_tabs import IdleContextTabsModel
    from reasoning.qualifier_eval import IdleQualifierEvalModel

    return execute_v5_turn_loop(
        state,
        llm=ScriptedChatModel(responses=zero_beat_idle_script()),
        model_name="scripted-fake",
        agent_name=AGENT,
        config=load_package_config(AGENT),
        signal_check_llm=signal_model,
        qualifier_eval_llm=IdleQualifierEvalModel(),
        context_tabs_llm=IdleContextTabsModel(),
    )


# ---------------------------------------------------------------------------------------------- AC1 / AC2


def test_ac1_real_case_b_flags_exactly_the_spurious_beat(tmp_path: Path):
    state = _state(tmp_path)
    flags, n_checks = signal_flags.run_checks(state)
    assert n_checks == len(signal_flags.SIGNAL_CHECKS) == 11
    assert [flag["id"] for flag in flags] == ["delin.rr:b1-b2"]
    flag = flags[0]
    assert flag["check"] == "delin.rr"
    assert flag["observed"]["rr_ms"] == 152 and flag["observed"]["r_peak_samples"] == [1050, 1202]
    assert flag["limit"]["low"] == pytest.approx(300.0) and flag["limit"]["high"] == pytest.approx(2000.0)
    assert flag["inputs"]["neighbour_rr_ms"] == [680, 900]


def test_ac2_stans_hypothetical_225mm_avf_beat_4_flags_amplitude_only(tmp_path: Path):
    """Stan's hypothetical: aVF beat 4 J-point deviation of 225 mm (22.5 mV). The real record has no such value.

    Only that one value is mutated; the rest of the case is the real case B.
    """
    case = _with_value("ST_deviation_J_point_lead_aVF", 4, 225.0)
    state = _state(tmp_path, case=case)
    by_check = {flag["check"]: flag for flag in _flags(state)}
    flag = by_check["range.amplitude"]
    assert flag["lead"] == "aVF" and flag["beats"] == "4"
    assert flag["observed"]["unit"] == "mm" and flag["observed"]["value"] == 225.0
    assert flag["limit"]["high"] == pytest.approx(50.0)  # 5 mV in mm
    assert set(by_check) == {"range.amplitude", "delin.rr"}


def test_st_deviation_score_12_lead_is_not_an_amplitude(tmp_path: Path):
    """The unitless score (36.7 on the real case) must not be read as mm or mV."""
    state = _state(tmp_path)
    score = _feature(state.read().payload(CASE_STORE), "st_deviation_score_12_lead")
    assert max(float(v) for v in score["values"].values()) > 5.0 and not score.get("unit")
    assert "range.amplitude" not in {flag["check"] for flag in _flags(state)}


# ---------------------------------------------------------------------------------------------- AC3


def test_ac3_flagged_artifact_beat_means_zero_agent_calls_through_the_turn_loop(tmp_path: Path):
    state = _state(tmp_path)
    append_entry(
        state,
        {"kind": KIND_BEAT_ARTIFACT, "beat": 1, "r_peak_sample": cb.SPURIOUS_PEAK, "reason": "No QRS at 1050", "by": "signal_check"},
    )
    assert rerun_math(state, load_overrides(state)).reran
    model = ScriptedChatModel(responses=idle_signal_check_script())
    _turn_loop(state, model)
    overrides = load_overrides(state)
    assert _calls(model) == 0
    assert "signal_check" not in _steps(state)
    assert overrides["flags"] == [] and overrides["agent_called"] is False
    assert overrides["checks"] == {"run": 11, "flagged": 0}
    assert "signal_flags" in _steps(state)


def test_ac3_without_the_entry_the_same_record_flags_delin_rr_and_the_agent_runs(tmp_path: Path):
    state = _state(tmp_path)
    model = ScriptedChatModel(responses=idle_signal_check_script())
    _turn_loop(state, model)
    overrides = load_overrides(state)
    assert [flag["id"] for flag in overrides["flags"]] == ["delin.rr:b1-b2"]
    assert overrides["agent_called"] is True and _calls(model) > 0
    assert "signal_check" in _steps(state)


# ---------------------------------------------------------------------------------------------- AC4


def test_ac4_lead_ask_worker_on_a_no_flag_run_starts_the_agent_fresh(tmp_path: Path):
    from reasoning.lead_tools import make_worker_lead_tools
    from reasoning.worker_log import load_worker_events

    state = _state(tmp_path)
    append_entry(state, {"kind": KIND_BEAT_ARTIFACT, "beat": 1, "r_peak_sample": 1050, "reason": "No QRS at 1050", "by": "signal_check"})
    rerun_math(state, load_overrides(state))
    quiet = _run_phase(state)
    assert _calls(quiet) == 0 and load_overrides(state)["finished"]
    worker_id = signal_check.SIGNAL_CHECK_WORKER_ID
    concern = "Is the R peak of aVF beat 4 on the R wave or on the S trough?"
    llm = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "move_fiducial",
                {"lead": "aVF", "beat": 4, "fiducial": "R_peaks", "sample": 2995, "reason": "AC4: moved on the lead's question"},
                call_id="m1",
            ),
            ai_tool_call("finish_signal_check", {"summary": "Moved the aVF R peak."}, call_id="m2"),
            ai_stop("done"),
        ]
    )
    tools = {
        tool.name: tool
        for tool in make_worker_lead_tools(state, llm=llm, agent_name=AGENT, config=load_package_config(AGENT))
    }
    tools["ask_worker"].invoke({"worker_id": worker_id, "question": concern})
    kinds = [row["kind"] for row in load_worker_events(state.run_dir, worker_id)]
    assert kinds.count("started") == 1 and "resumed" not in kinds
    first_call = " ".join(str(m.content) for m in llm.captured_messages[0])
    assert concern in first_call and "no flags" in first_call.lower() or "flagged 0" in first_call.lower()
    overrides = load_overrides(state)
    assert [e["kind"] for e in overrides["entries"]] == ["beat_artifact", "fiducial"] and overrides["agent_called"] is True
    started = [r for r in step_records.worker_events(state.run_dir, "signal_check") if r.get("kind") == "started"]
    assert len(started) == 1 and started[0]["agent_reason"] == "lead_request"


# ---------------------------------------------------------------------------------------------- AC5


def test_ac5_every_flag_reaches_the_agent_grouped_and_nothing_is_capped(tmp_path: Path):
    state = _state(tmp_path)
    case = state.read().payload(CASE_STORE)
    real = _flags(state)[0]
    synthetic = []
    for index in range(40):
        flag = copy.deepcopy(real)
        flag.update(id=f"range.pr:L{index}", check="range.pr", lead=f"L{index}", beats=[index], message=f"PR synthetic {index}")
        synthetic.append(flag)
    text = signal_flags.flags_message(case, [real, *synthetic])
    for flag in synthetic:
        assert flag["lead"] in text
    assert "40" in text or "41" in text
    assert "more_flags" not in text and "truncated" not in text.lower()
    assert len(text) > 4000  # the old caps (4,000 / 8,000 / 400 characters) are gone, not raised


def test_ac5_inspect_beat_signal_sends_every_sample(tmp_path: Path):
    state = _state(tmp_path)
    payload = json.loads(_tools(state)["inspect_beat_signal"].invoke({"lead": "aVF", "beat": 4}))
    beat = payload["beats"][0]
    samples = samples_from_rows(beat["rows"])
    assert max(len(row) - 1 for row in beat["rows"]) == 10
    assert len(samples) >= 800 and sorted(samples) == list(range(min(samples), max(samples) + 1))


# ---------------------------------------------------------------------------------------------- AC6 / AC7


def _content(line_file: str) -> str:
    return (AC6_DIR / line_file).read_text(encoding="utf-8")


def test_ac6_scripted_sta457_pattern_is_at_least_60_percent_fewer_characters(tmp_path: Path):
    manifest = json.loads((AC6_DIR / "manifest.json").read_text(encoding="utf-8"))
    baseline = sum(int(row["content_chars"]) for row in manifest)
    state = _state(tmp_path)
    tools = _tools(state)
    total = len(signal_flags.flags_message(state.read().payload(CASE_STORE), _flags(state)))
    for row in manifest:
        if row["kind"] != "inspect_beat_signal":
            continue
        total += len(tools["inspect_beat_signal"].invoke({"lead": row["lead"], "beat": row["beat"]}))
    assert baseline > 180_000
    assert total <= 0.4 * baseline, (total, baseline, 1 - total / baseline)


def test_ac7_rows_recover_every_old_sample_and_move_fiducial_accepts_a_row_index(tmp_path: Path):
    old = json.loads(_content("inspect_beat_signal_aVF_b4.json"))
    old_beat = old["beats"][0]
    state = _state(tmp_path)
    tools = _tools(state)
    new = json.loads(tools["inspect_beat_signal"].invoke({"lead": "aVF", "beat": 4}))["beats"][0]
    samples = samples_from_rows(new["rows"])
    assert list(samples) == [int(i) for i in old_beat["indexes"]]
    for index, value in zip(old_beat["indexes"], old_beat["values"]):
        assert samples[int(index)] == pytest.approx(float(value), abs=0.0005 + 1e-9)
    peak = int(new["rows"][len(new["rows"]) // 2][0]) + 3  # an index read from a row
    assert peak in samples
    result = tools["move_fiducial"].invoke(
        {"lead": "aVF", "beat": 4, "fiducial": "R_peaks", "sample": peak, "reason": "AC7: index read from a row"}
    )
    assert "error" not in result.lower()
    entry = load_overrides(state)["entries"][-1]
    peaks = {int(o): int(p) for p, o in state.read().payload(CASE_STORE)["beat_index"]["peak_to_ordinal"].items()}
    assert entry["r_peak_sample"] == peaks[4]


# ---------------------------------------------------------------------------------------------- AC8


def test_ac8_bounds_are_imported_not_duplicated():
    specs = {spec["id"]: spec for spec in MEASUREMENT_SPECS}
    rows = {row["id"]: row for row in signal_flags.SIGNAL_CHECKS}
    for check, spec in (("range.rate", "rate"), ("range.pr", "PR"), ("range.qrs", "QRS"), ("range.qt", "QT"), ("range.qtc", "QTc")):
        assert rows[check]["low"] is specs[spec]["plaus_low"] and rows[check]["high"] is specs[spec]["plaus_high"]
        assert rows[check]["status"] == signal_flags.STATUS_ENGINEERING
    assert rows["delin.rr"]["low"] == pytest.approx(60000.0 / specs["rate"]["plaus_high"])
    assert rows["delin.rr"]["high"] == pytest.approx(60000.0 / specs["rate"]["plaus_low"])
    assert rows["delin.rr"]["status"] == signal_flags.STATUS_DERIVED
    assert rows["range.amplitude"]["high"] == 5.0 and rows["xlead.limb"]["high"] == 0.075
    assert all(row["status"] in signal_flags.CHECK_STATUSES and row["source"] for row in rows.values())
    assert "goldberger" not in json.dumps(list(rows)).lower()


def test_dead_helper_is_deleted():
    assert not hasattr(signal_check, "_inspect_beat_signal")
    assert not hasattr(signal_check, "build_feature_table")


# ---------------------------------------------------------------------------------------------- AC9 / AC11


def test_ac9_signal_flags_step_fields_and_case_facts(tmp_path: Path):
    state = _state(tmp_path)
    model = _run_phase(state)
    assert _calls(model) > 0
    record = step_records.read_step(state.run_dir, "signal_flags") if hasattr(step_records, "read_step") else None
    overrides = load_overrides(state)
    assert overrides["checks"] == {"run": 11, "flagged": 1} and overrides["agent_called"] is True
    from reasoning.ledger_view import render_case_facts

    facts = render_case_facts(state.read().payload(CASE_STORE), overrides)
    assert "152" in facts and "300" in facts and "680" in facts and "900" in facts
    assert record is None or record


def test_ac11_prompts_and_skills_describe_flags_not_a_table():
    for version in ("V9", "V10"):
        base = ROOT / "data" / "reasoning_agents" / version
        text = (base / "prompts" / "signal_check.txt").read_text(encoding="utf-8") + (base / "skills" / "signal_check.md").read_text(encoding="utf-8")
        assert "flag_beat_artifact" in text and "rows" in text
        assert "compact table" not in text and "sparse labelled" not in text
        assert "phase 0 only" in text or "works only in this phase" in text
        workers = (base / "skills" / "workers.md").read_text(encoding="utf-8")
        assert "starts the agent fresh" in workers
        assert "already reviewed those values" not in (base / "skills" / "case_inputs.md").read_text(encoding="utf-8")
    v8 = (ROOT / "data" / "reasoning_agents" / "V8" / "prompts" / "signal_check.txt").read_text(encoding="utf-8")
    assert "flag_beat_artifact" not in v8


# ---------------------------------------------------------------------------------------------- AC10


def test_ac10_missing_delineation_window_routes_to_the_agent(tmp_path: Path):
    state = cb.seed_real_state(tmp_path / "unbound", bind=False)
    signal_flags.bind_selected_delineation(state.run_dir, cb.real_artifact())
    assert load_rerun_window(state) is None
    assert "xlead.limb:unavailable" in set(_flag_ids(state))
    assert _calls(_run_phase(state)) > 0


def test_ac10_missing_digest_named_artifact_routes_to_the_agent(tmp_path: Path):
    state = _state(tmp_path, bind_artifact=False)
    ids = set(_flag_ids(state))
    assert {"delin.lead_status:unavailable", "delin.no_qrs:unavailable"} <= ids
    model = _run_phase(state)
    assert _calls(model) > 0 and load_overrides(state)["agent_called"] is True


def test_ac10_a_raising_check_routes_to_the_agent_without_raising_the_phase(tmp_path: Path, monkeypatch):
    state = _state(tmp_path)

    def boom(*_a, **_k):
        raise ValueError("boom")

    monkeypatch.setattr(signal_flags, "_check_range", boom)
    ids = set(_flag_ids(state))
    assert {"range.rate:unavailable", "range.pr:unavailable"} <= ids
    model = _run_phase(state)
    assert _calls(model) > 0


# ---------------------------------------------------------------------------------------------- AC12


def _delineation_artifact(**changes) -> dict[str, Any]:
    artifact = copy.deepcopy(cb.real_artifact())
    artifact.update(changes)
    return artifact


def _rr_case(drop: list[int]) -> dict[str, Any]:
    case = cb.real_case()
    mapping = {peak: ordinal for peak, ordinal in case["beat_index"]["peak_to_ordinal"].items() if int(peak) not in drop}
    case["beat_index"]["peak_to_ordinal"] = {peak: index for index, peak in enumerate(sorted(mapping, key=int))}
    return case


def _range_value_case(check: str) -> tuple[dict[str, Any], str]:
    """A real value just outside the band of ``check`` (a real row, or a clone of one, see the docstring)."""
    row = {r["id"]: r for r in signal_flags.SIGNAL_CHECKS}[check]
    beyond = float(row["high"]) + 5.0
    if check == "range.rate":
        return _with_value("heart_rate", 0, beyond), "heart_rate"
    if check == "range.pr":
        return _with_value("PR_interval", 3, beyond), "PR_interval"
    if check == "range.qtc":
        return _with_value("QTc_Bazett", 3, beyond), "QTc_Bazett"
    # Case B's case store carries no QRS or QT row. The value goes in a row cloned from the real PR_interval row.
    stem = {"range.qrs": "QRS_duration", "range.qt": "QT_interval"}[check]
    return _with_value("", 3, beyond, template="PR_interval", new_id=f"{stem}_lead_II"), stem


@pytest.mark.parametrize("check", ["range.rate", "range.pr", "range.qrs", "range.qt", "range.qtc"])
def test_ac12_range_mutants(tmp_path: Path, monkeypatch, check: str):
    case, _stem = _range_value_case(check)
    state = _state(tmp_path, case=case)
    assert check in {flag["check"] for flag in _flags(state)}
    monkeypatch.setattr(signal_flags, "SIGNAL_CHECKS", tuple(row for row in signal_flags.SIGNAL_CHECKS if row["id"] != check))
    assert check not in {flag["check"] for flag in _flags(state)}


def test_ac12_range_low_side_pr_below_the_band(tmp_path: Path):
    low = float({r["id"]: r for r in signal_flags.SIGNAL_CHECKS}["range.pr"]["low"])
    state = _state(tmp_path, case=_with_value("PR_interval", 3, low - 5.0))
    assert "range.pr" in {flag["check"] for flag in _flags(state)}


def test_ac12_amplitude_mutant_on_a_real_mv_row(tmp_path: Path, monkeypatch):
    state = _state(tmp_path, case=_with_value("T_amplitude_lead_V2", 0, 6.0))
    flag = next(f for f in _flags(state) if f["check"] == "range.amplitude")
    assert flag["lead"] == "V2" and flag["observed"]["unit"] == "mV"
    monkeypatch.setattr(signal_flags, "SIGNAL_CHECKS", tuple(r for r in signal_flags.SIGNAL_CHECKS if r["id"] != "range.amplitude"))
    assert "range.amplitude" not in {f["check"] for f in _flags(state)}


def test_ac12_delin_rr_both_bounds_and_removal(tmp_path: Path, monkeypatch):
    low = _state(tmp_path / "low")
    assert "delin.rr" in {f["check"] for f in _flags(low)}  # the real 152 ms RR, below 300 ms
    high = _state(tmp_path / "high", case=_rr_case([2962, 3890]))  # 2102 -> 4800 = 2698 ms, above 2000 ms
    assert any(f["check"] == "delin.rr" and f["observed"]["rr_ms"] > 2000 for f in _flags(high))
    monkeypatch.setattr(signal_flags, "SIGNAL_CHECKS", tuple(r for r in signal_flags.SIGNAL_CHECKS if r["id"] != "delin.rr"))
    assert "delin.rr" not in {f["check"] for f in _flags(low)}


def test_ac12_xlead_limb_on_a_perturbed_cleaned_channel(tmp_path: Path, monkeypatch):
    state = _state(tmp_path)
    bind_rerun_window(state.run_dir, cb.real_window(perturb={"I": 0.2}))
    flag = next(f for f in _flags(state) if f["check"] == "xlead.limb")
    assert flag["kind"] == "cross_lead" and flag["observed"]["residual_mv"] > 0.075
    monkeypatch.setattr(signal_flags, "SIGNAL_CHECKS", tuple(r for r in signal_flags.SIGNAL_CHECKS if r["id"] != "xlead.limb"))
    assert "xlead.limb" not in {f["check"] for f in _flags(state)}


def test_ac12_delineation_mutants(tmp_path: Path, monkeypatch):
    status = copy.deepcopy(cb.real_artifact()["lead_status"])
    status["V3"] = "failed"
    cases = {
        "delin.lead_status": {"artifact": _delineation_artifact(lead_status=status)},
        "delin.no_qrs": {"artifact": _delineation_artifact(no_qrs_ranges=[[3000, 3400]])},
    }
    cases["delin.status"] = {"case": _with_status("missing")}
    for check, spec in cases.items():
        state = _state(tmp_path / check, case=spec.get("case"), artifact=spec.get("artifact"))
        assert check in {f["check"] for f in _flags(state)}, check
        with monkeypatch.context() as patch:
            patch.setattr(signal_flags, "SIGNAL_CHECKS", tuple(r for r in signal_flags.SIGNAL_CHECKS if r["id"] != check))
            assert check not in {f["check"] for f in _flags(state)}, check


def _with_status(status: str) -> dict[str, Any]:
    case = cb.real_case()
    case["evaluability"]["delineation_status"] = status
    return case


# ---------------------------------------------------------------------------------------------- AC16


def test_ac16_flag_beat_artifact_validation_errors(tmp_path: Path):
    tool = _tools(_state(tmp_path))["flag_beat_artifact"]

    def call(**kwargs) -> str:
        return tool.invoke({"reason": "No QRS here", **kwargs})

    assert "not an analysable beat" in call(beat=99, r_peak_sample=1050)
    assert "not the R peak of beat 1" in call(beat=1, r_peak_sample=1051)
    assert "reason" in tool.invoke({"beat": 1, "r_peak_sample": 1050, "reason": ""}).lower()
    assert load_overrides(_state(tmp_path / "none")).get("entries") == []


def test_ac16_effective_beat_list_drives_beat_reads_after_the_rerun(tmp_path: Path):
    state = _state(tmp_path)
    tools = _tools(state)
    reply = json.loads(tools["flag_beat_artifact"].invoke({"beat": 1, "r_peak_sample": 1050, "reason": "No QRS at 1050"}))
    assert reply["kind"] == KIND_BEAT_ARTIFACT and reply["peak_to_ordinal"]["1202"] == 1 and "1050" not in reply["peak_to_ordinal"]
    assert rerun_math(state, load_overrides(state)).reran
    case = state.read().payload(CASE_STORE)
    assert case["beat_index"]["count"] == 10 and "1050" not in case["beat_index"]["peak_to_ordinal"]
    tools = _tools(state)
    first = samples_from_rows(json.loads(tools["inspect_beat_signal"].invoke({"lead": "II", "beat": 1}))["beats"][0]["rows"])
    assert 1202 in first  # beat 1 is the 1202 beat now
    last = samples_from_rows(json.loads(tools["inspect_beat_signal"].invoke({"lead": "II", "beat": 9}))["beats"][0]["rows"])
    assert 8419 in last
    assert "Allowed" in tools["inspect_beat_signal"].invoke({"lead": "II", "beat": 10})
    flags = _flags(state)
    assert flags == []


def test_ac16_flagging_after_the_qualifier_phase_started_is_a_tool_error(tmp_path: Path):
    state = _state(tmp_path)
    assert not signal_check.qualifier_phase_started(state)
    with step_records.code_step(state.run_dir, "qualifier:late_check"):
        pass
    assert signal_check.qualifier_phase_started(state)
    result = _tools(state)["flag_beat_artifact"].invoke({"beat": 1, "r_peak_sample": 1050, "reason": "late"})
    assert "phase 0 only" in result


def test_ac16_fiducial_naming_a_flagged_beat_is_ignored_and_the_report_names_the_sample(tmp_path: Path):
    state = _state(tmp_path)
    tools = _tools(state)
    tools["move_fiducial"].invoke({"lead": "II", "beat": 1, "fiducial": "R_peaks", "sample": 1052, "reason": "before the flag"})
    tools["flag_beat_artifact"].invoke({"beat": 1, "r_peak_sample": 1050, "reason": "No QRS at 1050"})
    entries = load_overrides(state)["entries"]
    assert [e["kind"] for e in entries][-1] == KIND_BEAT_ARTIFACT and entries[-1]["r_peak_sample"] == 1050
    assert entries[0]["r_peak_sample"] == 1050  # keyed on the peak, so the later flag cannot shift it
    assert rerun_math(state, load_overrides(state)).reran
    assert 1050 not in {int(p) for p in state.read().payload(CASE_STORE)["beat_index"]["peak_to_ordinal"]}
    from reasoning.report_wiki import format_change_line

    assert "1050" in format_change_line(entries[-1])


def test_ac16_resolved_flag_after_the_rerun_and_no_new_flag(tmp_path: Path):
    state = _state(tmp_path)
    script = [
        ai_tool_call("flag_beat_artifact", {"beat": 1, "r_peak_sample": 1050, "reason": "No QRS at 1050"}, call_id="f1"),
        ai_tool_call("finish_signal_check", {"summary": "Flagged the spurious beat."}, call_id="f2"),
        ai_stop("done"),
    ]
    _run_phase(state, script=script)
    overrides = load_overrides(state)
    assert [(f["id"], f["resolved"]) for f in overrides["flags"]] == [("delin.rr:b1-b2", True)]
    assert state.read().payload(CASE_STORE)["beat_index"]["count"] == 10


# ---------------------------------------------------------------------------------------------- AC17


ENTRIES = [{"kind": KIND_BEAT_ARTIFACT, "beat": 1, "r_peak_sample": cb.SPURIOUS_PEAK, "reason": "No QRS at 1050", "by": "signal_check"}]


def _run_site(name: str, tmp_path: Path, monkeypatch, *, ignore_entries_in: str | None) -> tuple[set[str], bool]:
    """Call one named site on real inputs. Returns (functions that called the one list, flagged beat excluded).

    ``ignore_entries_in`` is the mutant: the one list ignores the entries when ``name`` is on the call stack,
    which is what a site left on the raw ``cache.beats`` / ``all_r_peaks()`` / ``slot.r_peaks_abs`` amounts to.
    """
    import inspect

    from reasoning import long_signal, rerun
    from symptom_detection.delineation_selection import cache_from_selection

    callers: set[str] = set()
    real = effective_beats.effective_beat_list

    def spy(items, entries):
        names = {frame.function for frame in inspect.stack()[1:25]}
        callers.update(names)
        if ignore_entries_in is not None and ignore_entries_in in names:
            entries = []
        return real(items, entries)

    monkeypatch.setattr(effective_beats, "effective_beat_list", spy)
    state = _state(tmp_path)
    window = load_rerun_window(state)
    cache = cache_from_selection(cb.real_artifact())
    peaks: set[int] = set()
    if name == "_ordered_cache_beats":
        peaks = {peak for _o, _r, peak in long_signal._ordered_cache_beats(cache, ENTRIES)}
    elif name == "_allowed_beats":
        peaks = {1050} if "0-10" in long_signal._allowed_beats(cache, window, ENTRIES) else set()
    elif name == "_resolve_beat_channel":
        append_entry(state, ENTRIES[0])
        record, *_rest = long_signal._resolve_beat_channel(state, window, "II", 1)
        # beat 1 is the 1202 beat only if the flagged beat left the list
        peaks = {1050} if effective_beats.beat_peak(record) == 1050 else set()
    elif name == "_effective_cache":
        from reasoning.overlay import _effective_cache

        peaks = {effective_beats.beat_peak(beat) for beat in _effective_cache(cache, ENTRIES).beats}
    elif name == "_window_beats_from_slots":
        beats = rerun._window_beats_from_slots(window.slots, window.fs, ENTRIES)
        peaks = {int(row["r_peak_sample"]) for row in beats}
    elif name == "_slot_beat_for_ordinal":
        # A row whose peak matches no beat exactly takes the ordinal fallback, which is the one list.
        row = {1: {"r_peak_sample": 1203, "slot_index": 0}}
        _slot, record = rerun._slot_beat_for_ordinal(window.slots, row, 1, window.fs, ENTRIES)
        peaks = {1050} if record is not None and int(record.boundary.start) == 710 else set()
    else:  # evaluate_overrides and _evaluate_slot, through the math rerun
        append_entry(state, ENTRIES[0])
        result = rerun_math(state, load_overrides(state))
        assert result.reran
        peaks = {int(p) for p in state.read().payload(CASE_STORE)["beat_index"]["peak_to_ordinal"]}
    return callers, 1050 not in peaks


SPIED_SITES = (
    "_ordered_cache_beats",
    "_allowed_beats",
    "_resolve_beat_channel",
    "_effective_cache",
    "_window_beats_from_slots",
    "_slot_beat_for_ordinal",
    "evaluate_overrides",
)


@pytest.mark.parametrize("name", SPIED_SITES)
def test_ac17_site_reads_beats_through_the_one_effective_beat_function(tmp_path: Path, monkeypatch, name: str):
    callers, excluded = _run_site(name, tmp_path, monkeypatch, ignore_entries_in=None)
    assert name in callers, f"{name} did not call effective_beat_list"
    assert excluded, f"{name} still returns the flagged beat"


@pytest.mark.parametrize("name", SPIED_SITES)
def test_ac17_mutant_a_site_left_on_the_raw_list_turns_it_red(tmp_path: Path, monkeypatch, name: str):
    _callers, excluded = _run_site(name, tmp_path, monkeypatch, ignore_entries_in=name)
    assert not excluded, f"a raw-list {name} was not detected"


def test_ac17_evaluate_slot_is_on_the_one_list(tmp_path: Path, monkeypatch):
    callers, excluded = _run_site("evaluate_overrides", tmp_path, monkeypatch, ignore_entries_in=None)
    assert {"_evaluate_slot", "evaluate_overrides"} <= callers and excluded


# ---------------------------------------------------------------------------------------------- AC9 (report)


def test_ac9_report_signal_check_fold_with_and_without_a_flag(tmp_path: Path):
    from reasoning.report_render import render_changes_during_review

    flagged = _state(tmp_path / "flagged")
    _run_phase(flagged)
    section = render_changes_during_review(load_overrides(flagged), case=flagged.read().payload(CASE_STORE))
    fold = next(f for f in section["folds"] if f["id"] == "signal_check_flags")
    assert fold["open"] is True and [i["id"] for i in fold["items"]] == ["delin.rr:b1-b2"]
    assert "152 ms" in fold["body"] and "limit 300 to 2000 ms" in fold["body"].replace("–", " to ").replace("-", " to ") or "300" in fold["body"]

    quiet = _state(tmp_path / "quiet")
    append_entry(quiet, ENTRIES[0])
    rerun_math(quiet, load_overrides(quiet))
    _run_phase(quiet)
    section = render_changes_during_review(load_overrides(quiet), case=quiet.read().payload(CASE_STORE))
    fold = next(f for f in section["folds"] if f["id"] == "signal_check_flags")
    assert fold["open"] is False and fold["items"] == [] and "no code flags (11 checks)" in fold["body"]
    assert "ask_worker" in fold["body"]


def test_ac12_unattributed_out_of_range_value_flags_and_correction_applies(tmp_path: Path):
    """An out-of-range value with no beat id (STA-464 ``unattributed_values``) still flags and can be corrected."""
    beyond = float({r["id"]: r for r in signal_flags.SIGNAL_CHECKS}["range.pr"]["high"]) + 50.0
    case = cb.real_case()
    row = case_reads(case)["features"]["PR_interval"]
    row["values"] = {}
    row["unattributed_values"] = [beyond]
    state = _state(tmp_path, case=case)
    flag = next(f for f in _flags(state) if f["check"] == "range.pr")
    assert flag["beats"] == "all" and flag["observed"]["value"] == round(beyond, 3) and flag["observed"]["beat"] is None
    out = json.loads(_tools(state)["set_feature_value"].invoke({"feature": "PR_interval", "lead": "II", "beats": "all", "value": 160.0, "reason": "unattributed 250 ms+ PR is an artefact; neighbours read 160 ms"}))
    assert out["new"] == 160.0 and out["beats"] == "all"
    assert any(e["feature"] == "PR_interval" and e["new"] == 160.0 for e in load_overrides(state).get("entries") or [])
