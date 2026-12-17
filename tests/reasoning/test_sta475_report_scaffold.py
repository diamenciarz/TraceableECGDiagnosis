"""STA-475 / R5: Findings built by code from the typed rows (acceptance criteria 1 to 11, 15).

Every test reads the real case B rerun at ``tests/fixtures/caseB_rerun``: the v167
case, ledger and evidence stores and the lead's recorded texts. Nothing here builds a
case from ``engine_rows()`` or invents a patient value. Tools are the real
``make_report_tools`` / ``decide`` / ``submit_report``, and counts are checked against
the scripted calls.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from graph_building.run_state import thaw
from reasoning.checks import (
    CHECK_EMBEDS,
    CHECK_VALUE_UNIT,
    CHECK_VALUES,
    write_check_issues,
)
from reasoning.citation_grammar import compact_ordinals
from reasoning.decide import decide
from reasoning.freeze import report_case_ledger
from reasoning.harness import seed_zero_beat_run
from reasoning.report_measurements import NOT_COMPUTED, NOT_MEASURED, STATUS_NOT_COMPUTED
from reasoning.report_render import (
    format_stored_number,
    preview_model_markdown,
)
from reasoning.report_scaffold import derive_findings, slot_issues
from reasoning.report_tools import (
    make_report_tools,
    submit_report,
    view_report,
    write_interpretation,
    write_report,
)
from reasoning.resolve import resolve_ref
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    discard_reasoning_run_state,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "caseB_rerun"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _stores() -> tuple[dict, dict, dict]:
    state = FIXTURE / "state"
    return (
        _json(state / "case.v000167.json"),
        _json(state / "diagnosis_ledger.v000167.json"),
        _json(state / "evidence.v000167.json"),
    )


@pytest.fixture()
def v167():
    return _stores()


@pytest.fixture()
def run(tmp_path):
    """A real run state whose case, ledger and evidence are the case B v167 files."""
    case, ledger, evidence = _stores()
    state, _fixture = seed_zero_beat_run(tmp_path / "run")
    with state.write("seed_v167") as tx:
        tx.replace(CASE_STORE, case)
        tx.replace(LEDGER_STORE, ledger)
        tx.replace(EVIDENCE_STORE, evidence)
    try:
        yield state
    finally:
        discard_reasoning_run_state(state.run_dir)


def _present(ledger: dict) -> list[str]:
    return [k for k, v in ledger["rows"].items() if v["status"] == "present"]


def _derived(v167, **kwargs):
    case, ledger, evidence = v167
    return derive_findings(case=case, ledger=ledger, evidence=evidence, report_store=kwargs.pop("store", {}), **kwargs)


def _row(v167, dx: str):
    return next(row for row in _derived(v167).rows if row.diagnosis == dx)


def _turns() -> dict[int, dict]:
    found: dict[int, dict] = {}
    for line in (FIXTURE / "steps" / "lead" / "record.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("kind") == "tool_call" and row.get("name") == "write_report":
            body = row["body"] if isinstance(row["body"], dict) else json.loads(row["body"])
            found[int(row["turn"])] = body
    return found


def _tool(state, name: str):
    return next(item for item in make_report_tools(state, agent_name="V10") if item.name == name)


def _errors(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("Error:")]


# --- AC1 token meaning and precision --------------------------------------------------


def _render(v167, token: str) -> str:
    case, _ledger, evidence = v167
    return preview_model_markdown(token, case=case, evidence=evidence)[0]


def test_ac1_token_meaning_and_precision(v167):
    assert format_stored_number(6.590070600182577) == "6.59007"
    assert _render(v167, "{{value rule=simple_risk_index}}") == "6.59007"
    assert _render(v167, "{{value rule=rule_low_simple_risk_mortality cutoff=true}}") == "30"
    assert _render(v167, "{{value rule=lbbb_mi_score beats=5}}") == "3"
    assert _render(v167, "{{value feature=PR_interval beats=9}}") == "333 ms"
    assert _render(v167, "{{value feature=PR_interval}}") == "159 ms"  # the @all median is not beat 9
    # A rule token without cutoff=true never renders the cutoff.
    assert _render(v167, "{{value rule=rule_low_simple_risk_mortality}}") == NOT_MEASURED
    assert _render(v167, "{{value rule=lbbb_mi_score_support}}") == NOT_MEASURED


# --- AC2 the real case B scaffold -------------------------------------------------------

AC2 = {
    "distal_lad_occlusion_suggested": ("3-6,8-10", [], "E58"),
    "inferobasal_ischemia_suspected": ("2-10", [], "E48"),
    "large_ischemic_area_at_risk": (
        "5-6,8-10",
        ["{{value feature=st_deviation_score_12_lead beats=5-6,8-10}} vs cut-off {{value rule=large_st_deviation_score cutoff=true}}"],
        "E52",
    ),
    "lbbb_mi_criterion_2_diagnosis": ("2-10", [], "E54"),
    "low_simple_risk_mortality": (
        "",
        ["{{value rule=simple_risk_index}} vs cut-off {{value rule=rule_low_simple_risk_mortality cutoff=true}}"],
        "E55",
    ),
    "simple_risk_index_calculated": ("", ["{{value rule=simple_risk_index}}"], "E53"),
    "simple_risk_index_value": ("", ["{{value rule=simple_risk_index}}"], "E57"),
    "st_elevation_myocardial_infarction": ("5-6,8-10", [], "E50"),
    "multivessel_or_left_main_ischemia": ("5,8-9", [], "E47"),
    "suspected_r_c_a_occlusion_in_inferior_mi": ("3-4,6,10", [], "E56"),
    "av_nodal_conduction_abnormality": ("9", [], "E44"),
    "lbbb_mi_score_threshold_diagnosis": (
        "5",
        ["{{value rule=lbbb_mi_score beats=5}} vs cut-off {{value rule=lbbb_mi_score_support cutoff=true}}"],
        "E51",
    ),
    "mi_during_lbbb_suspected": (
        "5",
        ["{{value rule=lbbb_mi_score beats=5}} vs cut-off {{value rule=lbbb_mi_score_support cutoff=true}}"],
        "E45",
    ),
}


def test_ac2_case_b_scaffold_pins_every_clause(v167):
    derived = _derived(v167)
    assert len(derived.rows) == 13
    assert {row.diagnosis for row in derived.rows} == set(AC2)
    for row in derived.rows:
        beats, groups, evidence = AC2[row.diagnosis]
        assert row.beats == beats, row.diagnosis
        assert row.groups == groups, row.diagnosis
        assert row.evidence_ids == [evidence], row.diagnosis
        assert f"[{evidence}]" in row.line()
    # one line per present row in the markdown, in category order
    lines = [line for line in derived.markdown.splitlines() if line.startswith("- [[")]
    assert len(lines) == 13


def test_ac2_ledger_beats_are_not_used(v167):
    """multivessel says ``all`` and av_nodal says ``all`` in the ledger; the rule fired on a subset."""
    _case, ledger, _evidence = v167
    assert ledger["rows"]["multivessel_or_left_main_ischemia"]["beats"] == "all"
    assert ledger["rows"]["av_nodal_conduction_abnormality"]["beats"] == "all"
    assert _row(v167, "multivessel_or_left_main_ischemia").beats == "5,8-9"
    assert _row(v167, "av_nodal_conduction_abnormality").beats == "9"


def test_ac2_numeric_output_is_not_a_fired_beat(v167):
    """lbbb_mi_score {"5": 3.0} adds no beats; beats 5 comes from lbbb_mi_score_support."""
    case, _ledger, _evidence = v167
    assert case["reads"]["rules"]["lbbb_mi_score"]["outputs"]["5"] == 3.0
    assert _row(v167, "lbbb_mi_score_threshold_diagnosis").beats == "5"


def test_ac2_unattributed_outputs_give_no_beats_clause(v167):
    case, ledger, evidence = copy.deepcopy(v167)
    rule = case["reads"]["rules"]["st_elevation_mi_pattern"]
    rule["outputs"] = {}
    rule["unattributed_outputs"] = [True, True, True]  # positional 0..n-1 values with no beat ids
    derived = derive_findings(case=case, ledger=ledger, evidence=evidence, report_store={})
    row = next(item for item in derived.rows if item.diagnosis == "st_elevation_myocardial_infarction")
    assert row.beats == ""
    assert "beats" not in row.line()
    assert compact_ordinals([]) == "all"  # the trap the clause rule avoids


# --- AC3 every token resolves independently --------------------------------------------


def _independent(case: dict, clause: dict) -> float | None:
    if clause["feature"]:
        ref = f"feature:{clause['feature']}@{clause['beats'] or 'all'}"
        if clause["lead"]:
            ref += f":{clause['lead']}"
        payload, err = resolve_ref(case, ref)
        assert not err, err
        return float(payload["median"])
    rule = case["reads"]["rules"][clause["rule"]]
    if clause["cutoff"]:
        payload, err = resolve_ref(case, f"rule:{clause['rule']}@all")
        assert not err, err
        return float(payload["cutoff"])
    if clause["beats"]:
        values = sorted(
            float(rule["outputs"][str(beat)])
            for beat in _expand(clause["beats"])
            if isinstance(rule["outputs"].get(str(beat)), (int, float))
        )
        return values[len(values) // 2]
    return float(rule["recording_output"])


def _expand(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        low, _, high = part.partition("-")
        out.extend(range(int(low), int(high or low) + 1))
    return out


def test_ac3_every_token_resolves_to_the_store_value(v167):
    case, _ledger, evidence = v167
    derived = _derived(v167)
    clauses = [(row, clause) for row in derived.rows for clause in row.clauses]
    assert len(clauses) == 10  # 2 + 2 + 1 + 1 + 2 + 2 tokens across the six rows that carry values
    for row, clause in clauses:
        expected = _independent(case, clause)
        shown = preview_model_markdown(clause["token"], case=case, evidence=evidence)[0]
        assert NOT_MEASURED not in shown, clause
        number = float(shown.split()[0])
        assert number == pytest.approx(float(f"{expected:g}")), (row.diagnosis, clause["token"], shown, expected)
        # and the number check accepts that number for this row
        issues = slot_issues(
            f"The recorded value is {shown.split()[0]}.", row, case=case, evidence=evidence,
            ledger=v167[1], graph=None, config=None,
        )
        assert not [i for i in issues if i.check == CHECK_VALUES], (clause["token"], issues)
    # a beats= token is resolved at that span, not at @all
    st = next(c for _r, c in clauses if c["feature"] == "st_deviation_score_12_lead")
    at_span, _ = resolve_ref(case, f"feature:st_deviation_score_12_lead@{st['beats']}")
    assert float(st["rendered"]) == pytest.approx(float(f"{at_span['median']:g}"))
    # where @all and the span differ the token follows the span (PR: beat 9 is 333, @all is 159)
    pr_all, _ = resolve_ref(case, "feature:PR_interval@all")
    pr_nine, _ = resolve_ref(case, "feature:PR_interval@9")
    assert (pr_all["median"], pr_nine["median"]) == (159.0, 333.0)
    assert _render(v167, "{{value feature=PR_interval beats=9}}") == "333 ms"


# --- AC4 the invariant -----------------------------------------------------------------


def test_ac4_empty_slots_pass_with_no_value_errors_and_no_stray_digits(v167):
    case, ledger, evidence = v167
    derived = _derived(v167)
    issues, _e, _m = write_check_issues(derived.markdown, case=case, evidence=evidence, ledger=ledger)
    assert [i.error for i in issues if i.check == CHECK_VALUES] == []
    stripped = re.sub(r"\{\{[^}]*\}\}", " ", derived.markdown)
    stripped = re.sub(r"\[\[[^\]]*\]\]|\[E\d+\]", " ", stripped)
    stripped = re.sub(r"beats \d+(?:[-,]\d+)*", " ", stripped)
    labels = [row.label for row in derived.rows]
    for label in labels:  # a masked KB label may carry a number ("Criterion 2")
        stripped = stripped.replace(label, " ")
    assert not re.search(r"\d", stripped), stripped


# --- AC5 the contradiction rule ---------------------------------------------------------


def _slot(v167, dx: str, text: str):
    case, ledger, evidence = v167
    return slot_issues(text, _row(v167, dx), case=case, evidence=evidence, ledger=ledger, graph=None, config=None)


def test_ac5_wrong_number_is_rejected_and_names_the_rows_own_token(v167):
    issues = _slot(v167, "av_nodal_conduction_abnormality", "PR 250 ms.")
    values = [i.error for i in issues if i.check == CHECK_VALUES]
    assert len(values) == 1
    assert "{{value feature=PR_interval beats=9}}" in values[0]
    assert "{{value feature=qrs_duration lead=V1}}" not in values[0]
    assert _slot(v167, "av_nodal_conduction_abnormality", "PR 333 ms.") == []


def test_ac5_beat_phrase_must_stay_inside_the_rows_ordinals(v167):
    issues = _slot(v167, "st_elevation_myocardial_infarction", "The pattern is clearest on beats 7.")
    assert len(issues) == 1 and "5-6,8-10" in issues[0].error
    assert _slot(v167, "st_elevation_myocardial_infarction", "Met on beats 5-6 and 8-10.") == []


@pytest.mark.parametrize(
    "dx,text",
    [
        ("av_nodal_conduction_abnormality", "PR is measurable on only 3 beats."),  # size of {3, 9, 10}
        ("av_nodal_conduction_abnormality", "PR measurable on beats 3, 9 and 10."),
        ("st_elevation_myocardial_infarction", "Met on 5 of 11 beats."),  # 5 fired, 11 in the recording
        ("multivessel_or_left_main_ischemia", "A 6-lead ST depression pattern."),  # six -> 6 in the rule id
    ],
)
def test_ac5_allowed_numbers_pass(v167, dx, text):
    assert _slot(v167, dx, text) == []


def test_ac5_allowed_counts_are_the_real_v167_ones(v167):
    allowance = _row(v167, "av_nodal_conduction_abnormality").allowance
    assert allowance.speakable == (3, 9, 10)
    assert 3 in allowance.numbers and 1 in allowance.numbers and 11 in allowance.numbers
    stemi = _row(v167, "st_elevation_myocardial_infarction").allowance
    assert stemi.speakable == (5, 6, 8, 9, 10) and 5 in stemi.numbers and 11 in stemi.numbers


def test_ac5_simple_risk_index_precision(v167):
    dx = "simple_risk_index_calculated"
    bad = _slot(v167, dx, "The index is 6.60.")
    assert [i for i in bad if i.check == CHECK_VALUES]
    assert _slot(v167, dx, "The index is 6.59.") == []
    assert _slot(v167, dx, "The index is 6.59007.") == []


def test_ac5_feature_typed_for_a_rule_names_the_rule_token(v167):
    case, _l, _e = v167
    issues, _a, _b = write_check_issues(
        "Index {{value feature=simple_risk_index}}.", case=case, evidence=v167[2], ledger=v167[1]
    )
    errors = [i.error for i in issues if i.check == CHECK_EMBEDS]
    assert len(errors) == 1 and "{{value rule=simple_risk_index}}" in errors[0]


# --- AC6 replay of the recorded lead texts ---------------------------------------------


def _replay(v167, turn: int) -> dict[str, list[str]]:
    case, ledger, evidence = v167
    body = _turns()[turn]
    issues, _a, _b = write_check_issues(body["markdown"], case=case, evidence=evidence, ledger=ledger)
    out: dict[str, list[str]] = {CHECK_VALUES: [], CHECK_VALUE_UNIT: [], CHECK_EMBEDS: []}
    for item in issues:
        if item.check in out:
            out[item.check].append(item.error)
    return out


def test_ac6_replay_turn_9(v167):
    got = _replay(v167, 9)
    assert got[CHECK_VALUES] == [] and got[CHECK_VALUE_UNIT] == []
    assert len(got[CHECK_EMBEDS]) == 2
    assert any("not a closed embed" in e for e in got[CHECK_EMBEDS])
    assert any("simple_risk_index" in e for e in got[CHECK_EMBEDS])


@pytest.mark.parametrize("turn", [11, 12, 13])
def test_ac6_replay_turns_11_to_13_keep_only_the_unit_error(v167, turn):
    got = _replay(v167, turn)
    assert got[CHECK_VALUES] == [] and got[CHECK_EMBEDS] == []
    assert len(got[CHECK_VALUE_UNIT]) == 1
    assert "{{value feature=PR_interval}}" in got[CHECK_VALUE_UNIT][0]


def test_ac6_replay_turn_18_keeps_exactly_one_error(v167):
    got = _replay(v167, 18)
    assert got[CHECK_VALUES] == [] and got[CHECK_EMBEDS] == []
    assert len(got[CHECK_VALUE_UNIT]) == 1 and "bpm" in got[CHECK_VALUE_UNIT][0]


def test_ac6_replay_turn_19_has_no_value_or_unit_errors(v167):
    got = _replay(v167, 19)
    assert got == {CHECK_VALUES: [], CHECK_VALUE_UNIT: [], CHECK_EMBEDS: []}


# --- AC7 write_interpretation -----------------------------------------------------------


def _interp(run, items: list[dict]) -> dict:
    tool = _tool(run, "write_interpretation")
    text = tool.invoke({"items": items})
    assert not text.startswith("Error:"), text
    return json.loads(text)


def _slots(run) -> dict:
    return dict(run.read().payload(REPORT_STORE).get("slots") or {})


def test_ac7_batch_saves_good_items_and_returns_the_bad_one_with_a_fix(run):
    result = _interp(
        run,
        [
            {"diagnosis": "av_nodal_conduction_abnormality", "text": "PR 250 ms on the one beat."},
            {"diagnosis": "st_elevation_myocardial_infarction", "text": "An ECG pattern, not a clinical diagnosis."},
            {"diagnosis": "context", "text": "The admission note records chest discomfort."},
        ],
    )
    assert result["saved"] == ["st_elevation_myocardial_infarction", "context"]
    assert [item["diagnosis"] for item in result["rejected"]] == ["av_nodal_conduction_abnormality"]
    assert "{{value feature=PR_interval beats=9}}" in result["rejected"][0]["errors"][0]
    assert set(_slots(run)) == {"st_elevation_myocardial_infarction", "context"}


def test_ac7_own_evidence_id_is_dropped_and_a_foreign_one_rejected(run):
    result = _interp(
        run,
        [
            {"diagnosis": "st_elevation_myocardial_infarction", "text": "An ECG pattern [E50]."},
            {"diagnosis": "av_nodal_conduction_abnormality", "text": "PR is prolonged [E50]."},
        ],
    )
    assert result["saved"] == ["st_elevation_myocardial_infarction"]
    assert "[E50]" not in _slots(run)["st_elevation_myocardial_infarction"]
    assert "E50 is not evidence of av_nodal_conduction_abnormality" in result["rejected"][0]["errors"][0]


def test_ac7_slot_for_a_non_present_row_is_kept_and_named_not_rendered(run):
    ledger = run.read().payload(LEDGER_STORE)["rows"]
    absent = next(k for k, v in ledger.items() if v["status"] == "absent")
    result = _interp(run, [{"diagnosis": absent, "text": "Not shown."}])
    assert result["saved"] == [absent]
    assert result["not_rendered"][0]["diagnosis"] == absent
    assert _slots(run)[absent] == "Not shown."
    assert absent not in json.loads(view_report(run))["markdown"].split("## Findings")[1].split("## ")[0]
    assert json.loads(view_report(run))["not_rendered"][0]["diagnosis"] == absent


def test_ac7_write_report_findings_is_rendered_by_code(run):
    out = write_report(run, "findings", "Anything.")
    assert out.startswith("Error:") and "rendered by code" in out
    assert "findings" not in (run.read().payload(REPORT_STORE).get("sections") or {})
    tools = [item.name for item in make_report_tools(run, agent_name="V10")]
    assert tools == ["write_interpretation", "write_report", "view_report", "submit_report"]


def test_ac7_report_patch_writes_slots_not_findings(run):
    from reasoning.report_patch import apply_report_patch

    apply_report_patch(
        run,
        {
            "slots": {"st_elevation_myocardial_infarction": "An ECG pattern."},
            "conclusion": "- [[st_elevation_myocardial_infarction]]",
        },
    )
    store = run.read().payload(REPORT_STORE)
    assert store["slots"] == {"st_elevation_myocardial_infarction": "An ECG pattern."}
    assert "An ECG pattern." in store["sections"]["findings"]["markdown"]


def test_ac7_later_call_moves_a_row_to_the_front_of_its_category(run):
    derived = derive_findings(
        case=run.read().payload(CASE_STORE),
        ledger=run.read().payload(LEDGER_STORE),
        evidence=run.read().payload(EVIDENCE_STORE),
        report_store={},
    )
    bucket = next(row.bucket for row in derived.rows if row.diagnosis == "st_elevation_myocardial_infarction")
    group = [row.diagnosis for row in derived.rows if row.bucket == bucket]
    assert len(group) >= 2
    first_by_id = sorted(group)[0]
    assert first_by_id != "st_elevation_myocardial_infarction"

    def order() -> list[str]:
        markdown = json.loads(view_report(run))["markdown"]
        lines = [line for line in markdown.split("## Findings")[1].splitlines() if line.startswith("- [[")]
        return [re.match(r"- \[\[([^\]]+)\]\]", line).group(1) for line in lines if re.match(r"- \[\[([^\]]+)\]\]", line).group(1) in group]

    assert order()[0] == first_by_id
    _interp(run, [{"diagnosis": "st_elevation_myocardial_infarction", "text": "An ECG pattern."}])
    assert order()[0] == "st_elevation_myocardial_infarction"


# --- AC8 re-decide, live ledger, submit -------------------------------------------------


def _conclusion(run) -> str:
    ledger = run.read().payload(LEDGER_STORE)
    return "\n".join(f"- [[{dx}]]" for dx in _present(ledger))


def test_ac8_redecide_updates_the_line_keeps_the_slot_and_submit_passes(run):
    _interp(run, [{"diagnosis": "av_nodal_conduction_abnormality", "text": "PR is prolonged on the one beat."}])
    out = decide(
        run,
        "av_nodal_conduction_abnormality",
        "present",
        evidence_items=[
            {
                "direction": "supports",
                "claim": "PR prolongation on beat 9",
                "refs": ["rule:rule_av_nodal_conduction_abnormality@9"],
            }
        ],
        beats="9",
    )
    new_id = json.loads(out)["evidence_ids"][0]
    assert new_id != "E44"
    case, ledger = report_case_ledger(run)
    findings = derive_findings(
        case=case, ledger=ledger, evidence=run.read().payload(EVIDENCE_STORE),
        report_store=run.read().payload(REPORT_STORE),
    ).markdown
    line = next(item for item in findings.splitlines() if item.startswith("- [[av_nodal_conduction_abnormality]]"))
    assert f"[{new_id}]" in line and "[E44]" not in line
    assert line.endswith("PR is prolonged on the one beat.")
    assert "retired" not in write_report(run, "conclusion", _conclusion(run))
    result = json.loads(submit_report(run, agent_name="V10"))
    assert result["submitted"] is True


def test_ac8_a_slot_that_now_contradicts_its_row_is_not_rendered_and_is_named(run):
    _interp(run, [{"diagnosis": "multivessel_or_left_main_ischemia", "text": "A 6-lead ST depression pattern."}])
    decide(
        run,
        "multivessel_or_left_main_ischemia",
        "present",
        evidence_items=[
            {"direction": "supports", "claim": "distal pattern", "refs": ["rule:rule_distal_lad_occlusion_suggested@3"]}
        ],
        beats="3",
    )
    assert "multivessel_or_left_main_ischemia" in _slots(run)  # the slot stays
    write_report(run, "conclusion", _conclusion(run))
    result = json.loads(submit_report(run, agent_name="V10"))
    assert result["submitted"] is True
    assert [item["diagnosis"] for item in result["not_rendered"]] == ["multivessel_or_left_main_ischemia"]
    findings = run.read().payload(REPORT_STORE)["sections"]["findings"]["markdown"]
    assert "6-lead" not in findings


def test_ac8_write_interpretation_rejections_are_never_downgraded(run):
    bad = {"diagnosis": "av_nodal_conduction_abnormality", "text": "PR 250 ms on the one beat."}
    for _ in range(4):  # the downgrade would let the 3rd identical try through
        result = _interp(run, [bad])
        assert result["saved"] == [] and len(result["rejected"]) == 1
    assert "av_nodal_conduction_abnormality" not in _slots(run)
    checks = run.read().payload(CHECKS_STORE)
    assert checks["warnings"] == []
    assert sum(row["count"] for row in checks["failures"]) == 4
    assert checks["tool_calls"]["write_interpretation"] == {"calls": 4, "rejected": 4}


# --- AC9 Measurements agreement (needs STA-468's stamp) ---------------------------------

FEATURE_TO_MEASUREMENT = {"PR_interval": "PR", "heart_rate": "rate", "qrs_duration": "QRS"}


def check_measurements_agree(rows: list[dict], scaffold_clauses: list[dict]) -> list[str]:
    """Differences between the scaffold's feature values and the Measurements table.

    A table with no measured row (the stamp is missing, every row is not computed)
    is a failure, never a pass: nothing was compared.
    """
    by_id = {str(row["id"]): row for row in rows}
    measured = [row for row in rows if row.get("status") != STATUS_NOT_COMPUTED and row.get("display") != NOT_COMPUTED]
    assert measured, "the Measurements table has no computed row (delineation stamp missing): nothing to compare"
    differences = []
    for clause in scaffold_clauses:
        row = by_id.get(FEATURE_TO_MEASUREMENT.get(clause["feature"], ""))
        if row is None or row.get("value") is None:
            continue
        shown = float(clause["rendered"].split()[0])
        if round(float(row["value"]), 4) != round(shown, 4):
            differences.append(f"{clause['token']}: scaffold {shown} vs Measurements {row['value']}")
    return differences


def test_ac9_measurements_agree_with_the_scaffold(v167):
    """Fails while the delineation stamp is missing, on purpose (STA-468)."""
    from reasoning.report_measurements import collect_measurement_rows

    case, _ledger, _evidence = v167
    rows = collect_measurement_rows(case)
    clauses = [clause for row in _derived(v167).rows for clause in row.clauses]
    differences = check_measurements_agree(rows, clauses)
    assert differences == [], "\n".join(differences)


def test_ac9_guard_a_stamp_missing_table_is_never_a_pass():
    stale = [
        {"id": "PR", "status": STATUS_NOT_COMPUTED, "display": NOT_COMPUTED, "value": None},
        {"id": "rate", "status": STATUS_NOT_COMPUTED, "display": NOT_COMPUTED, "value": None},
    ]
    with pytest.raises(AssertionError, match="nothing to compare"):
        check_measurements_agree(stale, [])


def test_ac9_guard_a_differing_pair_is_reported():
    rows = [{"id": "PR", "status": "abnormal", "display": "159", "value": 159.0}]
    clauses = [{"feature": "PR_interval", "token": "{{value feature=PR_interval beats=9}}", "rendered": "333 ms"}]
    assert check_measurements_agree(rows, clauses) == [
        "{{value feature=PR_interval beats=9}}: scaffold 333.0 vs Measurements 159.0"
    ]


# --- AC10 step records ------------------------------------------------------------------


def _finished(run) -> dict:
    from ecgpipeline import step_records

    rows = [row for row in step_records.load_records(run.run_dir, "report") if row.get("kind") == "finished"]
    assert len(rows) == 1
    return rows[0]


def test_ac10_scaffold_file_is_written_once_at_submit_by_the_report_step(run):
    from reasoning.paths import REPORT_SCAFFOLD_FILENAME
    from reasoning.run_package import _record_report_step

    target = Path(run.run_dir) / REPORT_SCAFFOLD_FILENAME
    _interp(run, [{"diagnosis": "av_nodal_conduction_abnormality", "text": "PR 250 ms."}])  # rejected
    _interp(run, [{"diagnosis": "st_elevation_myocardial_infarction", "text": "An ECG pattern."}])
    view_report(run)
    write_report(run, "conclusion", "- [[nothing_named]] 3 ms")  # rejected (calls: 2 write_report)
    write_report(run, "conclusion", _conclusion(run))
    assert not target.exists()  # nothing writes it before submit
    json.loads(submit_report(run, agent_name="V10"))
    assert not target.exists()  # nor does submit: the report step is the single writer
    _record_report_step(run)
    assert target.exists()
    rows = json.loads(target.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 13
    sources = [clause["source"] for row in rows for clause in row["clauses"]]
    assert "evidence:E51.resolved[0].cutoffs[0]" in sources
    assert "case.reads.rules.simple_risk_index.recording_output" in sources
    assert all(clause["source"] for row in rows for clause in row["clauses"])
    assert {row["diagnosis"] for row in rows} == set(AC2)


def test_ac10_finished_row_counters_match_the_scripted_calls(run):
    from reasoning.run_package import _record_report_step

    _interp(run, [{"diagnosis": "av_nodal_conduction_abnormality", "text": "PR 250 ms."}])  # 1 rejected
    _interp(run, [{"diagnosis": "av_nodal_conduction_abnormality", "text": "PR 250 ms."}])  # 2 rejected
    _interp(run, [{"diagnosis": "st_elevation_myocardial_infarction", "text": "An ECG pattern."}])  # ok
    bad = "- [[st_elevation_myocardial_infarction]] reaches 777 ms"
    write_report(run, "conclusion", bad)  # rejected
    write_report(run, "conclusion", _conclusion(run))  # ok
    json.loads(submit_report(run, agent_name="V10"))
    _record_report_step(run)
    done = _finished(run)
    assert done["submitted"] is True
    assert done["scaffold_rows"] == 13
    assert done["scaffold_value_tokens"] == sum(len(r.clauses) for r in _derived(_stores()).rows)
    assert done["slots_filled"] == 1 and done["slots_empty"] == 12
    assert done["interpretation_calls"] == 3 and done["interpretation_rejected"] == 2
    assert done["report_calls"] == 2 and done["report_rejected"] == 1
    failures = run.read().payload(CHECKS_STORE)["failures"]
    assert sum(done["rejected_by_check"].values()) == sum(row["count"] for row in failures) == 3
    assert done["rejected_by_check"]["value"] == 3  # one number error per rejected call, no dedupe


def test_ac10_check_step_contract_on_the_scripted_run(run):
    """STA-470's ``check_step_contract`` is not on this base; the test runs it once it is."""
    try:
        from ecgpipeline.step_records import check_step_contract  # type: ignore[attr-defined]
    except ImportError:
        pytest.skip("STA-470 check_step_contract is not on this base; rerun after rebasing onto it")
    from reasoning.run_package import _record_report_step

    _record_report_step(run)
    assert list(check_step_contract(run.run_dir)) == []


def test_ac10_only_the_report_step_writes_the_scaffold_file():
    src = Path(__file__).resolve().parents[2] / "src"
    users = [
        path.name
        for path in src.rglob("*.py")
        if "REPORT_SCAFFOLD_FILENAME" in path.read_text(encoding="utf-8")
        and path.name not in {"paths.py", "run_package.py"}
    ]
    assert users == []


# --- AC15 unit after a value token ------------------------------------------------------

UNIT_SENTENCE = "PR prolongation to {{value feature=PR_interval}} ms is recorded on one beat."


def _unit_issues(v167, text: str) -> list[str]:
    case, ledger, evidence = v167
    issues, _a, _b = write_check_issues(text, case=case, evidence=evidence, ledger=ledger)
    return [i.error for i in issues if i.check == CHECK_VALUE_UNIT]


def test_ac15_reject_the_recorded_sentence_and_a_beat_token(v167):
    errors = _unit_issues(v167, UNIT_SENTENCE)
    assert len(errors) == 1 and "{{value feature=PR_interval}}" in errors[0] and "already includes its unit" in errors[0]
    assert _unit_issues(v167, "PR prolongation to {{value feature=PR_interval}} is recorded on one beat.") == []
    assert len(_unit_issues(v167, "{{value feature=PR_interval beats=9}} ms after onset.")) == 1


@pytest.mark.parametrize(
    "text",
    [
        "{{value rule=lbbb_mi_score beats=5}} ms",  # a unitless token
        "{{value feature=PR_interval beats=4}} ms",  # NOT_MEASURED (no PR on beat 4)
        "{{value feature=ST_deviation_J_point lead=aVF}} ms",  # an mm token, then ms
        "{{value feature=PR_interval beats=9}} mV",  # an ms token, then mV
        "{{value feature=PR_interval beats=9}} msec",  # not a whole-word match
        "{{value feature=heart_rate}} ms",  # a bpm token, then ms
    ],
)
def test_ac15_accept_cases(v167, text):
    assert _unit_issues(v167, text) == []


def test_ac15_case_insensitive_and_bpm(v167):
    assert len(_unit_issues(v167, "{{value feature=PR_interval beats=9}} MS")) == 1
    assert len(_unit_issues(v167, "{{value feature=heart_rate}} bpm")) == 1
    assert len(_unit_issues(v167, "{{value feature=heart_rate}}bpm.")) == 1


def test_ac15_the_unit_comes_from_the_rendered_token_not_a_fixed_list(v167):
    case, ledger, evidence = copy.deepcopy(v167)
    case["reads"]["features"]["heart_rate"]["unit"] = "%"  # a future unit with no letters
    issues, _a, _b = write_check_issues("{{value feature=heart_rate}}%.", case=case, evidence=evidence, ledger=ledger)
    assert [i for i in issues if i.check == CHECK_VALUE_UNIT]
    case["reads"]["features"]["heart_rate"]["unit"] = "beats_per_min"
    issues, _a, _b = write_check_issues("{{value feature=heart_rate}} bpm", case=case, evidence=evidence, ledger=ledger)
    assert not [i for i in issues if i.check == CHECK_VALUE_UNIT]


def test_ac15_slot_and_conclusion_both_reject_it_and_it_never_downgrades(run):
    slot = _interp(run, [{"diagnosis": "av_nodal_conduction_abnormality", "text": UNIT_SENTENCE}])
    assert slot["saved"] == [] and "already includes its unit" in slot["rejected"][0]["errors"][0]
    conclusion = "- [[av_nodal_conduction_abnormality]] " + UNIT_SENTENCE
    for attempt in range(4):  # the 3rd identical call is not downgraded, and neither is the 4th
        out = write_report(run, "conclusion", conclusion)
        assert out.startswith("The report is not saved"), (attempt, out)
        assert "already includes its unit" in out
    assert "conclusion" not in (run.read().payload(REPORT_STORE).get("sections") or {})
    fixed = write_report(run, "conclusion", conclusion.replace("}} ms is", "}} is"))
    assert not fixed.startswith("The report is not saved"), fixed


def test_ac15_submit_rejects_it_four_times_and_stays_unsubmitted(run):
    text = _conclusion(run) + "\n" + UNIT_SENTENCE
    with run.write("seed_conclusion") as tx:
        stored = thaw(tx.current(REPORT_STORE))
        stored.setdefault("sections", {})["conclusion"] = {"markdown": text}
        tx.replace(REPORT_STORE, stored)
    for attempt in range(4):
        out = submit_report(run, agent_name="V10")
        assert "already includes its unit" in out, (attempt, out)
        assert run.read().payload(REPORT_STORE).get("submitted") is not True
