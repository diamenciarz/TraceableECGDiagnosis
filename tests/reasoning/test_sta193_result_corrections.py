"""STA-193: list recorded corrections under each changed result."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.qualifier_eval import (
    SOURCE_CODE,
    SOURCE_JUDGED,
    fact_row,
    qualifier_targets,
    run_qualifier_eval_phase,
    save_facts,
)
from reasoning.report_render import assemble_report_document, render_changes_during_review
from reasoning.run_overrides import KIND_QUALIFIER, append_entry, load_overrides
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    FROZEN_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    discard_reasoning_run_state,
)
from reasoning.turn_loop import load_package_config
from reasoning.wiki_pages import build_page
from tests.reasoning.test_signal_check import (
    AMP_NODE,
    QRS_NODE,
    QRS_RULE,
    ST_NODE,
    WIDE_QRS_ID,
    _qrs_graph,
    _rerun_window,
    _seed_window_run,
)

JOINT_RULE = "joint_qrs_amp_rule"
JOINT_DX = "Joint_Wide_Tall"
Q_HABITUS = "q_habitus"


def _feature_entry(
    node: str,
    feature: str,
    lead: str,
    value: float,
    *,
    beats: str = "all",
    old: float = 0.2,
    reason: str = "Rechecked against neighbours.",
) -> dict:
    return {
        "kind": "feature",
        "feature": feature,
        "node": node,
        "lead": lead,
        "beats": beats,
        "old": old,
        "new": value,
        "reason": reason,
        "by": "signal_check",
    }


def _qrs_entry(value: float, *, reason: str = "QRS duration rechecked.") -> dict:
    return _feature_entry(QRS_NODE, "qrs_duration", "V1", value, old=80.0, reason=reason)


def _amp_entry(value: float, *, reason: str = "R amplitude rechecked.") -> dict:
    return _feature_entry(AMP_NODE, "r_amplitude", "V1", value, old=1.2, reason=reason)


def _st_entry(value: float, *, reason: str = "ST deviation rechecked.") -> dict:
    return _feature_entry(ST_NODE, "st_deviation_j_point", "V3", value, old=0.2, reason=reason)


def _joint_graph() -> nx.DiGraph:
    graph = _qrs_graph()
    graph.add_node(JOINT_RULE, type="Rule", formula=f"{QRS_NODE} >= 120 and {AMP_NODE} >= 2")
    graph.add_node(JOINT_DX, type="Diagnosis", Name="Joint wide tall")
    graph.add_edge(QRS_NODE, JOINT_RULE, relationship="triggers")
    graph.add_edge(AMP_NODE, JOINT_RULE, relationship="triggers")
    graph.add_edge(JOINT_RULE, JOINT_DX, relationship="results_in")
    return graph


def _qualifier_graph() -> nx.DiGraph:
    graph = _qrs_graph()
    graph.add_node(
        Q_HABITUS,
        type="Qualifier",
        text="Body habitus changes voltage.",
        targets=[WIDE_QRS_ID],
        effect={"kind": "interpret", "how": "treat low voltage as expected"},
        condition={"type": "text", "text": "Context names obesity."},
    )
    graph.add_edge(Q_HABITUS, WIDE_QRS_ID, relationship="qualifies")
    return graph


def _seed_qualifier_fact(
    state, window, qid: str, *, applies: bool, source: str = SOURCE_JUDGED
) -> None:
    save_facts(
        state,
        {
            qid: fact_row(
                qid,
                applies=applies,
                source=source,
                reason="Judged from the case.",
                targets=qualifier_targets(window.graph, qid),
            )
        },
        case=state.read().payload(CASE_STORE),
    )


def _item(rendered: dict, entry_id: str) -> dict:
    for row in list(rendered.get("items") or []):
        if str(row.get("id") or "") == entry_id:
            return row
    for fold in rendered.get("folds") or []:
        for row in fold.get("items") or []:
            if str(row.get("id") or "") == entry_id:
                return row
    raise AssertionError(f"missing entry {entry_id}")


def _group(rendered: dict, node: str) -> dict:
    for row in rendered.get("result_groups") or []:
        if str(row.get("node") or "") == node:
            return row
    raise AssertionError(f"missing result group {node}")


def _wiki_types(item: dict) -> set[str]:
    return {
        str(target.get("type") or "")
        for target in item.get("wiki_targets") or []
        if target.get("type")
    }


def _other_ids(rendered: dict) -> set[str]:
    found: set[str] = set()
    for fold in rendered.get("folds") or []:
        if str(fold.get("id") or "") != "other_recorded_corrections":
            continue
        for row in fold.get("items") or []:
            found.add(str(row.get("id") or ""))
    return found


def _render_document(state, window, overrides):
    snapshot = state.read()
    return assemble_report_document(
        case=snapshot.payload(CASE_STORE),
        ledger=snapshot.payload(LEDGER_STORE),
        evidence=snapshot.payload(EVIDENCE_STORE),
        report_store=snapshot.payload(REPORT_STORE),
        graph=window.graph,
        config=load_package_config(),
        overrides=overrides,
        run_dir=state.run_dir,
    )


def test_two_dependency_corrections_list_under_the_changed_result():
    graph = _joint_graph()
    qrs = {**_qrs_entry(140.0), "id": "e1"}
    amp = {**_amp_entry(2.5), "id": "e2"}
    rendered = render_changes_during_review(
        {
            "entries": [qrs, amp],
            "effects": [
                {
                    "entry_ids": ["e1", "e2"],
                    "changed": [
                        {
                            "node": JOINT_RULE,
                            "before": {"satisfied": False},
                            "after": {"satisfied": True},
                        },
                        {
                            "node": JOINT_DX,
                            "before": {"math_status": "absent"},
                            "after": {"math_status": "present"},
                        },
                    ],
                }
            ],
        },
        case={"candidates": [{"id": JOINT_DX}], "reads": {"rules": {}}},
        graph=graph,
    )
    joint = _group(rendered, JOINT_RULE)
    ids = [str(item.get("id") or "") for item in joint.get("items") or []]
    assert ids == ["e1", "e2"]
    body = str(rendered.get("body") or "")
    assert "QRS duration rechecked." in body
    assert "R amplitude rechecked." in body
    assert "together with" not in body
    assert "each sufficient" not in body
    assert "needed in combination" not in body
    first = _item(rendered, "e1")
    second = _item(rendered, "e2")
    assert first["changed_result"] is True
    assert second["changed_result"] is True
    assert "feature" in _wiki_types(first)
    assert "feature" in _wiki_types(second)
    assert JOINT_RULE in (first.get("affected") or [])
    assert JOINT_RULE in (second.get("affected") or [])
    dx = _group(rendered, JOINT_DX)
    assert [str(item.get("id") or "") for item in dx.get("items") or []] == ["e1", "e2"]
    assert not rendered.get("folds")


def test_correction_outside_changed_result_stays_in_other_fold():
    graph = _qrs_graph()
    rendered = render_changes_during_review(
        {
            "entries": [
                {**_qrs_entry(140.0), "id": "e1"},
                {**_st_entry(0.3), "id": "e2"},
            ],
            "effects": [
                {
                    "entry_ids": ["e1", "e2"],
                    "changed": [
                        {
                            "node": QRS_RULE,
                            "before": {"satisfied": False},
                            "after": {"satisfied": True},
                        }
                    ],
                }
            ],
        },
        case={"candidates": [{"id": WIDE_QRS_ID}], "reads": {"rules": {}}},
        graph=graph,
    )
    group = _group(rendered, QRS_RULE)
    assert [str(item.get("id") or "") for item in group.get("items") or []] == ["e1"]
    assert _item(rendered, "e1")["changed_result"] is True
    assert _item(rendered, "e2")["changed_result"] is False
    assert _other_ids(rendered) == {"e2"}
    fold = rendered["folds"][0]
    assert fold["id"] == "other_recorded_corrections"
    assert "ST deviation rechecked." in str(fold.get("body") or "")
    assert "ST deviation rechecked." not in str(rendered.get("body") or "")
    assert "QRS duration rechecked." in str(rendered.get("body") or "")


def test_old_credit_fields_are_ignored_and_still_render():
    graph = _joint_graph()
    rendered = render_changes_during_review(
        {
            "entries": [
                {**_qrs_entry(140.0), "id": "e1"},
                {**_amp_entry(2.5), "id": "e2"},
            ],
            "effects": [
                {
                    "entry_ids": ["e1", "e2"],
                    "changed": [
                        {
                            "node": JOINT_RULE,
                            "before": {"satisfied": False},
                            "after": {"satisfied": True},
                        }
                    ],
                    "credited": {"e1": [JOINT_RULE], "e2": []},
                    "together_with": {"e1": ["e2"], "e2": ["e1"]},
                    "each_sufficient": {"e1": [JOINT_RULE]},
                    "combination": {"e1": ["e2"]},
                    "unattributed": ["orphan_rule"],
                }
            ],
        },
        case={"candidates": [{"id": JOINT_DX}], "reads": {"rules": {}}},
        graph=graph,
    )
    ids = [str(item.get("id") or "") for item in _group(rendered, JOINT_RULE).get("items") or []]
    assert ids == ["e1", "e2"]
    body = str(rendered.get("body") or "")
    assert "together with" not in body
    assert "each sufficient" not in body
    assert "needed in combination" not in body
    assert "cause not attributed" not in body
    assert "orphan_rule" not in body
    assert _item(rendered, "e1").get("together_with") in (None, [])
    assert _item(rendered, "e2").get("each_sufficient") in (None, [])


def test_changed_result_wiki_page_lists_the_same_corrections(tmp_path: Path):
    window = _rerun_window(graph=_joint_graph())
    state, _viz = _seed_window_run(tmp_path / "wiki-corrections", window)
    try:
        overrides = {
            "schema_version": 1,
            "entries": [
                {**_qrs_entry(140.0), "id": "e1"},
                {**_amp_entry(2.5), "id": "e2"},
            ],
            "effects": [
                {
                    "entry_ids": ["e1", "e2"],
                    "changed": [
                        {
                            "node": JOINT_RULE,
                            "before": {"satisfied": False},
                            "after": {"satisfied": True},
                        }
                    ],
                }
            ],
            "summary": "",
            "finished": True,
            "reran": True,
        }
        with state.write("freeze") as tx:
            tx.replace(
                FROZEN_STORE,
                {
                    "schema_version": 1,
                    "frozen": True,
                    "pending": [],
                    "reeval": {"signal_check": False, "trees": {}},
                    "case": state.read().payload(CASE_STORE),
                    "ledger": {},
                    "overrides": overrides,
                    "facts": {},
                },
            )
        page = build_page(
            "rule",
            JOINT_RULE,
            graph=window.graph,
            run_dir=state.run_dir,
        )
        texts = [str(block.get("text") or "") for block in page.get("blocks") or []]
        blob = "\n".join(texts)
        assert "QRS duration rechecked." in blob
        assert "R amplitude rechecked." in blob
        section = build_page(
            "section",
            "changes_during_review",
            graph=window.graph,
            run_dir=state.run_dir,
        )
        section_text = "\n".join(str(block.get("text") or "") for block in section.get("blocks") or [])
        assert JOINT_RULE in section_text
        assert "QRS duration rechecked." in section_text
        assert "R amplitude rechecked." in section_text
        document = _render_document(state, window, overrides)
        changes = next(row for row in document["sections"] if row["id"] == "changes_during_review")
        assert "QRS duration rechecked." in str(changes.get("body") or "")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_qualifier_evaluator_entry_records_before_when_reversing_applies(tmp_path: Path):
    window = _rerun_window(graph=_qualifier_graph())
    state, viz = _seed_window_run(tmp_path / "eval_before_reverse", window)
    try:
        # The stored fact is not an evaluator's judgement (a resume keeps those,
        # see test_v8_qualifier_resume.py). The phase's judgement replaces it and
        # the entry records what it replaced.
        _seed_qualifier_fact(state, window, Q_HABITUS, applies=True, source=SOURCE_CODE)
        run_qualifier_eval_phase(
            state,
            llm=ScriptedChatModel(
                responses=[
                    ai_tool_call(
                        "return_condition",
                        {"outcome": "does_not_apply", "reason": "Judged from the case.", "evidence": []},
                        call_id="qe-return",
                    ),
                    ai_stop("Qualifier judged."),
                ]
            ),
            graph=window.graph,
            visualization=viz,
        )
        entry = next(
            item
            for item in load_overrides(state).get("entries") or []
            if str(item.get("qualifier") or "") == Q_HABITUS
        )
        assert isinstance(entry.get("before"), dict)
        assert entry["before"].get("applies") is True
        assert entry.get("applies") is False
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_qualifier_evaluator_entry_before_null_when_no_prior(tmp_path: Path):
    window = _rerun_window(graph=_qualifier_graph())
    state, viz = _seed_window_run(tmp_path / "eval_before_pending", window)
    try:
        run_qualifier_eval_phase(
            state,
            llm=ScriptedChatModel(
                responses=[
                    ai_tool_call(
                        "return_condition",
                        {"outcome": "does_not_apply", "reason": "Judged from the case.", "evidence": []},
                        call_id="qe-return",
                    ),
                    ai_stop("Qualifier judged."),
                ]
            ),
            graph=window.graph,
            visualization=viz,
        )
        entry = next(
            item
            for item in load_overrides(state).get("entries") or []
            if str(item.get("qualifier") or "") == Q_HABITUS
        )
        assert "before" in entry
        assert entry.get("before") is None
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_qualifier_append_records_before_null_when_no_prior(tmp_path: Path):
    window = _rerun_window(graph=_qualifier_graph())
    state, _viz = _seed_window_run(tmp_path / "append_before_pending", window)
    try:
        payload = append_entry(
            state,
            {
                "kind": KIND_QUALIFIER,
                "qualifier": Q_HABITUS,
                "applies": False,
                "reason": "Judged from the case.",
                "by": WIDE_QRS_ID,
            },
        )
        entry = (payload.get("entries") or [])[-1]
        assert "before" in entry
        assert entry.get("before") is None
    finally:
        discard_reasoning_run_state(state.run_dir)
