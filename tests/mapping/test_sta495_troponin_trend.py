"""STA-495 AC2: deterministic, negation-safe troponin rise/fall mapping.

Everything goes through ``run_patient_mapping`` with a scripted chat model as
the only LLM stand-in. No model, no network. Writes stay under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from tests.mapping.test_sta394_review_scope import review_root  # noqa: F401

ABOVE = "troponin_above_99th_percentile_url"
RISE = "troponin_rising_or_falling"
DOC = "context.txt"


def _nodes() -> list[dict[str, Any]]:
    return [
        {"node_name": name, "label": name, "datatype": "bool", "subject_key": name, "description": "", "unit": ""}
        for name in (ABOVE, RISE)
    ]


def _map(root: Path, text: str, submit: dict[str, str] | None, label: str) -> dict[str, Any]:
    """``submit`` maps node -> verbatim quote the stub worker files as true. Never handed a RISE value unless listed."""
    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping

    def factory(spec: dict[str, Any]) -> ScriptedChatModel:
        steps = [ai_tool_call("read_document", {"doc": DOC, "page": 1}, call_id="read")]
        for index, (node, quote) in enumerate((submit or {}).items()):
            steps.append(
                ai_tool_call(
                    "submit_value",
                    {"node": node, "value": True, "polarity": "asserted", "quotes": [quote]},
                    call_id=f"sub-{index}",
                )
            )
        steps.append(ai_stop("done"))
        return ScriptedChatModel(responses=steps)

    with job_budget(1.0, run_path=root / "budgets" / label):
        artifact = run_patient_mapping(
            [{"name": DOC, "text": text}],
            _nodes(),
            model="scripted",
            patient_id="p1",
            signal_id=f"uploaded:p1/{label}",
            llm_factory=factory,
            graph_path=f"kb/{label}.graphml",
            run_root=root / "work" / label,
            prompt_version="V2",
        )
    assert artifact["status"] == "complete", artifact.get("reason") or artifact.get("lead_stopped_reason")
    return artifact


def _values(artifact: dict[str, Any]) -> dict[str, Any]:
    return artifact["rules_projection"]["values"]


def test_scenario_a_both_fields_true_from_quote(review_root: Path) -> None:
    quote = "Troponin was above the 99th percentile on arrival and a later sample was higher"
    art = _map(review_root, f"Chest pain.\n{quote}.", {ABOVE: quote}, "a")
    assert _values(art)[ABOVE] is True
    assert _values(art)[RISE] is True
    row = next(r for r in art["assignments"] if r["subject_key"] == RISE)
    assert row["quotes"] and row["spans"]
    assert row["source"] == "deterministic_troponin_trend"


@pytest.mark.parametrize(
    "text",
    [
        "Troponin pending.",
        "No rise in troponin.",
        "Troponin negative.",
        "Troponin flat.",
        "Troponin stable.",
        "Troponin not measured.",
        "Troponin 80 ng/L, above the 99th percentile.",
        "Troponin rise above the 99th percentile.",
        "Chest pain for two hours. No troponin result is in the note.",
    ],
)
def test_negated_pending_or_single_value_leaves_rise_unknown(review_root: Path, text: str) -> None:
    label = "neg" + str(abs(hash(text)))
    submit = {ABOVE: text.rstrip(".")} if "99th" in text else None
    art = _map(review_root, text, submit, label)
    assert RISE not in _values(art)  # not true and not false
    assert RISE in art["rules_projection"]["unknown"]


def test_no_troponin_text_leaves_unknown(review_root: Path) -> None:
    art = _map(review_root, "Age 61. Comfortable sitting.", None, "none")
    assert RISE not in _values(art)


def test_fell_and_rose_assert_true(review_root: Path) -> None:
    art = _map(review_root, "Troponin rose from 20 to 400 ng/L over six hours.", None, "rose")
    assert _values(art)[RISE] is True


_RISE_TEXT = "Troponin rose from 20 to 80 ng/L overnight."


def _post_pass(row: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    from mapping.troponin_trend import apply_troponin_trend

    changed = apply_troponin_trend([row], documents=[{"name": DOC, "text": _RISE_TEXT}], nodes=_nodes()[1:])
    return changed, row


def test_post_pass_sets_an_unknown_row_from_the_document() -> None:
    changed, row = _post_pass({"subject_key": RISE, "value": None})
    assert changed is True and row["value"] is True  # control: the guards below are what stop this


def test_post_pass_never_overrides_a_mapper_set_false() -> None:
    changed, row = _post_pass({"subject_key": RISE, "value": False, "status": "clear"})
    assert changed is False and row["value"] is False


def test_post_pass_never_overrides_a_conflict_row() -> None:
    changed, row = _post_pass({"subject_key": RISE, "value": None, "status": "conflict"})
    assert changed is False and row["value"] is None and row["status"] == "conflict"


def test_post_pass_leaves_a_row_with_candidates_alone() -> None:
    changed, row = _post_pass({"subject_key": RISE, "value": None, "candidates": [{"value": False}]})
    assert changed is False and row["value"] is None
