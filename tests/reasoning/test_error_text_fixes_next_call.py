"""H3: a reasoning tool error lists the refs and ids that would pass.

Oracle (the paste test): the first ref or id the error lists, put into the same call,
passes that check. Real tools: ``decide`` and the read tools on a stored case.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import pytest

from reasoning.case_reads import READS_KEY
from reasoning.decide import decide
from reasoning.harness import STEMI_ID, seed_zero_beat_run
from reasoning.read_tools import make_read_tools, read_context_note
from reasoning.resolve import GRAMMAR_ALLOWED
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.turn_loop import load_package_config

CAVEAT = {"direction": "caveat", "claim": "No analysable beats."}


def _rule_less(tmp_path: Path) -> ReasoningRunState:
    """The zero-beat case with every rule removed: patient, feature refs remain."""
    state, _fixture = seed_zero_beat_run(tmp_path / "run", config=load_package_config("V8"))
    case = copy.deepcopy(state.read().payload(CASE_STORE))
    case.setdefault("evaluability", {})["rules"] = {}
    case[READS_KEY]["rules"] = {}
    with state.write("strip-rules") as tx:
        tx.replace(CASE_STORE, case)
    return state


def _decide(state: ReasoningRunState, refs: list[str]) -> str:
    return decide(state, STEMI_ID, "undetermined", [{**CAVEAT, "refs": refs}], missing=["age"])


def _first_listed_ref(error: str) -> str:
    """First ref after ``Refs that resolve:``, or the first one in the plain ``Allowed:`` list."""
    tail = error.split("Refs that resolve: ", 1)[1] if "Refs that resolve: " in error else error.split("Allowed: ", 1)[1]
    first = tail.split(", ")[0].strip()
    return first[:-1] if first.endswith(".") else first


def test_decide_empty_refs_error_lists_refs_that_resolve(tmp_path: Path) -> None:
    state = _rule_less(tmp_path)
    try:
        error = _decide(state, [])
        assert error.startswith("Error: refs: evidence item 1 for STEMI has no refs"), error
        assert "no rule: refs exist in this case" in error
        assert "patient:age" in error
        assert GRAMMAR_ALLOWED not in error and "(none)" not in error
        # Paste test: the first listed ref makes the same call succeed.
        pasted = _first_listed_ref(error)
        assert pasted.startswith(("feature:", "quote:", "patient:")), pasted
        result = _decide(state, [pasted])
        assert not result.startswith("Error"), (pasted, result)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_decide_empty_refs_error_with_every_scheme_present_lists_every_ref(tmp_path: Path) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "run", config=load_package_config("V8"))
    try:
        error = _decide(state, [])
        assert "evidence item 1 for STEMI has no refs" in error
        assert "rule:stemi_rule@all" in error and "patient:age" in error
        assert "no rule: refs exist" not in error
        pasted = _first_listed_ref(error)
        assert not _decide(state, [pasted]).startswith("Error"), pasted
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_second_item_is_numbered(tmp_path: Path) -> None:
    state = _rule_less(tmp_path)
    try:
        ok = {**CAVEAT, "refs": ["patient:age"]}
        error = decide(state, STEMI_ID, "undetermined", [ok, {**CAVEAT, "refs": []}], missing=["age"])
        assert "evidence item 2 for STEMI has no refs" in error, error
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_unknown_rule_ref_never_says_allowed_none(tmp_path: Path) -> None:
    state = _rule_less(tmp_path)
    try:
        error = _decide(state, ["rule:rule_X@all"])
        assert error.startswith("Error: refs: rule:rule_X@all is not a known ref"), error
        assert "no rule: refs exist in this case" in error
        assert "Allowed: (none)" not in error and "(none)" not in error
        assert "patient:age" in error
        result = _decide(state, [_first_listed_ref(error)])
        assert not result.startswith("Error"), result
    finally:
        discard_reasoning_run_state(state.run_dir)


@pytest.mark.parametrize(
    ("bad", "scheme"),
    [
        ("quote:q_missing", "quote"),
        ("note:n_missing", "note"),
        ("doc:d_missing", "doc"),
    ],
)
def test_other_schemes_with_no_refs_say_so_and_list_what_resolves(
    tmp_path: Path, bad: str, scheme: str
) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "run", config=load_package_config("V8"))
    try:
        error = _decide(state, [bad])
        assert error.startswith(f"Error: refs: {bad} is not a"), error
        assert f"no {scheme}: refs exist in this case" in error
        assert "(none)" not in error
        pasted = _first_listed_ref(error)
        assert not _decide(state, [pasted]).startswith("Error"), (pasted, error)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_unknown_ref_of_a_scheme_that_has_refs_lists_them(tmp_path: Path) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "run", config=load_package_config("V8"))
    try:
        error = _decide(state, ["rule:rule_X@all"])
        assert "Allowed: rule:stemi_rule@all" in error, error
        pasted = _first_listed_ref(error)
        assert not _decide(state, [pasted]).startswith("Error"), (pasted, error)
        patient = _decide(state, ["patient:nope"])
        assert "Allowed: patient:age" in patient, patient
    finally:
        discard_reasoning_run_state(state.run_dir)


def _notes_case(*note_ids: str) -> dict[str, Any]:
    return {
        "candidates": [{"id": "type_4b_mi"}],
        READS_KEY: {
            "mapping": {
                "notes": [
                    {"note_id": note_id, "text": f"A made up note {note_id}.", "quotes": [], "document_id": "d1"}
                    for note_id in note_ids
                ]
            }
        },
    }


def test_read_context_note_with_no_notes_says_so() -> None:
    error = read_context_note(_notes_case(), "note_x")
    assert error == "Error: id: note_x is not a context note. This case has no context notes."
    assert "(none)" not in error
    empty = read_context_note(_notes_case(), "")
    assert empty == "Error: id: a note id is required. This case has no context notes."


def test_read_context_note_lists_the_note_ids_and_the_first_one_reads() -> None:
    case = _notes_case("note_a", "note_b")
    error = read_context_note(case, "note_zzz")
    assert error.startswith("Error: id: note_zzz is not a context note"), error
    assert "Allowed: note:note_a, note:note_b" in error
    pasted = _first_listed_ref(error)
    assert pasted == "note:note_a"
    assert not read_context_note(case, pasted).startswith("Error")


def test_read_context_note_through_the_real_tool_object(tmp_path: Path) -> None:
    state, _fixture = seed_zero_beat_run(tmp_path / "run", config=load_package_config("V8"))
    try:
        tool = next(item for item in make_read_tools(state) if item.name == "read_context_note")
        result = tool.invoke({"id": "note_x"})
        assert re.fullmatch(
            r"Error: id: note_x is not a context note\. This case has no context notes\.", str(result)
        ), result
    finally:
        discard_reasoning_run_state(state.run_dir)
