"""decide rejects a present/absent row that cites only notes, and stores next_step."""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.decide import decide
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState, discard_reasoning_run_state


def _state(tmp_path: Path) -> ReasoningRunState:
    case = {
        "candidates": [
            {
                "id": "type_4b_mi",
                "missing_patient": ["type4b_stent_thrombosis_evidence"],
            }
        ],
        "evaluability": {"analysable_beats": 4},
        "reads": {
            "mapping": {
                "notes": [
                    {
                        "note_id": "note_suspected",
                        "text": "Suspected stent thrombosis.",
                        "quotes": ["Suspected stent thrombosis."],
                        "document_id": "d1",
                        "subject_keys": ["type4b_stent_thrombosis_evidence"],
                    }
                ]
            }
        },
    }
    state = ReasoningRunState.load(tmp_path / "decide")
    with state.write("seed") as tx:
        tx.replace(CASE_STORE, case)
    return state


def test_present_on_a_note_alone_is_rejected(tmp_path: Path) -> None:
    state = _state(tmp_path)
    try:
        result = decide(
            state,
            "type_4b_mi",
            "present",
            evidence_items=[{
                "direction": "supports",
                "claim": "the note says suspected",
                "refs": ["note:note_suspected"],
            }],
        )
        assert result.startswith("Error:")
        assert "note" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_missing_is_filled_and_next_step_is_stored(tmp_path: Path) -> None:
    state = _state(tmp_path)
    try:
        result = decide(
            state,
            "type_4b_mi",
            "undetermined",
            evidence_items=[{
                "direction": "caveat",
                "claim": "angiography is not in the record",
                "refs": ["note:note_suspected"],
            }],
            missing=[],
            next_step="Confirm stent thrombosis on the angiogram.",
        )
        payload = json.loads(result)
        assert payload["next_step"] == "Confirm stent thrombosis on the angiogram."
        assert "type4b_stent_thrombosis_evidence" in payload["missing_fields"]
        row = state.read().payload(LEDGER_STORE)["rows"]["type_4b_mi"]
        assert row["next_step"] == "Confirm stent thrombosis on the angiogram."
        assert row["missing_fields"] == ["type4b_stent_thrombosis_evidence"]
    finally:
        discard_reasoning_run_state(state.run_dir)
