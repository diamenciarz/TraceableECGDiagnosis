"""Needs confirmation sits above Not assessed. Code owns both sections."""

from __future__ import annotations

from reasoning.report_render import REPORT_LAYOUT, render_code_sections


def _case() -> dict:
    return {
        "evaluability": {"analysable_beats": 8},
        "candidates": [
            {
                "id": "type_4b_mi",
                "label": "Type 4b MI",
                "missing_patient": ["type4b_stent_thrombosis_evidence"],
            },
            {
                "id": "type_4a_mi",
                "label": "Type 4a MI",
                "missing_patient": ["type4a_postprocedure_troponin_gt_5_url"],
            },
            {"id": "other_dx", "label": "Other", "missing_patient": ["age"]},
        ],
        "reads": {
            "mapping": {
                "notes": [
                    {
                        "note_id": "note_4b",
                        "text": "Suspected stent thrombosis.",
                        "quotes": ["Suspected stent thrombosis."],
                        "document_id": "d1",
                        "subject_keys": ["type4b_stent_thrombosis_evidence"],
                    },
                    {
                        "note_id": "note_4a",
                        "text": "Pre-procedure troponin only.",
                        "quotes": ["131 ng/L before the procedure"],
                        "document_id": "d1",
                        "subject_keys": ["type4a_postprocedure_troponin_gt_5_url"],
                    },
                ]
            }
        },
    }


def _ledger() -> dict:
    return {
        "rows": {
            "type_4b_mi": {
                "status": "undetermined",
                "missing_fields": [],
                "next_step": "Confirm stent thrombosis on angiography.",
            },
            "type_4a_mi": {
                "status": "undetermined",
                "missing_fields": ["type4a_postprocedure_troponin_gt_5_url"],
                "next_step": "Enter the post-procedure troponin.",
            },
            "other_dx": {"status": "undetermined", "missing_fields": []},
        }
    }


def test_needs_confirmation_is_above_not_assessed_and_they_do_not_overlap() -> None:
    names = [key for key, _title in REPORT_LAYOUT]
    assert names.index("needs_confirmation") < names.index("not_assessed")
    sections = render_code_sections(case=_case(), ledger=_ledger())
    confirm = sections["needs_confirmation"]
    missed = sections["not_assessed"]
    assert confirm["foldable"] is True
    assert confirm["folded"] is False
    assert missed["foldable"] is True
    assert missed["folded"] is True
    assert missed["fields_collapsed"] is True
    confirmed_ids = {item["diagnosis"] for item in confirm["items"]}
    missed_ids = {item["diagnosis"] for item in missed["items"]}
    assert confirmed_ids == {"type_4b_mi", "type_4a_mi"}
    assert "other_dx" in missed_ids
    assert confirmed_ids.isdisjoint(missed_ids)
    for item in confirm["items"]:
        assert item["note_citations"]
        assert item["next_step"]
    other = next(item for item in missed["items"] if item["diagnosis"] == "other_dx")
    assert other["missing_fields"] == ["age"]
    assert other["fields_collapsed"] is True
