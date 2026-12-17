"""STA-383: semi-match scoring still reaches the public totals."""

from __future__ import annotations

from app.evaluation_service import _summary_text, _totals
from evaluation.scoring import SubtypeIndex, score_diagnoses


def _ancestor_index() -> SubtypeIndex:
    index = SubtypeIndex()
    index.ids.update({"STEMI", "inferior STEMI"})
    index.up["inferior STEMI"] = {"STEMI": 1}
    index.loaded = True
    return index


def test_semi_match_counts_reach_totals_and_summary() -> None:
    index = _ancestor_index()
    result = {
        "diagnosis_ranking": [{"name": "STEMI", "active": True}],
        "visualization": [
            {
                "rule_name": "R1",
                "satisfied": True,
                "resulting_diagnoses": ["STEMI"],
            }
        ],
    }
    checked = score_diagnoses(["inferior STEMI"], [], result, mode="free", graph=index)
    diagnoses = checked["checks"]["expected_present"]["diagnoses"]
    assert diagnoses[0]["status"] == "semi-match"
    assert checked["checks"]["every_call_cited"]["pass"] is True
    rows = [{"public": {"set": "tune", "free": checked, "reasoning": None}}]
    totals = _totals(rows, 0.0, index)
    pooled = totals["free_diagnosis"]
    assert pooled["semi_as_match"]["true_expected"] == 1
    assert pooled["semi_as_match"]["true_called"] == 1
    assert pooled["semi_as_miss"]["true_expected"] == 0
    assert pooled["semi_as_miss"]["true_called"] == 0
    text = _summary_text({"folder": "run", "modes": [], "totals": totals})
    assert "free semi-as-match" in text
    assert "free semi-as-miss" in text
