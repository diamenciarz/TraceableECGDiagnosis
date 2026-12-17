"""Case B: does a beat id name the same physical beat in every lead?

The cross-lead join in ``AnomalyDetector._join_components_on_beat_id`` is only
sound if ``beat_id`` comes from ONE shared R-peak detection and not from per-lead
numbering. Evidence in the code is in ``docs/specs/caseB-fixes/beat-id-alignment.md``;
these tests pin it on the real case B delineation
(``tests/fixtures/caseB/real/caseB_delineation_stage.json``: 11 beats, each with a
consensus ``anchor`` and per-lead ``R_peaks``) and on the real per-lead ST values
of ``caseB_rules_stage.json``.

Tolerance: half the median RR interval of the consensus anchors (449.75 ms at
1000 Hz). Two leads' R peaks of one beat id further apart than that could belong
to different heartbeats. The stronger check is also applied: each lead's R peak is
nearest to its own beat's anchor of all the anchors.

Not fixed here (reported): beats 1 and 2 are only 152 ms apart, and beat 1 has an
R peak on a single lead (V6).
"""

from __future__ import annotations

import copy
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.provenance import SymptomEvaluation

REAL = Path(__file__).resolve().parents[1] / "fixtures" / "caseB" / "real"
SCORE = "st_deviation_score_12_lead"
RULE = "large_st_deviation_score"
JOINED = [5, 6, 8, 9, 10]


def _beats() -> list[dict[str, Any]]:
    stage = json.loads((REAL / "caseB_delineation_stage.json").read_text(encoding="utf-8"))
    return stage["output"]["beats"]


def _r_peaks(beat: dict[str, Any]) -> dict[str, int]:
    return {lead: int(f["R_peaks"]) for lead, f in beat["leads"].items() if "R_peaks" in f}


def _anchors(beats: list[dict[str, Any]]) -> list[int]:
    return [int(b["anchor"]) for b in beats]


def _tolerance(beats: list[dict[str, Any]]) -> float:
    anchors = _anchors(beats)
    return statistics.median(b - a for a, b in zip(anchors, anchors[1:])) / 2


def _violations(beats: list[dict[str, Any]], tol: float) -> list[str]:
    """Every way a beat id fails to name one physical beat across leads."""
    anchors = _anchors(beats)
    found: list[str] = []
    for beat in beats:
        peaks = _r_peaks(beat)
        for lead, sample in peaks.items():
            nearest = min(range(len(anchors)), key=lambda i: abs(anchors[i] - sample))
            if beat["beat_id"] != nearest:
                found.append(f"beat {beat['beat_id']} lead {lead}: R {sample} is nearest anchor of beat {nearest}")
        leads = sorted(peaks)
        for i, a in enumerate(leads):
            for b in leads[i + 1 :]:
                if abs(peaks[a] - peaks[b]) > tol:
                    found.append(f"beat {beat['beat_id']} {a}/{b}: {abs(peaks[a] - peaks[b])} samples apart")
    return found


def _score_row() -> dict[str, Any]:
    stage = json.loads((REAL / "caseB_rules_stage.json").read_text(encoding="utf-8"))
    return next(r for r in stage["visualization"] if r["rule_name"] == RULE)["triggered_symptoms"][0]


def test_anchors_and_tolerance_are_the_measured_ones():
    beats = _beats()
    assert [b["beat_id"] for b in beats] == list(range(11))
    assert _anchors(beats) == [370, 1050, 1202, 2102, 2962, 3890, 4800, 5699, 6582, 7512, 8419]
    assert _tolerance(beats) == pytest.approx(449.75)
    # reported, not fixed: beats 1 and 2 are 152 ms apart and beat 1 is seen on one lead only
    assert _anchors(beats)[2] - _anchors(beats)[1] == 152
    assert list(_r_peaks(beats[1])) == ["V6"]


def test_every_lead_pair_of_one_beat_id_names_the_same_physical_beat():
    beats = _beats()
    tol = _tolerance(beats)
    assert _violations(beats, tol) == []
    pairs = 0
    for beat in beats:
        peaks = _r_peaks(beat)
        spread = max(peaks.values()) - min(peaks.values())
        assert spread <= tol, beat["beat_id"]
        pairs += len(peaks) * (len(peaks) - 1) // 2
    assert pairs > 400  # not hollow: beats 2-10 carry 11-12 leads each
    # the joined beats of the 12-lead score: all 12 leads have an R peak
    for beat_id in JOINED:
        assert len(_r_peaks(beats[beat_id])) == 12
    assert max(max(_r_peaks(b).values()) - min(_r_peaks(b).values()) for b in _beats()) == 160  # beat 4, ms


def test_join_keeps_exactly_the_beats_where_every_component_lead_has_a_value():
    """Real joining path: the engine's multi-lead formula over the 12 real per-lead ST rows."""
    score = _score_row()
    components = score["components"]
    assert len(components) == 12
    detector = AnomalyDetector.from_graphml(REAL / "kb160701_Graph.graphml")
    cache = {
        comp["node_name"]: SymptomEvaluation(
            comp["node_name"],
            np.asarray(comp["value"], dtype=float),
            np.asarray(comp["indexes"]["points"], dtype=int),
            dict(comp),
            beat_ids=np.asarray(comp["beat_ids"], dtype=int),
        )
        for comp in components
    }
    joined = detector._evaluate_symptom(SCORE, {}, 250, None, _cache=cache)

    expected = sorted(set.intersection(*({int(b) for b in c["beat_ids"]} for c in components)))
    assert expected == JOINED
    assert joined.beat_ids.tolist() == expected
    # the score on each joined id is the abs-sum of the 12 leads' values AT THAT id
    by_lead = {c["lead"]: dict(zip(c["beat_ids"], c["value"])) for c in components}
    want = [sum(abs(v[b]) for v in by_lead.values()) for b in expected]
    assert np.asarray(joined.value).tolist() == pytest.approx(want)

    beats = {b["beat_id"]: b for b in _beats()}
    tol = _tolerance(list(beats.values()))
    for beat_id in expected:
        peaks = _r_peaks(beats[beat_id])
        assert set(by_lead) <= set(peaks)  # every component lead has an R peak on this id
        used = [peaks[lead] for lead in by_lead]
        assert max(used) - min(used) <= tol
        assert all(abs(p - beats[beat_id]["anchor"]) <= tol for p in used)


def test_per_lead_renumbering_breaks_the_alignment_check():
    beats = _beats()
    tol = _tolerance(beats)
    assert _violations(beats, tol) == []
    shifted = copy.deepcopy(beats)
    # renumber lead II per lead: its fiducials of beat k move to id k+1 (what per-lead numbering would do)
    for k in range(len(shifted) - 1, 0, -1):
        previous = shifted[k - 1]["leads"].get("II")
        if previous is None:
            shifted[k]["leads"].pop("II", None)
        else:
            shifted[k]["leads"]["II"] = dict(previous)
    shifted[0]["leads"].pop("II", None)
    found = _violations(shifted, tol)
    assert found
    assert any("lead II" in v and "nearest anchor" in v for v in found)
    assert any("II/" in v or "/II" in v for v in found)  # also the tolerance check, one beat apart ~900 ms
