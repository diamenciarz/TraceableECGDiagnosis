"""The STAFF "no ischaemia" negative acts in the record verdict, through the real scorer.

``score`` and ``check_result`` are the entries the app uses. The map is the committed one
(its entries), written for a graph fixture of the real V8 node set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.evaluation_service import check_result
from evaluation import label_map as LM
from evaluation.ground_truth import load_ground_truth
from evaluation.scoring import score
from tests.evaluation.label_map_support import (
    ANTERIOR,
    DATASETS,
    NEGATIVE_NODES,
    PRIOR_MI,
    STEMI,
    fires,
    v8_index,
)

BASELINE = DATASETS / "staff_iii" / "records" / "001a"
POST = DATASETS / "staff_iii" / "records" / "004d"
INFLATION_LAD = DATASETS / "staff_iii" / "records" / "039d"
INFERIOR_PRESENT = ("inferobasal_ischemia_suspected", "multivessel_or_left_main_ischemia")


def _absent(checked: dict[str, Any]) -> dict[str, Any]:
    return checked["checks"]["must_not_call_absent"]


@pytest.mark.parametrize("record", [BASELINE, POST], ids=["baseline", "post"])
@pytest.mark.parametrize(
    "node",
    NEGATIVE_NODES,
)
def test_an_ischaemia_call_on_a_baseline_or_post_recording_fails_the_verdict(record: Path, node: str) -> None:
    truth = load_ground_truth(record)
    checked = score(truth, fires(node), mode="free", graph=v8_index())
    assert checked["verdict"] == "fail"
    assert _absent(checked) == {"pass": False, "present": [node]}
    assert checked["called"] == [node]


def test_every_called_node_of_the_negative_is_listed() -> None:
    truth = load_ground_truth(BASELINE)
    called = [ANTERIOR, "posterolateral_ischemia_suggested", *INFERIOR_PRESENT, PRIOR_MI]
    checked = score(truth, fires(*called), mode="free", graph=v8_index())
    assert checked["verdict"] == "fail"
    assert _absent(checked)["present"] == [node for node in called if node != PRIOR_MI]


def test_the_app_entry_gives_the_same_verdict() -> None:
    truth = load_ground_truth(BASELINE)
    checked = check_result(truth, fires(STEMI), mode="free", graph=v8_index())
    assert checked["verdict"] == "fail" and _absent(checked)["present"] == [STEMI]


@pytest.mark.parametrize("record", [BASELINE, POST], ids=["baseline", "post"])
def test_a_prior_mi_call_or_no_call_passes(record: Path) -> None:
    truth = load_ground_truth(record)
    index = v8_index()
    for called in ((PRIOR_MI,), ("postischemic_t_wave_pattern_diagnosis",), ("myocardial_injury",), ()):
        checked = score(truth, fires(*called), mode="free", graph=index)
        assert checked["verdict"] == "pass", called
        assert _absent(checked) == {"pass": True, "present": []}


def test_an_inflation_record_is_unaffected_by_the_negative() -> None:
    truth = load_ground_truth(INFLATION_LAD)
    index = v8_index()
    checked = score(truth, fires(ANTERIOR, STEMI), mode="free", graph=index)
    assert _absent(checked) == {"pass": True, "present": []}
    [row] = checked["checks"]["expected_present"]["diagnoses"]
    assert row["status"] == "semi-match"
    assert score(truth, fires(), mode="free", graph=index)["verdict"] == "fail"  # expected ischaemia not called


def test_a_blocked_node_id_still_forbids_that_node() -> None:
    from evaluation.scoring import score_diagnoses

    checked = score_diagnoses([], [STEMI], fires(STEMI), mode="free", graph=v8_index())
    assert _absent(checked) == {"pass": False, "present": [STEMI]}


def test_without_a_map_the_verdict_is_unavailable_never_a_text_match(tmp_path: Path) -> None:
    truth = load_ground_truth(BASELINE)
    checked = score(truth, fires(ANTERIOR), mode="free", graph=v8_index("kb1:0000000000000000"))
    assert checked["verdict"] == "unavailable" and checked["unavailable"] == LM.UNAVAILABLE_NO_MAP
    from evaluation.scoring import score_diagnoses
    from evaluation.scoring import ExpectedLabel

    blocked = [ExpectedLabel("no myocardial ischaemia (balloon baseline or post-occlusion recording)", "must_not_call", "staff_iii")]
    direct = score_diagnoses([], blocked, fires(ANTERIOR), mode="free", graph=v8_index("kb1:0000000000000000"))
    assert direct["verdict"] == "unavailable"


# --- an artery with no KB node is an uncovered positive, never a negative ----------------

RCA_RECORDS = ("001c", "005c", "077c", "089c")
RCA_LABEL = "myocardial ischaemia during balloon occlusion: RCA"


@pytest.mark.parametrize("record_id", RCA_RECORDS)
def test_an_rca_occlusion_is_not_scored_as_a_negative_or_a_false_positive(record_id: str) -> None:
    folder = DATASETS / "staff_iii" / "records" / record_id
    truth = load_ground_truth(folder)
    assert [(item["group"], item["label"]) for item in truth.diagnoses] == [("balloon occlusion", RCA_LABEL)]
    index = v8_index()
    label_map = index.label_map
    assert label_map is not None and label_map.lookup("staff_iii", "balloon occlusion", RCA_LABEL) == ()
    # Whatever the rules call, including every node of the negative, no must_not_call check fires.
    checked = score(truth, fires(*NEGATIVE_NODES), mode="free", graph=index)
    assert _absent(checked) == {"pass": True, "present": []}
    [row] = checked["checks"]["expected_present"]["diagnoses"]
    assert row["expected"] == RCA_LABEL and row["status"] == "miss" and row["via"] is None
    assert checked["verdict"] == "fail"  # the expected label is uncovered, so it is missed
    assert score(truth, fires(), mode="free", graph=index)["verdict"] == "fail"
