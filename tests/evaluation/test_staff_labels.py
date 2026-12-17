"""STAFF III and demo records: a whole occlusion recording is expected ischaemia; baseline and post expect none."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from evaluation import staff_labels as SL
from evaluation.ground_truth import load_ground_truth
from evaluation.label_map import LABEL_MAP_DIR, load_label_map
from evaluation.scoring import diagnosis_pool, score
from tests.evaluation.label_map_support import (
    ANTERIOR,
    DATASETS,
    KB_HASH,
    POSTEROLATERAL,
    REPO,
    fires,
    v8_index as _index,
)


def _rows(name: str) -> list[dict[str, str]]:
    with (DATASETS / name / "records.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _parent_rows(name: str) -> list[dict[str, str]]:
    """Rows of STAFF III recordings that are parents. Showcase crops, twins and the F and E55 records
    inherit their expectation from a parent and carry no inflation rows."""
    found = []
    for row in _rows(name):
        label = _label(name, row["record_id"])
        if label["dataset"] == "staff_iii" and not label["ground_truth"].get("crop"):
            found.append(row)
    return found


def _staff_rows(name: str) -> list[dict[str, str]]:
    """Every STAFF III recording of the dataset, including the showcase crops and twins (they carry their
    own diagnoses, so the expectation test must cover them). F and E55 are not STAFF III."""
    return [row for row in _rows(name) if _label(name, row["record_id"])["dataset"] == "staff_iii"]


def _label(name: str, record_id: str) -> dict[str, Any]:
    return json.loads((DATASETS / name / "records" / record_id / "label.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["staff_iii", "demo"])
def test_every_inflation_recording_expects_ischaemia_and_every_other_expects_none(name: str) -> None:
    rows = _staff_rows(name)
    assert rows
    if name == "demo":
        assert {"096c-t0", "096c-t0-sig", "096c-t378", "039b-t0"} <= {row["record_id"] for row in rows}
    for row in rows:
        diagnoses = _label(name, row["record_id"])["diagnoses"]
        if row["phase"] == "inflation":
            assert [item["id"] for item in diagnoses] == [f"balloon_occlusion_{row['occluded_artery'].lower()}"], row
            assert diagnoses[0]["label"] == SL.OCCLUSION_LABELS[row["occluded_artery"]]
            assert diagnoses[0]["group"] == "balloon occlusion"
        else:
            assert diagnoses == [
                {"id": SL.NO_ISCHAEMIA_ID, "label": SL.NO_ISCHAEMIA_LABEL, "group": "must_not_call"}
            ], row


def test_the_phases_are_the_documented_ones() -> None:
    phases = {row["phase"] for row in _rows("staff_iii")}
    assert phases == {"inflation", "baseline_room", "baseline_cathlab", "post_room", "post_cathlab"}
    expected = {row["record_id"] for row in _rows("staff_iii") if row["phase"] == "inflation"}
    assert len(expected) == 11
    assert {row["record_id"] for row in _parent_rows("demo") if row["phase"] == "inflation"} == {"039c", "077c", "096c"}


def test_inflation_times_are_ignored() -> None:
    timed = [{"occluded_artery": "LAD", "d0_s": 10.0, "d1_s": 20.0}]
    untimed = [{"occluded_artery": "LAD", "d0_s": None, "d1_s": None}]
    assert SL.staff_diagnoses("inflation", timed) == SL.staff_diagnoses("inflation", untimed)
    two = [{"occluded_artery": "LAD"}, {"occluded_artery": "LAD"}]
    assert len(SL.staff_diagnoses("inflation", two)) == 1


def test_baseline_and_post_phases_expect_no_ischaemia_and_an_unknown_artery_is_refused() -> None:
    negative = [{"id": SL.NO_ISCHAEMIA_ID, "label": SL.NO_ISCHAEMIA_LABEL, "group": "must_not_call"}]
    assert SL.NO_ISCHAEMIA_LABEL == "no myocardial ischaemia (balloon baseline or post-occlusion recording)"
    for phase in ("baseline_room", "baseline_cathlab", "post_room", "post_cathlab"):
        assert SL.staff_diagnoses(phase, [{"occluded_artery": "LAD"}]) == negative
        assert SL.staff_diagnoses(phase, None) == negative
    # A phase that is not one of the five is not guessed.
    for phase in ("", None, "washout"):
        assert SL.staff_diagnoses(phase, [{"occluded_artery": "LAD"}]) == []
    with pytest.raises(ValueError, match="occluded artery"):
        SL.staff_diagnoses("inflation", [])
    for artery in ("LMCA", "DIAG", "SVG"):
        with pytest.raises(ValueError, match="no occlusion label"):
            SL.staff_diagnoses("inflation", [{"occluded_artery": artery}])


def test_artery_spellings_are_the_normalised_ones_in_the_data() -> None:
    """``occluded_artery`` is ``normalize_staff_artery`` of ``occluded_artery_raw``; the label text follows it."""
    from evaluation.common import normalize_staff_artery

    seen: dict[str, str] = {}
    for name in SL.STAFF_DATASETS:
        for row in _parent_rows(name):
            for inflation in _label(name, row["record_id"])["ground_truth"]["inflations"]:
                raw, artery = inflation["occluded_artery_raw"], inflation["occluded_artery"]
                assert normalize_staff_artery(raw) == artery
                if artery is not None:
                    seen[raw] = artery
    assert {"prox LAD": "LAD", "mid LAD": "LAD", "prox RCA": "RCA", "dist circ": "LCX"}.items() <= seen.items()
    assert set(seen.values()) <= set(SL.OCCLUSION_LABELS)
    # Left main spellings normalise to LM, which has a label (the committed sample has no LM recording).
    for raw in ("LM", "left main", "Left Main"):
        assert normalize_staff_artery(raw) == "LM"


def test_a_left_main_inflation_row_gets_its_label() -> None:
    """D4: three LM occlusion recordings exist in the full STAFF III data; the migration must not raise on them."""
    row = {
        "occluded_artery": "LM", "occluded_artery_raw": "left main", "d0_s": 12.0, "d1_s": 62.0, "d2_s": 5.0,
        "injection_times_s": [], "phase": "inflation",
    }
    [made] = SL.staff_diagnoses("inflation", [row])
    assert made == {
        "id": "balloon_occlusion_lm",
        "label": "myocardial ischaemia during balloon occlusion: LM",
        "group": "balloon occlusion",
    }
    assert SL.OCCLUSION_LABELS["LM"] == made["label"]
    raw = {"ground_truth": {"phase": "inflation", "inflations": [row]}, "diagnoses": []}
    assert SL.apply_to_label(raw) is True and raw["diagnoses"] == [made]
    # ... and it is still a decision in the map: no KB node contains left-main occlusion ischaemia.
    label_map = load_label_map(KB_HASH)
    assert label_map is not None and label_map.lookup("staff_iii", SL.OCCLUSION_GROUP, made["label"]) == ()


def test_the_fixed_labels_are_in_the_map_or_reviewed_without_a_match() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    reviewed = {
        row["label"]
        for row in json.loads(next(LABEL_MAP_DIR.glob("*.json")).read_text(encoding="utf-8"))["reviewed_without_match"]
        if row["dataset"] == "staff_iii"
    }
    nodes = {"LAD": {ANTERIOR: "broader"}, "LCX": {POSTEROLATERAL: "broader"}, "RCA": {}, "LM": {}}
    assert set(nodes) == set(SL.OCCLUSION_LABELS)
    for artery, text in SL.OCCLUSION_LABELS.items():
        found = {item.diagnosis: item.relation for item in label_map.lookup("staff_iii", SL.OCCLUSION_GROUP, text)}
        assert found == nodes[artery], artery
        assert (text in reviewed) == (not nodes[artery]), artery
    assert {item.relation for item in label_map.entries if item.group == SL.OCCLUSION_GROUP} == {"broader"}


def test_an_occlusion_recording_is_scored_and_a_baseline_expects_no_ischaemia() -> None:
    index = _index()
    lad = load_ground_truth(DATASETS / "staff_iii" / "records" / "039d")
    checked = score(lad, fires(ANTERIOR), mode="free", graph=index)
    [row] = checked["checks"]["expected_present"]["diagnoses"]
    assert row["expected"] == SL.OCCLUSION_LABELS["LAD"] and row["status"] == "semi-match"
    pooled = diagnosis_pool([checked], index)
    assert pooled["semi_as_match"]["true_expected"] == 1 and pooled["semi_as_miss"]["true_expected"] == 0

    # D3: an RCA occlusion has no ischaemia node; calling the occlusion-localisation node does not match it.
    rca = load_ground_truth(DATASETS / "staff_iii" / "records" / "001c")
    for fired in ("suspected_r_c_a_occlusion_in_inferior_mi", ANTERIOR, "takotsubo_syndrome"):
        missed = score(rca, fires(fired), mode="free", graph=index)
        assert missed["checks"]["expected_present"]["diagnoses"][0]["status"] == "miss"
        assert missed["verdict"] == "fail"

    # An LCX occlusion is lenient-only through the posterolateral node.
    lcx = next(
        row["record_id"] for row in _rows("staff_iii")
        if row["phase"] == "inflation" and row["occluded_artery"] == "LCX"
    )
    lcx_truth = load_ground_truth(DATASETS / "staff_iii" / "records" / lcx)
    found = score(lcx_truth, fires(POSTEROLATERAL), mode="free", graph=index)
    assert found["checks"]["expected_present"]["diagnoses"][0]["status"] == "semi-match"

    # A baseline recording expects nothing positive; its no-ischaemia row is a negative, not an expected call.
    baseline = load_ground_truth(DATASETS / "staff_iii" / "records" / "001a")
    nothing = score(baseline, fires(ANTERIOR), mode="free", graph=index)
    assert nothing["checks"]["expected_present"]["diagnoses"] == []


def test_a_demo_record_scores_like_its_staff_source() -> None:
    index = _index()
    demo = load_ground_truth(DATASETS / "demo" / "records" / "039c")
    assert demo.dataset == "staff_iii"
    checked = score(demo, fires("anterior_stemi_localization"), mode="free", graph=index)
    assert checked["checks"]["expected_present"]["diagnoses"][0]["status"] == "semi-match"


def test_the_migration_reproduces_the_committed_labels(tmp_path: Path) -> None:
    stripped = tmp_path / "datasets"
    for name in SL.STAFF_DATASETS:
        for row in _parent_rows(name):
            target = stripped / name / "records" / row["record_id"]
            target.mkdir(parents=True)
            raw = _label(name, row["record_id"])
            raw["diagnoses"] = []
            (target / "label.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    changed = SL.apply_to_datasets(stripped)
    assert len(changed) == 33  # 14 inflation recordings and 19 baseline or post recordings
    for name in SL.STAFF_DATASETS:
        for row in _parent_rows(name):
            made = (stripped / name / "records" / row["record_id"] / "label.json").read_bytes()
            assert made == (DATASETS / name / "records" / row["record_id"] / "label.json").read_bytes()
    assert SL.apply_to_datasets(stripped) == []
    assert SL.main([str(stripped)]) == 0


def test_the_importer_writes_the_same_expectation() -> None:
    from evaluation.common import build_staff_label_payload

    def rows(phase: str, artery: str | None) -> pd.DataFrame:
        return pd.DataFrame([{
            "record_id": "900c", "patient_id": 900, "phase": phase, "phase_slot": "BI1",
            "occluded_artery": artery, "occluded_artery_raw": artery, "d0_s": 0.0, "d1_s": 20.0, "d2_s": 5.0,
            "injection_times_s": [], "age": None, "sex": None, "location_flag": "anterior",
        }])

    made = build_staff_label_payload("900c", 1000, 60000, ["I", "II"], rows("inflation", "RCA"), [])
    assert [item["label"] for item in made["diagnoses"]] == [SL.OCCLUSION_LABELS["RCA"]]
    left_main = build_staff_label_payload("900c", 1000, 60000, ["I", "II"], rows("inflation", "LM"), [])
    assert [item["label"] for item in left_main["diagnoses"]] == [SL.OCCLUSION_LABELS["LM"]]
    for phase in ("baseline_room", "baseline_cathlab", "post_room", "post_cathlab"):
        base = build_staff_label_payload("900a", 1000, 60000, ["I", "II"], rows(phase, None), [])
        assert base["diagnoses"] == [
            {"id": SL.NO_ISCHAEMIA_ID, "label": SL.NO_ISCHAEMIA_LABEL, "group": "must_not_call"}
        ]


def test_no_hard_coded_separators_in_the_new_modules() -> None:
    for name in ("label_map.py", "staff_labels.py"):
        text = (REPO / "src" / "evaluation" / name).read_text(encoding="utf-8")
        assert 'os.path' not in text and '"/"' not in text and "'/'" not in text
