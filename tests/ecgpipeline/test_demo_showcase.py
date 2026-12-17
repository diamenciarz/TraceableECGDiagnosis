"""Showcase crops and twins of the demo dataset (generator, loader, labels, agent view)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from ecgpipeline.demo_showcase import (
    CROPS,
    TWIN_SUFFIX,
    ShowcaseError,
    build_showcase,
    crop_context,
    generated_record_ids,
    twin_context,
)
from ecgpipeline.paths import REPO_ROOT

DATASETS = REPO_ROOT / "data" / "datasets"
DEMO = DATASETS / "demo"
RECORDS = DEMO / "records"
KB = "run_20261028_175641/Graph.graphml"

# Intended crop starts, pinned separately from the label so a wrong build and a wrong test cannot agree.
INTENDED_STARTS = {
    "039c-t644": ("039c", 644000),
    "077c-t243": ("077c", 243000),
    "096c-t378": ("096c", 378000),
    "096c-t0": ("096c", 0),
    "039b-t0": ("039b", 0),
}
CROP_IDS = list(INTENDED_STARTS)
TWIN_IDS = [f"{cid}{TWIN_SUFFIX}" for cid in CROP_IDS]


@pytest.fixture(autouse=True)
def _no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def _label(record_id: str) -> dict:
    return json.loads((RECORDS / record_id / "label.json").read_text(encoding="utf-8"))


def _context(record_id: str) -> str:
    return (RECORDS / record_id / "context.txt").read_bytes().decode("utf-8")


# ---------------------------------------------------------------- C1


def test_dataset_validates_with_the_showcase_records() -> None:
    from evaluation.datasets import validate_dataset_dir

    errors, _warnings = validate_dataset_dir(DEMO)
    assert errors == []
    ids = {line.split(",")[0] for line in (DEMO / "records.csv").read_text(encoding="utf-8").splitlines()}
    assert set(CROP_IDS + TWIN_IDS) <= ids


# ---------------------------------------------------------------- C3


def test_crop_bytes_equal_the_parent_slice_read_back_from_the_label() -> None:
    from evaluation.datasets import DatasetSignalSource, DatasetStore
    from ecgpipeline.signal_ids import parse_signal_id

    source = DatasetSignalSource(DatasetStore(DATASETS))
    for crop_id in CROP_IDS:
        crop_block = _label(crop_id)["ground_truth"]["crop"]
        start, end = crop_block["start_sample"], crop_block["end_sample"]
        parent = source.load(parse_signal_id(f"dataset:demo/{crop_block['source_record']}")).samples
        crop = np.load(RECORDS / crop_id / "signal.npy")
        assert crop.shape == (12, 10000) and crop.dtype == np.float64
        assert crop.flags["C_CONTIGUOUS"]
        assert end - start == 10000
        assert np.array_equal(crop, parent[:, start:end]), crop_id
        # Table-driven pin of the intended starts, independent of the label.
        assert (crop_block["source_record"], start) == INTENDED_STARTS[crop_id]


# ---------------------------------------------------------------- C4


def test_labels_keep_only_what_belongs_to_the_window() -> None:
    from ecgpipeline.signal_labels import validate_signal_labels

    expected = {
        "039c-t644": ("bi3-inflation", "bi3-lad"),
        "077c-t243": ("bi2-inflation", "bi2-rca"),
        "096c-t378": ("bi1-inflation", "bi1-lcx"),
        "096c-t0": None,
        "039b-t0": None,
    }
    for crop_id, regions in expected.items():
        label = _label(crop_id)
        truth = label["ground_truth"]
        assert label["record_id"] == crop_id and label["n_samples"] == 10000
        assert label["dataset"] == "staff_iii"
        assert truth["duration_s"] == 10.0
        assert "events" not in truth, "no event of the five parents falls inside its crop"
        assert "inflations" not in truth and "phase_slot" not in truth
        if regions is None:
            assert "regions" not in truth and "territories" not in truth
        else:
            assert [(r["id"], r["start_sample"], r["end_sample"]) for r in truth["regions"]] == [
                (regions[0], 0, 10000)
            ]
            assert [(t["id"], t["start_sample"], t["end_sample"]) for t in truth["territories"]] == [
                (regions[1], 0, 10000)
            ]
        for key in ("regions", "territories", "events"):
            for item in truth.get(key, []):
                assert item.get("sample", 0) < 10000 and item.get("end_sample", 0) <= 10000
        _labels, errors, _warnings = validate_signal_labels(label, label["channels"], label["n_samples"])
        assert errors == []
    from evaluation.diagnosis_metrics import resolve_label
    from evaluation.staff_labels import NO_ISCHAEMIA_ID, NO_ISCHAEMIA_LABEL
    from ecgpipeline.signal_labels import MUST_NOT_CALL_GROUP
    from tests.evaluation.label_map_support import v8_index

    no_ischaemia = [{"id": NO_ISCHAEMIA_ID, "label": NO_ISCHAEMIA_LABEL, "group": MUST_NOT_CALL_GROUP}]
    index = v8_index()
    for record_id in ("096c-t0", "096c-t0" + TWIN_SUFFIX):
        assert _label(record_id)["diagnoses"] == no_ischaemia, record_id
    d_label = _label("039b-t0")["diagnoses"]
    assert d_label == no_ischaemia
    resolved = [
        resolve_label(item["label"], index, group=item["group"], dataset="staff_iii")
        for item in _label("096c-t0")["diagnoses"]
    ]
    assert resolved == [
        resolve_label(item["label"], index, group=item["group"], dataset="staff_iii") for item in d_label
    ]
    c0 = _label("096c-t0")["ground_truth"]
    assert c0["phase"] == "pre_inflation"
    assert "occluded_artery" not in c0 and "occluded_artery_raw" not in c0
    assert _label("039b-t0")["ground_truth"]["phase"] == "baseline_cathlab"
    assert _label("039c-t644")["ground_truth"]["phase"] == "inflation"
    for crop_id in CROP_IDS:
        assert "location_flag" in _label(crop_id)["ground_truth"]
        assert "demo_difficulty" in _label(crop_id)["ground_truth"]


# ---------------------------------------------------------------- contexts, twins (C5, T1)


def test_contexts_and_agent_view() -> None:
    from app.patients import documents_for_signal
    from ecgpipeline import paths
    from symptom_detection.signal_eval import load_agent_signal

    parents = {pid: (RECORDS / pid / "context.txt").read_text(encoding="utf-8") for pid in ("039c", "077c", "096c", "039b")}
    assert _context("039c-t644") == parents["039c"].replace(
        "a parent who died suddenly in their fifties.\n",
        "a parent who died suddenly in their fifties.\nHe had a heart attack several years ago.\n",
    )
    assert _context("077c-t243") == parents["077c"]
    assert _context("096c-t378") == parents["096c"] and _context("096c-t0") == parents["096c"]
    d = _context("039b-t0")
    assert d.startswith("age: 48\nsex: M\n\nAdmission note\n")
    assert d.endswith("Blood pressure is 128/78 mmHg and the pulse is 68 per minute.\n")
    assert "planned procedure on his heart arteries" in d and "heart attack several years ago" in d
    assert "planned check" not in d

    for record_id in CROP_IDS + TWIN_IDS:
        signal_id = f"dataset:demo/{record_id}"
        loaded = load_agent_signal(signal_id, paths.PROCESSED_ROOT, paths.UPLOADED_ROOT)
        assert set(loaded.labels) == {"dataset", "record_id", "fs", "n_samples", "channels"}, record_id
        docs = documents_for_signal(signal_id, paths.PROCESSED_ROOT, paths.UPLOADED_ROOT)
        assert [doc["name"] for doc in docs] == ["context"]
        assert docs[0]["text"] == _context(record_id)
    for twin_id, head in zip(TWIN_IDS, ("age: 48\nsex: M\n", "age: 61\nsex: M\n", "age: 76\nsex: M\n", "age: 76\nsex: M\n", "age: 48\nsex: M\n")):
        assert _context(twin_id) == head


def test_twins_are_derived_from_their_crops() -> None:
    for crop_id, twin_id in zip(CROP_IDS, TWIN_IDS):
        assert (RECORDS / twin_id / "signal.npy").read_bytes() == (RECORDS / crop_id / "signal.npy").read_bytes()
        assert dict(_label(twin_id), record_id=None) == dict(_label(crop_id), record_id=None)
        assert _label(twin_id)["record_id"] == twin_id
        parent = INTENDED_STARTS[crop_id][0]
        first_two = "\n".join((RECORDS / parent / "context.txt").read_text(encoding="utf-8").split("\n")[:2]) + "\n"
        assert _context(twin_id) == first_two


# ---------------------------------------------------------------- C2 (production evaluate path)


@pytest.mark.parametrize("record_id", CROP_IDS + TWIN_IDS)
def test_each_crop_and_twin_is_analysed_whole(record_id: str) -> None:
    from app.signal_service import evaluate_signal_against_graph
    from symptom_detection.analysis_window import clamp_analysis_window

    label = _label(record_id)
    assert clamp_analysis_window(None, None, label["n_samples"], label["fs"]) == (0, 10000)
    with contextlib_redirect():
        result = evaluate_signal_against_graph(
            graph_relative_path=KB,
            signal_id=f"dataset:demo/{record_id}",
            graph_root=REPO_ROOT / "data" / "graph_building" / "runs",
            signal_root=DATASETS.parent / "evaluation" / "processed",
            uploaded_root=DATASETS.parent / "uploaded",
            reasoning_agent=False,
            accept_session=False,
            patient_values={},
            patient_values_mode="exact",
            window_start_sample=None,
            window_end_sample=None,
            app_reasoning_cache=False,
            persist_reasoning=False,
        )
    assert result["signal"]["n_samples"] == 10000
    assert (result["signal"]["window"]["start_sample"], result["signal"]["window"]["end_sample"]) == (0, 10000)


def contextlib_redirect():
    import contextlib

    return contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------- generator behaviour


def test_generator_rebuild_equals_the_committed_records_and_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first" / "demo"
    second = tmp_path / "second" / "demo"
    ids = build_showcase(first, datasets_root=DATASETS)
    assert ids == generated_record_ids()
    build_showcase(second, datasets_root=DATASETS)
    for record_id in ids:
        committed = sorted(p.relative_to(RECORDS / record_id).as_posix() for p in (RECORDS / record_id).rglob("*") if p.is_file())
        built = sorted(p.relative_to(first / "records" / record_id).as_posix() for p in (first / "records" / record_id).rglob("*") if p.is_file())
        assert built == committed, record_id
        for rel in committed:
            data = (RECORDS / record_id / rel).read_bytes()
            assert (first / "records" / record_id / rel).read_bytes() == data, (record_id, rel)
            assert (second / "records" / record_id / rel).read_bytes() == data
    for name in ("records.csv", "dataset.json"):
        assert (first / name).read_bytes() == (DEMO / name).read_bytes()
        assert (second / name).read_bytes() == (DEMO / name).read_bytes()
    for path in list(first.rglob("*.txt")) + list(first.rglob("*.json")) + [first / "records.csv"]:
        assert b"\r" not in path.read_bytes(), path


def test_generator_refuses_existing_records_and_never_touches_parents(tmp_path: Path) -> None:
    with pytest.raises(ShowcaseError, match="--force"):
        build_showcase(DEMO, datasets_root=DATASETS)
    out = tmp_path / "demo"
    build_showcase(out, datasets_root=DATASETS)
    with pytest.raises(ShowcaseError, match="--force"):
        build_showcase(out, datasets_root=DATASETS)
    marker = out / "records" / CROP_IDS[0] / "context.txt"
    marker.write_text("changed\n", encoding="utf-8")
    build_showcase(out, datasets_root=DATASETS, force=True)
    assert marker.read_bytes() == (RECORDS / CROP_IDS[0] / "context.txt").read_bytes()
    assert sorted(p.name for p in (out / "records").iterdir()) == sorted(generated_record_ids())


def test_generator_fails_loudly_when_a_source_line_changed() -> None:
    spec_a = next(s for s in CROPS if s.scenario == "A")
    spec_d = next(s for s in CROPS if s.scenario == "D")
    with pytest.raises(ShowcaseError):
        crop_context(spec_a, "age: 48\nsex: M\n\nAdmission note\nsomething else\n")
    with pytest.raises(ShowcaseError):
        crop_context(spec_d, "age: 48\nsex: M\n\nNo heading here\n")
    with pytest.raises(ShowcaseError):
        twin_context("sex: M\nage: 48\n", "x")


# ---------------------------------------------------------------- Scenario F


F_ID = "09010_hr-ctx"
PTB = DATASETS / "ptb_xl" / "records" / "09010_hr"
F_NOTE_LINES = [
    "Seen in the emergency department with two days of sharp pain on the left side of the chest that began after he moved furniture.",
    "The pain is not brought on by walking or exertion.",
    "No breathlessness, sweating or fainting.",
    "Treated high blood pressure, non-smoker.",
    "Heart sounds normal, no rub.",
    "Blood pressure 134/80 mmHg, pulse 64 per minute.",
]
REMOVED_LINES = [
    "The pain is worse when he twists or presses on the chest wall.",
    "On examination he is tender over the left lower ribs.",
]


def test_f_signal_label_context_and_agent_view() -> None:
    from app.patients import documents_for_signal
    from ecgpipeline import paths
    from symptom_detection.signal_eval import load_agent_signal

    assert (RECORDS / F_ID / "signal.npy").read_bytes() == (PTB / "signal.npy").read_bytes()
    label = _label(F_ID)
    source = json.loads((PTB / "label.json").read_text(encoding="utf-8"))
    assert label["record_id"] == F_ID
    assert label["ground_truth"]["source"] == {"dataset": "ptb_xl", "record_id": "09010_hr"}
    stripped = json.loads(json.dumps(label))
    del stripped["ground_truth"]["source"]
    stripped["record_id"] = source["record_id"]
    assert stripped == {**source, "ground_truth": {k: v for k, v in source["ground_truth"].items() if k != "source"}}
    text = _context(F_ID)
    assert text == "age: 61\nsex: male\n\nEmergency department note\n" + "\n".join(F_NOTE_LINES) + "\n"
    assert (PTB / "context.txt").read_text(encoding="utf-8") == "age: 61\nsex: male\n"  # the signal-only side
    for phrase in ("twists or presses", "chest wall", "tender", "left lower ribs"):
        assert phrase not in text.lower()
    row = next(r for r in _rows() if r["record_id"] == F_ID)
    assert (row["source_dataset"], row["source_record"], row["patient_id"]) == ("ptb_xl", "09010_hr", "Demo_patient_F")
    loaded = load_agent_signal(f"dataset:demo/{F_ID}", paths.PROCESSED_ROOT, paths.UPLOADED_ROOT)
    assert set(loaded.labels) == {"dataset", "record_id", "fs", "n_samples", "channels"}
    docs = documents_for_signal(f"dataset:demo/{F_ID}", paths.PROCESSED_ROOT, paths.UPLOADED_ROOT)
    assert [d["name"] for d in docs] == ["context"] and docs[0]["text"] == text
    from evaluation.datasets import validate_dataset_dir

    assert validate_dataset_dir(DEMO)[0] == []


def _rows() -> list[dict[str, str]]:
    import csv

    with (DEMO / "records.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_f_guard_passes_the_real_note_and_refuses_each_removed_line() -> None:
    from ecgpipeline.demo_showcase import assert_f_note_clean, f_context_text

    built = f_context_text((PTB / "context.txt").read_text(encoding="utf-8"))
    assert built == _context(F_ID)
    assert_f_note_clean(built)
    for removed in REMOVED_LINES:
        for variant in (removed, removed.upper()):
            with pytest.raises(ShowcaseError):
                assert_f_note_clean(built + variant + "\n")
    for single in ("Tender.", "pain over the chest wall"):
        with pytest.raises(ShowcaseError):
            assert_f_note_clean(built + single + "\n")


@pytest.mark.parametrize("record_id", [F_ID])
def test_f_is_analysed_whole(record_id: str) -> None:
    from app.signal_service import evaluate_signal_against_graph
    from symptom_detection.analysis_window import clamp_analysis_window

    assert clamp_analysis_window(None, None, 5000, 500) == (0, 5000)
    with contextlib_redirect():
        result = evaluate_signal_against_graph(
            graph_relative_path=KB,
            signal_id=f"dataset:demo/{record_id}",
            graph_root=REPO_ROOT / "data" / "graph_building" / "runs",
            signal_root=DATASETS.parent / "evaluation" / "processed",
            uploaded_root=DATASETS.parent / "uploaded",
            reasoning_agent=False,
            accept_session=False,
            patient_values={},
            patient_values_mode="exact",
            window_start_sample=None,
            window_end_sample=None,
            app_reasoning_cache=False,
            persist_reasoning=False,
        )
    assert result["signal"]["n_samples"] == 5000


# ---------------------------------------------------------------- Scenario E55 (E1-E6, T2)

E_ID = "E55"
E_DIR = RECORDS / E_ID
FROZEN_E = REPO_ROOT / "data" / "demo" / "E"
FIXTURES = Path(__file__).parent / "fixtures"
E_NAMES = [
    "GP referral letter",
    "ED triage note",
    "Nursing note: collateral history (1)",
    "Nursing note: collateral history (2)",
    "Medication reconciliation",
    "Cardiology admission note",
]
E_FILES = [
    "demo-e-01-gp-referral-letter.txt",
    "demo-e-02-ed-triage-note.txt",
    "demo-e-03-nursing-note-collateral-history-a.txt",
    "demo-e-04-nursing-note-collateral-history-b.txt",
    "demo-e-05-medication-reconciliation.txt",
    "demo-e-06-cardiology-admission-clerking.txt",
]


def test_e1_signal_identity() -> None:
    ludb55 = DATASETS / "ludb" / "records" / "55"
    ludb33 = np.load(DATASETS / "ludb" / "records" / "33" / "signal.npy")
    assert (E_DIR / "signal.npy").read_bytes() == (ludb55 / "signal.npy").read_bytes()
    assert not np.array_equal(np.load(E_DIR / "signal.npy"), ludb33)
    # The frozen fixture is still LUDB 33 rescaled per lead, so nobody "fixes" it by accident.
    old = np.load(FROZEN_E / "uploaded" / "Demo_patient_E" / "ecg_2026-11-02_1144" / "signal.npy").astype(np.float64)
    assert old.shape == ludb33.shape
    for lead in range(12):
        x, y = ludb33[lead].astype(np.float64), old[lead]
        slope, offset = np.polyfit(x, y, 1)  # an exact per-lead affine map: scale and a small offset
        assert np.abs(y - (slope * x + offset)).max() < 1e-9, lead
        assert 0.6 < slope < 1.5
    assert (E_DIR / "context.txt").read_bytes() == b"age: 54\nsex: F\n" == (ludb55 / "context.txt").read_bytes()


def test_e2_label_equals_ludb55_except_identity_and_resolves_through_the_label_map() -> None:
    from evaluation.diagnosis_metrics import resolve_label
    from tests.evaluation.label_map_support import v8_index

    own = _label_of(E_DIR)
    source = _label_of(DATASETS / "ludb" / "records" / "55")
    assert own["record_id"] == E_ID == E_DIR.name
    assert own["dataset"] == "ludb"
    assert own["ground_truth"] == {**source.get("ground_truth", {}), "source": {"dataset": "ludb", "record_id": "55"}}
    assert {k: v for k, v in own.items() if k not in ("record_id", "ground_truth")} == {
        k: v for k, v in source.items() if k not in ("record_id", "ground_truth")
    }
    index = v8_index()
    outcomes = {}
    for item in own["diagnoses"]:
        got = resolve_label(item["label"], index, group=item["group"], dataset=own["dataset"])
        same = resolve_label(item["label"], index, group=item["group"], dataset=source["dataset"])
        assert got == same
        outcomes[item["label"]] = got[0]["status"]
    assert [label for label, status in outcomes.items() if status == "mapped"] == [
        "STEMI: anterior wall",
        "STEMI: lateral wall",
        "STEMI: septal",
        "posterior wall",
        "Scar formation: anterior wall",
        "Scar formation: septal",
    ]


def _label_of(folder: Path) -> dict:
    return json.loads((folder / "label.json").read_text(encoding="utf-8"))


def test_e3_loader_returns_six_named_documents_then_context() -> None:
    from app.patients import documents_for_signal
    from ecgpipeline import paths
    from ecgpipeline.source_ids import assign_document_ids
    from evaluation.datasets import validate_dataset_dir
    from symptom_detection.signal_eval import load_agent_signal

    assert validate_dataset_dir(DEMO)[0] == []
    loaded = load_agent_signal("dataset:demo/E55", paths.PROCESSED_ROOT, paths.UPLOADED_ROOT)
    assert set(loaded.labels) == {"dataset", "record_id", "fs", "n_samples", "channels"}
    docs = documents_for_signal("dataset:demo/E55", paths.PROCESSED_ROOT, paths.UPLOADED_ROOT)
    assert [d["name"] for d in docs] == E_NAMES + ["context"]
    assert [d["link"] for d in docs[:6]] == [f"demo/E55/documents/{name}" for name in E_FILES]
    assert docs[6]["text"] == "age: 54\nsex: F\n"
    ids = [d["document_id"] for d in assign_document_ids(docs)]
    again = [d["document_id"] for d in assign_document_ids(documents_for_signal("dataset:demo/E55", paths.PROCESSED_ROOT, paths.UPLOADED_ROOT))]
    assert ids == again and len(set(ids)) == 7 and all(i.startswith("doc-") for i in ids[:6])
    for name, doc in zip(E_FILES, docs):
        assert doc["text"] == (E_DIR / "documents" / name).read_text(encoding="utf-8")


def test_records_without_an_index_return_only_the_context_document() -> None:
    from app.patients import documents_for_signal
    from ecgpipeline import paths

    for record in CROP_IDS + TWIN_IDS + [F_ID]:
        assert not (RECORDS / record / "documents").exists(), record
        docs = documents_for_signal(f"dataset:demo/{record}", paths.PROCESSED_ROOT, paths.UPLOADED_ROOT)
        assert [d["name"] for d in docs] == ["context"]
    for dataset, record in (("ludb", "55"), ("ptb_xl", "09010_hr")):
        docs = documents_for_signal(f"dataset:{dataset}/{record}", paths.PROCESSED_ROOT, paths.UPLOADED_ROOT)
        assert [d["name"] for d in docs] == ["context"]


def test_t2_signal_only_twins_of_e_and_f_are_the_existing_records() -> None:
    assert (DATASETS / "ludb" / "records" / "55" / "signal.npy").read_bytes() == (E_DIR / "signal.npy").read_bytes()
    assert (DATASETS / "ludb" / "records" / "55" / "context.txt").read_bytes() == b"age: 54\nsex: F\n"
    assert (PTB / "context.txt").read_bytes() == b"age: 61\nsex: male\n"
    assert (PTB / "signal.npy").read_bytes() == (RECORDS / F_ID / "signal.npy").read_bytes()
    assert not (RECORDS / "E55-sig").exists()


def test_e4_scrubbed_documents_have_no_giveaways_and_keep_the_planted_facts() -> None:
    import re

    label = _label_of(E_DIR)
    texts = {name: (E_DIR / "documents" / name).read_text(encoding="utf-8") for name in E_FILES}
    texts["context"] = (E_DIR / "context.txt").read_text(encoding="utf-8")
    phrases = [
        r"\bLAD\b", "STEMI", "ST elevation", "ST-elevation", "reciprocal", "rising", "ischaemic-type", "primary PCI",
        "anteroseptal", "stent thrombosis", "reinfarction", "28 day", "rise of", "126%", "cath lab", "loading dose",
        "heparin", "procedure", "contrast", "repeat troponin", "supply-demand", "Pericarditis is unlikely",
    ]
    for name, text in texts.items():
        for phrase in phrases:
            assert not re.search(phrase, text, re.IGNORECASE), (name, phrase)
        for item in label["diagnoses"]:
            assert item["label"].lower() not in text.lower(), (name, item["label"])
    assert "30 September 2026" in texts[E_FILES[2]] and "9 October 2026" in texts[E_FILES[3]]
    note = texts[E_FILES[5]]
    assert "58 ng/L" in note and "131 ng/L" in note
    # The unscrubbed fixture does hit the phrases, so the grep above can fail.
    raw = (FROZEN_E / "uploaded" / "documents" / E_FILES[5]).read_text(encoding="utf-8")
    assert sum(1 for p in phrases if re.search(p, raw, re.IGNORECASE)) >= 15


def test_scrubbed_cardiology_note_equals_the_reviewed_text() -> None:
    from ecgpipeline.demo_showcase import scrub_cardiology_note

    expected = (FIXTURES / "demo_e06_scrubbed_expected.txt").read_bytes().decode("utf-8")
    note = E_DIR / "documents" / E_FILES[5]
    assert note.read_bytes().decode("utf-8") == expected
    source = (FROZEN_E / "uploaded" / "documents" / E_FILES[5]).read_text(encoding="utf-8")
    assert scrub_cardiology_note(source) == expected
    for name in E_FILES[:5]:
        assert (E_DIR / "documents" / name).read_bytes() == (FROZEN_E / "uploaded" / "documents" / name).read_bytes()


def test_scrub_fails_loudly_when_the_source_changed() -> None:
    from ecgpipeline.demo_showcase import assert_e55_clean, scrub_cardiology_note

    source = (FROZEN_E / "uploaded" / "documents" / E_FILES[5]).read_text(encoding="utf-8")
    with pytest.raises(ShowcaseError):
        scrub_cardiology_note(source.replace("Anteroseptal STEMI", "Anterior STEMI"))
    with pytest.raises(ShowcaseError):
        scrub_cardiology_note(source + "extra\n")
    clean = {E_FILES[2]: "30 September 2026", E_FILES[3]: "9 October 2026", E_FILES[5]: "58 ng/L 131 ng/L"}
    assert_e55_clean(clean, ["Sinus rhythm"])
    with pytest.raises(ShowcaseError):
        assert_e55_clean({**clean, E_FILES[5]: "58 ng/L 131 ng/L cath lab"}, [])
    with pytest.raises(ShowcaseError):
        assert_e55_clean({**clean, E_FILES[5]: "58 ng/L 131 ng/L Sinus rhythm"}, ["Sinus rhythm"])
    with pytest.raises(ShowcaseError):
        assert_e55_clean({**clean, E_FILES[5]: "131 ng/L"}, [])


def test_e5_the_frozen_demo_e_folder_is_unchanged() -> None:
    import hashlib

    pinned = json.loads((FIXTURES / "demo_e_master_sha256.json").read_text(encoding="utf-8"))
    # README.md and meta.json: the false LUDB 55 claims, corrected in this PR. patient_entry.json is excluded
    # from THIS loop only: it is pinned in test_e5_patient_entry_differs_from_master_only_in_name (name value
    # restored to master's, whole file hashed), so `id`, `kind`, `signal_ids` and `documents` stay pinned.
    corrected = {"README.md", "meta.json", "patient_entry.json"}
    current = {
        p.relative_to(FROZEN_E).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(FROZEN_E.rglob("*"))
        if p.is_file()
    }
    assert set(current) == set(pinned)
    for rel, digest in pinned.items():
        if rel not in corrected:
            assert current[rel] == digest, rel


def test_e5_patient_entry_differs_from_master_only_in_name() -> None:
    import hashlib

    pinned = json.loads((FIXTURES / "demo_e_master_sha256.json").read_text(encoding="utf-8"))["patient_entry.json"]
    text = (FROZEN_E / "patient_entry.json").read_text(encoding="utf-8")
    renamed = '"name": "Demo patient E (old fixture, not scenario E)"'
    assert text.count(renamed) == 1
    # Put master's display name back; every other byte (id, kind, signal_ids, documents) must match master.
    restored = text.replace(renamed, '"name": "Demo patient E"')
    assert hashlib.sha256(restored.encode("utf-8")).hexdigest() == pinned
    entry = json.loads(text)
    assert entry["signal_ids"] == ["uploaded:Demo_patient_E/ecg_2026-11-02_1144"]
    assert entry["kind"] == "user" and entry["id"] == "Demo_patient_E"


def test_loader_refuses_a_malformed_documents_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.patients import DatasetDocumentsError, documents_for_signal

    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", tmp_path)
    record = tmp_path / "synth" / "records" / "r1"
    (record / "documents").mkdir(parents=True)
    (record / "context.txt").write_text("age: 1\nsex: M\n", encoding="utf-8")
    (record / "documents" / "a.txt").write_text("alpha\n", encoding="utf-8")
    index = record / "documents" / "index.json"

    def load():
        return documents_for_signal("dataset:synth/r1", tmp_path, tmp_path)

    index.write_text(json.dumps([{"file": "a.txt", "name": "Alpha"}]), encoding="utf-8")
    assert [(d["name"], d["text"]) for d in load()] == [("Alpha", "alpha\n"), ("context", "age: 1\nsex: M\n")]
    for bad in (
        [{"file": "a.txt"}],
        [{"name": "Alpha"}],
        [{"file": "missing.txt", "name": "Missing"}],
        [{"file": "a.txt", "name": "Alpha"}, {"file": "a.txt", "name": "Again"}],
        [{"file": "../context.txt", "name": "Up"}],
        {"file": "a.txt", "name": "Alpha"},
    ):
        index.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(DatasetDocumentsError):
            load()
    index.write_text(json.dumps([{"file": "a.txt", "name": "Alpha"}]), encoding="utf-8")
    (record / "documents" / "stray.txt").write_text("not listed\n", encoding="utf-8")
    with pytest.raises(DatasetDocumentsError, match="stray.txt"):
        load()


# ---------------------------------------------------------------- Part 6: false statements about E corrected


def test_demo_e_text_no_longer_claims_ludb_55() -> None:
    meta = json.loads((FROZEN_E / "meta.json").read_text(encoding="utf-8"))
    assert meta["source_ecg"].startswith("LUDB record 33")
    assert "LUDB record 55" not in json.dumps(meta)
    readme = (FROZEN_E / "README.md").read_text(encoding="utf-8")
    assert readme.splitlines()[0] == "# Demo patient E (Run 12 fixture; signal is LUDB 33 rescaled, not LUDB 55)"
    assert "demo/E55" in readme
    assert "LUDB 55" not in "\n".join(readme.splitlines()[1:]).replace("not LUDB 55", "")
    top = (REPO_ROOT / "data" / "demo" / "README.md").read_text(encoding="utf-8")
    assert "LUDB 55" in top and "synthetic Demo patient E / LUDB 55" not in top
    assert "python -m ecgpipeline demo build-showcase" in top and "--fresh-patient-values" in top


def test_old_user_patient_e_is_not_listed_as_scenario_e() -> None:
    patients = json.loads((REPO_ROOT / "data" / "uploaded" / "patients.json").read_text(encoding="utf-8"))
    rows = [p for p in patients["patients"] if p["id"] == "Demo_patient_E"]
    assert [p["name"] for p in rows] == ["Demo patient E (old fixture, not scenario E)"]
    assert [d["link"] for d in rows[0]["documents"]][0] == "documents/demo-e-01-gp-referral-letter.txt"
    # `demo load-e` rewrites the registry row from patient_entry.json, so the frozen file carries the same name.
    entry = json.loads((FROZEN_E / "patient_entry.json").read_text(encoding="utf-8"))
    assert entry["name"] == "Demo patient E (old fixture, not scenario E)"


def test_load_e_keeps_the_renamed_display_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ecgpipeline.demo_fixture import EXPECTED_KB_HASH, load_demo_fixture

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    uploaded, generated = tmp_path / "uploaded", tmp_path / "generated"
    load_demo_fixture(
        active_kb_hash=EXPECTED_KB_HASH, uploaded_root=uploaded, generated_root=generated, repo_root=REPO_ROOT
    )
    registry = json.loads((uploaded / "patients.json").read_text(encoding="utf-8"))
    rows = [p for p in registry["patients"] if p["id"] == "Demo_patient_E"]
    assert [p["name"] for p in rows] == ["Demo patient E (old fixture, not scenario E)"]


def test_staff_label_migration_leaves_crops_alone() -> None:
    from evaluation.staff_labels import apply_to_label

    for crop_id in CROP_IDS:
        raw = _label(crop_id)
        before = json.dumps(raw, sort_keys=True)
        assert apply_to_label(raw) is False
        assert json.dumps(raw, sort_keys=True) == before


def test_c0_no_ischaemia_constants_match_staff_labels() -> None:
    """demo_showcase (layer 0) cannot import evaluation (layer 1), so it carries copies; they must not drift."""
    from ecgpipeline import demo_showcase
    from evaluation import staff_labels

    assert demo_showcase.NO_ISCHAEMIA_ID == staff_labels.NO_ISCHAEMIA_ID
    assert demo_showcase.NO_ISCHAEMIA_LABEL == staff_labels.NO_ISCHAEMIA_LABEL
    assert demo_showcase.NO_ISCHAEMIA_GROUP == staff_labels.MUST_NOT_CALL_GROUP
