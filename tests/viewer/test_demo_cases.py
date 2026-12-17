"""Demo cohort: difficulty stays in ground_truth and never reaches an agent."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from app.live_session import DEFAULT_SPEED, reasoning_labels, start_replay_session
from app.models import LiveReplayRequest
from app.patients import documents_for_signal
from app.signal_labels import labels_for_reasoning
from symptom_detection.signal_eval import reasoning_label_opt_in, session_documents
from evaluation.viewer_labels import viewer_staff_payload
from kb.qualifier_context import (
    REASONING_LABEL_KEYS,
    reasoning_label_fields,
    split_recording_label,
)

UPLOADED = Path(__file__).resolve().parents[2] / "data" / "uploaded"
LEVEL_TOKENS = (
    "demo_difficulty",
    "most_suggestive",
    "least_suggestive",
    "intermediate",
    "baseline",
)

DATASET = "staff_iii"


class _DemoPatientRow(NamedTuple):
    name: str
    note_filename: str
    record: str


# The four STAFF III demo records and their hidden level (ground_truth.demo_difficulty).
DEMO_DIFFICULTY: dict[str, str] = {
    "039b": "baseline",
    "039c": "most_suggestive",
    "077c": "intermediate",
    "096c": "least_suggestive",
}

DEMO_PATIENTS: tuple[_DemoPatientRow, ...] = (
    _DemoPatientRow("Demo patient A", "demo-patient-a-admission.txt", "039c"),
    _DemoPatientRow("Demo patient B", "demo-patient-b-admission.txt", "077c"),
    _DemoPatientRow("Demo patient C", "demo-patient-c-admission.txt", "096c"),
    _DemoPatientRow("Demo patient D", "demo-patient-d-admission.txt", "039b"),
)


def signal_id_for(record: str) -> str:
    return f"dataset:{DATASET}/{record}"


def _demo_signal_ids(record: str) -> list[str]:
    """Canonical ``dataset:`` id and the pre-migration ``uploaded:`` id still on disk."""
    return [signal_id_for(record), f"uploaded:{DATASET}/{record}"]


def _demo_label_path(record: str) -> Path:
    from ecgpipeline.paths import DATASETS_ROOT

    migrated = DATASETS_ROOT / DATASET / "records" / record / "label.json"
    if migrated.is_file():
        return migrated
    return UPLOADED / DATASET / record / "label.json"


FORBIDDEN = re.compile(
    r"diagnos"
    r"|\blad\b|\brca\b|\blcx\b|\blm\b"
    r"|left anterior descending|right coronary|circumflex|left main"
    r"|\bartery\b|\bterritor"
    r"|\banterior\b|\binferior\b|\blateral\b|\bseptal\b|\bposterior\b"
    r"|occlusion|balloon|inflation|\bpci\b|\bstaff\b"
    r"|suggestive|difficulty|intermediate|baseline"
    r"|most_suggestive|least_suggestive|demo_difficulty"
    r"|\bstemi\b|ischaem|ischem|infarct",
    re.IGNORECASE,
)


def _assert_no_level(blob: str, where: str) -> None:
    lowered = blob.lower()
    for token in LEVEL_TOKENS:
        assert token not in lowered, (where, token)


_LEVEL_WORD = re.compile(
    r"\b(?:demo_difficulty|most_suggestive|least_suggestive|intermediate|baseline)\b",
    re.IGNORECASE,
)


def _assert_no_level_word(blob: str, where: str) -> None:
    """Level names as words. ``baseline_cathlab`` is a STAFF phase, not the demo level."""
    match = _LEVEL_WORD.search(blob)
    assert match is None, (where, match.group(0) if match else "")


def test_replay_default_speed_is_real_time() -> None:
    assert DEFAULT_SPEED == 1.0
    assert LiveReplayRequest.model_fields["speed"].default == 1.0
    speed = inspect.signature(start_replay_session).parameters["speed"].default
    assert speed == 1.0


def test_split_moves_demo_difficulty_under_ground_truth() -> None:
    body, text = split_recording_label({
        "fs": 1000,
        "n_samples": 8,
        "channels": ["II"],
        "demo_difficulty": "baseline",
        "age": 48,
        "sex": "M",
    })
    assert "demo_difficulty" not in REASONING_LABEL_KEYS
    assert body["ground_truth"]["demo_difficulty"] == "baseline"
    assert "demo_difficulty" not in body or body.get("demo_difficulty") is None
    assert "demo_difficulty" not in text
    assert "baseline" not in text
    kept, _again = split_recording_label(body)
    assert kept["ground_truth"]["demo_difficulty"] == "baseline"


def test_staff_rewrite_keeps_demo_difficulty(tmp_path: Path, monkeypatch) -> None:
    import evaluation.common as common

    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)
    folder = datasets / "staff_iii" / "records" / "039c"
    folder.mkdir(parents=True)
    original = {
        "dataset": "staff_iii",
        "record_id": "039c",
        "fs": 100,
        "n_samples": 4,
        "channels": ["I", "II"],
        "ground_truth": {"demo_difficulty": "most_suggestive", "phase": "inflation"},
    }
    (folder / "label.json").write_text(json.dumps(original), encoding="utf-8")
    fresh = viewer_staff_payload(
        record_id="039c",
        fs=100,
        n_samples=4,
        channels=["I", "II"],
    )
    assert "demo_difficulty" not in json.dumps(fresh)
    common.save_processed_recording(tmp_path / "staff_iii", "039c", np.zeros((2, 4)), fresh)
    written = json.loads((folder / "label.json").read_text(encoding="utf-8"))
    assert written["ground_truth"]["demo_difficulty"] == "most_suggestive"

    fresh["demo_difficulty"] = "intermediate"
    assert common._commit_label_and_context(folder, fresh) is True
    migrated = json.loads((folder / "label.json").read_text(encoding="utf-8"))
    assert migrated["ground_truth"]["demo_difficulty"] == "intermediate"
    assert "demo_difficulty" not in migrated
    assert common._commit_label_and_context(folder, fresh) is False


def test_layout_migration_keeps_demo_difficulty(tmp_path: Path) -> None:
    from evaluation.common import migrate_recording_dir

    folder = tmp_path / "096c"
    folder.mkdir()
    (folder / "label.json").write_text(json.dumps({
        "dataset": "staff_iii",
        "record_id": "096c",
        "fs": 1000,
        "demo_difficulty": "least_suggestive",
        "ground_truth": {"phase": "inflation"},
    }), encoding="utf-8")
    (folder / "context.txt").write_text("age: 76\nsex: M\n", encoding="utf-8")
    assert migrate_recording_dir(folder) is True
    written = json.loads((folder / "label.json").read_text(encoding="utf-8"))
    assert written["ground_truth"]["demo_difficulty"] == "least_suggestive"
    assert "demo_difficulty" not in written
    context = (folder / "context.txt").read_text(encoding="utf-8")
    assert context == "age: 76\nsex: M\n"
    _assert_no_level(context, "migrated context")
    assert migrate_recording_dir(folder) is False


def test_committed_demo_level_never_reaches_an_agent() -> None:
    from ecgpipeline.paths import DATASETS_ROOT

    demo_dir = DATASETS_ROOT / "demo" / "records"
    if demo_dir.is_dir() and any(path.is_dir() for path in demo_dir.iterdir()):
        _assert_migrated_demo_level_stays_out_of_the_agent()
        return
    registry = json.loads((UPLOADED / "patients.json").read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in registry["patients"]}
    staff_ids = set(by_name["STAFF III"]["signal_ids"])
    for record in DEMO_DIFFICULTY:
        assert set(_demo_signal_ids(record)).isdisjoint(staff_ids)
    def _owns_only(record: str, owned: list[str]) -> None:
        assert len(owned) == 1
        assert owned[0] in _demo_signal_ids(record)

    _owns_only("039c", by_name["Demo patient A"]["signal_ids"])
    _owns_only("039b", by_name["Demo patient D"]["signal_ids"])
    _owns_only("077c", by_name["Demo patient B"]["signal_ids"])
    _owns_only("096c", by_name["Demo patient C"]["signal_ids"])
    for spec in DEMO_PATIENTS:
        text = (UPLOADED / "documents" / spec.note_filename).read_text(encoding="utf-8")
        assert FORBIDDEN.search(text) is None
    def _assigned_signal_id(record: str) -> str:
        for patient in registry["patients"]:
            for signal_id in patient.get("signal_ids") or []:
                if signal_id in _demo_signal_ids(record):
                    return str(signal_id)
        raise AssertionError(f"no patient owns {record}")

    for record, level in DEMO_DIFFICULTY.items():
        label_path = _demo_label_path(record)
        raw = json.loads(label_path.read_text(encoding="utf-8"))
        assert raw["ground_truth"]["demo_difficulty"] == level
        signal_id = _assigned_signal_id(record)
        context_path = label_path.parent / "context.txt"
        context = context_path.read_text(encoding="utf-8")
        _assert_no_level(context, f"{record} context")
        documents = documents_for_signal(signal_id, UPLOADED, UPLOADED)
        session_docs = session_documents(signal_id, UPLOADED, UPLOADED)
        doc_text = "\n".join(str(item.get("text") or "") for item in documents)
        _assert_no_level(doc_text, f"{record} documents")
        _assert_no_level(json.dumps(session_docs), f"{record} session documents")
        for produced in (
            reasoning_label_fields(raw),
            labels_for_reasoning(raw),
            reasoning_label_opt_in(signal_id, UPLOADED, UPLOADED),
            reasoning_labels(raw),
        ):
            _assert_no_level(json.dumps(produced), f"{record} labels")
            assert set(produced) <= {"fs", "n_samples", "channels"}
        truth = raw.get("ground_truth") or {}
        for value in _ground_truth_strings(truth):
            assert value not in context, (record, value)
            assert value not in doc_text, (record, value)
            assert value not in json.dumps(session_docs), (record, value)


def _assert_migrated_demo_level_stays_out_of_the_agent() -> None:
    from ecgpipeline.paths import DATASETS_ROOT

    registry = json.loads((UPLOADED / "patients.json").read_text(encoding="utf-8"))
    names = {item["name"] for item in registry["patients"]}
    for spec in DEMO_PATIENTS:
        assert spec.name not in names
    for record, level in DEMO_DIFFICULTY.items():
        for dataset_name, signal_id in (
            ("staff_iii", f"dataset:staff_iii/{record}"),
            ("demo", f"dataset:demo/{record}"),
        ):
            folder = DATASETS_ROOT / dataset_name / "records" / record
            raw = json.loads((folder / "label.json").read_text(encoding="utf-8"))
            assert raw["ground_truth"]["demo_difficulty"] == level
            context = (folder / "context.txt").read_text(encoding="utf-8")
            _assert_no_level_word(context, f"{signal_id} context")
            documents = documents_for_signal(signal_id, UPLOADED, UPLOADED)
            session_docs = session_documents(signal_id, UPLOADED, UPLOADED)
            doc_text = "\n".join(str(item.get("text") or "") for item in documents)
            _assert_no_level_word(doc_text, f"{signal_id} documents")
            _assert_no_level_word(json.dumps(session_docs), f"{signal_id} session documents")
            for produced in (
                reasoning_label_fields(raw),
                labels_for_reasoning(raw),
                reasoning_label_opt_in(signal_id, UPLOADED, UPLOADED),
                reasoning_labels(raw),
            ):
                _assert_no_level(json.dumps(produced), f"{signal_id} labels")
                assert set(produced) <= {"fs", "n_samples", "channels"}
            truth = raw.get("ground_truth") or {}
            for value in _ground_truth_strings(truth):
                assert value not in context, (signal_id, value)
                assert value not in doc_text, (signal_id, value)
                assert value not in json.dumps(session_docs), (signal_id, value)


def _ground_truth_strings(value: object) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for child in value.values():
            found.extend(_ground_truth_strings(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.extend(_ground_truth_strings(child))
    elif isinstance(value, str):
        token = value.strip()
        if len(token) >= 3:
            found.append(token)
    return found
