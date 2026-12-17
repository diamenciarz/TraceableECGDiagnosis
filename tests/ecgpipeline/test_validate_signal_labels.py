from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest

from ecgpipeline.paths import DATA_ROOT, UPLOADED_ROOT
from ecgpipeline.signal_labels import (
    LABEL_SCHEMA,
    parse_signal_labels,
    validate_signal_labels,
)

CHANNELS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
N_SAMPLES = 100
DATASET_FOLDERS = ("ludb", "ptb_xl", "staff_iii")

# Dataset labels are read-only; only Stan edits them. The walk must not delete
# ground-truth events. This converted STAFF III clip still has one sample past
# n_samples. Any new error, or the disappearance of this one, fails the walk.
KNOWN_WALK_ERRORS: frozenset[tuple[str, str, str]] = frozenset(
    {
        (
            "staff_iii/089d/label.json",
            "ground_truth.events[2].sample",
            "sample 352001 is at or past n_samples 300000",
        ),
    }
)


def test_label_schema_is_data():
    assert set(LABEL_SCHEMA) == {"keys", "types", "features", "arteries", "example"}
    assert "fs" in LABEL_SCHEMA["keys"]
    assert "diagnosis" in LABEL_SCHEMA["types"]
    assert "R_peaks" in LABEL_SCHEMA["features"]
    assert LABEL_SCHEMA["arteries"]["LAD"]
    example = LABEL_SCHEMA["example"]
    _, errors, _warnings = validate_signal_labels(example, example["channels"], example["n_samples"])
    assert errors == []


def test_app_signal_labels_has_no_parser():
    import app.signal_labels as module

    assert not hasattr(module, "parse_signal_labels")
    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "parse_signal_labels" not in defined
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "ecgpipeline.signal_labels":
            imported.update(alias.name for alias in node.names)
    assert "parse_signal_labels" not in imported


def test_sample_at_or_past_n_samples_is_error():
    raw = {
        "ground_truth": {
            "events": [
                {"label": "early", "sample": 0},
                {"label": "mid", "sample": 1},
                {"label": "late", "sample": N_SAMPLES},
            ]
        }
    }
    _labels, errors, _warnings = validate_signal_labels(raw, CHANNELS, N_SAMPLES)
    assert any(item.path == "ground_truth.events[2].sample" for item in errors)


def test_start_at_or_after_end_is_error():
    raw = {
        "ground_truth": {
            "regions": [{"label": "band", "start_sample": 10, "end_sample": 10}],
        }
    }
    _labels, errors, _warnings = validate_signal_labels(raw, CHANNELS, N_SAMPLES)
    assert any(item.path == "ground_truth.regions[0].start_sample" for item in errors)


def test_lead_not_in_channels_is_error():
    raw = {
        "ground_truth": {
            "regions": [
                {
                    "label": "band",
                    "start_sample": 0,
                    "end_sample": 10,
                    "leads": ["ZZ"],
                }
            ],
        }
    }
    _labels, errors, _warnings = validate_signal_labels(raw, CHANNELS, N_SAMPLES)
    assert any(item.path == "ground_truth.regions[0].leads[0]" for item in errors)


def test_unknown_artery_without_leads_is_error():
    raw = {"ground_truth": {"territories": [{"artery": "XYZ"}]}}
    _labels, errors, _warnings = validate_signal_labels(raw, CHANNELS, N_SAMPLES)
    assert any(item.path == "ground_truth.territories[0].artery" for item in errors)


def test_label_in_expected_and_must_not_call_is_error():
    raw = {
        "diagnoses": [
            {"label": "STEMI"},
            {"label": "STEMI", "group": "must_not_call"},
        ]
    }
    _labels, errors, _warnings = validate_signal_labels(raw, CHANNELS, N_SAMPLES)
    assert any(item.path == "diagnoses[1].label" for item in errors)


def test_unknown_key_is_warning():
    raw = {"not_in_schema": 1, "diagnoses": []}
    _labels, errors, warnings = validate_signal_labels(raw, CHANNELS, N_SAMPLES)
    assert errors == []
    assert any(item.path == "not_in_schema" for item in warnings)


def _label_json_paths() -> list[Path]:
    paths: list[Path] = []
    for name in DATASET_FOLDERS:
        root = UPLOADED_ROOT / name
        if root.is_dir():
            paths.extend(sorted(root.rglob("label.json")))
    datasets_root = DATA_ROOT / "datasets"
    if datasets_root.is_dir():
        paths.extend(sorted(datasets_root.rglob("label.json")))
    return paths


def _drop_likelihood(labels: dict) -> dict:
    out = copy.deepcopy(labels)
    for item in out.get("diagnoses") or []:
        if isinstance(item, dict):
            item.pop("likelihood", None)
    return out


def _raw_without_likelihood(raw: dict) -> dict:
    out = copy.deepcopy(raw)
    for item in out.get("diagnoses") or []:
        if isinstance(item, dict):
            item.pop("likelihood", None)
    return out


def _walk_file_key(path: Path) -> str:
    try:
        return path.relative_to(UPLOADED_ROOT).as_posix()
    except ValueError:
        return path.relative_to(DATA_ROOT).as_posix()


def test_walk_dataset_labels_only_known_errors():
    paths = _label_json_paths()
    if not paths:
        pytest.skip("no dataset label.json files in this checkout")
    found: set[tuple[str, str, str]] = set()
    unexpected: list[str] = []
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        channels = [str(name) for name in (raw.get("channels") or [])]
        n_samples = int(raw["n_samples"]) if raw.get("n_samples") is not None else 0
        parsed, errors, _warnings = validate_signal_labels(raw, channels, n_samples)
        file_key = _walk_file_key(path)
        for item in errors:
            key = (file_key, item.path, item.message)
            if key in KNOWN_WALK_ERRORS:
                found.add(key)
            else:
                unexpected.append(f"{file_key}#{item.path}")
        without = parse_signal_labels(_raw_without_likelihood(raw))
        assert _drop_likelihood(parsed) == without
        for item, source in zip(parsed.get("diagnoses") or [], raw.get("diagnoses") or []):
            if not isinstance(item, dict) or not isinstance(source, dict):
                continue
            if source.get("likelihood"):
                assert "likelihood" in item
    assert unexpected == []
    assert found == KNOWN_WALK_ERRORS
