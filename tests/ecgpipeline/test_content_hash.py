from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from ecgpipeline.canonical_json import canonical_json
from ecgpipeline.content_hash import record_hash, signal_content_hash
from ecgpipeline.signal_labels import parse_signal_labels

# sha256(b"abc")
SIGNAL_ABC = "sh1:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
RECORD_VECTOR = "rh1:94b803556e50b0c9"

VECTOR_TRUTH = {
    "dataset": None,
    "record_id": "rec-1",
    "documents": [],
    "diagnoses": [{"id": "stemi", "label": "STEMI"}],
    "delineation": {},
    "regions": [],
    "events": [],
    "territories": [],
    "ground_truth": {"axis": "normal"},
}
VECTOR_META = {"age": 40, "sex": None}
VECTOR_CONTEXT = "hello"


def test_canonical_json_sorts_keys_and_ignores_spacing():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert canonical_json({"a": 1}) == '{"a":1}'


def test_signal_content_hash_fixed_vector(tmp_path: Path):
    path = tmp_path / "signal.npy"
    path.write_bytes(b"abc")
    assert signal_content_hash(path) == SIGNAL_ABC


def test_signal_content_hash_memoized_on_path_size_mtime(tmp_path: Path, monkeypatch):
    path = tmp_path / "signal.npy"
    path.write_bytes(b"abc")
    reads = {"n": 0}
    original = Path.read_bytes

    def counting(self: Path, *args: object, **kwargs: object) -> bytes:
        if self.resolve() == path.resolve():
            reads["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", counting)
    first = signal_content_hash(path)
    second = signal_content_hash(path)
    assert first == second == SIGNAL_ABC
    assert reads["n"] == 1


def test_record_hash_fixed_vector():
    assert (
        record_hash(SIGNAL_ABC, VECTOR_TRUTH, VECTOR_META, VECTOR_CONTEXT) == RECORD_VECTOR
    )


def test_record_hash_stable_for_whitespace_key_order_and_ignored_keys():
    raw_a = json.loads('{"diagnoses":[{"label":"STEMI","id":"stemi"}],"zzz":1}')
    raw_b = {
        "zzz": 1,
        "ignored": {"nope": True},
        "diagnoses": [{"id": "stemi", "label": "STEMI", "unused": 0}],
    }
    hashed = [
        record_hash(SIGNAL_ABC, parse_signal_labels(raw), VECTOR_META, VECTOR_CONTEXT)
        for raw in (raw_a, raw_b)
    ]
    assert hashed[0] == hashed[1]


def test_record_hash_blank_metadata_is_null():
    with_blank = record_hash(SIGNAL_ABC, VECTOR_TRUTH, {"age": "", "sex": "   "}, None)
    with_null = record_hash(SIGNAL_ABC, VECTOR_TRUTH, {"age": None, "sex": None}, None)
    assert with_blank == with_null


def _mutate(path: tuple[str, ...], value: object) -> dict:
    out = copy.deepcopy(VECTOR_TRUTH)
    cursor: dict | list = out
    for key in path[:-1]:
        cursor = cursor[key]  # type: ignore[index]
    cursor[path[-1]] = value  # type: ignore[index]
    return out


def test_record_hash_changes_with_diagnosis():
    changed = _mutate(("diagnoses",), [{"id": "stemi", "label": "NSTEMI"}])
    assert record_hash(SIGNAL_ABC, changed, VECTOR_META, VECTOR_CONTEXT) != RECORD_VECTOR


def test_record_hash_changes_with_event():
    changed = _mutate(("events",), [{"id": "e0", "label": "mark", "sample": 4, "color": "#2980b9"}])
    assert record_hash(SIGNAL_ABC, changed, VECTOR_META, VECTOR_CONTEXT) != RECORD_VECTOR


def test_record_hash_changes_with_region():
    changed = _mutate(
        ("regions",),
        [{"id": "r0", "label": "span", "start_sample": 0, "end_sample": 10, "leads": None, "color": "#c0392b"}],
    )
    assert record_hash(SIGNAL_ABC, changed, VECTOR_META, VECTOR_CONTEXT) != RECORD_VECTOR


def test_record_hash_changes_with_territory():
    changed = _mutate(("territories",), [{"id": "t0", "artery": "RCA", "leads": ["II"]}])
    assert record_hash(SIGNAL_ABC, changed, VECTOR_META, VECTOR_CONTEXT) != RECORD_VECTOR


def test_record_hash_changes_with_scalar():
    changed = _mutate(("ground_truth", "axis"), "left")
    assert record_hash(SIGNAL_ABC, changed, VECTOR_META, VECTOR_CONTEXT) != RECORD_VECTOR


def test_record_hash_changes_with_metadata_cell():
    assert (
        record_hash(SIGNAL_ABC, VECTOR_TRUTH, {"age": 41, "sex": None}, VECTOR_CONTEXT)
        != RECORD_VECTOR
    )


def test_record_hash_changes_with_context():
    assert record_hash(SIGNAL_ABC, VECTOR_TRUTH, VECTOR_META, "hello!") != RECORD_VECTOR


def test_signal_byte_change_changes_hash(tmp_path: Path):
    path = tmp_path / "signal.npy"
    path.write_bytes(b"abc")
    before = signal_content_hash(path)
    path.write_bytes(b"abd")
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1))
    after = signal_content_hash(path)
    assert before == SIGNAL_ABC
    assert after != before
    assert after == "sh1:" + hashlib.sha256(b"abd").hexdigest()
    assert record_hash(after, VECTOR_TRUTH, VECTOR_META, VECTOR_CONTEXT) != RECORD_VECTOR
