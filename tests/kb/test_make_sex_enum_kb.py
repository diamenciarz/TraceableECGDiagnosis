"""Tests for make_sex_enum_kb (STA-335 follow-up)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import networkx as nx
import pytest

from ecgpipeline.paths import REPO_ROOT
from graph_building.graph_saving import load_graphml, save_graphml
from graph_building.paths import GRAPH_NAME
from kb.formula_compare import compared_constants
from ecgpipeline.make_sex_enum_kb import (
    PATCH_PATH,
    SOURCE_RUN,
    STAMP_PATH,
    MakeSexEnumKbError,
    apply_unified_patch,
    assert_no_script_leaves,
    make_sex_enum_kb,
)
from kb.patient_datatypes import ALLOWED_VALUES_ATTR, decode_allowed_values, encode_allowed_values
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.patient_values import UNAVAILABLE

SOURCE = REPO_ROOT / SOURCE_RUN
PATCH = REPO_ROOT / PATCH_PATH
STAMP = REPO_ROOT / STAMP_PATH
COMMITTED_KB_HASH = "kb1:68531e4f7f391e9a"
SEX_FORMULAS = ("male_40_or_older", "male_under_40", "female_patient")


@pytest.fixture
def source_copy(tmp_path: Path) -> Path:
    dest = tmp_path / "source_run"
    shutil.copytree(SOURCE, dest)
    return dest


@pytest.fixture
def stamp_copy(tmp_path: Path) -> Path:
    path = tmp_path / "kb_stamp.json"
    shutil.copy2(STAMP, path)
    return path


@pytest.fixture
def patch_copy(tmp_path: Path) -> Path:
    path = tmp_path / "sex_enum.patch"
    shutil.copy2(PATCH, path)
    return path


def _run_build(
    tmp_path: Path,
    source: Path,
    *,
    output_name: str = "out_run",
    patch: Path | None = None,
    stamp: Path | None = None,
) -> tuple[Path, str]:
    output = tmp_path / output_name
    out_dir, kb_hash = make_sex_enum_kb(
        source_dir=source,
        output_dir=output,
        patch_path=patch or PATCH,
        stamp_path=stamp or STAMP,
        force=True,
        check_git=False,
    )
    return out_dir, kb_hash


def test_patch_matches_encode_allowed_values_and_formula_constants():
    allowed = encode_allowed_values(["M", "F"])
    assert allowed == '["M","F"]'
    graph = load_graphml(SOURCE / GRAPH_NAME)
    patched_text = apply_unified_patch(
        (SOURCE / GRAPH_NAME).read_text(encoding="utf-8"),
        PATCH.read_text(encoding="utf-8"),
    )
    assert '["M","F"]' in patched_text
    literals: set[str] = set()
    for name in SEX_FORMULAS:
        formula = str(graph.nodes[name].get("formula") or "")
        _numbers, strings = compared_constants(formula, "sex")
        literals.update(strings)
        assert set(strings) <= {"M", "F"}
    assert literals == {"M", "F"}


def test_two_runs_same_kb_hash_as_stamp(source_copy: Path, tmp_path: Path, stamp_copy: Path):
    out_a, hash_a = _run_build(tmp_path, source_copy, output_name="run_a", stamp=stamp_copy)
    out_b, hash_b = _run_build(tmp_path, source_copy, output_name="run_b", stamp=stamp_copy)
    assert hash_a == hash_b == COMMITTED_KB_HASH
    stamp = json.loads(stamp_copy.read_text(encoding="utf-8"))
    assert hash_a == stamp["kb_hash"]
    assert (out_a / "kb_stamp.json").is_file()
    assert (out_b / "kb_stamp.json").is_file()


def test_refuse_on_graph_sha256_mismatch(source_copy: Path, tmp_path: Path, stamp_copy: Path):
    text = (source_copy / GRAPH_NAME).read_text(encoding="utf-8")
    (source_copy / GRAPH_NAME).write_text(text.replace("Patient", "PatienX", 1), encoding="utf-8")
    with pytest.raises(MakeSexEnumKbError, match="graph_sha256"):
        _run_build(tmp_path, source_copy, stamp=stamp_copy)


def test_refuse_on_dirty_git_status(source_copy: Path, tmp_path: Path, stamp_copy: Path, patch_copy: Path, monkeypatch):
    def _dirty(_path: Path) -> str:
        return " M Graph.graphml\n"

    monkeypatch.setattr("ecgpipeline.make_sex_enum_kb.git_status_porcelain", _dirty)
    with pytest.raises(MakeSexEnumKbError, match="git changes"):
        make_sex_enum_kb(
            source_dir=source_copy,
            output_dir=tmp_path / "out",
            patch_path=patch_copy,
            stamp_path=stamp_copy,
            force=True,
            check_git=True,
        )


def test_refuse_on_script_leaf(tmp_path: Path):
    graph = nx.DiGraph()
    graph.add_node(
        "script_probe",
        type="ECG",
        Name="Script Probe",
        datatype="bool",
        feature_script="ecg_features/probe.py",
    )
    path = tmp_path / "Graph.graphml"
    save_graphml(graph, path)
    with pytest.raises(MakeSexEnumKbError, match="script leaf"):
        assert_no_script_leaves(path)


def test_make_sex_enum_kb_checks_script_leaves_before_stamp(
    source_copy: Path, tmp_path: Path, stamp_copy: Path, monkeypatch
):
    seen: list[Path] = []

    def _record(path: Path) -> None:
        seen.append(path)
        assert_no_script_leaves(path)

    monkeypatch.setattr("ecgpipeline.make_sex_enum_kb.assert_no_script_leaves", _record)
    _run_build(tmp_path, source_copy, stamp=stamp_copy)
    assert len(seen) == 1
    assert seen[0].name == GRAPH_NAME.name


def test_ecg_features_not_copied(source_copy: Path, tmp_path: Path, stamp_copy: Path, patch_copy: Path):
    features = source_copy / "ecg_features"
    features.mkdir()
    (features / "probe.py").write_text("def compute(ecg):\n    return 1\n", encoding="utf-8")
    out_dir, _ = make_sex_enum_kb(
        source_dir=source_copy,
        output_dir=tmp_path / "out",
        patch_path=patch_copy,
        stamp_path=stamp_copy,
        force=True,
        check_git=False,
    )
    assert not (out_dir / "ecg_features").exists()


def test_patched_enum_eval_matches_original(source_copy: Path, tmp_path: Path, stamp_copy: Path):
    out_dir, _ = _run_build(tmp_path, source_copy, stamp=stamp_copy)
    original = load_graphml(source_copy / GRAPH_NAME)
    patched = load_graphml(out_dir / GRAPH_NAME)
    assert patched.nodes["sex"]["datatype"] == "enum"
    assert decode_allowed_values(patched.nodes["sex"][ALLOWED_VALUES_ATTR]) == ["M", "F"]

    samples = [
        {"sex": "M", "age": 50},
        {"sex": "F", "age": 30},
        {"sex": "M", "age": 30},
        {"sex": "F", "age": 50},
    ]

    def flags(graph, subject: dict) -> dict[str, bool]:
        detector = AnomalyDetector(graph)

        def eval_name(name: str) -> bool:
            value = detector._evaluate_patient(name, subject, {})
            if value is UNAVAILABLE:
                return False
            return bool(value)

        return {name: eval_name(name) for name in SEX_FORMULAS}

    for subject in samples:
        assert flags(original, subject) == flags(patched, subject)


def _tree_digest(root: Path) -> str:
    chunks = [
        str(path.relative_to(root)).encode("utf-8") + b"\0" + path.read_bytes() + b"\0"
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    return hashlib.sha256(b"".join(chunks)).hexdigest()


def test_source_folder_unchanged_after_run(source_copy: Path, tmp_path: Path, stamp_copy: Path):
    digest_before = _tree_digest(source_copy)
    _run_build(tmp_path, source_copy, stamp=stamp_copy)
    digest_after = _tree_digest(source_copy)
    assert digest_before == digest_after


def test_kb_module_main_help_prints_usage():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "kb.make_sex_enum_kb", "--help"],
        cwd=REPO_ROOT,
        env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "usage:" in proc.stdout.lower() or "usage:" in proc.stderr.lower()
    assert "make_sex_enum_kb" in proc.stdout + proc.stderr or "sex-enum" in (
        proc.stdout + proc.stderr
    ).lower()


def test_ecgpipeline_kb_make_sex_enum_prints_path_and_hash(
    source_copy: Path, tmp_path: Path, stamp_copy: Path, patch_copy: Path
):
    import subprocess
    import sys

    output = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ecgpipeline",
            "kb",
            "make-sex-enum",
            "--no-git-check",
            "--force",
            "--source",
            str(source_copy),
            "--output",
            str(output),
            "--patch",
            str(patch_copy),
            "--stamp",
            str(stamp_copy),
        ],
        cwd=REPO_ROOT,
        env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [line.strip() for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) >= 2
    assert lines[-1] == COMMITTED_KB_HASH
    assert Path(lines[-2]).resolve() == output.resolve()
