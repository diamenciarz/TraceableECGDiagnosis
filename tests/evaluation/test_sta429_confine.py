"""STA-429: confine evaluation folders and split versions before any filesystem call.

Windows rules run on Linux through PureWindowsPath. Refused inputs carry a
marker token. A spy fails the test if that token reaches the filesystem.
"""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
from fastapi.testclient import TestClient

from ecgpipeline.portable_paths import (
    InvalidFolderPath,
    OutsideFolderPath,
    confine_path,
    confine_resolved,
)
from ecgpipeline.store_writer import write_json

TOKEN = "zzsta429token"
ROOT = "D:/Projects/TraceableECG/data/evaluation"
INVALID = "Invalid evaluation folder."
OUTSIDE = "Evaluation folder is outside the allowed folders."
BAD_SPLIT = "Invalid split version."


def _unc_inputs() -> list[str]:
    return [
        f"\\\\srv\\share\\{TOKEN}",
        f"//srv/share/{TOKEN}",
        f"\\/srv/share/{TOKEN}",
        f"\\\\?\\C:\\{TOKEN}",
        f"\\\\?\\UNC\\srv\\share\\{TOKEN}",
        f"\\\\.\\pipe\\{TOKEN}",
        f"\\??\\C:\\{TOKEN}",
    ]


class FilesystemSpy:
    """Record, and refuse, any filesystem call whose path contains the token."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, token: str = TOKEN) -> None:
        self.token = token.casefold()
        self.hits: list[str] = []
        self._install(monkeypatch)

    def see(self, value: object) -> None:
        try:
            text = os.fspath(value)  # type: ignore[arg-type]
        except TypeError:
            return
        folded = str(text).replace("\\", "/").casefold()
        if self.token in folded:
            self.hits.append(folded)
            raise RuntimeError("filesystem access")

    def assert_clean(self) -> None:
        assert self.hits == []

    def _guard(self, real):
        def wrapped(path, *args, **kwargs):
            self.see(path)
            return real(path, *args, **kwargs)

        return wrapped

    def _install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(os, "stat", self._guard(os.stat))
        monkeypatch.setattr(os, "lstat", self._guard(os.lstat))
        monkeypatch.setattr(os, "scandir", self._guard(os.scandir))
        monkeypatch.setattr(os, "listdir", self._guard(os.listdir))
        monkeypatch.setattr(os.path, "realpath", self._guard(os.path.realpath))
        monkeypatch.setattr(io, "open", self._guard(io.open))
        monkeypatch.setattr("builtins.open", self._guard(open))
        import ntpath

        if hasattr(ntpath, "_getfinalpathname"):
            monkeypatch.setattr(ntpath, "_getfinalpathname", self._guard(ntpath._getfinalpathname))
        try:
            import nt
        except ImportError:
            nt = None
        if nt is not None and hasattr(nt, "_getfinalpathname"):
            monkeypatch.setattr(nt, "_getfinalpathname", self._guard(nt._getfinalpathname))

        real_resolve = Path.resolve
        real_stat = Path.stat

        def resolve(path: Path, *args, **kwargs):
            self.see(path)
            return real_resolve(path, *args, **kwargs)

        def stat(path: Path, *args, **kwargs):
            self.see(path)
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", resolve)
        monkeypatch.setattr(Path, "stat", stat)


def _patch_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    eval_root = tmp_path / "evaluation"
    generated = tmp_path / "generated"
    eval_root.mkdir()
    generated.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
    return eval_root, generated


def _es2(folder: Path, **extra: object) -> None:
    write_json(folder / "evaluation.json", {
        "schema_version": "es2",
        "tests": [{"signal_id": "dataset:tiny/rec-a"}],
        **extra,
    })


def _assert_invalid(response) -> None:
    assert response.status_code == 400, response.text
    assert response.json()["detail"] == INVALID


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> FilesystemSpy:
    return FilesystemSpy(monkeypatch)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from app.main import app

    _patch_roots(monkeypatch, tmp_path)
    return TestClient(app)


def test_windows_rooted_path_is_invalid() -> None:
    """Mutation: dropping the rooted-path rule lets \\T through as outside or inside."""
    for text in (rf"\{TOKEN}", f"/{TOKEN}"):
        with pytest.raises(InvalidFolderPath, match=INVALID):
            confine_path(text, [ROOT], base=ROOT, flavour=PureWindowsPath)


def test_trailing_dot_or_space_is_invalid() -> None:
    """Mutation: dropping the trailing dot/space rule accepts these parts."""
    samples = (f"a/.. /{TOKEN}", f".../{TOKEN}", f"{TOKEN} ", f"runs/{TOKEN} ")
    for flavour in (PureWindowsPath, PurePosixPath):
        for text in samples:
            with pytest.raises(InvalidFolderPath, match=INVALID):
                confine_path(text, [ROOT], base=ROOT, flavour=flavour)


def test_extended_drive_prefix_is_inside_after_resolve() -> None:
    """Mutation: dropping the \\\\?\\ strip marks the long-path form outside."""
    inside = confine_resolved(
        rf"\\?\D:\Projects\TraceableECG\data\evaluation\{TOKEN}",
        [ROOT],
        flavour=PureWindowsPath,
    )
    assert inside.lower().startswith(r"d:\projects")
    with pytest.raises(OutsideFolderPath, match=OUTSIDE):
        confine_resolved(rf"\\?\UNC\srv\share\{TOKEN}", [ROOT], flavour=PureWindowsPath)


def test_pure_rules_on_both_flavours() -> None:
    invalid = [
        f"../{TOKEN}",
        f"runs/../../{TOKEN}",
        f"a/.. /{TOKEN}",
        f".../{TOKEN}",
        "C:",
        f"C:{TOKEN}",
        f"runs/{TOKEN}:ads",
        "NUL",
        "NUL .txt",
        "CON.",
        "runs/con.txt",
        "CONIN$",
        "COM\u00b9",
        f"a{chr(0)}b",
        f"{TOKEN} ",
    ]
    for flavour in (PureWindowsPath, PurePosixPath):
        for text in invalid:
            with pytest.raises(InvalidFolderPath):
                confine_path(text, [ROOT], base=ROOT, flavour=flavour)
    for text in (rf"\{TOKEN}", f"/{TOKEN}"):
        with pytest.raises(InvalidFolderPath):
            confine_path(text, [ROOT], base=ROOT, flavour=PureWindowsPath)
    with pytest.raises(InvalidFolderPath):
        confine_path(rf"D:\{TOKEN}", [ROOT], base=ROOT, flavour=PurePosixPath)

    accepted = [
        rf"D:\Projects\TraceableECG\data\evaluation\{TOKEN}",
        f"D:/Projects/TraceableECG/data/evaluation/{TOKEN}",
        rf"d:\projects\traceableecg\DATA\evaluation\{TOKEN}",
        rf"comparisons\{TOKEN}",
    ]
    for text in accepted:
        confined = confine_path(text, [ROOT], base=ROOT, flavour=PureWindowsPath)
        assert TOKEN in confined.relative
    with pytest.raises(OutsideFolderPath):
        confine_path(rf"E:\elsewhere\{TOKEN}", [ROOT], base=ROOT, flavour=PureWindowsPath)
    with pytest.raises(OutsideFolderPath):
        confine_path(
            r"D:\Projects\TraceableECG\data\evaluation_old\x",
            [ROOT],
            base=ROOT,
            flavour=PureWindowsPath,
        )
    reserved_root = "D:/CON/evaluation"
    kept = confine_path(
        rf"D:\CON\evaluation\{TOKEN}",
        [reserved_root],
        base=reserved_root,
        flavour=PureWindowsPath,
    )
    assert kept.relative == TOKEN


def test_http_entries_refuse_unc_before_filesystem(
    client: TestClient, spy: FilesystemSpy, tmp_path: Path,
) -> None:
    _es2(tmp_path / "evaluation" / "safe", marker="present")
    for raw in _unc_inputs():
        _assert_invalid(client.get("/api/evaluation/runs/show", params={"folder": raw}))
        _assert_invalid(client.get(
            "/api/evaluation/runs/test",
            params={"folder": raw, "signal_id": "dataset:tiny/rec-a"},
        ))
        _assert_invalid(client.get("/api/evaluation/judge", params={"folder": raw}))
        for side in ("left", "right"):
            body = {"left": "safe", "right": "safe", "out_dir": "out"}
            body[side] = raw
            _assert_invalid(client.post("/api/evaluation/compare-kb", json=body))
        refused = client.post("/api/evaluation/runs", json={"rerun_of": raw, "tests": []})
        _assert_invalid(refused)
        spy.assert_clean()


def test_cli_entries_refuse_unc_before_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spy: FilesystemSpy,
) -> None:
    from ecgpipeline.cli_eval import cmd_evaluate_judge, cmd_evaluate_rerun, cmd_evaluate_run

    _patch_roots(monkeypatch, tmp_path)
    for raw in _unc_inputs():
        with pytest.raises(InvalidFolderPath, match=INVALID):
            cmd_evaluate_run(argparse.Namespace(
                kb="demo.graphml", tests=[], delineator="", reasoning=False,
                cost_limit="", rerun_stopped=raw, json=True, preclose="",
            ))
        with pytest.raises(InvalidFolderPath, match=INVALID):
            cmd_evaluate_rerun(argparse.Namespace(
                folder=raw, test="dataset:tiny/rec-a", cost_limit=None, json=True,
            ))
        with pytest.raises(InvalidFolderPath, match=INVALID):
            cmd_evaluate_judge(argparse.Namespace(
                folder=raw, tests=[], cost_limit="0", json=True,
            ))
        spy.assert_clean()


def test_split_routes_refuse_bad_versions_before_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spy: FilesystemSpy,
) -> None:
    from app.main import app

    _patch_roots(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "app.evaluation_job.kb_info_for",
        lambda *args, **kwargs: {"kb": "demo.graphml", "kb_hash": "kb1:" + "ab" * 32},
    )
    info = {"kb": "demo.graphml", "kb_hash": "kb1:" + "ab" * 32, "path": "demo.graphml"}
    monkeypatch.setattr("app.active_kb.active_kb_info", lambda *args, **kwargs: info)
    monkeypatch.setattr("app.routes.evaluation.active_kb_info", lambda *args, **kwargs: info)
    http = TestClient(app)
    versions = [*_unc_inputs(), "sp1-zz", "sp1-0123456789ab/.."]
    for raw in versions:
        resolved = http.post("/api/evaluation/splits/resolve", json={"splits": {"tiny": raw}})
        assert resolved.status_code == 400, resolved.text
        assert resolved.json()["detail"] == BAD_SPLIT
        put = http.put("/api/evaluation/setup", json={
            "cohort_record_ids": ["dataset:synth/rec1"],
            "dataset_namespace": "synth",
            "delineator": "GroundTruthLudb",
            "split_id": raw,
            "preclose_enabled": False,
            "reasoning": False,
            "agents": {},
        })
        assert put.status_code == 400, put.text
        assert put.json()["detail"] == BAD_SPLIT
        spy.assert_clean()

    monkeypatch.setattr("app.evaluation_job._cohort_namespace", lambda records, requested: f"../{TOKEN}")
    put_dataset = http.put("/api/evaluation/setup", json={
        "cohort_record_ids": ["dataset:synth/rec1"],
        "dataset_namespace": f"../{TOKEN}",
        "delineator": "GroundTruthLudb",
        "split_id": "sp1-0123456789ab",
        "preclose_enabled": False,
        "reasoning": False,
        "agents": {},
    })
    assert put_dataset.status_code == 400, put_dataset.text
    assert put_dataset.json()["detail"] == BAD_SPLIT
    dataset = http.post(
        "/api/evaluation/splits/resolve",
        json={"splits": {f"../{TOKEN}": "sp1-0123456789ab", "../x": "sp1-0123456789ab"}},
    )
    assert dataset.status_code == 400, dataset.text
    assert dataset.json()["detail"] == BAD_SPLIT
    spy.assert_clean()


def test_resolve_skips_blank_and_unknown_dataset_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app
    from tests.evaluation.test_datasets import write_tiny_dataset

    datasets = tmp_path / "datasets"
    write_tiny_dataset(datasets)
    _patch_roots(monkeypatch, tmp_path)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)
    http = TestClient(app)
    response = http.post("/api/evaluation/splits/resolve", json={"splits": {
        "tiny": None,
        "other": "",
        "deleted-dataset": "sp1-0123456789ab",
        "../x": None,
    }})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["warnings"] == []
    assert any(key.startswith("dataset:tiny/") for key in body["sets"])


def test_split_path_rejects_non_sp1_version() -> None:
    """Mutation: accepting any version lets holdout through split_path."""
    from evaluation.splits import SplitError, split_path

    with pytest.raises(SplitError, match=BAD_SPLIT):
        split_path("tiny", "holdout")
    with pytest.raises(SplitError, match=BAD_SPLIT):
        split_path("../x", "sp1-0123456789ab")
    path = split_path("tiny", "sp1-0123456789ab", Path("/tmp/sta429-not-created"))
    assert path.name == "sp1-0123456789ab.json"


def test_record_set_falls_back_to_tune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import _record_set

    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
    manifest = {"dataset_namespace": "tiny", "split_id": "holdout"}
    assert _record_set(manifest, "dataset:tiny/rec-a") == "tune"


def test_split_list_skips_a_stray_notes_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app
    from evaluation.splits import save_split
    from tests.evaluation.test_datasets import write_tiny_dataset

    datasets = tmp_path / "datasets"
    write_tiny_dataset(datasets)
    _patch_roots(monkeypatch, tmp_path)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)
    saved = save_split("tiny", ["rec-a"], ["rec-b"])
    notes = tmp_path / "splits" / "tiny" / "notes.json"
    write_json(notes, {"note": "not a split"})
    listed = TestClient(app).get("/api/evaluation/datasets/tiny/splits")
    assert listed.status_code == 200, listed.text
    versions = [row["version"] for row in listed.json()["splits"]]
    assert versions == [saved["version"]]


def test_valid_split_still_resolves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app
    from tests.evaluation.test_sta375_foundation import _confirm, _isolate, _write_record

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text="age 40")
    manifest = _confirm(tmp_path, signal_id, datasets)
    version = str(manifest["split_id"])
    assert version.startswith("sp1-") and len(version) == len("sp1-") + 12
    resolved = TestClient(app).post(
        "/api/evaluation/splits/resolve",
        json={"splits": {"synth": version}},
    )
    assert resolved.status_code == 200, resolved.text
    assert resolved.json()["recorded"]["synth"] == version


def test_outside_folder_message_ignores_existence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    eval_root, generated = _patch_roots(monkeypatch, tmp_path)
    outside = tmp_path / "elsewhere" / "run"
    _es2(outside, marker="present")
    missing = tmp_path / "missing-run"
    http = TestClient(app)
    present = http.get("/api/evaluation/runs/show", params={"folder": str(outside)})
    absent = http.get("/api/evaluation/runs/show", params={"folder": str(missing)})
    assert present.status_code == 400 and absent.status_code == 400
    assert present.json()["detail"] == absent.json()["detail"] == OUTSIDE
    sibling = tmp_path / "evaluation_old" / "x"
    _es2(sibling, marker="sibling")
    # The patched evaluation root is tmp/evaluation, so evaluation_old is the sibling prefix.
    assert eval_root.name == "evaluation"
    prefixed = http.get("/api/evaluation/runs/show", params={"folder": str(sibling)})
    assert prefixed.status_code == 400, prefixed.text
    assert prefixed.json()["detail"] == OUTSIDE
    assert generated.is_dir()


def test_symlink_escape_is_outside_and_unopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation: dropping the post-resolve re-check opens the symlink target."""
    from app.main import app

    eval_root, _generated = _patch_roots(monkeypatch, tmp_path)
    outside = tmp_path / "secret-dir"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("do-not-read", encoding="utf-8")
    write_json(outside / "evaluation.json", {"schema_version": "es2", "tests": [], "marker": "escaped"})
    link = eval_root / "link"
    link.symlink_to(outside, target_is_directory=True)
    opened: list[str] = []
    real_builtin = open
    real_io = io.open

    def guard(file, *args, **kwargs):
        text = "" if isinstance(file, int) else os.fspath(file)
        if "secret-dir" in str(text):
            opened.append(str(text))
        return real_builtin(file, *args, **kwargs)

    def guard_io(file, *args, **kwargs):
        text = "" if isinstance(file, int) else os.fspath(file)
        if "secret-dir" in str(text):
            opened.append(str(text))
        return real_io(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guard)
    monkeypatch.setattr(io, "open", guard_io)
    shown = TestClient(app).get("/api/evaluation/runs/show", params={"folder": str(link)})
    assert shown.status_code == 400, shown.text
    assert shown.json()["detail"] == OUTSIDE
    assert opened == []
    assert secret.read_text(encoding="utf-8") == "do-not-read"


def test_read_scope_uses_evaluation_root_not_eval_data_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation: reading paths.EVAL_DATA instead of evaluation_root() misses this folder."""
    from app.main import app

    patched = tmp_path / "patched-eval"
    _es2(patched / "run", marker="patched-root")
    monkeypatch.setattr(
        "app.evaluation_service.evaluation_root",
        lambda root=None: Path(root) if root is not None else patched,
    )
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", tmp_path / "generated")
    shown = TestClient(app).get("/api/evaluation/runs/show", params={"folder": "run"})
    assert shown.status_code == 200, shown.text
    assert shown.json()["marker"] == "patched-root"


def test_show_comparison_absolute_is_not_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spy: FilesystemSpy,
) -> None:
    from app.main import app

    eval_root, generated = _patch_roots(monkeypatch, tmp_path)
    run = generated / "evaluation_setups" / "runs" / "job"
    _es2(run, marker="es2-run", kb_hash="kb-sta429")
    http = TestClient(app)
    shown = http.get("/api/evaluation/runs/show", params={"folder": str(run.resolve())})
    assert shown.status_code == 200, shown.text
    assert shown.json()["marker"] == "es2-run"
    for raw in _unc_inputs():
        _assert_invalid(http.get("/api/evaluation/runs/show", params={"folder": raw}))
        spy.assert_clean()
    assert eval_root.is_dir()


def test_round_trip_labels_open_the_same_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.evaluation_service import test_dir_name
    from app.main import app
    from app.reasoning_judge import show_judge_table
    from ecgpipeline.cli_eval import cmd_evaluate_judge_show
    from tests.evaluation.test_datasets import write_tiny_dataset

    datasets = tmp_path / "datasets"
    write_tiny_dataset(datasets)
    eval_root, generated = _patch_roots(monkeypatch, tmp_path)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    signal_id = "dataset:tiny/rec-a"
    run = generated / "evaluation_setups" / "runs" / "job"
    _es2(run, marker="run-marker", kb_hash="kb-sta429")
    test_dir = run / "tests" / test_dir_name(signal_id)
    write_json(test_dir / "free.json", {"verdict": "pass"})
    _es2(eval_root / "comparisons" / "cmp", marker="cmp-marker", kb_hash="kb-sta429", kind="comparison")
    judge_dir = run / "judge" / "20260101T000000Z"
    write_json(judge_dir / "judge.json", {"created_at": "2026-01-01T00:00:00+00:00", "judge_model": "fake"})
    http = TestClient(app)
    listed = http.get("/api/evaluation/runs", params={"kb_hash": "kb-sta429"})
    assert listed.status_code == 200, listed.text
    folders = [row["folder"] for row in listed.json()["evaluations"]]
    assert str(run.resolve()) in folders or str(run) in folders
    assert "comparisons/cmp" in folders
    judges = http.get("/api/evaluation/judge", params={"folder": str(run)})
    assert judges.status_code == 200, judges.text
    assert judges.json()["folder"] in {str(run), str(run.resolve())}
    entry = judges.json()["judges"][0]["folder"]
    targets = [*folders, judges.json()["folder"], entry]
    for folder in targets:
        shown = http.get("/api/evaluation/runs/show", params={"folder": folder})
        assert shown.status_code == 200, (folder, shown.text)
        opened = http.get("/api/evaluation/runs/test", params={"folder": folder, "signal_id": signal_id})
        assert opened.status_code == 200, (folder, opened.text)
        judged = http.get("/api/evaluation/judge", params={"folder": folder})
        assert judged.status_code == 200, (folder, judged.text)
        table = show_judge_table(folder)
        assert table.get("folder")
        assert cmd_evaluate_judge_show(argparse.Namespace(folder=folder, json=True)) == 0
    again = http.get("/api/evaluation/runs/show", params={"folder": "comparisons/cmp"})
    assert again.status_code == 200, again.text
    assert again.json()["folder"] == "comparisons/cmp"
    assert again.json()["marker"] == "cmp-marker"


def test_rerun_of_accepts_a_run_and_refuses_a_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.evaluation_job import _cells_for_rerun
    from app.main import app

    eval_root, generated = _patch_roots(monkeypatch, tmp_path)
    run = generated / "evaluation_setups" / "runs" / "job"
    write_json(run / "request.json", {
        "kb_hash": "kb",
        "setup_digest": "ab" * 32,
        "cells": [{"signal_id": "dataset:tiny/rec-a", "step": "rules", "force": True}],
    })
    cells = _cells_for_rerun(str(run), kb_hash="kb", setup_digest="ab" * 32)
    assert cells and cells[0]["force"] is False
    comparison = eval_root / "comparisons" / "cmp"
    comparison.mkdir(parents=True)
    refused = TestClient(app).post("/api/evaluation/runs", json={"rerun_of": str(comparison), "tests": []})
    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"] == OUTSIDE


def test_absolute_out_dir_is_invalid_and_cli_judge_does_not_write_es2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app
    from ecgpipeline.cli_eval import cmd_evaluate_judge

    _eval_root, generated = _patch_roots(monkeypatch, tmp_path)
    run = generated / "evaluation_setups" / "runs" / "job"
    _es2(run, marker="es2")
    http = TestClient(app)
    for out in (str(tmp_path / "abs-out"), "../escape"):
        for path, body in (
            ("/api/evaluation/compare-kb", {"left": "l", "right": "r", "out_dir": out}),
            ("/api/evaluation/compare-arms", {"setup_ids": ["a", "b"], "out_dir": out}),
        ):
            response = http.post(path, json=body)
            assert response.status_code == 400, response.text
            assert response.json()["detail"] == INVALID
    with pytest.raises(OutsideFolderPath, match=OUTSIDE):
        cmd_evaluate_judge(argparse.Namespace(
            folder=str(run), tests=[], cost_limit="2", json=True,
        ))
    assert not (run / "judge").exists()


def test_call_time_patch_reaches_every_folder_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.evaluation_job import (
        comparison_output_dir,
        evaluation_test_payload,
        show_public_evaluation,
        start_job,
    )
    from app.evaluation_service import confine_evaluation_folder
    from app.reasoning_judge import list_judges, run_reasoning_judge, show_judge_table
    from ecgpipeline.cli_eval import (
        cmd_evaluate_judge,
        cmd_evaluate_judge_show,
        cmd_evaluate_rerun,
        cmd_evaluate_run,
        cmd_evaluate_show,
    )

    class Sentinel(RuntimeError):
        pass

    def boom(raw, scope, *, root=None):
        raise Sentinel(scope)

    scopes: list[str] = []

    def recording(raw, scope, *, root=None):
        scopes.append(scope)
        raise Sentinel(scope)

    monkeypatch.setattr("app.evaluation_service.confine_evaluation_folder", recording)
    with pytest.raises(Sentinel):
        show_public_evaluation("shared")
    assert "comparisons" in scopes

    monkeypatch.setattr("app.evaluation_service.confine_evaluation_folder", boom)
    callers = [
        lambda: show_public_evaluation("shared"),
        lambda: show_public_evaluation(str(tmp_path / "abs")),
        lambda: evaluation_test_payload("run", "dataset:tiny/rec-a"),
        lambda: list_judges("run"),
        lambda: show_judge_table("run"),
        lambda: run_reasoning_judge("run"),
        lambda: start_job([], setup_id=None, delineator=None, cost_limit_usd=None, splits=None, rerun_of="job"),
        lambda: cmd_evaluate_show(argparse.Namespace(folder="shared", json=True)),
        lambda: cmd_evaluate_judge_show(argparse.Namespace(folder="run", json=True)),
        lambda: cmd_evaluate_judge(argparse.Namespace(folder="run", tests=[], cost_limit="0", json=True)),
        lambda: cmd_evaluate_rerun(argparse.Namespace(folder="setup", test="dataset:tiny/a", cost_limit=None, json=True)),
        lambda: cmd_evaluate_run(argparse.Namespace(
            kb="kb", tests=[], delineator="", reasoning=False, cost_limit="",
            rerun_stopped="job", json=True, preclose="",
        )),
    ]
    for call in callers:
        with pytest.raises(Sentinel):
            call()

    seen: list[str] = []

    def overwrite(raw, scope, *, root=None):
        seen.append(scope)
        if scope == "judge":
            raise Sentinel("overwrite")
        return tmp_path / "comparisons" / str(raw), f"comparisons/{raw}"

    monkeypatch.setattr("app.evaluation_service.confine_evaluation_folder", overwrite)
    with pytest.raises(Sentinel, match="overwrite"):
        comparison_output_dir("name")
    assert seen == ["write", "judge"]
    with pytest.raises(TypeError):
        confine_evaluation_folder("x", "internal", root="not-a-path")  # type: ignore[arg-type]


def test_removed_helpers_and_raw_paths_are_gone() -> None:
    root = Path(__file__).resolve().parents[2]
    files = [
        root / "src/app/evaluation_job.py",
        root / "src/app/evaluation_service.py",
        root / "src/app/reasoning_judge.py",
        root / "src/ecgpipeline/cli_eval.py",
    ]
    blob = "\n".join(path.read_text(encoding="utf-8") for path in files)
    assert "_reject_unconfined_folder" not in blob
    assert "_resolve_folder" not in blob
    job = (root / "src/app/evaluation_job.py").read_text(encoding="utf-8")
    show = job[job.index("def _opened_comparison"): job.index("def _opened_setup")]
    assert "getcwd" not in show and "Path.cwd" not in show
    assert "Path(folder)" not in show and "Path(text)" not in show
    assert "direct = Path(folder)" not in job
    cli = (root / "src/ecgpipeline/cli_eval.py").read_text(encoding="utf-8")
    assert "root / text" not in cli


def test_p1_root_itself_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The scope root itself is invalid, including compare out_dir='.'."""
    from app.main import app

    eval_root, _generated = _patch_roots(monkeypatch, tmp_path)
    _es2(eval_root, marker="root-itself")
    comparisons = eval_root / "comparisons"
    _es2(comparisons, marker="comparisons-root")
    kept = (comparisons / "evaluation.json").read_bytes()
    _es2(eval_root / "left", marker="left")
    _es2(eval_root / "right", marker="right")
    http = TestClient(app)
    for name in (".", str(eval_root.resolve()), "comparisons/."):
        shown = http.get("/api/evaluation/runs/show", params={"folder": name})
        assert shown.status_code == 400, (name, shown.text)
        assert shown.json()["detail"] == INVALID, name
    written = http.post(
        "/api/evaluation/compare-kb",
        json={"left": "left", "right": "right", "out_dir": "."},
    )
    assert written.status_code == 400, written.text
    assert written.json()["detail"] == INVALID
    assert (comparisons / "evaluation.json").read_bytes() == kept


def test_p2_read_scope_excludes_the_rest_of_generated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """READ is the evaluation root plus evaluation_setups, not all of generated."""
    from app.main import app

    _eval_root, generated = _patch_roots(monkeypatch, tmp_path)
    session = generated / "case_sessions" / "zzsta429session"
    _es2(session, marker="session")
    http = TestClient(app)
    targets = (
        ("/api/evaluation/runs/show", {"folder": str(session)}),
        ("/api/evaluation/runs/test", {"folder": str(session), "signal_id": "dataset:tiny/rec-a"}),
        ("/api/evaluation/judge", {"folder": str(session)}),
    )
    for path, params in targets:
        response = http.get(path, params=params)
        assert response.status_code == 400, (path, response.text)
        assert response.json()["detail"] == OUTSIDE


def test_p3_cli_rerun_stays_inside_evaluation_setups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI rerun confines to evaluation_setups, not the evaluation data root."""
    from ecgpipeline.cli_eval import _show_es2, cmd_evaluate_rerun

    eval_root, _generated = _patch_roots(monkeypatch, tmp_path)
    planted = eval_root / "not-a-setup"
    write_json(planted / "setup.json", {"setup_digest": "ab" * 32, "kb_hash": "kb"})
    with pytest.raises(OutsideFolderPath, match=OUTSIDE):
        _show_es2(str(planted.resolve()))
    with pytest.raises(OutsideFolderPath, match=OUTSIDE):
        cmd_evaluate_rerun(argparse.Namespace(
            folder=str(planted.resolve()), test="dataset:tiny/rec-a", cost_limit=None, json=True,
        ))


def test_p5_call_time_patch_reaches_show_comparison_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Show's comparison branch must call the wrapper, not a private lookup."""
    from app.evaluation_job import show_public_evaluation

    scopes: list[str] = []

    def boom(raw, scope, *, root=None):
        scopes.append(scope)
        raise RuntimeError(scope)

    monkeypatch.setattr("app.evaluation_service.confine_evaluation_folder", boom)
    with pytest.raises(RuntimeError):
        show_public_evaluation("shared")
    assert "comparisons" in scopes


def test_p4_comparisons_prefix_strips_once_when_both_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    eval_root, _generated = _patch_roots(monkeypatch, tmp_path)
    _es2(eval_root / "comparisons" / "x", marker="flat")
    _es2(eval_root / "comparisons" / "comparisons" / "x", marker="nested")
    shown = TestClient(app).get(
        "/api/evaluation/runs/show",
        params={"folder": "comparisons/comparisons/x"},
    )
    assert shown.status_code == 200, shown.text
    assert shown.json()["marker"] == "nested"
    assert shown.json()["folder"] == "comparisons/comparisons/x"
