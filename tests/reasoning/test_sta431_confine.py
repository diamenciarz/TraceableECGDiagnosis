"""STA-431: reasoning, inspector, and graph ids are confined before resolve.

The spy fails the test if a refused path reaches stat, open, or resolve.
Windows UNC and rooted forms are refused on Linux, before a backslash fold
can turn them into a path that resolve would touch.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from tests.evaluation.test_sta429_confine import FilesystemSpy

TOKEN = "zzsta431token"


def _bad_inputs() -> list[str]:
    return [
        f"\\\\srv\\share\\{TOKEN}",
        f"//srv/share/{TOKEN}",
        f"\\{TOKEN}",
        f"jobs:C:/{TOKEN}",
        f"C:{TOKEN}",
        f"C:\\{TOKEN}",
        f"{TOKEN}.",
    ]


def _backslash_abs(path: Path) -> str:
    """Windows-rooted spelling of a POSIX path. A slash fold would make it absolute."""
    return "\\" + str(path).lstrip("/").replace("/", "\\")


def _patch_reasoning_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    return root


def test_reasoning_routes_refuse_unconfined_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutant: resolve the run id before the lexical check. The spy must stay empty."""
    from app.main import app

    root = _patch_reasoning_root(monkeypatch, tmp_path)
    spy = FilesystemSpy(monkeypatch, TOKEN)
    http = TestClient(app)
    routes = (
        "/api/reasoning/case",
        "/api/reasoning/report",
        "/api/reasoning/workers",
        "/api/reasoning/history",
        "/api/reasoning/turn-context",
        "/api/reasoning/memory",
        "/api/reasoning/coverage",
        "/api/reasoning/decision-changes",
    )
    inside = root / "kb" / "uploaded" / "tiny" / "rec-a" / "V10"
    inside.mkdir(parents=True)
    rooted_inside = _backslash_abs(inside)
    for route in routes:
        for folder in (*_bad_inputs(), rooted_inside):
            shown = http.get(route, params={"path": folder})
            assert shown.status_code == 400, (route, folder, shown.text)
            assert shown.json()["detail"] == "Path escapes reasoning runs root", (route, folder, shown.text)
    spy.assert_clean()


def test_previous_run_id_refuses_before_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live and case runners pass previous_run_id through _run_dir_for_id."""
    from app.reasoning_service import _seed_rerun_from_previous

    _patch_reasoning_root(monkeypatch, tmp_path)
    spy = FilesystemSpy(monkeypatch, TOKEN)
    for folder in _bad_inputs():
        with pytest.raises(HTTPException) as exc:
            _seed_rerun_from_previous(None, folder)
        assert exc.value.status_code == 400
        assert exc.value.detail == "Path escapes reasoning runs root"
    spy.assert_clean()


def test_inspector_refuses_unconfined_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutant: drop the inspector pre-check. A drive or UNC relative must not be resolved."""
    from app.inspector_service import resolve_run_dir

    root = _patch_reasoning_root(monkeypatch, tmp_path)
    (root / "kept").mkdir()
    spy = FilesystemSpy(monkeypatch, TOKEN)
    rooted_inside = "reasoning:" + _backslash_abs(root / "kept")
    samples = [
        f"reasoning:\\\\srv\\share\\{TOKEN}",
        f"reasoning://srv/share/{TOKEN}",
        f"reasoning:\\{TOKEN}",
        f"jobs:C:/{TOKEN}",
        f"reasoning:C:/{TOKEN}",
        f"reasoning:C:{TOKEN}",
        f"reasoning:C:\\{TOKEN}",
        f"reasoning:{TOKEN}.",
        rooted_inside,
    ]
    for run_id in samples:
        with pytest.raises(HTTPException) as exc:
            resolve_run_dir(run_id)
        assert exc.value.status_code == 400, run_id
        assert exc.value.detail == "invalid run id", run_id
    spy.assert_clean()


def test_validate_graph_path_refuses_unconfined_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutant: join a Windows rooted path onto the graph root before refusing it."""
    from app.graph_service import validate_graph_path

    root = tmp_path / "graphs"
    root.mkdir()
    kept = root / "a.graphml"
    kept.write_text("<graphml/>", encoding="utf-8")
    spy = FilesystemSpy(monkeypatch, TOKEN)
    samples = [
        f"\\\\srv\\share\\{TOKEN}.graphml",
        f"//srv/share/{TOKEN}.graphml",
        f"\\{TOKEN}.graphml",
        f"C:/{TOKEN}.graphml",
        f"C:{TOKEN}",
        f"C:\\{TOKEN}",
        f"{TOKEN}./a.graphml",
    ]
    for relative in samples:
        with pytest.raises(HTTPException) as exc:
            validate_graph_path(relative, root)
        assert exc.value.status_code == 400, relative
    assert validate_graph_path("a.graphml", root) == kept.resolve()
    spy.assert_clean()


def test_rooted_backslash_inside_the_root_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rooted \\x that a slash fold would place inside the root is still invalid."""
    from app.inspector_service import resolve_run_dir
    from app.reasoning_service import _run_dir_for_id

    root = _patch_reasoning_root(monkeypatch, tmp_path)
    folder = root / "kb" / "uploaded" / "tiny" / "rec-a" / "V10"
    folder.mkdir(parents=True)
    (root / "kept").mkdir()
    with pytest.raises(HTTPException) as exc:
        _run_dir_for_id(_backslash_abs(folder))
    assert exc.value.status_code == 400
    with pytest.raises(HTTPException) as exc:
        resolve_run_dir("reasoning:" + _backslash_abs(root / "kept"))
    assert exc.value.status_code == 400
    assert exc.value.detail == "invalid run id"


def test_exact_root_still_opens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reasoning root itself stays open. Dropping allow_exact_root refuses it."""
    from app.inspector_service import resolve_run_dir
    from app.reasoning_service import _run_dir_for_id

    root = _patch_reasoning_root(monkeypatch, tmp_path)
    assert _run_dir_for_id(str(root)) == root.resolve()
    _source, _relative, folder = resolve_run_dir("reasoning:.")
    assert folder == root.resolve()


def test_valid_reasoning_run_id_still_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import app
    from app.reasoning_service import _run_dir_for_id

    root = _patch_reasoning_root(monkeypatch, tmp_path)
    folder = root / "kb" / "uploaded" / "tiny" / "rec-a" / "V10"
    folder.mkdir(parents=True)
    loaded = _run_dir_for_id(str(folder))
    assert loaded == folder.resolve()
    relative = _run_dir_for_id("kb/uploaded/tiny/rec-a")
    assert relative == folder.resolve()
    assert _run_dir_for_id("kb\\uploaded\\tiny\\rec-a") == folder.resolve()
    shown = TestClient(app).get("/api/reasoning/case", params={"path": "kb/uploaded/tiny/rec-a"})
    assert shown.status_code == 200, shown.text
    assert shown.json()["signal_id"] == ""
    folded = TestClient(app).get("/api/reasoning/case", params={"path": "kb\\uploaded\\tiny\\rec-a"})
    assert folded.status_code == 200, folded.text
