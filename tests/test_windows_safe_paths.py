"""Every committed path must check out on Windows, and cache keys must map to Windows-safe file names."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from ecgpipeline.content_hash import key_disk_path, key_filename

_REPO = Path(__file__).resolve().parents[1]
_ILLEGAL = re.compile(r'[<>:"|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _bad_component(part: str) -> bool:
    if _ILLEGAL.search(part) or part.endswith((".", " ")):
        return True
    return part.split(".")[0].upper() in _RESERVED


def test_committed_paths_are_windows_safe() -> None:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=_REPO, capture_output=True, check=True
        ).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    bad = [p for p in out.split("\0") if p and any(_bad_component(c) for c in p.split("/"))]
    assert bad == [], f"Windows-illegal committed paths: {bad}"


def test_key_filename_has_no_colon() -> None:
    assert key_filename("ck1:8db03ec259bd844b", ".json") == "ck1_8db03ec259bd844b.json"


def test_key_disk_path_prefers_safe_name(tmp_path: Path) -> None:
    assert key_disk_path(tmp_path, "ck1:abc", ".pkl") == tmp_path / "ck1_abc.pkl"
    (tmp_path / "ck1_abc.pkl").write_bytes(b"x")
    assert key_disk_path(tmp_path, "ck1:abc", ".pkl").name == "ck1_abc.pkl"


def _assert_windows_safe(path: Path) -> None:
    assert not _bad_component(path.name), path.name
    assert not _bad_component(path.name + ".tmp"), path.name


def test_every_key_cache_writer_uses_windows_safe_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import diagnosis_match_cache, reasoning_cache
    from symptom_detection import delineation_cache
    from symptom_detection import rule_cache

    _assert_windows_safe(delineation_cache.disk_path_for_key("ck1:abc", cache_dir=tmp_path))
    _assert_windows_safe(reasoning_cache.disk_path("", "", key="ck1:abc"))
    _assert_windows_safe(rule_cache.disk_path("", "", key="ck1:abc"))
    monkeypatch.setattr(diagnosis_match_cache, "_hashes_for_pair", lambda a, b: ("kb1:a", "kb1:b"))
    _assert_windows_safe(diagnosis_match_cache.disk_path("a", "b"))
    from ecgpipeline.portable_paths import path_component, record_identity

    component = path_component("CON", record_identity("synthetic", "a:b"))
    _assert_windows_safe(tmp_path / component)


_KEYED_NAME = re.compile(r'/\s*f"\{([^}]*)\}\.(?:pkl|json|jsonl|npz|npy|tmp)"')
_SAFE_WRAPPERS = ("safe_component(", "_safe(", "safe_ident(", "_slug(", "safe_cache_component(", "key_filename(")


def test_no_raw_cache_key_used_as_a_file_name() -> None:
    """A path built as ``dir / f"{key}.ext"`` from a ck1:/kb1: hash breaks on Windows; use key_disk_path."""
    offenders = []
    for py in (_REPO / "src").rglob("*.py"):
        for lineno, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            for expr in _KEYED_NAME.findall(line):
                if re.search(r"key|digest|hash", expr, re.I) and not expr.startswith(_SAFE_WRAPPERS):
                    offenders.append(f"{py.relative_to(_REPO)}:{lineno}: {line.strip()}")
    assert offenders == [], "\n".join(offenders)
    print("WINPATH ok")
