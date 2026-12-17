"""STA-277: forbidden leftovers must not return."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "src" / "evaluation"
APP = REPO / "src" / "app"

FORBIDDEN_EVAL_HELPERS = ("def cache_path", "def save_eval_cache", "def load_eval_cache")


def test_eval_scripts_have_no_private_delineation_cache_helpers() -> None:
    hits: list[str] = []
    for path in EVAL.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for needle in FORBIDDEN_EVAL_HELPERS:
            if needle in text:
                hits.append(f"{path.relative_to(REPO)}: {needle}")
    assert hits == []
    shared = (EVAL / "delineation_cache.py").read_text(encoding="utf-8")
    assert "def load_cached" in shared
    assert "def save_cached" in shared
    for name in ("staff_eval.py", "ludb_eval.py", "ptbxl_eval.py"):
        text = (EVAL / name).read_text(encoding="utf-8")
        assert "from evaluation.delineation_cache import load_cached, save_cached" in text


def test_no_mtime_freshness_checks_left() -> None:
    generations = (REPO / "src" / "symptom_detection" / "cache_input_versions.py").read_text(
        encoding="utf-8"
    )
    assert "_KB_GENERATIONS" not in generations

    stamp = (APP / "routes" / "graphs.py").read_text(encoding="utf-8")
    start = stamp.find("def get_graph_stamp")
    assert start != -1
    chunk = stamp[start : start + 600]
    assert "graph_mtime" not in chunk
    assert "kb_hash" in chunk

    token = (APP / "context_tabs_cache.py").read_text(encoding="utf-8")
    fn = token.find("def graph_version_token")
    assert fn != -1
    body = token[fn : token.find("\ndef ", fn + 1)]
    assert "st_mtime" not in body
    assert "mtime_ns" not in body

    usable = (APP / "reasoning_cache.py").read_text(encoding="utf-8")
    fn = usable.find("def is_usable")
    body = usable[fn : usable.find("\ndef ", fn + 1)]
    assert "entry.graph_mtime" not in body
    assert "float(graph_mtime)" not in body or "del graph_mtime" in body
