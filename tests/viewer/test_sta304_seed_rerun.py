"""STA-304: reasoning seed/rerun stop importing app; missing injection raises.

No model runs and no LLM calls. No patient or report text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"


def test_missing_seed_injection_raises(monkeypatch) -> None:
    import reasoning.seed as seed_mod

    monkeypatch.setattr(seed_mod, "_SETTINGS", None)
    with pytest.raises(TypeError, match="settings resolver is required"):
        seed_mod._settings()

    monkeypatch.setattr(seed_mod, "_VALIDATE_GRAPH_PATH", None)
    with pytest.raises(TypeError, match="validate_graph_path resolver is required"):
        seed_mod._bound_validate_graph_path()

    monkeypatch.setattr(seed_mod, "_CACHED_PATIENT_QUOTE_LOOKUP", None)
    with pytest.raises(TypeError, match="cached_patient_quote_lookup resolver is required"):
        seed_mod._bound_cached_patient_quote_lookup()


def test_seed_and_rerun_do_not_import_app() -> None:
    import ast

    offenders: list[str] = []
    for rel in ("reasoning/seed.py", "reasoning/rerun.py"):
        tree = ast.parse((SRC_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top == "app":
                        offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top == "app":
                    offenders.append(f"{rel}:{node.lineno}: from {node.module}")
    assert offenders == []
    assert not (SRC_ROOT / "app" / "rule_index_shift.py").exists()
    assert (SRC_ROOT / "symptom_detection" / "rule_index_shift.py").is_file()
