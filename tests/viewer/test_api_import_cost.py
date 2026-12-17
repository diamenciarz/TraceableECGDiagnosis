"""API modules must not pull neurokit2 / openai at import time."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _import_modules(statement: str, forbidden: list[str]) -> None:
    env = os.environ.copy()
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    forbidden_literal = repr(forbidden)
    script = f"""
import sys
{statement}
bad = [name for name in {forbidden_literal} if name in sys.modules]
if bad:
    raise SystemExit("imported " + ",".join(bad))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_config_import_skips_neurokit_and_openai():
    _import_modules("import app.config", ["neurokit2", "openai"])


def test_extractor_service_import_skips_langchain_openai():
    _import_modules("import app.extractor_service", ["langchain_openai", "openai", "docx", "tqdm"])


def test_builder_service_import_skips_langchain_agents_and_openai():
    _import_modules("import app.builder_service", ["langchain.agents", "openai", "langchain_openai"])


def test_signal_service_import_skips_heavy_signal_stack():
    _import_modules(
        "import app.signal_service",
        ["pandas", "wfdb", "matplotlib", "neurokit2", "sklearn"],
    )


def test_app_main_import_skips_neurokit_and_openai():
    _import_modules(
        "import app.main",
        [
            "neurokit2",
            "openai",
            "langchain_openai",
            "pandas",
            "wfdb",
            "matplotlib",
            "sklearn",
            "docx",
            "numpy",
        ],
    )


def test_default_delineator_skips_neurokit2_and_sklearn():
    _import_modules(
        "from symptom_detection.delineation_runtime import resolve_delineator; resolve_delineator(None)",
        ["neurokit2", "sklearn", "pandas", "matplotlib"],
    )
