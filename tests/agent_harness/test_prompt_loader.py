"""STA-281: loaded prompts and skills match the master snapshot byte for byte."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from agent_harness.prompt_loader import load_prompt, load_skills
from graph_building.runner import _load_agent_module
from reasoning.context_tabs import (
    CONTEXT_TABS_KIND,
    CONTEXT_TABS_KIND_PATIENT,
    CONTEXT_TABS_KIND_SIGNAL,
)
from reasoning.signal_check import SIGNAL_CHECK_KIND
from reasoning.turn_loop import load_package_config, package_dir
from reasoning.workers import TREE_KIND

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / "goldens" / "master_prompts.json"
BUILDER_ROOT = ROOT / "data" / "graph_building" / "agents"
BUILDER_VERSIONS = ("V2", "V3", "V4", "V5", "V7")
REASONING_VERSIONS = ("V8", "V9", "V10")
WORKER_KINDS = (
    TREE_KIND,
    SIGNAL_CHECK_KIND,
    CONTEXT_TABS_KIND,
    CONTEXT_TABS_KIND_PATIENT,
    CONTEXT_TABS_KIND_SIGNAL,
)


def _golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _builder_module(version: str):
    return _load_agent_module(version, BUILDER_ROOT / version)


def test_builder_prompts_and_skills_match_master_snapshot() -> None:
    golden = _golden()["builder"]
    for version in BUILDER_VERSIONS:
        path = BUILDER_ROOT / version
        module = _builder_module(version)
        expected = golden[version]
        for name, body in expected["prompts"].items():
            assert load_prompt(path, name) == body
            assert module._load_prompt(path, name) == body
        names = expected["skills"]["prefix_names"]
        assert load_skills(path, names) == expected["skills"]["prefix_blob"]
        assert module._load_skills(path, names) == expected["skills"]["prefix_blob"]
        for skill_name, body in expected["skills"]["each"].items():
            assert load_skills(path, [skill_name]) == body
            assert module._load_skills(path, [skill_name]) == body


def test_reasoning_prompts_and_skills_match_master_snapshot() -> None:
    golden = _golden()["reasoning"]
    for version in REASONING_VERSIONS:
        path = package_dir(version)
        expected = golden[version]
        config = load_package_config(version)
        assert list(config.get("prefix_skills") or []) == expected["skills"]["prefix_names"]
        for name, body in expected["prompts"].items():
            assert load_prompt(path, name) == body
        names = expected["skills"]["prefix_names"]
        assert load_skills(path, names) == expected["skills"]["prefix_blob"]
        for skill_name, body in expected["skills"]["each"].items():
            assert load_skills(path, [skill_name]) == body


def test_reasoning_worker_system_prompts_match_master_snapshot() -> None:
    golden = _golden()["reasoning_worker_prompts"]
    for version in REASONING_VERSIONS:
        expected = golden[version]
        for kind in WORKER_KINDS:
            assert kind.system_prompt_text(version) == expected[kind.name]


def test_missing_prompt_and_skill_are_empty(tmp_path: Path) -> None:
    assert load_prompt(tmp_path, "missing") == ""
    assert load_skills(tmp_path, ["missing"]) == ""


def test_builder_prefix_names_still_come_from_each_package() -> None:
    """Call-site skill lists are unchanged; only the loader moved."""
    golden = _golden()["builder"]
    for version in BUILDER_VERSIONS:
        path = BUILDER_ROOT / version
        module = _builder_module(version)
        if hasattr(module, "PREFIX_SKILLS"):
            names = list(module.PREFIX_SKILLS)
        else:
            config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8")) or {}
            names = list(module.prefix_skill_names(config))
        assert names == golden[version]["skills"]["prefix_names"]
