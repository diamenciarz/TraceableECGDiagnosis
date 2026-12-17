"""STA-382: exact-key ah1 reads are gone; fixture E loads under the Run 12 key."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from ecgpipeline.paths import REPO_ROOT
_REMOVED = re.compile(
    r"ah1:|read_current_or_legacy|legacy_agent_prompt_version|"
    r"with_legacy_prompt_version|agent_content_hash|agent_hash"
)
# Judge still uses the version name v1. These are the only src/app hits.
_JUDGE_V1_FILES = {
    "src/app/cache_resolve.py",
    "src/app/evaluation_job.py",
}
# Pinned on master before this PR. es2 stage keys do not read the app v1 token.
_ES2_CK2_DELINEATION = (
    "ck2:4819fac5911512aaef1d99de3fa0f88f8d37eabaed1fdea0c511593a3c8e0ebc"
)


def _forbid_model(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"n": 0}

    def boom(*_args: object, **_kwargs: object) -> None:
        calls["n"] += 1
        raise AssertionError("model should not be called")

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", boom)
    monkeypatch.setattr("app.mapping_service.run_patient_mapping", boom)
    return calls


def test_removed_readers_are_gone_from_src_and_scripts() -> None:
    hits: list[str] = []
    for folder in ("src", "scripts"):
        base = REPO_ROOT / folder
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".json", ".md"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                if _REMOVED.search(line):
                    hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert hits == [], "\n".join(hits)
    assert not (REPO_ROOT / "src/ecgpipeline/agent_hash.py").exists()
    assignment = (REPO_ROOT / "src/app/patient_assignment_cache.py").read_text(encoding="utf-8")
    reasoning = (REPO_ROOT / "src/app/reasoning_cache.py").read_text(encoding="utf-8")
    assert "def _load_legacy_assignment" in assignment
    assert "allow_legacy" in assignment
    # STA-423 D6: the run-key layout readers and the newest-pickle scan are gone.
    assert "def _load_content_hash_entry" not in reasoning
    assert "def _legacy_disk_path" not in reasoning
    assert "def _load_disk" not in reasoning
    assert "legacy_key" not in reasoning


def test_lowercase_v1_in_src_app_is_judge_only() -> None:
    hits: list[str] = []
    for path in (REPO_ROOT / "src/app").rglob("*.py"):
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if '"v1"' not in line:
                continue
            hits.append(f"{rel}:{lineno}: {line.strip()}")
            assert rel in _JUDGE_V1_FILES, rel
            assert "patient_values" not in line
    assert hits, "judge v1 should still be a current version name"
    agents = (REPO_ROOT / "src/app/evaluation_agents.py").read_text(encoding="utf-8")
    assert 'item in {"V2", "V3"}' in agents
    assert 'item in {"V9", "V10"}' in agents
    assert "patient_values" not in "".join(
        line for line in agents.splitlines() if '"v1"' in line
    )


def test_patient_values_ck1_prompt_version_is_registry_v2() -> None:
    """The paid ck1 key takes prompt_version from the registry default, now V2."""
    from app.cache_keys import (
        agent_prompt_version,
        build_patient_values_inputs,
        patient_values_key_hash,
    )
    from app.cache_resolve import patient_values_prompt_version
    from app.evaluation_agents import default_version, list_agents, set_agent_versions_path
    from app.patient_assignment import PATIENT_VALUES_VERSION, patient_values_version
    from ecgpipeline.content_hash import key_filename

    set_agent_versions_path(None)
    assert default_version("patient_values") == "V3"
    assert patient_values_version() == "V3"
    assert PATIENT_VALUES_VERSION == "V3"
    assert patient_values_prompt_version() == "V3"
    assert agent_prompt_version("patient_values", patient_values_version()) == "V3"
    inputs = build_patient_values_inputs(
        signal_content="sh1:" + "ab" * 32,
        documents=[{"name": "note", "text": "age: 58"}],
        nodes=[{"node_name": "age", "subject_key": "age"}],
        model_id="openai/gpt-6-luna",
        prompt_version=patient_values_prompt_version(),
    )
    assert inputs["prompt_version"] == "V3"
    key = patient_values_key_hash(inputs)
    assert key.startswith("ck1:")
    assert ":" not in key_filename(key, ".json")
    assert patient_values_key_hash({**inputs, "prompt_version": "V1"}) != key
    versions = [row["version"] for row in list_agents()["agents"]["patient_values"]["versions"]]
    assert versions == ["V2", "V3"]
    marked = {
        row["version"]: row["default"]
        for row in list_agents()["agents"]["patient_values"]["versions"]
    }
    assert marked["V3"] is True
    assert marked["V2"] is False
    judge = [row["version"] for row in list_agents()["agents"]["judge"]["versions"]]
    assert "v1" in judge
    registry = json.loads((REPO_ROOT / "agent_versions.json").read_text(encoding="utf-8"))
    assert set(registry["patient_values"]) == {"V3", "V2", "V1"}
    assert registry["patient_values_default"] == "V3"
    assert "v1" not in registry["patient_values"]


def test_es2_ck2_delineation_key_is_unchanged() -> None:
    from evaluation.setup import ENGINE_REVISIONS, delineation_dependencies, stage_key

    key = stage_key(
        delineation_dependencies(
            waveform_digest="sh1:" + "ab" * 32,
            fs=500,
            lead_order=["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
            units="mV",
            window_policy="full",
            strategy="OpenEcg",
            package_version="0.11.0",
            adapter_revision=ENGINE_REVISIONS["delineation_adapter"],
            model_checksum="c" * 64,
        )
    )
    assert key.startswith("ck2:")
    assert ":" not in key.split(":", 1)[1]
    assert key == _ES2_CK2_DELINEATION

def test_fixture_e_rekeyed_entry_loads_with_zero_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ecgpipeline.atomic_io import write_pickle_atomic, write_text_atomic
    from ecgpipeline.content_hash import key_disk_path, key_filename
    from ecgpipeline.demo_fixture import EXPECTED_KB_HASH, load_demo_fixture
    from ecgpipeline.llm_settings import save_llm_settings
    from ecgpipeline.make_sex_enum_kb import make_sex_enum_kb
    from app.cache_keys import patient_values_key_hash, reasoning_key_hash
    from app.config import settings
    from app.patient_assignment import get_cached_patient_assignments, get_patient_records
    from app.patient_assignment_cache import CACHE_DIR as ASSIGNMENT_DIR
    from app.patient_assignment_cache import load_assignment_cache
    from app.reasoning_cache import (
        CACHE_DIR as REASONING_DIR,
        REASONING_CACHE_VERSION,
        _content_key,
        _entry_for_content_key,
        _reasoning_inputs,
        clear_reasoning_cache,
        get_reasoning_cache,
    )

    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    calls = _forbid_model(monkeypatch)
    assert "API_KEY" not in os.environ
    from app.evaluation_agents import set_agent_versions_path

    set_agent_versions_path(None)

    graph_root = tmp_path / "graphs"
    run_dir = graph_root / "run_20261028_175641_sex_enum"
    _output, kb_hash = make_sex_enum_kb(
        output_dir=run_dir,
        check_git=False,
    )
    assert kb_hash == EXPECTED_KB_HASH
    graph_path = "run_20261028_175641_sex_enum/Graph.graphml"

    uploaded = tmp_path / "uploaded"
    generated = tmp_path / "generated"
    load_demo_fixture(
        active_kb_hash=EXPECTED_KB_HASH,
        uploaded_root=uploaded,
        generated_root=generated,
        repo_root=REPO_ROOT,
    )
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "signals")
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    monkeypatch.setattr("ecgpipeline.llm_settings.PREFERENCES_PATH", tmp_path / "prefs.json")
    assignment_dir = generated / "patient_assignment_cache"
    monkeypatch.setattr("app.patient_assignment_cache.CACHE_DIR", assignment_dir)

    committed = list((REPO_ROOT / "data/demo/E/generated/patient_assignment_cache").glob("ck1_*.json"))
    assert len(committed) == 1
    committed_payload = json.loads(committed[0].read_text(encoding="utf-8"))
    # The old values were fallbacks written when the fixture was assembled.
    # That context and model differed from Run 12.
    assert committed_payload["inputs"]["model_id"] == "openai/gpt-6-luna"
    assert committed_payload["inputs"]["prompt_version"] == "V2"
    assert committed_payload["inputs"]["context_hash"] == "ch1:1a68d246a7df6f7d"
    committed_key = patient_values_key_hash(committed_payload["inputs"])
    assert committed[0].name == key_filename(committed_key, ".json")
    assert ":" not in committed[0].name
    assert len(committed_payload["assignments"]) == 52

    signal_id = "uploaded:Demo_patient_E/ecg_2026-11-02_1144"
    patient_id = "Demo_patient_E"
    from app.cache_resolve import patient_values_prompt_version

    assert patient_values_prompt_version() == "V3"
    prefs = tmp_path / "prefs.json"
    assert load_assignment_cache(graph_path, patient_id, signal_id) is None
    loaded_v2 = load_assignment_cache(
        graph_path,
        patient_id,
        signal_id,
        inputs=committed_payload["inputs"],
    )
    assert loaded_v2 is not None
    assert len(loaded_v2["assignments"]) == 52
    save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-6-luna",
            "models": {"patient_assignment": "openai/gpt-6-luna"},
        },
        path=prefs,
    )
    loaded = loaded_v2
    assert load_assignment_cache(graph_path, patient_id, signal_id) is None
    assert loaded["records"]["labs"][0]["metric"] == "HbA1c"
    assert loaded["records"]["labs"][0]["value"] == 61
    records = get_patient_records(
        graph_root, tmp_path / "signals", uploaded, patient_id, signal_id, graph_path
    )
    assert records == {"records": None, "flagged": []}
    cached_rows = get_cached_patient_assignments(
        graph_root, tmp_path / "signals", uploaded, graph_path, patient_id, signal_id
    )["assignments"]
    assert not cached_rows

    save_llm_settings({}, path=prefs)
    assert load_assignment_cache(graph_path, patient_id, signal_id) is None
    save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-6-other",
            "models": {"patient_assignment": "openai/gpt-6-other"},
        },
        path=prefs,
    )
    assert load_assignment_cache(graph_path, patient_id, signal_id) is None
    assert calls["n"] == 0

    current_inputs = dict(loaded["inputs"])
    ah1_inputs = dict(current_inputs)
    ah1_inputs["prompt_version"] = "V1:ah1:0123456789abcdef"
    ah1_key = patient_values_key_hash(ah1_inputs)
    assert ah1_key != patient_values_key_hash(current_inputs)
    for path in assignment_dir.glob("ck1_*.json"):
        path.unlink()
    ah1_body = dict(loaded)
    ah1_body["inputs"] = ah1_inputs
    ah1_path = key_disk_path(assignment_dir, ah1_key, ".json")
    assert ":" not in ah1_path.name
    write_text_atomic(ah1_path, json.dumps(ah1_body))
    assert load_assignment_cache(graph_path, patient_id, signal_id) is None
    assert load_assignment_cache(graph_path, patient_id, signal_id, allow_legacy=True) is None
    missed = get_patient_records(
        graph_root, tmp_path / "signals", uploaded, patient_id, signal_id, graph_path
    )
    assert missed == {"records": None, "flagged": []}
    assert calls["n"] == 0

    reasoning_dir = tmp_path / "reasoning"
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", reasoning_dir)
    clear_reasoning_cache()
    reasoning_inputs = _reasoning_inputs(signal_id, graph_path, agent_version="V10", strategy="OpenEcg")
    current_reasoning = _content_key(signal_id, graph_path, agent_version="V10", strategy="OpenEcg")
    # An entry saved before an edit to the rules key (an exempt field) is still served.
    ah1_reasoning = dict(reasoning_inputs)
    ah1_reasoning["rules_key"] = "ck1:edited-rules-key"
    ah1_reasoning_key = reasoning_key_hash(ah1_reasoning)
    assert ah1_reasoning_key != current_reasoning
    pickle_path = key_disk_path(reasoning_dir, ah1_reasoning_key, ".pkl")
    assert ":" not in pickle_path.name
    write_pickle_atomic(
        pickle_path,
        {
            "cache_version": REASONING_CACHE_VERSION,
            "agent_version": "V10",
            "signal_id": signal_id,
            "graph_path": graph_path,
            "inputs": ah1_reasoning,
            "diagnoses": {
                "STEMI": {
                    "active_r_peaks": [],
                    "motivations": [],
                    "action": "keep",
                    "recording_active": True,
                }
            },
            "log": {"events": [{"kind": "note"}]},
            "order": ["STEMI"],
            "legacy": False,
        },
    )
    assert _entry_for_content_key(signal_id, current_reasoning) is None
    served = get_reasoning_cache(signal_id, graph_path, 0.0, None, "OpenEcg", "V10")
    assert "STEMI" in served.diagnoses
    clear_reasoning_cache()
    stranger = get_reasoning_cache("uploaded:sta382/nobody", graph_path, 0.0, None, "OpenEcg", "V10")
    assert "STEMI" not in stranger.diagnoses
    assert calls["n"] == 0
    assert "API_KEY" not in os.environ
    del ASSIGNMENT_DIR, REASONING_DIR


def test_fixture_e_context_hash_matches_run_12_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loaded context document is Run 12's text, and its hash is the stored one."""
    from app.cache_resolve import patient_documents_for
    from app.config import settings
    from ecgpipeline.content_hash import context_content_hash
    from ecgpipeline.demo_fixture import EXPECTED_KB_HASH, load_demo_fixture
    from ecgpipeline.make_sex_enum_kb import make_sex_enum_kb

    monkeypatch.delenv("API_KEY", raising=False)
    graph_root = tmp_path / "graphs"
    _output, kb_hash = make_sex_enum_kb(
        output_dir=graph_root / "run_20261028_175641_sex_enum",
        check_git=False,
    )
    assert kb_hash == EXPECTED_KB_HASH
    uploaded = tmp_path / "uploaded"
    generated = tmp_path / "generated"
    load_demo_fixture(
        active_kb_hash=EXPECTED_KB_HASH,
        uploaded_root=uploaded,
        generated_root=generated,
        repo_root=REPO_ROOT,
    )
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "signals")
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)

    docs = patient_documents_for(
        "uploaded:Demo_patient_E/ecg_2026-11-02_1144",
        tmp_path / "signals",
        uploaded,
    )
    context = next(doc for doc in docs if doc.get("name") == "context")
    snapshot = json.loads(
        (
            REPO_ROOT / "data/demo/E/generated/mapping_reviews/Demo_patient_E/snapshot.json"
        ).read_text(encoding="utf-8")
    )
    recorded = snapshot["documents"][6]
    assert recorded["text"] == "age: 54\nsex: F\n"
    assert context["text"] == recorded["text"]
    committed = json.loads(
        next(
            (REPO_ROOT / "data/demo/E/generated/patient_assignment_cache").glob("ck1_*.json")
        ).read_text(encoding="utf-8")
    )
    assert context_content_hash(docs) == committed["inputs"]["context_hash"]
    del generated
