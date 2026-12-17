from symptom_detection.delineation_cache import SignalDelineationCache, clear_cache, save_cache
from app.reasoning_cache import (
    DiagnosisReasoning,
    RuleReasoning,
    _entry_from_payload,
    clear_reasoning_cache,
    delete_reasoning_files,
    disk_path,
    get_reasoning_cache,
    save_reasoning_cache,
)
from reasoning.overlay import overlay_ranking
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord


def test_reasoning_disk_path_and_gap_fill(tmp_path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "reasoning")
    clear_cache()
    clear_reasoning_cache()
    signal_id = "builtin:ptb_xl/00001_hr"
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    delin.add_beats(
        [
            HeartbeatRecord(0, BeatBoundary(0, 400), {"II": {"R_peaks": 100}}),
            HeartbeatRecord(1, BeatBoundary(400, 800), {"II": {"R_peaks": 500}}),
        ],
        0,
        800,
    )
    save_cache(signal_id, "NeurokitDwt", delin)
    entry = get_reasoning_cache(signal_id, "run_x/Graph.graphml", 3.0, delin, "NeurokitDwt", "V10")
    assert entry.uncovered([100, 500]) == [100, 500]
    entry.covered_r_peaks = [100]
    entry.diagnoses["STEMI"] = DiagnosisReasoning(
        active_r_peaks=[100],
        motivations=[
            {
                "text": "The values of {ST_deviation_J_point_lead_V3} are too low for a {43} year old patient.",
                "citations": [
                    {"kind": "symptom", "id": "ST_deviation_J_point_lead_V3"},
                    {"kind": "patient", "field": "age", "value": "43"},
                ],
                "r_peaks": [100],
            }
        ],
    )
    from symptom_detection.cache_input_versions import kb_dir
    run_key = kb_dir("run_x/Graph.graphml")
    save_reasoning_cache(signal_id, run_key, entry)
    files = list((tmp_path / "reasoning").glob("*.pkl"))
    assert files
    path = files[0]
    assert path.is_file()

    clear_reasoning_cache()
    loaded = get_reasoning_cache(signal_id, "run_x/Graph.graphml", 3.0, delin, "NeurokitDwt", "V10")
    assert loaded.covered_r_peaks == [100]
    assert loaded.uncovered([100, 500]) == [500]
    overlay = overlay_ranking(
        [{"name": "STEMI", "active": True, "rank": 0, "concurrent_support": 1, "index_fraction": 1}],
        loaded,
        [100, 500],
    )
    assert overlay[0]["modified"] is True
    assert overlay[0]["active_r_peaks"] == [100]
    assert delete_reasoning_files(signal_id) == 1
    assert not path.exists()


def test_reasoning_cache_dir_is_under_generated(monkeypatch):
    # Undo the autouse tmp redirect so the module default is what gets checked.
    monkeypatch.undo()
    from app.reasoning_cache import CACHE_DIR
    from ecgpipeline.paths import DATA_ROOT

    # GENERATED_ROOT is a temp dir in every test (conftest), so compare with the default location.
    assert CACHE_DIR == DATA_ROOT / "generated" / "reasoning_cache"


def test_reasoning_log_reloads_after_memory_clear(tmp_path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection.cache_input_versions import kb_dir

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "reasoning")
    clear_cache()
    clear_reasoning_cache()
    signal_id = "builtin:ptb_xl/00001_hr"
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    delin.add_beats(
        [HeartbeatRecord(0, BeatBoundary(0, 400), {"II": {"R_peaks": 100}})],
        0,
        400,
    )
    save_cache(signal_id, "NeurokitDwt", delin)
    entry = get_reasoning_cache(signal_id, "run_x/Graph.graphml", 3.0, delin, "NeurokitDwt", "V10")
    entry.log = {
        "status": "committed",
        "events": [
            {"at": "t0", "kind": "thought", "content": {"text": "review STE", "duration_s": 1.2}},
            {"at": "t1", "kind": "tool", "content": {"name": "list_diagnoses", "args": {}}},
        ],
        "diagnoses": [{"name": "STEMI", "change": "unchanged"}],
    }
    entry.applied = "reasoning"
    run_key = kb_dir("run_x/Graph.graphml")
    save_reasoning_cache(signal_id, run_key, entry)
    saved_files = list((tmp_path / "reasoning").glob("*.pkl"))
    assert saved_files
    saved = saved_files[0]
    assert "reasoning" in saved.parts
    assert saved.with_suffix(".json").is_file()

    clear_reasoning_cache()
    loaded = get_reasoning_cache(signal_id, "run_x/Graph.graphml", 99.0, delin, "NeurokitDwt", "V10")
    assert loaded.log["status"] == "committed"
    assert loaded.log["events"][0]["kind"] == "thought"
    assert loaded.applied == "reasoning"


def test_old_reasoning_pickle_without_version_is_a_miss(tmp_path, monkeypatch):
    import pickle

    from app import reasoning_cache as reason_mod
    from symptom_detection.cache_input_versions import kb_dir

    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "reasoning")
    clear_reasoning_cache()
    signal_id = "builtin:ptb_xl/00001_hr"
    run_key = kb_dir("run_x/Graph.graphml")
    path = disk_path(signal_id, run_key)
    path.parent.mkdir(parents=True)
    with path.open("wb") as handle:
        pickle.dump(
            {
                "order": ["STEMI"],
                "log": {"status": "committed", "report": [{"type": "text", "markdown": "old"}]},
                "referenced_r_peaks": [100],
            },
            handle,
        )
    path.with_suffix(".json").write_text('{"status": "committed"}\n', encoding="utf-8")
    loaded = get_reasoning_cache(
        signal_id,
        "run_x/Graph.graphml",
        3.0,
        SignalDelineationCache(source_mtime=1.0, n_samples=5000),
        "NeurokitDwt",
        "V10",
    )
    assert loaded.order == []
    assert loaded.sessions == []
    assert not loaded.log


def test_old_pickle_without_rules_loads():
    entry = _entry_from_payload(
        {
            "order": ["STEMI"],
            "diagnoses": {"STEMI": {"active_r_peaks": [100], "motivations": [{"text": "v1"}]}},
            "covered_r_peaks": [100],
            "log": {"status": "committed"},
        }
    )
    assert entry.rules == {}
    assert entry.diagnoses["STEMI"].active_r_peaks == [100]
    assert entry.diagnoses["STEMI"].action == ""
    assert "report" not in entry.log or not entry.log.get("report")


def test_save_load_rules_and_log_report(tmp_path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection.cache_input_versions import kb_dir

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "reasoning")
    clear_cache()
    clear_reasoning_cache()
    signal_id = "builtin:ptb_xl/00001_hr"
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    delin.add_beats(
        [HeartbeatRecord(0, BeatBoundary(0, 400), {"II": {"R_peaks": 100}})],
        0,
        400,
    )
    save_cache(signal_id, "NeurokitDwt", delin)
    entry = get_reasoning_cache(signal_id, "run_x/Graph.graphml", 3.0, delin, "NeurokitDwt", "V10")
    entry.rules["stemi_rule"] = RuleReasoning(
        active_r_peaks=[100],
        motivations=[{"text": "false fire", "citations": []}],
    )
    entry.diagnoses["STEMI"] = DiagnosisReasoning(
        active_r_peaks=[100],
        motivations=[{"text": "keep", "action": "keep"}],
        action="keep",
    )
    entry.log = {
        "status": "committed",
        "report": [{"type": "text", "markdown": "# Impression\nMath stands.\n"}],
    }
    run_key = kb_dir("run_x/Graph.graphml")
    save_reasoning_cache(signal_id, run_key, entry)
    clear_reasoning_cache()
    loaded = get_reasoning_cache(signal_id, "run_x/Graph.graphml", 3.0, delin, "NeurokitDwt", "V10")
    assert loaded.rules["stemi_rule"].active_r_peaks == [100]
    assert loaded.rules["stemi_rule"].motivations[0]["text"] == "false fire"
    assert loaded.log["report"][0]["markdown"].startswith("# Impression")
    assert loaded.diagnoses["STEMI"].action == "keep"


def test_keep_recording_diagnosis_stays_active_without_peaks():
    from app.reasoning_cache import ReasoningCacheEntry

    cache = ReasoningCacheEntry(
        diagnoses={
            "acute_myocardial_injury": DiagnosisReasoning(
                action="keep",
                recording_active=True,
                active_r_peaks=[],
                motivations=[{"text": "biomarkers stand", "action": "keep"}],
            )
        }
    )
    overlay = overlay_ranking(
        [{"name": "acute_myocardial_injury", "active": True, "rank": 0, "concurrent_support": 1, "index_fraction": 1}],
        cache,
        [100],
    )
    assert overlay[0]["active"] is True
    assert overlay[0]["active_r_peaks"] == []


def test_keep_action_is_not_modified_and_an_unlisted_name_stays_math():
    from app.reasoning_cache import ReasoningCacheEntry

    cache = ReasoningCacheEntry(
        diagnoses={
            "STEMI": DiagnosisReasoning(
                action="keep",
                active_r_peaks=[100, 200],
                motivations=[{"text": "anatomy does not apply", "action": "keep"}],
            )
        }
    )
    overlay = overlay_ranking(
        [
            {"name": "STEMI", "active": True, "rank": 0, "concurrent_support": 1, "index_fraction": 1},
            {"name": "lbbb", "active": True, "rank": 1, "concurrent_support": 0, "index_fraction": 0},
        ],
        cache,
        [100, 200],
    )
    by_name = {item["name"]: item for item in overlay}
    assert by_name["STEMI"]["modified"] is False
    assert by_name["STEMI"]["active_r_peaks"] == [100, 200]
