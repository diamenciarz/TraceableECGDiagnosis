from symptom_detection.delineation_cache import SignalDelineationCache, save_cache, get_cache, clear_cache
from symptom_detection.rule_cache import (
    GraphRuleStore,
    get_rule_cache,
    run_key_from_graph_path,
    save_rule_cache,
    clear_rule_cache,
)
from symptom_detection.rule_index_shift import shift_rule_indexes
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord


def test_shift_rule_indexes_offsets_points_and_ranges_not_values():
    payload = {
        "satisfied_rules": ["STEMI_rule"],
        "triggered_symptoms": ["ste_j_ii"],
        "visualization": [
            {
                "rule_name": "STEMI_rule",
                "per_hit": [{"point": 10, "range": [8, 12], "lead": "II"}],
                "aggregated": [{"lead": "II", "points": [10, 20], "ranges": [[8, 12]]}],
                "triggered_symptoms": [
                    {
                        "node_name": "ste_j_ii",
                        "value": [True, False],
                        "beat_ids": [0, 1],
                        "indexes": {"kind": "points", "points": [10, 20], "ranges": []},
                    }
                ],
            }
        ],
    }
    shifted = shift_rule_indexes(payload, 1000)
    assert shifted["triggered_symptoms"] == ["ste_j_ii"]
    vis = shifted["visualization"][0]
    assert vis["per_hit"][0]["point"] == 1010
    assert vis["per_hit"][0]["range"] == [1008, 1012]
    assert vis["aggregated"][0]["points"] == [1010, 1020]
    assert vis["aggregated"][0]["ranges"] == [[1008, 1012]]
    symptom = vis["triggered_symptoms"][0]
    assert symptom["value"] == [True, False]
    assert symptom["beat_ids"] == [0, 1]
    assert symptom["indexes"]["points"] == [1010, 1020]
    roundtrip = shift_rule_indexes(shifted, -1000)
    assert roundtrip["visualization"][0]["per_hit"][0]["point"] == 10


def test_rule_store_lookup_by_slot_index():
    cache = SignalDelineationCache(n_samples=20_000)
    cache.add_beats(
        [
            HeartbeatRecord(0, BeatBoundary(0, 400), {"II": {"R_peaks": 200}}),
            HeartbeatRecord(1, BeatBoundary(400, 800), {"II": {"R_peaks": 600}}),
        ],
        0,
        800,
    )
    store = GraphRuleStore("Graph.graphml", 1.0)
    rules = {"satisfied_rules": ["STEMI_rule"], "visualization": []}
    store.store(0, rules, 0, 800, [200, 600])
    snap = store.lookup(0)
    assert snap is not None
    assert snap["rules"] == rules
    assert snap["r_peaks"] == [200, 600]
    assert store.covered_ranges == [(0, 800)]
    stale = GraphRuleStore("Graph.graphml", 2.0)
    assert stale.lookup(0) is None
    assert cache.window_r_peaks(0, 800) == [200, 600]


def test_run_key_from_graph_path():
    assert run_key_from_graph_path("sample.graphml") == "sample"
    assert run_key_from_graph_path("Graph.graphml") == "Graph"
    assert run_key_from_graph_path("run_20260908_165217/Graph.graphml") == "run_20260908_165217_Graph"
    assert run_key_from_graph_path(
        "run_20260908_165217/checkpoints/0002_phase_symptoms_done/Graph.graphml"
    ) == "run_20260908_165217_0002_phase_symptoms_done_Graph"


def test_existing_run_folder_with_ontology_in_checkpoint_name_still_loads():
    from symptom_detection.rule_cache import disk_path

    relative = (
        "run_20261011_211839_222-nodes_single-tools/"
        "checkpoints/0002_dx_mi_ecg_ontology/Graph.graphml"
    )
    key = run_key_from_graph_path(relative)
    assert key == "run_20261011_211839_222-nodes_single-tools_0002_dx_mi_ecg_ontology_Graph"
    path = disk_path("uploaded:demo/rec", key, "demo", "NeurokitDwt")
    assert "0002_dx_mi_ecg_ontology" in path.as_posix()


def test_rule_disk_path_has_no_graphml_directory():
    from symptom_detection.rule_cache import disk_path

    path = disk_path(
        "builtin:ptb_xl/00001_hr",
        run_key_from_graph_path("run_x/Graph.graphml"),
        "ptb_xl",
        "NeurokitDwt",
    )
    assert "graphml" not in {part.lower() for part in path.parts}
    assert path.parent.parent.parent.parent.parent.name == "run_x_Graph"
    assert path.parent.parent.parent.parent.name == "ptb_xl"
    assert path.parent.parent.parent.name == "NeurokitDwt"
    assert path.parent.parent.name == "builtin"
    assert path.parent.name == "ptb_xl"


def test_rule_cache_requires_matching_delineation_peaks(tmp_path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rules")
    clear_cache()
    clear_rule_cache()
    signal_id = "builtin:ptb_xl/00001_hr"
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    delin.add_beats(
        [HeartbeatRecord(0, BeatBoundary(0, 400), {"II": {"R_peaks": 100}})],
        0,
        400,
    )
    save_cache(signal_id, "NeurokitDwt", delin)
    graph_path = "run_x/Graph.graphml"
    run_key = run_key_from_graph_path(graph_path)
    entry = get_rule_cache(signal_id, graph_path, 3.0, delin, "NeurokitDwt")
    entry.store.store(0, {"satisfied_rules": ["R"], "visualization": []}, 0, 400, [100])
    entry.remember_peaks([100])
    save_rule_cache(signal_id, run_key, entry)

    clear_cache()
    clear_rule_cache()
    loaded_delin = get_cache(signal_id, "NeurokitDwt", source_mtime=1.0, n_samples=5000)
    loaded = get_rule_cache(signal_id, graph_path, 3.0, loaded_delin, "NeurokitDwt")
    assert loaded.store.lookup(0)["rules"]["satisfied_rules"] == ["R"]

    loaded_delin.beats.clear()
    clear_rule_cache()
    kept = get_rule_cache(signal_id, graph_path, 3.0, loaded_delin, "NeurokitDwt")
    assert kept.store.lookup(0)["rules"]["satisfied_rules"] == ["R"]

    files = list((tmp_path / "rules").glob("*.pkl"))
    assert files
    import pickle
    with files[0].open("rb") as handle:
        kept_payload = pickle.load(handle)
    assert kept_payload["referenced_r_peaks"] == [100]
    assert kept_payload["snapshots"]


def test_rule_cache_misses_when_scripts_hash_changes(tmp_path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rules")
    clear_cache()
    clear_rule_cache()
    signal_id = "builtin:ptb_xl/00001_hr"
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    delin.add_beats(
        [HeartbeatRecord(0, BeatBoundary(0, 400), {"II": {"R_peaks": 100}})],
        0,
        400,
    )
    save_cache(signal_id, "NeurokitDwt", delin)
    graph_path = "run_x/Graph.graphml"
    run_key = run_key_from_graph_path(graph_path)
    entry = get_rule_cache(signal_id, graph_path, 3.0, delin, "NeurokitDwt", scripts_hash="aaa")
    entry.store.store(0, {"satisfied_rules": ["R"], "visualization": []}, 0, 400, [100])
    entry.remember_peaks([100])
    save_rule_cache(signal_id, run_key, entry)

    clear_rule_cache()
    loaded = get_rule_cache(signal_id, graph_path, 3.0, delin, "NeurokitDwt", scripts_hash="aaa")
    assert loaded.store.lookup(0)["rules"]["satisfied_rules"] == ["R"]

    clear_rule_cache()
    changed = get_rule_cache(signal_id, graph_path, 3.0, delin, "NeurokitDwt", scripts_hash="bbb")
    assert changed.store.lookup(0) is None
    assert changed.scripts_hash == "bbb"
    from symptom_detection.rule_cache import stored_stamp_differs
    assert stored_stamp_differs(signal_id, graph_path, "", 3.0, "bbb") is False


def test_rule_cache_is_one_file_per_patient_and_patient_values(tmp_path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod
    from symptom_detection.rule_cache import delete_rule_cache, disk_path, list_rule_cache_signals, patient_values_key

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rules")
    clear_cache()
    clear_rule_cache()
    signal_id = "uploaded:ward/ecg1"
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    delin.add_beats(
        [HeartbeatRecord(0, BeatBoundary(0, 400), {"II": {"R_peaks": 100}})],
        0,
        400,
    )
    save_cache(signal_id, "NeurokitDwt", delin)
    graph_path = "run_x/Graph.graphml"
    age = patient_values_key({"age": 71})
    first = get_rule_cache(
        signal_id, graph_path, 3.0, delin, "NeurokitDwt", patient_id="ward", patient_values_key=age,
    )
    first.store.store(0, {"visualization": [{"rule_name": "R"}]}, 0, 400, [100])
    first.remember_peaks([100])
    save_rule_cache(signal_id, run_key_from_graph_path(graph_path), first)

    other = get_rule_cache(
        signal_id, graph_path, 3.0, delin, "NeurokitDwt", patient_id="other", patient_values_key=age,
    )
    # Same values_key shares the content-hash entry.
    assert other.store.lookup(0) is not None
    different = get_rule_cache(
        signal_id, graph_path, 3.0, delin, "NeurokitDwt", patient_id="other",
        patient_values_key=patient_values_key({"age": 10}),
    )
    assert different.store.lookup(0) is None
    assert list((tmp_path / "rules").glob("*.pkl"))
    assert list_rule_cache_signals(graph_path, "ward") == [signal_id]

    clear_rule_cache()
    reloaded = get_rule_cache(
        signal_id, graph_path, 3.0, delin, "NeurokitDwt", patient_id="ward", patient_values_key=age,
    )
    assert reloaded.store.lookup(0)["rules"]["visualization"][0]["rule_name"] == "R"

    clear_rule_cache()
    changed_values = get_rule_cache(
        signal_id,
        graph_path,
        3.0,
        delin,
        "NeurokitDwt",
        patient_id="ward",
        patient_values_key=patient_values_key({"age": 40}),
    )
    assert changed_values.store.lookup(0) is None
    before = list((tmp_path / "rules").glob("*.pkl"))
    assert before
    assert delete_rule_cache(signal_id, graph_path, "ward") >= 1
    assert list((tmp_path / "rules").glob("*.pkl")) == []


def test_rule_cache_appends_windows_and_switches_with_strategy(tmp_path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod
    from symptom_detection.rule_cache import delete_rule_cache, disk_path

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rules")
    clear_cache()
    clear_rule_cache()
    signal_id = "uploaded:ward/ecg1"
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    graph_path = "run_x/Graph.graphml"
    run_key = run_key_from_graph_path(graph_path)
    first = get_rule_cache(signal_id, graph_path, 3.0, delin, "NeurokitDwt", patient_id="ward")
    first.store.store(0, {"visualization": [{"rule_name": "A"}]}, 0, 400, [100])
    first.store.store(1, {"visualization": [{"rule_name": "B"}]}, 400, 800, [800])
    first.remember_peaks([100, 800])
    save_rule_cache(signal_id, run_key, first)

    other = get_rule_cache(signal_id, graph_path, 3.0, delin, "SharedRPeaks", patient_id="ward")
    other.store.store(0, {"visualization": [{"rule_name": "C"}]}, 0, 400, [100])
    other.remember_peaks([100])
    save_rule_cache(signal_id, run_key, other)

    clear_rule_cache()
    reloaded = get_rule_cache(signal_id, graph_path, 9.0, delin, "NeurokitDwt", patient_id="ward")
    assert reloaded.store.lookup(0)["rules"]["visualization"][0]["rule_name"] == "A"
    assert reloaded.store.lookup(1)["rules"]["visualization"][0]["rule_name"] == "B"
    assert reloaded.store.graph_mtime == 3.0
    switched = get_rule_cache(signal_id, graph_path, 3.0, delin, "SharedRPeaks", patient_id="ward")
    assert switched.store.lookup(0)["rules"]["visualization"][0]["rule_name"] == "C"
    assert disk_path(signal_id, run_key, "ward", "NeurokitDwt") != disk_path(signal_id, run_key, "ward", "SharedRPeaks")
    from symptom_detection.rule_cache import stored_stamp_differs
    assert stored_stamp_differs(signal_id, graph_path, "ward", 9.0, "") is False
    assert delete_rule_cache(signal_id, graph_path, "ward") == 2


def test_append_only_growth_keeps_stored_rule_windows(tmp_path, monkeypatch):
    """A longer append-only recording updates the sample stamp and keeps snapshots."""
    import pickle

    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod
    from symptom_detection.rule_cache import disk_path, patient_values_key, stored_stamp_differs

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rules")
    clear_cache()
    clear_rule_cache()
    signal_id = "uploaded:live/growing"
    graph_path = "run_x/Graph.graphml"
    run_key = run_key_from_graph_path(graph_path)
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    entry = get_rule_cache(signal_id, graph_path, 3.0, delin, "test", patient_id="ward")
    entry.store.store(0, {"visualization": [{"rule_name": "A"}]}, 0, 400, [100])
    entry.remember_peaks([100])
    save_rule_cache(signal_id, run_key, entry)
    files = list((tmp_path / "rules").glob("*.pkl"))
    assert files
    path = files[0]

    clear_rule_cache()
    grown = SignalDelineationCache(source_mtime=9.0, n_samples=8000)
    loaded = get_rule_cache(
        signal_id,
        graph_path,
        3.0,
        grown,
        "test",
        patient_id="ward",
        append_only=True,
    )
    assert loaded.store.lookup(0)["rules"]["visualization"][0]["rule_name"] == "A"
    assert loaded.n_samples == 8000
    assert loaded.source_mtime == 9.0
    with path.open("rb") as handle:
        raw = pickle.load(handle)
    assert raw["n_samples"] == 5000
    assert stored_stamp_differs(signal_id, graph_path, "ward", 3.0, "") is False

    loaded.store.store(1, {"visualization": [{"rule_name": "B"}]}, 400, 800, [800])
    loaded.remember_peaks([100, 800])
    save_rule_cache(signal_id, run_key, loaded)
    clear_rule_cache()
    again = get_rule_cache(
        signal_id,
        graph_path,
        3.0,
        SignalDelineationCache(source_mtime=12.0, n_samples=9000),
        "test",
        patient_id="ward",
        append_only=True,
    )
    assert again.store.lookup(0)["rules"]["visualization"][0]["rule_name"] == "A"
    assert again.store.lookup(1)["rules"]["visualization"][0]["rule_name"] == "B"
    assert again.n_samples == 9000

    mismatch = get_rule_cache(
        signal_id,
        graph_path,
        3.0,
        SignalDelineationCache(source_mtime=12.0, n_samples=9000),
        "test",
        patient_id="ward",
        patient_values_key=patient_values_key({"age": 40}),
        append_only=True,
    )
    assert mismatch.store.lookup(0) is None
    assert path.is_file()  # original content-hash file stays
    clear_rule_cache()
    still = get_rule_cache(signal_id, graph_path, 3.0, grown, "test", patient_id="ward", append_only=True)
    assert still.store.lookup(1)["rules"]["visualization"][0]["rule_name"] == "B"


def test_old_rule_cache_version_is_a_persistable_miss(tmp_path, monkeypatch):
    import pickle

    from symptom_detection import rule_cache as rule_mod
    from symptom_detection.rule_cache import RULE_CACHE_VERSION, disk_path

    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rules")
    clear_rule_cache()
    signal_id = "uploaded:ward/ecg1"
    graph_path = "run_x/Graph.graphml"
    run_key = run_key_from_graph_path(graph_path)
    path = disk_path(signal_id, run_key, "ward", "NeurokitDwt")
    path.parent.mkdir(parents=True)
    with path.open("wb") as handle:
        pickle.dump(
            {
                "cache_version": RULE_CACHE_VERSION - 1,
                "graph_path": graph_path,
                "graph_mtime": 3.0,
                "snapshots": {"100": {"rules": {"visualization": [{"rule_name": "old"}]}}},
                "referenced_r_peaks": [100],
                "patient_values_key": "",
            },
            handle,
        )
    loaded = get_rule_cache(
        signal_id,
        graph_path,
        3.0,
        SignalDelineationCache(source_mtime=1.0, n_samples=5000),
        "NeurokitDwt",
        patient_id="ward",
    )
    assert loaded.persist is True
    assert loaded.store.snapshots == {}
    assert path.is_file()
    loaded.store.store(0, {"visualization": [{"rule_name": "new"}]}, 0, 400, [100])
    save_rule_cache(signal_id, run_key, loaded)
    clear_rule_cache()
    again = get_rule_cache(
        signal_id,
        graph_path,
        3.0,
        SignalDelineationCache(source_mtime=1.0, n_samples=5000),
        "NeurokitDwt",
        patient_id="ward",
    )
    assert again.store.lookup(0)["rules"]["visualization"][0]["rule_name"] == "new"
    content = [p for p in (tmp_path / "rules").glob("*.pkl") if p.parent == tmp_path / "rules"]
    assert content
    with content[0].open("rb") as handle:
        saved = pickle.load(handle)
    assert saved["cache_version"] == RULE_CACHE_VERSION
    assert "100" not in saved["snapshots"]
