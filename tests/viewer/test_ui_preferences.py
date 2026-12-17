from pathlib import Path

from fastapi.testclient import TestClient

from app import ui_preferences
from app.main import app

client = TestClient(app)


def test_builder_context_tokens_round_trip_and_reject_invalid(tmp_path: Path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)

    saved = client.put("/api/ui-preferences", json={"builder_context_tokens": 524_288})
    assert saved.status_code == 200
    assert saved.json()["builder_context_tokens"] == 524_288

    kept = client.put("/api/ui-preferences", json={"builder_left_ratio": 0.2})
    assert kept.status_code == 200
    assert kept.json()["builder_context_tokens"] == 524_288
    assert kept.json()["builder_left_ratio"] == 0.2

    text = client.put("/api/ui-preferences", json={"builder_context_tokens": "786432"})
    assert text.status_code == 200
    assert text.json()["builder_context_tokens"] == 786_432

    # Above a typical window is stored; the run clamps it against the model window.
    huge = client.put("/api/ui-preferences", json={"builder_context_tokens": 9_000_000})
    assert huge.status_code == 200
    assert huge.json()["builder_context_tokens"] == 9_000_000

    cleared = client.put("/api/ui-preferences", json={"builder_context_tokens": None})
    assert cleared.status_code == 200
    assert cleared.json()["builder_context_tokens"] is None

    for bad in (0, -1, "nope", "512k", 3.5, True):
        rejected = client.put("/api/ui-preferences", json={"builder_context_tokens": bad})
        assert rejected.status_code == 200
        assert rejected.json()["builder_context_tokens"] is None


def test_reasoning_context_tokens_round_trip_independent_of_builder(tmp_path: Path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)

    saved = client.put("/api/ui-preferences", json={"reasoning_context_tokens": 524_288})
    assert saved.status_code == 200
    assert saved.json()["reasoning_context_tokens"] == 524_288
    assert saved.json().get("builder_context_tokens") is None

    builder = client.put("/api/ui-preferences", json={"builder_context_tokens": 786_432})
    assert builder.json()["builder_context_tokens"] == 786_432
    assert builder.json()["reasoning_context_tokens"] == 524_288

    kept = client.put("/api/ui-preferences", json={"builder_left_ratio": 0.2})
    assert kept.json()["reasoning_context_tokens"] == 524_288
    assert kept.json()["builder_context_tokens"] == 786_432

    text = client.put("/api/ui-preferences", json={"reasoning_context_tokens": "786432"})
    assert text.json()["reasoning_context_tokens"] == 786_432

    huge = client.put("/api/ui-preferences", json={"reasoning_context_tokens": 9_000_000})
    assert huge.json()["reasoning_context_tokens"] == 9_000_000

    cleared = client.put("/api/ui-preferences", json={"reasoning_context_tokens": None})
    assert cleared.status_code == 200
    assert cleared.json()["reasoning_context_tokens"] is None
    assert cleared.json()["builder_context_tokens"] == 786_432

    for bad in (0, -1, "nope", "512k", 3.5, True):
        rejected = client.put("/api/ui-preferences", json={"reasoning_context_tokens": bad})
        assert rejected.status_code == 200
        assert rejected.json()["reasoning_context_tokens"] is None


def test_missing_preferences_file_returns_empty_object(tmp_path: Path):
    path = tmp_path / "ui_preferences.json"
    assert ui_preferences.load_ui_preferences(path) == {}


def test_wiki_dock_default_layout_round_trip_and_legacy_file(tmp_path: Path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)

    layout = {
        "grid": {"root": {"type": "branch", "data": []}, "height": 480, "width": 640, "orientation": "HORIZONTAL"},
        "panels": {"signal": {"id": "signal"}, "report": {"id": "report"}},
    }
    saved = client.put("/api/ui-preferences", json={"wiki_dock_default_layout": layout})
    assert saved.status_code == 200
    assert saved.json()["wiki_dock_default_layout"] == layout

    kept = client.put("/api/ui-preferences", json={"left_pane_width_ratio": 0.2})
    assert kept.status_code == 200
    assert kept.json()["wiki_dock_default_layout"] == layout
    assert kept.json()["left_pane_width_ratio"] == 0.2

    legacy_path = tmp_path / "legacy_ui_preferences.json"
    legacy_path.write_text('{"graph_pane_height_ratio": 0.25}\n', encoding="utf-8")
    legacy = ui_preferences.load_ui_preferences(legacy_path)
    assert "wiki_dock_default_layout" not in legacy
    assert legacy["graph_pane_height_ratio"] == 0.25


def test_save_and_load_graph_pane_height_ratio(tmp_path: Path):
    path = tmp_path / "ui_preferences.json"
    saved = ui_preferences.save_ui_preferences({"graph_pane_height_ratio": 0.5}, path)
    assert saved["graph_pane_height_ratio"] == 0.5
    assert path.exists()
    loaded = ui_preferences.load_ui_preferences(path)
    assert loaded["graph_pane_height_ratio"] == 0.5


def test_save_does_not_clamp_or_snap_ratios(tmp_path: Path):
    path = tmp_path / "ui_preferences.json"
    saved = ui_preferences.save_ui_preferences(
        {
            "graph_pane_height_ratio": 2,
            "left_pane_width_ratio": 0.03,
            "right_pane_width_ratio": 0.25,
        },
        path,
    )
    assert saved["graph_pane_height_ratio"] == 2
    assert saved["left_pane_width_ratio"] == 0.03
    assert saved["right_pane_width_ratio"] == 0.25


def test_ui_preferences_endpoints_round_trip(tmp_path: Path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)

    empty = client.get("/api/ui-preferences")
    assert empty.status_code == 200
    assert empty.json() == {}

    saved = client.put("/api/ui-preferences", json={"graph_pane_height_ratio": 0.42})
    assert saved.status_code == 200
    assert saved.json()["graph_pane_height_ratio"] == 0.42
    assert path.exists()

    loaded = client.get("/api/ui-preferences")
    assert loaded.json()["graph_pane_height_ratio"] == 0.42

    slashed = client.put("/api/ui-preferences/", json={"left_pane_width_ratio": 0.18})
    assert slashed.status_code == 200
    assert slashed.json()["left_pane_width_ratio"] == 0.18
    assert slashed.json()["graph_pane_height_ratio"] == 0.42

    session = client.put(
        "/api/ui-preferences",
        json={
            "last_graph_path": "run_x/Graph.graphml",
            "last_signal_id": "builtin:ptb_xl/00400_hr",
            "last_delineation_strategy": "NeurokitDwt",
        },
    )
    assert session.status_code == 200
    assert session.json()["last_graph_path"] == "run_x/Graph.graphml"
    assert session.json()["last_signal_id"] == "builtin:ptb_xl/00400_hr"
    assert session.json()["last_delineation_strategy"] == "NeurokitDwt"
    assert session.json()["graph_pane_height_ratio"] == 0.42

    search_height = client.put(
        "/api/ui-preferences",
        json={"search_results_height_ratio": 0.7, "search_results_open_height_ratio": 0.7},
    )
    assert search_height.status_code == 200
    assert search_height.json()["search_results_height_ratio"] == 0.7
    assert search_height.json()["search_results_open_height_ratio"] == 0.7
    assert search_height.json()["graph_pane_height_ratio"] == 0.42

    builder = client.put(
        "/api/ui-preferences",
        json={
            "builder_left_ratio": 0.3,
            "builder_right_ratio": 0.25,
            "builder_compare_left_ratio": 0.18,
            "builder_compare_right_ratio": 0.22,
            "builder_source_ratio": 0.44,
            "builder_source_list_ratio": 0.3,
            "builder_source_notes_ratio": 0.31,
            "builder_selected_source": "Fourth_Definition_of_MI_2018",
            "builder_selected_versions": {"Fourth_Definition_of_MI_2018": "V2"},
            "builder_enabled_sources": ["Fourth_Definition_of_MI_2018"],
            "builder_user_prompt": "Prefer BookA over inherited nodes.",
            "builder_source_notes": {"Fourth_Definition_of_MI_2018": {"V2": "later edition"}},
        },
    )
    assert builder.status_code == 200
    assert builder.json()["builder_left_ratio"] == 0.3
    assert builder.json()["builder_right_ratio"] == 0.25
    assert builder.json()["builder_compare_left_ratio"] == 0.18
    assert builder.json()["builder_compare_right_ratio"] == 0.22
    assert builder.json()["builder_source_ratio"] == 0.44
    assert builder.json()["builder_source_list_ratio"] == 0.3
    assert builder.json()["builder_source_notes_ratio"] == 0.31
    assert builder.json()["builder_selected_source"] == "Fourth_Definition_of_MI_2018"
    assert builder.json()["builder_selected_versions"] == {"Fourth_Definition_of_MI_2018": "V2"}
    assert builder.json()["builder_enabled_sources"] == ["Fourth_Definition_of_MI_2018"]
    assert builder.json()["builder_user_prompt"] == "Prefer BookA over inherited nodes."
    assert builder.json()["builder_source_notes"] == {"Fourth_Definition_of_MI_2018": {"V2": "later edition"}}
    assert builder.json()["graph_pane_height_ratio"] == 0.42

    later = client.put(
        "/api/ui-preferences",
        json={"last_graph_path": "run_y/Graph.graphml"},
    )
    assert later.status_code == 200
    assert later.json()["search_results_height_ratio"] == 0.7
    assert later.json()["last_graph_path"] == "run_y/Graph.graphml"
    assert later.json()["builder_left_ratio"] == 0.3

    extractor = client.put(
        "/api/ui-preferences",
        json={
            "extractor_selected_source": "Fourth_Definition_of_MI_2018",
            "extractor_selected_versions": {
                "Fourth_Definition_of_MI_2018": "V2",
                "ECG_Emergency_Decision_Making": "V2",
            },
        },
    )
    assert extractor.status_code == 200
    assert extractor.json()["extractor_selected_source"] == "Fourth_Definition_of_MI_2018"
    assert extractor.json()["extractor_selected_versions"] == {
        "Fourth_Definition_of_MI_2018": "V2",
        "ECG_Emergency_Decision_Making": "V2",
    }
    assert extractor.json()["last_graph_path"] == "run_y/Graph.graphml"

    diagnose = client.put(
        "/api/ui-preferences",
        json={
            "diagnose_graph_path": "run_x/Graph.graphml",
            "diagnose_patient_id": "demo",
            "diagnose_signal_id": "uploaded:demo/rec",
        },
    )
    assert diagnose.status_code == 200
    assert diagnose.json()["diagnose_graph_path"] == "run_x/Graph.graphml"
    assert diagnose.json()["diagnose_patient_id"] == "demo"
    assert diagnose.json()["diagnose_signal_id"] == "uploaded:demo/rec"
    assert diagnose.json()["extractor_selected_source"] == "Fourth_Definition_of_MI_2018"

    ui_preferences.save_ui_preferences({"my_read_first": True}, path=path)
    kept_legacy = client.put("/api/ui-preferences", json={"left_pane_width_ratio": 0.2})
    assert kept_legacy.status_code == 200
    assert kept_legacy.json()["left_pane_width_ratio"] == 0.2
    assert kept_legacy.json().get("my_read_first") is True


def test_load_maps_diagnose_ontology_ratio_to_diagnose_kb_ratio(tmp_path: Path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)
    path.write_text('{"diagnose_ontology_ratio": 0.41}\n', encoding="utf-8")
    loaded = ui_preferences.load_ui_preferences(path)
    assert loaded["diagnose_kb_ratio"] == 0.41
    response = client.get("/api/ui-preferences")
    assert response.status_code == 200
    assert response.json()["diagnose_kb_ratio"] == 0.41


def test_stored_evaluate_after_build_is_stripped_on_read(tmp_path: Path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)
    path.write_text(
        '{"evaluate_after_build": {"enabled": true, "tests": ["a1"]}, "left_pane_width_ratio": 0.3}\n',
        encoding="utf-8",
    )
    loaded = client.get("/api/ui-preferences")
    assert loaded.status_code == 200
    assert "evaluate_after_build" not in loaded.json()
    assert loaded.json()["left_pane_width_ratio"] == 0.3


def test_evaluate_after_build_is_not_a_preference(tmp_path: Path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)
    saved = client.put(
        "/api/ui-preferences",
        json={"evaluate_after_build": {"enabled": True, "tests": ["a1"], "patients": ["b", "a"]}},
    )
    assert saved.status_code == 200
    assert "evaluate_after_build" not in saved.json()
    loaded = client.get("/api/ui-preferences")
    assert "evaluate_after_build" not in loaded.json()


def test_put_legacy_diagnose_ontology_ratio_stores_diagnose_kb_ratio(tmp_path: Path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)
    saved = client.put("/api/ui-preferences", json={"diagnose_ontology_ratio": 0.41})
    assert saved.status_code == 200
    assert saved.json()["diagnose_kb_ratio"] == 0.41
    assert "diagnose_ontology_ratio" not in saved.json()
