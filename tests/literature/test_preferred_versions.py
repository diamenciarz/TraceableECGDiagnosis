import json
from pathlib import Path

from literature.packages import load_preferred_versions, pick_preferred_version


def test_load_preferred_versions_reads_ui_preferences(tmp_path: Path):
    path = tmp_path / "ui_preferences.json"
    path.write_text(
        json.dumps(
            {
                "extractor_selected_source": "BookA",
                "extractor_selected_versions": {
                    "BookA": "V2",
                    "BookB": " V1 ",
                    "": "V9",
                    "Skip": "",
                },
            }
        ),
        encoding="utf-8",
    )
    assert load_preferred_versions(path) == {"BookA": "V2", "BookB": "V1"}


def test_load_preferred_versions_missing_or_invalid(tmp_path: Path):
    assert load_preferred_versions(tmp_path / "missing.json") == {}
    bad = tmp_path / "ui_preferences.json"
    bad.write_text("[]", encoding="utf-8")
    assert load_preferred_versions(bad) == {}


def test_pick_preferred_version_uses_saved_then_highest():
    versions = ["V1", "V2", "V4"]
    assert pick_preferred_version("BookA", versions, {"BookA": "V2"}) == "V2"
    assert pick_preferred_version("BookA", versions, {"BookA": "V9"}) == "V4"
    assert pick_preferred_version("BookA", versions, {}) == "V4"
    assert pick_preferred_version("BookA", [], {"BookA": "V2"}) == ""
