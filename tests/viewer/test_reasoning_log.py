from app.reasoning_log import build_diagnosis_entries, snapshot_from_ranking, summarize


def test_build_entries_sorts_by_impact():
    math = snapshot_from_ranking(
        [
            {"name": "STEMI", "active": True, "active_r_peaks": [10, 20, 30]},
            {"name": "NORM", "active": False, "active_r_peaks": []},
        ]
    )
    overlay = snapshot_from_ranking(
        [
            {"name": "NORM", "active": True, "active_r_peaks": [10]},
            {"name": "STEMI", "active": False, "active_r_peaks": []},
        ]
    )
    entries = build_diagnosis_entries(math, overlay, {})
    assert entries[0]["name"] == "STEMI"
    assert entries[0]["change"] == "disabled"
    assert entries[1]["name"] == "NORM"
    assert entries[1]["change"] == "enabled"
    summary = summarize(entries, math["order"], overlay["order"])
    assert summary["disabled"] == ["STEMI"]
    assert summary["enabled"] == ["NORM"]
    assert summary["reordered"] is True
