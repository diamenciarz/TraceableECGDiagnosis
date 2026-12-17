from app.signal_labels import shift_labels_to_window
from ecgpipeline.signal_labels import parse_signal_labels


def test_parse_assigns_missing_colors_and_keeps_explicit_ones():
    labels = parse_signal_labels({
        "fs": 500,
        "channels": ["I"],
        "subject": {"id": "ptb-77", "age": 51, "sex": "F", "report": "sinus rhythm", "unused": None},
        "documents": [{"name": "note", "link": "documents/note.txt"}],
        "diagnoses": [{"label": "Sinus bradycardia", "group": "Rhythm"}],
        "regions": [{"label": "ignored-top-level", "start_sample": 1, "end_sample": 4}],
        "events": [{"label": "ignored-top-level", "sample": 3}],
        "territories": [{"artery": "RCA", "start_sample": 1, "end_sample": 4}],
        "ground_truth": {
            "regions": [
                {"label": "inflation", "start_sample": 10, "end_sample": 50},
                {"label": "recovery", "start_sample": 50, "end_sample": 80, "color": "#111111"},
            ],
            "events": [{"label": "deflation", "sample": 50}],
            "territories": [{"artery": "LAD", "start_sample": 10, "end_sample": 50}],
        },
    })
    assert "subject" not in labels
    assert labels["documents"] == [{"name": "note", "link": "documents/note.txt"}]
    assert labels["diagnoses"][0]["label"] == "Sinus bradycardia"
    assert labels["regions"][0]["color"]
    assert labels["regions"][0]["color"] != "#111111"
    assert labels["regions"][1]["color"] == "#111111"
    assert labels["events"][0]["color"]
    assert labels["territories"][0]["leads"] == ["V1", "V2", "V3", "V4", "I", "aVL"]
    assert labels["territories"][0]["artery"] == "LAD"
    assert [event["label"] for event in labels["events"]] == ["deflation"]
    assert labels["regions"][0]["leads"] is None


def test_parse_keeps_likelihood_above_zero():
    labels = parse_signal_labels({
        "diagnoses": [
            {"label": "anteroseptal myocardial infarction", "group": "MI", "likelihood": 100},
            {"label": "sinus rhythm", "group": "rhythm", "likelihood": 0},
        ],
    })
    assert labels["diagnoses"][0]["likelihood"] == 100
    assert "likelihood" not in labels["diagnoses"][1]


def test_parse_skips_instant_regions_and_unknown_keys():
    labels = parse_signal_labels({
        "inflations": [{"phase_slot": "BI1"}],
        "regions": [{"label": "ignored-top-level", "start_sample": 0, "end_sample": 20}],
        "ground_truth": {
            "regions": [
                {"label": "instant", "start_sample": 12, "end_sample": 12},
                {"label": "ok", "start_sample": 0, "end_sample": 20, "leads": ["II", "III"]},
            ],
        },
    })
    assert labels["regions"] == [
        {
            "id": "ok",
            "label": "ok",
            "start_sample": 0,
            "end_sample": 20,
            "leads": ["II", "III"],
            "color": labels["regions"][0]["color"],
        }
    ]


def test_shift_labels_clips_to_window():
    labels = parse_signal_labels({
        "delineation": {"II": {"R_peaks": [5, 15, 25]}},
        "ground_truth": {
            "regions": [{"label": "span", "start_sample": 8, "end_sample": 22}],
            "events": [{"label": "inside", "sample": 12}, {"label": "outside", "sample": 30}],
            "territories": [{"artery": "RCA", "start_sample": 0, "end_sample": 40}],
        },
    })
    shifted = shift_labels_to_window(labels, 10, 20)
    assert shifted["delineation"]["II"]["R_peaks"] == [5]
    assert shifted["regions"][0]["start_sample"] == 0
    assert shifted["regions"][0]["end_sample"] == 10
    assert [event["label"] for event in shifted["events"]] == ["inside"]
    assert shifted["events"][0]["sample"] == 2
    assert shifted["territories"][0]["start_sample"] == 0
    assert shifted["territories"][0]["end_sample"] == 10


def test_parse_promotes_replay_markers_stored_under_ground_truth():
    labels = parse_signal_labels({
        "subject": {"age": 43},
        "ground_truth": {
            "report": "ground-truth-report-secret",
            "events": [{"label": "balloon-secret-event", "sample": 12}],
            "regions": [{"label": "region-secret-label", "start_sample": 0, "end_sample": 20}],
            "territories": [{
                "artery": "LAD",
                "label": "territory-secret-label",
                "start_sample": 0,
                "end_sample": 20,
            }],
        },
    })
    assert labels["events"][0]["label"] == "balloon-secret-event"
    assert labels["regions"][0]["label"] == "region-secret-label"
    assert labels["territories"][0]["artery"] == "LAD"
    assert labels["territories"][0]["label"] == "territory-secret-label"
    assert labels["ground_truth"]["report"] == "ground-truth-report-secret"
    assert "events" not in labels["ground_truth"]
    shifted = shift_labels_to_window(labels, 10, 20)
    assert shifted["events"][0]["sample"] == 2
    assert shifted["ground_truth"]["report"] == "ground-truth-report-secret"
