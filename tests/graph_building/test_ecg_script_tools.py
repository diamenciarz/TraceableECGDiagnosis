"""define_ecg_script writes a file only after the example check succeeds."""

from pathlib import Path

from symptom_detection.ecg_scripts import BeatView, EcgScriptInputs, ScriptError
from delineation.signal_utils import _STANDARD_12_LEAD_ORDER
import numpy as np

from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord


S1 = "ECG_Emergency_Decision_Making/V1/1"
SCRIPT_BODY = "R in V1 on each beat."


def _quote_span():
    text = "R in V1"
    start = SCRIPT_BODY.find(text)
    return {
        "section_id": S1,
        "source_id": "Book",
        "source_version": "1",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }
BEAT_CODE = (
    "def compute(ecg):\n"
    "    return {beat.beat_id: True for beat in ecg.beats}\n"
)
RECORDING_CODE = "def compute(ecg):\n    return 72.0\n"
BAD_CODE = "def compute(ecg):\n    raise RuntimeError('nope')\n"


def _tool(tools, name):
    return next(item for item in tools if getattr(item, "name", None) == name)


def _bind(graph) -> None:
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=SCRIPT_BODY, source_version="1")

    graph.set_section_record_lookup(lookup)


def _example() -> EcgScriptInputs:
    beats = [
        BeatView(1, 0, 40, {"II": {"R_peaks": 10}}),
        BeatView(2, 40, 80, {"II": {"R_peaks": 50}}),
    ]
    return EcgScriptInputs(
        np.zeros((12, 80), dtype=np.float64),
        list(_STANDARD_12_LEAD_ORDER),
        250,
        beats,
        40.0,
        {"II": 40.0},
    )


def _invoke(tool, **overrides):
    payload = {
        "node_id": "v1_has_r",
        "Name": "V1 Has R",
        "feature_scope": "beat",
        "code": BEAT_CODE,
        "description": "R peak present in V1",
        "thoughts": "The section asks for an R in V1 on each beat.",
        "quote": _quote_span(),
        "sources": [S1],
    }
    payload.update(overrides)
    return tool.invoke(payload)


def test_define_and_revise_keep_or_drop_the_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("symptom_detection.ecg_scripts.load_example_ecg", _example)
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _bind(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    tools = get_history_graph_tools(gb, history, tmp_path)
    define = _tool(tools, "define_ecg_script")
    revise = _tool(tools, "revise_ecg_script")

    missing_thoughts = _invoke(define, thoughts="")
    assert missing_thoughts.startswith("Error")
    assert not (tmp_path / "ecg_features" / "v1_has_r.py").exists()

    builtin = _invoke(define, node_id="heart_rate", Name="Custom Heart Rate")
    assert "builtin" in builtin
    assert not (tmp_path / "ecg_features" / "heart_rate.py").exists()

    failed = _invoke(define, code=BAD_CODE)
    assert failed.startswith("Error")
    assert "RuntimeError" in failed
    assert not (tmp_path / "ecg_features" / "v1_has_r.py").exists()
    assert not gb.G.has_node("v1_has_r")

    ok = _invoke(define)
    assert "defined successfully" in ok
    assert "2 beats" in ok
    node = gb.G.nodes["v1_has_r"]
    assert node["feature_script"] == "ecg_features/v1_has_r.py"
    assert node["feature_scope"] == "beat"
    assert node["datatype"] is bool
    assert "formula" not in node
    saved = (tmp_path / "ecg_features" / "v1_has_r.py").read_text(encoding="utf-8")
    assert "def compute" in saved
    assert history.events_for_node("v1_has_r")[0]["tool"] == "define_ecg_script"

    blocked = gb.modify_node("v1_has_r", new_formula="heart_rate > 0")
    assert "revise_ecg_script" in blocked
    assert "formula" not in gb.G.nodes["v1_has_r"]

    revised_fail = _invoke(
        revise,
        code=BAD_CODE,
        description="should not stick",
        Name="V1 Has R Peak",
    )
    assert revised_fail.startswith("Error")
    assert (tmp_path / "ecg_features" / "v1_has_r.py").read_text(encoding="utf-8") == saved
    assert gb.G.nodes["v1_has_r"]["description"] == "R peak present in V1"
    assert gb.G.nodes["v1_has_r"]["Name"] == "V1 Has R"

    revised = _invoke(
        revise,
        feature_scope="recording",
        code=RECORDING_CODE,
        description="whole tracing rate",
        Name="Median Rate",
    )
    assert "revised successfully" in revised
    assert "72.0" in revised
    assert gb.G.nodes["v1_has_r"]["feature_scope"] == "recording"
    assert gb.G.nodes["v1_has_r"]["datatype"] is float
    assert gb.G.nodes["v1_has_r"]["description"] == "whole tracing rate"
    assert history.events_for_node("v1_has_r")[-1]["tool"] == "revise_ecg_script"


def test_define_and_revise_reject_disallowed_script(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("symptom_detection.ecg_scripts.load_example_ecg", _example)
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _bind(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    tools = get_history_graph_tools(gb, history, tmp_path)
    define = _tool(tools, "define_ecg_script")
    revise = _tool(tools, "revise_ecg_script")

    os_code = "import os\ndef compute(ecg):\n    return 1.0\n"
    rejected = _invoke(define, code=os_code)
    assert rejected.startswith("Error")
    assert "Line 1" in rejected
    assert "import of 'os'" in rejected
    assert not (tmp_path / "ecg_features" / "v1_has_r.py").exists()
    assert not gb.G.has_node("v1_has_r")

    dunder = _invoke(
        define,
        code="def compute(ecg):\n    return ().__class__.__base__.__subclasses__()\n",
    )
    assert dunder.startswith("Error")
    assert "__class__" in dunder
    assert not (tmp_path / "ecg_features" / "v1_has_r.py").exists()

    imported = _invoke(
        define,
        code="def compute(ecg):\n    return __import__('os').name\n",
    )
    assert imported.startswith("Error")
    assert "__import__" in imported
    assert not gb.G.has_node("v1_has_r")

    ok = _invoke(define)
    assert "defined successfully" in ok
    saved = (tmp_path / "ecg_features" / "v1_has_r.py").read_text(encoding="utf-8")

    revised_fail = _invoke(revise, code=os_code, Name="V1 Has R Peak")
    assert revised_fail.startswith("Error")
    assert "import of 'os'" in revised_fail
    assert (tmp_path / "ecg_features" / "v1_has_r.py").read_text(encoding="utf-8") == saved
    assert gb.G.nodes["v1_has_r"]["Name"] == "V1 Has R"


def test_define_does_not_save_when_the_example_signal_is_missing(tmp_path: Path, monkeypatch):
    def missing():
        raise ScriptError("The example ECG could not be loaded, so the script was not saved.")

    monkeypatch.setattr("symptom_detection.ecg_scripts.load_example_ecg", missing)
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _bind(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    define = _tool(get_history_graph_tools(gb, history, tmp_path), "define_ecg_script")
    message = _invoke(define)
    assert message.startswith("Error")
    assert "not saved" in message
    assert not (tmp_path / "ecg_features" / "v1_has_r.py").exists()
    assert not gb.G.has_node("v1_has_r")


def test_write_ecg_script_add_and_modify_through_the_sandbox(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("symptom_detection.ecg_scripts.load_example_ecg", _example)
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _bind(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    write = _tool(get_history_graph_tools(gb, history, tmp_path), "write_ecg_script")

    bad_action = _invoke(write, action="upsert")
    assert bad_action.startswith("Error")
    assert "add" in bad_action and "modify" in bad_action

    failed = _invoke(write, action="add", code=BAD_CODE)
    assert failed.startswith("Error")
    assert "RuntimeError" in failed
    assert not (tmp_path / "ecg_features" / "v1_has_r.py").exists()
    assert not gb.G.has_node("v1_has_r")

    os_code = "import os\ndef compute(ecg):\n    return 1.0\n"
    rejected = _invoke(write, action="add", code=os_code)
    assert rejected.startswith("Error")
    assert "import of 'os'" in rejected
    assert not gb.G.has_node("v1_has_r")

    ok = _invoke(write, action="add")
    assert "defined successfully" in ok
    assert gb.G.nodes["v1_has_r"]["feature_script"] == "ecg_features/v1_has_r.py"
    saved = (tmp_path / "ecg_features" / "v1_has_r.py").read_text(encoding="utf-8")
    assert history.events_for_node("v1_has_r")[0]["tool"] == "write_ecg_script"

    revised_fail = _invoke(write, action="modify", code=BAD_CODE, Name="V1 Has R Peak")
    assert revised_fail.startswith("Error")
    assert (tmp_path / "ecg_features" / "v1_has_r.py").read_text(encoding="utf-8") == saved
    assert gb.G.nodes["v1_has_r"]["Name"] == "V1 Has R"

    revised = _invoke(
        write,
        action="modify",
        feature_scope="recording",
        code=RECORDING_CODE,
        description="whole tracing rate",
        Name="Median Rate",
    )
    assert "revised successfully" in revised
    assert gb.G.nodes["v1_has_r"]["feature_scope"] == "recording"
    assert history.events_for_node("v1_has_r")[-1]["tool"] == "write_ecg_script"
