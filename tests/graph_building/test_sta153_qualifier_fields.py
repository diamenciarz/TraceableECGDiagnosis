"""STA-153: structured Qualifier fields and qualifier audit script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.qualifier_audit import audit_qualifiers, format_table
from kb.qualifier_context import classify_qualifiers, collect_active_qualifiers
from graph_building.tool_descriptions import DEFINE_QUALIFIER

V2 = "ST_deviation_J_point_lead_V2"
S1 = "Book/V2/0"
QUOTE = "Criterion text for testing."
REPO = Path(__file__).resolve().parents[2]


def _span(text=QUOTE, section_id=S1, body=QUOTE):
    start = body.find(text)
    assert start >= 0
    return {
        "section_id": section_id,
        "source_id": "Book",
        "source_version": "2",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _cite():
    return {
        "thoughts": "The section states this criterion.",
        "quote": _span(),
    }


def _bind(graph: GraphBuilder, body: str = QUOTE) -> None:
    from kb.quote_spans import SectionRecord

    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=body, source_version="2")

    graph.set_section_record_lookup(lookup)


def _builder() -> GraphBuilder:
    graph = GraphBuilder()
    _bind(graph)
    graph.set_persist_quotes(False)
    return graph


def _bound(graph: GraphBuilder, tmp_path: Path):
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    return tools["propose_tree"], graph


def _seed_hosts(graph: GraphBuilder) -> None:
    graph.define_ecg_node(V2, float, V2, V2, ["-1"], Name="ST V2")
    graph.define_patient_node("age", "number", "age", ["-1"], Name="Age")
    graph.define_diagnosis_node("Anterior_STEMI", "Anterior STEMI", ["-1"], Name="Anterior STEMI")
    graph.define_rule_node(
        "Paced_Rhythm_Rule",
        f"{V2} > 0",
        "Paced rhythm",
        ["-1"],
        diagnosis="Anterior_STEMI",
        Name="Paced Rhythm Rule",
    )
    graph.define_rule_node(
        "ST_Elevation_Rule",
        f"{V2} >= 2",
        "ST elevation",
        ["-1"],
        diagnosis="Anterior_STEMI",
        Name="ST Elevation Rule",
    )
    graph.define_ecg_node(
        "Low_QRS_Voltage",
        bool,
        f"{V2} < 1",
        "Low voltage",
        ["-1"],
        Name="Low QRS Voltage",
    )


def test_boolean_and_text_qualifiers_write(tmp_path: Path):
    graph = _builder()
    _seed_hosts(graph)
    propose, graph = _bound(graph, tmp_path)
    message = propose.invoke(
        {
            "nodes": [
                {
                    "action": "add",
                    "node_id": "Q_Paced_STT",
                    "type": "Qualifier",
                    "Name": "Paced rhythm limits ST-T reading",
                    "text": "With a paced rhythm, ST-T findings cannot be read reliably.",
                    "targets": ["Anterior_STEMI", "ST_Elevation_Rule"],
                    "effect": {
                        "kind": "disable_dx",
                        "how": "Leave ST-T diagnoses undetermined on paced beats.",
                    },
                    "condition": {"type": "boolean", "trigger": ["Paced_Rhythm_Rule"]},
                    **_cite(),
                },
                {
                    "action": "add",
                    "node_id": "Q_Low_Voltage_Habitus",
                    "type": "Qualifier",
                    "Name": "Low voltage from habitus or effusion",
                    "text": "Low voltage may reflect body habitus or effusion.",
                    "targets": ["Low_QRS_Voltage"],
                    "effect": {
                        "kind": "interpret",
                        "how": "Mention body habitus or pericardial effusion as a possible cause.",
                    },
                    "condition": {
                        "type": "text",
                        "text": "Patient context mentions obesity, emphysema or pericardial effusion.",
                    },
                    **_cite(),
                },
            ]
        }
    )
    assert message.startswith("Wrote"), message
    paced = graph.G.nodes["Q_Paced_STT"]
    assert paced["activation"] == "triggered"
    assert paced["effect"]["kind"] == "disable_dx"
    assert paced["condition"]["type"] == "boolean"
    assert set(paced["targets"]) == {"Anterior_STEMI", "ST_Elevation_Rule"}
    assert graph.G.get_edge_data("Q_Paced_STT", "Anterior_STEMI")["relationship"] == "qualifies"
    assert graph.G.get_edge_data("Paced_Rhythm_Rule", "Q_Paced_STT")["relationship"] == "triggers"
    habitus = graph.G.nodes["Q_Low_Voltage_Habitus"]
    assert habitus["activation"] == "text"
    assert habitus["condition"]["type"] == "text"
    assert classify_qualifiers(graph.G)["Q_Low_Voltage_Habitus"].get("needs_judgement") is True


def test_invalid_effect_kind_returns_error_shape(tmp_path: Path):
    graph = _builder()
    _seed_hosts(graph)
    propose, graph = _bound(graph, tmp_path)
    message = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "node_id": "Q_Bad_Effect",
                "type": "Qualifier",
                "Name": "Bad Effect",
                "text": "A comment.",
                "targets": ["Anterior_STEMI"],
                "effect": {"kind": "bogus", "how": "not a real kind"},
                "condition": {"type": "text", "text": "Always mention this."},
                **_cite(),
            }
        }
    )
    assert message.startswith("Nothing written"), message
    assert "Error: " in message
    assert "effect.kind" in message
    assert "bogus" in message
    assert "Allowed:" in message
    assert "disable_dx" in message
    assert not graph.G.has_node("Q_Bad_Effect")


def test_targets_and_qualifies_stay_in_sync_both_ways(tmp_path: Path):
    graph = _builder()
    _seed_hosts(graph)
    propose, graph = _bound(graph, tmp_path)
    from_targets = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "node_id": "Q_From_Targets",
                "type": "Qualifier",
                "Name": "From Targets",
                "text": "Comment from targets.",
                "targets": ["Anterior_STEMI"],
                "effect": {"kind": "enable_dx", "how": "Enable when the hint applies."},
                "condition": {"type": "text", "text": "Reviewer judgement."},
                **_cite(),
            }
        }
    )
    assert from_targets.startswith("Wrote"), from_targets
    assert graph.G.get_edge_data("Q_From_Targets", "Anterior_STEMI")["relationship"] == "qualifies"
    assert graph.G.nodes["Q_From_Targets"]["targets"] == ["Anterior_STEMI"]

    from_edges = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "node_id": "Q_From_Edges",
                "type": "Qualifier",
                "Name": "From Edges",
                "text": "Comment from qualifies edges.",
                "outgoing": [{"to": "ST_Elevation_Rule", "relationship": "qualifies"}],
                "effect": {"kind": "override_result", "how": "Override the ST rule when this applies."},
                "condition": {"type": "text", "text": "Reviewer judgement."},
                **_cite(),
            }
        }
    )
    assert from_edges.startswith("Wrote"), from_edges
    assert graph.G.get_edge_data("Q_From_Edges", "ST_Elevation_Rule")["relationship"] == "qualifies"
    assert graph.G.nodes["Q_From_Edges"]["targets"] == ["ST_Elevation_Rule"]


def test_patient_ecg_diagnosis_trigger_edges_are_accepted(tmp_path: Path):
    graph = _builder()
    _seed_hosts(graph)
    propose, graph = _bound(graph, tmp_path)
    message = propose.invoke(
        {
            "nodes": [
                {
                    "action": "add",
                    "node_id": "Q_From_Patient",
                    "type": "Qualifier",
                    "Name": "From Patient",
                    "text": "Age changes reading.",
                    "targets": ["Anterior_STEMI"],
                    "effect": {"kind": "adjust_input", "how": "Read ST in light of age."},
                    "condition": {"type": "boolean", "trigger": ["age"]},
                    **_cite(),
                },
                {
                    "action": "add",
                    "node_id": "Q_From_Ecg",
                    "type": "Qualifier",
                    "Name": "From Ecg",
                    "text": "Voltage changes reading.",
                    "targets": ["Anterior_STEMI"],
                    "effect": {"kind": "interpret", "how": "Low voltage changes ST reading."},
                    "condition": {"type": "boolean", "trigger": ["Low_QRS_Voltage"]},
                    **_cite(),
                },
                {
                    "action": "add",
                    "node_id": "Q_From_Dx",
                    "type": "Qualifier",
                    "Name": "From Dx",
                    "text": "Diagnosis status changes reading.",
                    "targets": ["ST_Elevation_Rule"],
                    "effect": {"kind": "override_result", "how": "Override ST once the diagnosis is present."},
                    "condition": {"type": "boolean", "trigger": ["Anterior_STEMI"]},
                    **_cite(),
                },
            ]
        }
    )
    assert message.startswith("Wrote"), message
    assert graph.G.get_edge_data("age", "Q_From_Patient")["relationship"] == "triggers"
    assert graph.G.get_edge_data("Low_QRS_Voltage", "Q_From_Ecg")["relationship"] == "triggers"
    assert graph.G.get_edge_data("Anterior_STEMI", "Q_From_Dx")["relationship"] == "triggers"
    classified = classify_qualifiers(
        graph.G,
        present_diagnoses=["Anterior_STEMI"],
        true_patients=["age"],
        true_ecg=["Low_QRS_Voltage"],
    )
    assert classified["Q_From_Patient"]["active"] is True
    assert classified["Q_From_Ecg"]["active"] is True
    assert classified["Q_From_Dx"]["active"] is True


def test_boolean_parent_q_to_q_is_refused_with_merge(tmp_path: Path):
    graph = _builder()
    _seed_hosts(graph)
    propose, graph = _bound(graph, tmp_path)
    first = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "node_id": "Q_Boolean_Parent",
                "type": "Qualifier",
                "Name": "Boolean Parent",
                "text": "Parent comment.",
                "targets": ["Anterior_STEMI"],
                "effect": {"kind": "interpret", "how": "Parent hint."},
                "condition": {"type": "boolean", "trigger": ["Paced_Rhythm_Rule"]},
                **_cite(),
            }
        }
    )
    assert first.startswith("Wrote"), first
    refused = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "node_id": "Q_Boolean_Child",
                "type": "Qualifier",
                "Name": "Boolean Child",
                "text": "Child comment.",
                "targets": ["Anterior_STEMI"],
                "effect": {"kind": "interpret", "how": "Child hint."},
                "condition": {"type": "boolean", "trigger": ["Q_Boolean_Parent"]},
                **_cite(),
            }
        }
    )
    assert refused.startswith("Nothing written"), refused
    assert "merge" in refused.lower()
    assert not graph.G.has_node("Q_Boolean_Child")


def test_legacy_always_and_triggered_load_and_activate(tmp_path: Path):
    graph = _builder()
    _seed_hosts(graph)
    always = graph.define_qualifier_node(
        "Q_Legacy_Always",
        "Standing anatomy comment.",
        ["-1"],
        "always",
        Name="Legacy Always",
    )
    assert "successfully" in always
    graph.link_qualifier("Q_Legacy_Always", "Anterior_STEMI", ["-1"])
    triggered = graph.define_qualifier_node(
        "Q_Legacy_Triggered",
        "Comment after the paced rule.",
        ["-1"],
        "triggered",
        Name="Legacy Triggered",
    )
    assert "successfully" in triggered
    linked = graph.trigger_qualifier("Paced_Rhythm_Rule", "Q_Legacy_Triggered", ["-1"])
    assert "triggers" in linked
    graph.link_qualifier("Q_Legacy_Triggered", "Anterior_STEMI", ["-1"])

    path = tmp_path / "legacy.graphml"
    graph.save_graph(path)
    loaded = GraphBuilder()
    loaded.set_persist_quotes(False)
    loaded.load_graph(path)
    always_node = loaded.G.nodes["Q_Legacy_Always"]
    assert always_node["activation"] == "always"
    assert always_node["condition"]["type"] == "text"
    triggered_node = loaded.G.nodes["Q_Legacy_Triggered"]
    assert triggered_node["activation"] == "triggered"
    assert triggered_node["condition"]["type"] == "boolean"
    classified = classify_qualifiers(
        loaded.G,
        present_diagnoses=["Anterior_STEMI"],
        fired_rules=["Paced_Rhythm_Rule"],
    )
    assert classified["Q_Legacy_Always"]["active"] is True
    assert classified["Q_Legacy_Triggered"]["active"] is True
    assert collect_active_qualifiers(
        loaded.G,
        present_diagnoses=["Anterior_STEMI"],
        fired_rules=["Paced_Rhythm_Rule"],
    ) == {"Q_Legacy_Always", "Q_Legacy_Triggered"}


def test_text_parent_q_to_q_is_allowed_and_needs_judgement(tmp_path: Path):
    graph = _builder()
    _seed_hosts(graph)
    propose, graph = _bound(graph, tmp_path)
    message = propose.invoke(
        {
            "nodes": [
                {
                    "action": "add",
                    "node_id": "Q_Text_Parent",
                    "type": "Qualifier",
                    "Name": "Text Parent",
                    "text": "Judged parent fact.",
                    "targets": ["Anterior_STEMI"],
                    "effect": {"kind": "interpret", "how": "Parent fact for the reviewer."},
                    "condition": {"type": "text", "text": "Patient context names a judged fact."},
                    **_cite(),
                },
                {
                    "action": "add",
                    "node_id": "Q_Text_Child",
                    "type": "Qualifier",
                    "Name": "Text Child",
                    "text": "Follow-on after the parent.",
                    "targets": ["Anterior_STEMI"],
                    "effect": {"kind": "enable_dx", "how": "Enable only after the parent fact."},
                    "condition": {"type": "boolean", "trigger": ["Q_Text_Parent"]},
                    **_cite(),
                },
            ]
        }
    )
    assert message.startswith("Wrote"), message
    assert graph.G.get_edge_data("Q_Text_Parent", "Anterior_STEMI")["relationship"] == "qualifies"
    assert graph.G.get_edge_data("Q_Text_Parent", "Q_Text_Child")["relationship"] == "triggers"
    classified = classify_qualifiers(graph.G, present_diagnoses=["Anterior_STEMI"])
    assert classified["Q_Text_Parent"].get("needs_judgement") is True
    assert classified["Q_Text_Parent"]["active"] is False
    assert classified["Q_Text_Child"]["active"] is False


def test_audit_counts_match_hand_counts(tmp_path: Path):
    graph = _builder()
    _seed_hosts(graph)
    graph.define_qualifier_node(
        "Q_Cutoff",
        f"Men need {V2} at least 2 mm.",
        ["-1"],
        "always",
        Name="Cutoff Restate",
        effect={"kind": "interpret", "how": "Restates the ST cut-off."},
        targets=["Anterior_STEMI"],
    )
    graph.define_qualifier_node(
        "Q_No_Effect",
        "Legacy comment with no effect.",
        ["-1"],
        "always",
        Name="No Effect",
    )
    graph.link_qualifier("Q_No_Effect", "Anterior_STEMI", ["-1"])
    graph.define_qualifier_node(
        "Q_Text_Parent",
        "Judged parent.",
        ["-1"],
        condition={"type": "text", "text": "A judged fact."},
        effect={"kind": "interpret", "how": "Parent fact."},
        targets=["Anterior_STEMI"],
        Name="Text Parent",
    )
    graph.define_qualifier_node(
        "Q_Allowed_Child",
        "Child after parent.",
        ["-1"],
        condition={"type": "boolean", "trigger": ["Q_Text_Parent"]},
        effect={"kind": "enable_dx", "how": "Enable after the parent."},
        targets=["Anterior_STEMI"],
        Name="Allowed Child",
    )
    graph.define_qualifier_node(
        "Q_Bool_Parent",
        "Boolean parent.",
        ["-1"],
        condition={"type": "boolean", "trigger": ["Paced_Rhythm_Rule"]},
        effect={"kind": "disable_dx", "how": "Disable on paced beats."},
        targets=["Anterior_STEMI"],
        Name="Bool Parent",
    )
    graph.define_qualifier_node(
        "Q_Other_Child",
        "Should have been merged.",
        ["-1"],
        "triggered",
        Name="Other Child",
        effect={"kind": "interpret", "how": "Leftover chain."},
        targets=["Anterior_STEMI"],
    )
    graph.G.add_edge(
        "Q_Bool_Parent",
        "Q_Other_Child",
        relationship="triggers",
        relation="triggers",
        sources=["-1"],
    )

    counts = audit_qualifiers(graph.G)
    assert counts["qualifiers"] == 6
    assert counts["repeats_rule_cutoff"] == 1
    assert counts["no_effect"] == 1
    assert counts["q_to_q_allowed"] == 1
    assert counts["q_to_q_other"] == 1
    assert counts["effect"]["interpret"] == 3
    assert counts["effect"]["enable_dx"] == 1
    assert counts["effect"]["disable_dx"] == 1
    assert counts["condition"]["boolean"] == 3
    assert counts["condition"]["text"] == 3
    table = format_table(counts)
    assert "repeats_rule_cutoff" in table
    assert "q_to_q_allowed" in table

    path = tmp_path / "audit.graphml"
    graph.save_graph(path)
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "audit_qualifiers.py"), str(path), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload["qualifiers"] == 6
    assert payload["repeats_rule_cutoff"] == 1
    assert payload["q_to_q_allowed"] == 1
    assert payload["q_to_q_other"] == 1


def test_skill_and_descriptions_use_new_fields():
    skill = Path("data/graph_building/agents/V5/skills/qualifiers.md").read_text(encoding="utf-8")
    assert "Formula first" in skill
    assert "paced rhythm" in skill.lower()
    assert "## Targets, effect, and condition" in skill
    assert "## Activation" not in skill
    assert "Q_Paced_STT" in DEFINE_QUALIFIER
    assert "disable_dx" in DEFINE_QUALIFIER
    assert "Q_Low_Voltage_Habitus" in DEFINE_QUALIFIER
    assert "condition" in DEFINE_QUALIFIER
