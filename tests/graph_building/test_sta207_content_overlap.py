"""STA-207: show the lead existing nodes that already say the same thing.

Fake workers and a fake lead model only. No paid LLM calls. Fixtures are
short synthetic strings, not guideline or report text.
"""

from __future__ import annotations

import json
from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.content_overlap import (
    computed_candidates_for_input,
    exact_cutoff_match,
    extract_cutoffs,
    extract_leads,
    merge_first_line,
    overlap_for_text,
)
from graph_building.history_wrap import get_history_graph_tools
from graph_building.lead_worker import (
    ask_sections,
    format_worker_id,
    namespaced_finding_id,
    wrap_graph_writes,
)
from graph_building.node_history import NodeHistoryLog
from graph_building.run_state import get_run_state
from kb.quote_spans import SectionRecord
from graph_building.sources import coerce_sources
from graph_building.tool_schema import apply_v5_tool_contracts
from tests.graph_building.test_lead_worker import (
    _accepted_id,
    _accepting_judge,
    _lookup,
    _record,
    _tools,
)
from tests.graph_building.test_sta152_formula_first_hints import _bind, _cite

AHA_SID = "AHA_Ischemia/V1/6"
UD_SID = "Fourth_Def/V2/10"
UD_QUOTE = "V2-V3 cut-off 1.5 mm in women, 2 mm in men 40 or older, 2.5 mm in younger men."
UD_BODY = f"HEAD {UD_QUOTE} TAIL"

PROSE_SID = "ECG_ED/V1/20"
BOX_SID = "ECG_ED/V1/1"
BOX_QUOTE = "Two neighbouring leads show the elevation pattern."
PROSE_QUOTE = "Two neighbouring leads show the elevation pattern."
BOX_BODY = f"BOX {BOX_QUOTE} END"
PROSE_BODY = f"PROSE {PROSE_QUOTE} END"

THRESHOLD_FORMULA = (
    "(male_40_or_older and ST_deviation_J_point_lead_V2 >= 2 and "
    "ST_deviation_J_point_lead_V3 >= 2) or (male_under_40 and "
    "ST_deviation_J_point_lead_V2 >= 2.5 and ST_deviation_J_point_lead_V3 >= 2.5) or "
    "(female_patient and ST_deviation_J_point_lead_V2 >= 1.5 and "
    "ST_deviation_J_point_lead_V3 >= 1.5)"
)


class FakeLeadModel:
    """Scripted lead. Follows merge-first when the tool reply shows it."""

    def decide(self, ask_payload: dict, tools: dict) -> list[str]:
        messages: list[str] = []
        for result in ask_payload.get("results") or []:
            for finding in result.get("findings") or []:
                merge = str(finding.get("merge_first") or "")
                fid = str(finding.get("id") or "")
                if merge.startswith("add these sources to node ") and fid:
                    node_id = merge.split("add these sources to node ", 1)[1].strip()
                    messages.append(
                        str(
                            tools["add_citation"].invoke(
                                {"node_id": node_id, "findings": [fid]}
                            )
                        )
                    )
                else:
                    messages.append("create")
        return messages


def _threshold_graph() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.G.add_node(
        "v2_v3_elevation_threshold",
        type="Rule",
        Name="V2-V3 ST Elevation Threshold Met",
        formula=THRESHOLD_FORMULA,
        description="V2 and V3 elevation cut-offs by sex and age.",
        sources=[AHA_SID],
    )
    graph.G.add_node(
        "unrelated_rate",
        type="Qualifier",
        Name="Unrelated Rate Note",
        text="Thirty-day mortality was 12 percent in that series.",
        description="context rate",
        sources=["Other/V1/0"],
    )
    return graph


def _ud_lookup():
    return _lookup(
        {
            UD_SID: {
                "text": UD_BODY,
                "source_version": "V2",
                "source_id": "Fourth_Def",
                "section": "Definition > ST cut-offs",
            },
            AHA_SID: {
                "text": "prior cut-off note",
                "source_version": "V1",
                "source_id": "AHA_Ischemia",
                "section": "Ischemia > Thresholds",
            },
        }
    )


def _box_lookup():
    return _lookup(
        {
            BOX_SID: {
                "text": BOX_BODY,
                "source_version": "V1",
                "source_id": "ECG_ED",
                "section": "STEMI recognition > Box 1-2",
            },
            PROSE_SID: {
                "text": PROSE_BODY,
                "source_version": "V1",
                "source_id": "ECG_ED",
                "section": "STEMI recognition > Contiguous elevation",
            },
        }
    )


def _box_graph() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.G.add_node(
        "contiguous_st_elevation_pattern",
        type="Rule",
        Name="Elevation in Neighbouring Leads",
        formula=(
            "ST_deviation_J_point_lead_II >= 1 and ST_deviation_J_point_lead_III >= 1"
        ),
        description="Two neighbouring leads show the elevation pattern.",
        sources=[PROSE_SID],
    )
    graph.G.add_node(
        "pacing_note",
        type="Qualifier",
        Name="Pacing Note",
        text="A paced rhythm limits ST-T reading.",
        description="unrelated pacing note",
        sources=["Other/V1/9"],
    )
    return graph


def _ud_runner():
    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = _accepted_id(
            tools["submit_finding"].invoke({"claim": UD_QUOTE, "quotes": [UD_QUOTE]})
        )
        tools["finalize"].invoke(
            {
                "digest": "Restated V2-V3 cut-offs.",
                "answers": {kwargs["questions"][0]: [finding_id]},
            }
        )

    return runner


def _box_runner():
    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = _accepted_id(
            tools["submit_finding"].invoke({"claim": BOX_QUOTE, "quotes": [BOX_QUOTE]})
        )
        tools["finalize"].invoke(
            {
                "digest": "Box restates neighbouring-lead elevation.",
                "answers": {kwargs["questions"][0]: [finding_id]},
            }
        )

    return runner


def _write_tools(tmp_path: Path, graph: GraphBuilder, lookup):
    graph.set_section_record_lookup(lookup)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False),
        tmp_path,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    return graph, history, {item.name: item for item in tools}


def test_extract_numbers_with_units_and_mm_to_mv():
    cut = extract_cutoffs("women 1.5 mm in V2-V3; also 0.15 mV")
    assert 1.5 in cut.raw_numbers
    assert 0.15 in cut.millivolts
    assert extract_leads("V2–V3 and lead II") == {"V2", "V3", "II"}


def test_extract_sex_and_age_groups():
    cut = extract_cutoffs("men over 40 and women under 40")
    assert "M" in cut.sexes
    assert "F" in cut.sexes
    ops = {op for op, _value in cut.ages}
    assert ">" in ops or ">=" in ops
    assert "<" in ops


def test_exact_cutoff_match_mm_against_rule_formula():
    graph = _threshold_graph()
    finding = extract_cutoffs(UD_QUOTE)
    node = graph.G.nodes["v2_v3_elevation_threshold"]
    from graph_building.content_overlap import cutoffs_from_node

    node_cut = cutoffs_from_node("v2_v3_elevation_threshold", node)
    assert exact_cutoff_match(finding, node_cut)
    rate = extract_cutoffs("Thirty-day mortality was 12 percent in that series.")
    assert not exact_cutoff_match(rate, node_cut)


def test_overlap_lists_every_exact_match_then_nearest_wording():
    graph = _threshold_graph()
    graph.G.add_node(
        "almost_same_title",
        type="Diagnosis",
        Name="V2-V3 ST Elevation Threshold Met",
        description="canvas title only",
        sources=["Other/V1/1"],
    )
    graph.G.add_node(
        "distant_one",
        type="ECG",
        Name="Axis",
        formula="heart_rate > 0",
        description="axis leftover",
        sources=["Other/V1/2"],
    )
    graph.G.add_node(
        "distant_two",
        type="ECG",
        Name="Pacing",
        formula="heart_rate > 3",
        description="pacing leftover",
        sources=["Other/V1/3"],
    )
    report = overlap_for_text(graph, UD_QUOTE, section_id=UD_SID, lookup=_ud_lookup())
    exact_ids = [row.node_id for row in report.exact]
    assert exact_ids == ["v2_v3_elevation_threshold"]
    wording_ids = [row.node_id for row in report.wording]
    assert "distant_one" not in wording_ids or wording_ids[0] != "distant_one"
    assert report.merge_first == merge_first_line("v2_v3_elevation_threshold")
    listed = [row.node_id for row in report.candidates]
    assert listed[0] == "v2_v3_elevation_threshold"
    assert "unrelated_rate" not in listed or listed.index("v2_v3_elevation_threshold") == 0


def test_related_section_nodes_are_included(tmp_path: Path):
    del tmp_path
    graph = _box_graph()
    lookup = _box_lookup()
    report = overlap_for_text(
        graph,
        BOX_QUOTE,
        section_id=BOX_SID,
        lookup=lookup,
    )
    ids = [row.node_id for row in report.candidates]
    assert "contiguous_st_elevation_pattern" in ids
    reasons = {
        row.node_id: row.reason
        for row in report.candidates
        if row.node_id == "contiguous_st_elevation_pattern"
    }
    assert reasons["contiguous_st_elevation_pattern"] in {
        "exact_cutoff",
        "same_inputs",
        "related_section",
        "wording",
    }


def test_clinician_input_candidates_list_computed_nodes():
    graph = GraphBuilder()
    graph.G.add_node(
        "computed_st_v2",
        type="ECG",
        Name="ST elevation V2",
        formula="ST_deviation_J_point_lead_V2 >= 1.5",
        description="computed J-point elevation in V2",
        sources=["-1"],
    )
    graph.G.add_node(
        "other_rule",
        type="Rule",
        Name="Unrelated",
        formula="heart_rate > 9",
        description="rate leftover",
        sources=["Other/V1/4"],
    )
    item = {
        "action": "add",
        "type": "Patient",
        "node_id": "st_elevation_v2",
        "Name": "ST elevation V2",
        "datatype": "number",
        "description": "clinician-entered ST elevation in V2",
        "subject_key": "st_elevation_v2",
    }
    rows = computed_candidates_for_input(graph, item)
    ids = [row.node_id for row in rows]
    assert "computed_st_v2" in ids
    assert ids[0] == "computed_st_v2"


def test_replay_2018_sections_cite_existing_threshold_no_new_qualifier(tmp_path: Path):
    graph = _threshold_graph()
    lookup = _ud_lookup()
    graph.set_section_record_lookup(
        lambda sid: SectionRecord(
            section_id=sid,
            text=str((lookup(sid) or {}).get("text") or ""),
            source_id=str((lookup(sid) or {}).get("source_id") or ""),
            source_version=str((lookup(sid) or {}).get("source_version") or ""),
            section=str((lookup(sid) or {}).get("section") or ""),
        )
        if lookup(sid)
        else None
    )
    asked = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": UD_SID, "questions": ["What cut-off does this section state?"]}],
            lookup=lookup,
            graph=graph,
            worker_runner=_ud_runner(),
            finding_judge=_accepting_judge,
        )
    )
    finding = asked["results"][0]["findings"][0]
    assert finding["merge_first"] == merge_first_line("v2_v3_elevation_threshold")
    assert finding["existing_nodes"][0]["node_id"] == "v2_v3_elevation_threshold"
    assert finding["existing_nodes"][0]["type"] == "Rule"
    assert set(finding["existing_nodes"][0]) == {"node_id", "type", "reason"}
    assert finding["existing_nodes"][0]["reason"] == "exact_cutoff"

    _graph, _history, tools = _write_tools(tmp_path, graph, lookup)
    fake = FakeLeadModel()
    messages = fake.decide(asked, tools)
    assert messages
    assert not str(messages[0]).startswith("Error"), messages[0]
    assert messages[0] != "create"
    assert "v2_v3_elevation_threshold" in messages[0]
    sources = coerce_sources(graph.G.nodes["v2_v3_elevation_threshold"].get("sources"))
    assert AHA_SID in sources
    assert UD_SID in sources
    assert not any(
        str(data.get("type") or "") == "Qualifier"
        for _name, data in graph.G.nodes(data=True)
        if str(_name) != "unrelated_rate"
    )


def test_replay_box_against_prose_merges_into_existing_node(tmp_path: Path):
    graph = _box_graph()
    lookup = _box_lookup()
    graph.set_section_record_lookup(
        lambda sid: SectionRecord(
            section_id=sid,
            text=str((lookup(sid) or {}).get("text") or ""),
            source_id=str((lookup(sid) or {}).get("source_id") or ""),
            source_version=str((lookup(sid) or {}).get("source_version") or ""),
            section=str((lookup(sid) or {}).get("section") or ""),
        )
        if lookup(sid)
        else None
    )
    asked = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": BOX_SID, "questions": ["What pattern does this box state?"]}],
            lookup=lookup,
            graph=graph,
            worker_runner=_box_runner(),
            finding_judge=_accepting_judge,
        )
    )
    finding = asked["results"][0]["findings"][0]
    ids = [row["node_id"] for row in finding.get("existing_nodes") or []]
    assert "contiguous_st_elevation_pattern" in ids
    assert finding.get("merge_first") == merge_first_line("contiguous_st_elevation_pattern")

    _graph, _history, tools = _write_tools(tmp_path, graph, lookup)
    fake = FakeLeadModel()
    messages = fake.decide(asked, tools)
    assert messages
    assert not str(messages[0]).startswith("Error"), messages[0]
    assert messages[0] != "create"
    sources = coerce_sources(
        graph.G.nodes["contiguous_st_elevation_pattern"].get("sources")
    )
    assert PROSE_SID in sources
    assert BOX_SID in sources
    assert not graph.G.has_node("box_elevation_duplicate")


def test_judge_sees_overlap_pair_and_can_flag(tmp_path: Path):
    seen: dict[str, object] = {}

    def judge(claim: str, quotes: list[str], overlap_nodes=None) -> dict:
        seen["claim"] = claim
        seen["quotes"] = quotes
        seen["overlap_nodes"] = list(overlap_nodes or [])
        return {"supported": True, "reason": "quotes support the claim", "overlap": True}

    graph = _threshold_graph()
    get_run_state(tmp_path).attach_graph(graph)  # the run attaches its builder; workers read the committed graph
    lookup = _ud_lookup()
    asked = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": UD_SID, "questions": ["What cut-off does this section state?"]}],
            lookup=lookup,
            graph=graph,
            worker_runner=_ud_runner(),
            finding_judge=judge,
        )
    )
    nodes = seen.get("overlap_nodes") or []
    assert any(row.get("node_id") == "v2_v3_elevation_threshold" for row in nodes)
    assert asked["results"][0]["findings"][0].get("overlap_flag") is True


def test_propose_tree_lists_computed_candidates_for_clinician_input(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(False)

    def lookup(section_id: str):
        if section_id != "Book/V2/0":
            return None
        return SectionRecord(section_id=section_id, text="Criterion text for testing.", source_version="2")

    graph.set_section_record_lookup(lookup)
    graph.G.add_node(
        "computed_st_v2",
        type="ECG",
        Name="ST elevation V2",
        formula="ST_deviation_J_point_lead_V2 >= 1.5",
        description="computed J-point elevation in V2",
        sources=["-1"],
    )
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    message = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Patient",
                "node_id": "st_elevation_v2",
                "Name": "Entered ST Elevation V2",
                "datatype": "number",
                "description": "clinician-entered ST elevation in V2",
                "subject_key": "st_elevation_v2",
                **_cite(),
            }
        }
    )
    assert message.startswith("Wrote 1 node"), message
    assert graph.G.has_node("st_elevation_v2")
    assert "Computed nodes that may already supply st_elevation_v2" in message
    assert "computed_st_v2" in message


def test_creating_a_node_is_not_refused_when_overlap_exists(tmp_path: Path):
    graph = _threshold_graph()
    _bind(graph)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    message = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Qualifier",
                "node_id": "st_elevation_lead_threshold_qualifier",
                "Name": "ST Elevation Lead Threshold",
                "text": UD_QUOTE,
                "description": UD_QUOTE,
                "activation": "always",
                "effect": {"kind": "interpret", "how": "Restates a numeric cut-off in prose."},
                "outgoing": [{"to": "v2_v3_elevation_threshold", "relationship": "qualifies"}],
                **_cite(),
            }
        }
    )
    assert message.startswith("Wrote 1 node"), message
    assert graph.G.has_node("st_elevation_lead_threshold_qualifier")
    assert merge_first_line("v2_v3_elevation_threshold") in message
