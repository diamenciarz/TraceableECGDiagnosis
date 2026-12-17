"""STA-483: a later node write must not drop citations that add_citation committed.

Replays build 1's 327 node-history events (fixtures/sta483_build1_replay.txt) through the real
V5 write tools (``propose_tree``, ``add_citation``), then runs the real end-of-build audit.
Only the section text is made up.
"""

from __future__ import annotations

from pathlib import Path

from ecgpipeline.step_records import EXECUTION_STEP_ID, append_record_row, standalone_work_dir
from graph_building import citation_audit
from graph_building.GraphBuilder import GraphBuilder
from graph_building.global_rules import get_global_rule_tools
from graph_building.history_wrap import get_history_graph_tools
from graph_building.lead_worker import wrap_graph_writes
from graph_building.node_history import NodeHistoryLog
from graph_building.run_state import FINDINGS_STORE, get_run_state, replace_store
from graph_building.tool_schema import apply_v5_tool_contracts
from kb.quote_spans import SectionRecord

FIXTURE = Path(__file__).parent / "fixtures" / "sta483_build1_replay.txt"
ALIASES = {
    "A": "AHA_Ischemia_Infarction_2009_PartVI/V1/",
    "E": "ECG_Emergency_Decision_Making/V1/",
    "F": "Fourth_Definition_of_MI_2018/V2/",
}
BODY = "AAAAQUOTEBODYTOKENBBBB"
QUOTE = "QUOTEBODYTOKEN"
LOST = [
    ("st_elevation_two_contiguous_leads", "F38"),
    ("st_elevation_two_contiguous_leads", "F39"),
    ("rule_acute_ischemia_st_elevation", "A7"),
    ("rule_acute_ischemia_st_elevation", "F39"),
    ("rule_age_sex_st_elevation_two_contiguous_leads", "A3"),
    ("rule_age_sex_st_elevation_two_contiguous_leads", "A5"),
    ("rule_age_sex_st_elevation_two_contiguous_leads", "F38"),
    ("rule_age_sex_st_elevation_two_contiguous_leads", "F39"),
    ("acute_mi", "A14"),
    ("acute_mi", "A15"),
    ("acute_mi", "A16"),
    ("acute_mi", "E56"),
    ("acute_mi", "E58"),
    ("acute_mi", "E59"),
    ("acute_mi", "E60"),
    ("acute_mi", "F23"),
    ("acute_mi", "F27"),
]


def _section(alias: str) -> str:
    return ALIASES[alias[0]] + alias[1:]


def _events() -> list[tuple[str, str, str, list[str]]]:
    out = []
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        sections = parts[3].split(",") if len(parts) > 3 else []
        out.append((parts[0], parts[1], parts[2], sections))
    return out


def _lookup(section_id: str):
    for prefix in ALIASES.values():
        if str(section_id).startswith(prefix):
            file_name, version, _index = str(section_id).rsplit("/", 2)
            return SectionRecord(
                section_id=section_id, text=BODY, source_id=file_name, source_version=version, section="Heading"
            )
    return None


def _finding(section_id: str, n: int) -> dict:
    file_name, version, _index = section_id.rsplit("/", 2)
    start = BODY.find(QUOTE)
    return {
        "id": f"worker-001/f{n}",
        "section_id": section_id,
        "statement": "A criterion is stated.",
        "spans": [
            {
                "section_id": section_id,
                "source_id": file_name,
                "source_version": version,
                "section": "Heading",
                "start": start,
                "end": start + len(QUOTE),
                "span_kind": "verbatim",
                "text": QUOTE,
            }
        ],
        "relation": "",
        "target": "",
        "worker_id": "worker-001",
        "decision": "",
        "decision_target": "",
    }


def _title(node: str) -> str:
    return " ".join(word.capitalize() for word in node.split("_"))


def test_build1_replay_keeps_every_citation_and_the_audit_is_ok(tmp_path: Path):
    events = _events()
    assert len(events) == 327 and sum(1 for event in events if event[1] == "C") == 85
    aliases = sorted({alias for _e, _k, _n, sections in events for alias in sections})
    finding_ids = {alias: f"worker-001/f{n}" for n, alias in enumerate(aliases, start=1)}
    findings = {finding_ids[alias]: _finding(_section(alias), n) for n, alias in enumerate(aliases, start=1)}
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {"schema_version": 1, "next_worker": 3, "findings": findings, "sections": {}},
    )
    graph = GraphBuilder()
    graph.set_persist_quotes(True)
    graph.set_section_record_lookup(_lookup)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    wrapped = wrap_graph_writes(
        get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False)
        + get_global_rule_tools(tmp_path, _lookup),
        tmp_path,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(wrapped)
    tools = {item.name: item for item in wrapped}

    work = standalone_work_dir(tmp_path)
    for event_id, kind, node, sections in events:
        ids = [finding_ids[alias] for alias in sections]
        if kind == "C":
            call_id = f"call_{event_id}"
            result = str(tools["add_citation"].invoke({"node_id": node, "findings": ids}))
            assert not result.startswith("Error"), (event_id, result)
            base = {"checkpoint_index": 0, "turn": 1, "name": "add_citation", "call_id": call_id}
            append_record_row(work, EXECUTION_STEP_ID, {**base, "kind": "tool_call", "body": {"node_id": node, "findings": ids}})
            append_record_row(work, EXECUTION_STEP_ID, {**base, "kind": "tool_result", "body": result})
            continue
        item = {
            "node_id": node,
            "thoughts": "The worker finding states this criterion.",
            "description": f"Criterion for {node} ({event_id}).",
        }
        if kind == "P":
            item.update({"action": "add", "type": "Diagnosis", "Name": _title(node)})
        else:
            item["action"] = "modify"
        if ids:
            item["findings"] = ids
        result = str(tools["propose_tree"].invoke({"nodes": item}))
        assert "Error" not in result.split("\n")[0] and "Draft: committed" in result, (event_id, result)

    committed = get_run_state(tmp_path).read().graph.G
    final = {
        node: {str(source) for source in data.get("sources") or []} for node, data in committed.nodes(data=True)
    }
    cited = {(node, _section(alias)) for _e, kind, node, sections in events if kind == "C" for alias in sections}
    missing = sorted((node, section) for node, section in cited if section not in final.get(node, set()))
    assert missing == []
    for node, alias in LOST:
        assert _section(alias) in final[node], (node, alias)

    audit = citation_audit.compute_citation_audit(tmp_path)
    assert audit["ok"] is True, audit
    assert audit["add_citation_ok"] == audit["citation_added"] == audit["sources_ok"]
