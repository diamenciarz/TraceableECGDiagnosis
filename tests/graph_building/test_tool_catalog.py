from ecgpipeline.paths import AGENTS_DIR
from graph_building.tool_catalog import catalog_for_agent, format_tool_text


def _lead_groups(catalog):
    return next(agent["groups"] for agent in catalog if agent["id"] == "lead")


def _ids(groups):
    return {group["id"]: [row["id"] for row in group["tools"]] for group in groups}


def test_v2_catalog_has_book_write_and_offload():
    catalog = catalog_for_agent(AGENTS_DIR / "V2")
    assert [agent["id"] for agent in catalog] == ["lead"]
    groups = _lead_groups(catalog)
    by_group = _ids(groups)
    assert "get_sections" in by_group["literature"]
    assert "get_section" not in by_group["literature"]
    assert "describe_ecg_features" in by_group["graph_inspect"]
    assert "define_ecg_node" in by_group["graph_write"]
    assert "define_ecg_script" in by_group["graph_write"]
    assert "revise_ecg_script" in by_group["graph_write"]
    assert "modify_ecg_node" in by_group["graph_write"]
    assert "modify_patient_node" in by_group["graph_write"]
    assert "modify_rule_node" in by_group["graph_write"]
    assert "modify_diagnosis_node" in by_group["graph_write"]
    assert "modify_qualifier_node" in by_group["graph_write"]
    assert "modify_node" not in {name for names in by_group.values() for name in names}
    assert "list_context" in by_group["context"]
    assert "offload_context" in by_group["context"]
    assert "feedback" in by_group["run"]
    assert "team" not in by_group
    assert "report_progress" not in {name for names in by_group.values() for name in names}
    literature = next(group for group in groups if group["id"] == "literature")
    section = next(row for row in literature["tools"] if row["id"] == "get_sections")
    assert "Arguments" in section["content"]
    assert "locked" not in section["content"].lower()
    assert "rejected" not in section["content"].lower()
    assert "Any stored edition" in section["content"]
    assert "- **file**" in section["content"]
    assert "- **sections**" in section["content"]
    assert "- **source_id**" not in section["content"]
    write = next(group for group in groups if group["id"] == "graph_write")
    ecg = next(row for row in write["tools"] if row["id"] == "define_ecg_node")
    assert "combines ECG nodes" in ecg["content"]
    script = next(row for row in write["tools"] if row["id"] == "define_ecg_script")
    assert "compute(ecg)" in script["content"]
    assert "V1, V2, V3, V4, V5, V6, I, II, III, aVR, aVL, aVF" in script["content"]


def test_format_tool_text_lists_arguments():
    from langchain.tools import tool

    @tool
    def sample_tool(source_id: str, note: str = "") -> str:
        """Open a section."""
        return source_id + note

    text = format_tool_text(sample_tool)
    assert "Open a section." in text
    assert "source_id" in text
    assert "required" in text
    assert "note" in text


def test_v3_catalog_memory_tools_are_write_and_delete():
    groups = _lead_groups(catalog_for_agent(AGENTS_DIR / "V3"))
    by_group = _ids(groups)
    assert by_group["memory"] == ["write_memory", "delete_memory"]
    assert "read_memory" not in by_group["memory"]
    assert "list_context" in by_group["context"]


def test_v5_lead_catalog_groups_in_view_and_behind_skills():
    catalog = catalog_for_agent(AGENTS_DIR / "V5")
    groups = _lead_groups(catalog)
    assert [group["id"] for group in groups] == ["in_view", "revise_graph", "ecg_scripts"]
    by_group = _ids(groups)
    assert "find_sections" in by_group["in_view"]
    assert "propose_tree" in by_group["in_view"]
    assert "delete_node" in by_group["in_view"]
    assert "write_ecg_script" in by_group["ecg_scripts"]
    assert "resolve_conflict" in by_group["revise_graph"]
    assert "list_versions" not in {name for names in by_group.values() for name in names}
    assert "list_skills" not in {name for names in by_group.values() for name in names}


def test_v5_catalog_nests_lead_worker_and_judge():
    catalog = catalog_for_agent(AGENTS_DIR / "V5")
    assert [agent["id"] for agent in catalog] == ["lead", "worker", "judge"]
    worker = next(agent for agent in catalog if agent["id"] == "worker")
    worker_ids = [row["id"] for group in worker["groups"] for row in group["tools"]]
    assert worker_ids == ["submit_finding", "finalize"]
    submit = next(row for group in worker["groups"] for row in group["tools"] if row["id"] == "submit_finding")
    assert "Accepted arguments" in submit["content"]
    assert "### Arguments" in submit["content"]
    assert "digest" in submit["content"]
    finalize = next(row for group in worker["groups"] for row in group["tools"] if row["id"] == "finalize")
    assert "Accepted arguments" in finalize["content"]
    judge = next(agent for agent in catalog if agent["id"] == "judge")
    judge_ids = [row["id"] for group in judge["groups"] for row in group["tools"]]
    assert judge_ids == ["check_finding_quotes"]


def test_offload_context_description_is_readable():
    groups = _lead_groups(catalog_for_agent(AGENTS_DIR / "V2"))
    context = next(group for group in groups if group["id"] == "context")
    offload = next(row for row in context["tools"] if row["id"] == "offload_context")
    assert "            indexes" not in offload["content"]
    assert "- **indexes**:" in offload["content"]
    assert "- **tool_names**:" in offload["content"]
    assert "### Arguments" in offload["content"]
    assert "- **keep_last**" in offload["content"]
