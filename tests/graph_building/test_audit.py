from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.audit import _resolve_audit_prompt, audit_graph_diff
from graph_building.checkpointing import CheckpointManager
from tests.graph_building.span_factory import quotes

DEFAULT = "default audit prompt"


def test_empty_prompt_uses_default():
    assert _resolve_audit_prompt("", DEFAULT) == DEFAULT
    assert _resolve_audit_prompt(None, DEFAULT) == DEFAULT
    assert _resolve_audit_prompt("   ", DEFAULT) == DEFAULT
    assert _resolve_audit_prompt("custom", DEFAULT) == "custom"


def test_diff_against_checkpoint(tmp_path: Path):
    gb = GraphBuilder()
    gb.define_diagnosis_node(
        "STEMI",
        "stemi",
        ["ECG_Emergency_Decision_Making/V1/1"],
        quote=quotes(gb, {"ECG_Emergency_Decision_Making/V1/1": "STEMI"}),
    )
    ckpt = CheckpointManager(
        run_path=tmp_path,
        kg_builder=gb,
        memory_file=tmp_path / "memory.json",
        skills_dir=tmp_path / "skills",

    )
    ckpt.create_checkpoint("phase_rules_done")
    gb.define_diagnosis_node(
        "RCA_occlusion",
        "rca",
        ["ECG_Emergency_Decision_Making/V1/8"],
        quote=quotes(gb, {"ECG_Emergency_Decision_Making/V1/8": "RCA occlusion"}),
    )

    def fake_llm(_prompt: str) -> str:
        return '{"verdict": "pass", "flagged_items": []}'

    result = audit_graph_diff(
        gb,
        fake_llm,
        since_checkpoint="phase_rules_done",
        custom_prompt="",
        default_prompt=DEFAULT,
        run_path=tmp_path,
    )
    assert result["verdict"] == "pass"
    assert "RCA_occlusion" in result["delta_summary"]["added_nodes"]
    assert (tmp_path / "audit.jsonl").exists()
