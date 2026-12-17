"""STA-203: the report skill offers the confidence widget when a source states certainty."""

from __future__ import annotations

from pathlib import Path

from reasoning.embed_grammar import find_embeds, validate_embed
from tests.reasoning.test_read_tools import _case

V8 = Path(__file__).resolve().parents[2] / "data/reasoning_agents/V8"


def test_confidence_embed_error_message_does_not_mention_excerpt():
    case = _case()
    tokens = find_embeds("{{confidence node=Right_Bundle_Branch_Block source=q_17}}")
    assert len(tokens) == 1
    err = validate_embed(tokens[0], case=case)
    assert err is not None
    assert "excerpt" not in err.lower()


def test_v8_ecg_report_skill_offers_confidence_widget():
    text = (V8 / "skills" / "ecg_report.md").read_text(encoding="utf-8")
    assert "{{confidence node=" in text
    assert "stored quote states" in text.lower() or "certainty" in text.lower()
