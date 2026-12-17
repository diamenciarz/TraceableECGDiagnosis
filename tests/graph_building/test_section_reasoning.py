from graph_building.subagents import compact_research_brief, structured_research_brief


def test_compact_research_brief_strips_quotes():
    raw = {
        "findings": [
            {
                "kind": "Symptom",
                "name": "STE_III_gt_II",
                "sources": ["ECG_Emergency_Decision_Making/V2/8"],
                "quote": {"ECG_Emergency_Decision_Making/V2/8": "a long unused excerpt"},
                "description": "STE in III exceeds II",
                "claim": "STE III > II favours RCA",
            }
        ],
        "notes": "ok",
    }
    import json

    compact = json.loads(compact_research_brief(json.dumps(raw)))
    assert "quote" not in compact["findings"][0]
    assert compact["findings"][0]["source_ids"] == ["ECG_Emergency_Decision_Making/V2/8"]
    assert compact["findings"][0]["claim"]


def test_structured_research_brief_keeps_formula_and_quote():
    import json

    raw = {
        "findings": [
            {
                "kind": "Symptom",
                "name": "ste_iii_gt_ii",
                "Name": "STE III > II",
                "source_ids": ["ECG_Emergency_Decision_Making/V2/8"],
                "formula": "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
                "quote": [
                    {
                        "text": "STE in lead III exceeds lead II",
                        "source_id": "ECG_Emergency_Decision_Making",
                        "source_version": "V2",
                        "section_id": "ECG_Emergency_Decision_Making/V2/8",
                        "section": "Synthetic",
                        "start": 0,
                        "end": 34,
                        "span_kind": "verbatim",
                    }
                ],
                "claim": "STE III > II favours RCA",
                "text": "",
            }
        ],
        "notes": "ok",
        "candidates": ["proximal_rca_occlusion"],
    }
    brief = json.loads(structured_research_brief(json.dumps(raw)))
    finding = brief["findings"][0]
    assert finding["formula"].startswith("(ST_deviation_J_point_lead_III")
    assert finding["Name"] == "STE III > II"
    assert finding["quote"][0]["text"].startswith("STE in lead III")
    assert "text" not in finding
    assert brief["candidates"] == ["proximal_rca_occlusion"]
