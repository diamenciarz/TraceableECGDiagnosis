"""Top-level OR clauses from rule formulas (STA-372)."""

from graph_building.formula_cutoffs import expression_or_branches


CONTIGUOUS = (
    "(ST_deviation_J_point_lead_II >= 1 and ST_deviation_J_point_lead_III >= 1) or "
    "(ST_deviation_J_point_lead_V1 >= 1 and ST_deviation_J_point_lead_V2 >= 1) or "
    "v2_v3_elevation_threshold"
)


def test_single_comparison_is_one_branch():
    assert expression_or_branches("QRS_duration >= 120") == ["QRS_duration >= 120"]


def test_contiguous_st_formula_lists_every_or_clause():
    branches = expression_or_branches(CONTIGUOUS)
    assert len(branches) == 3
    assert "ST_deviation_J_point_lead_II" in branches[0]
    assert "ST_deviation_J_point_lead_V1" in branches[1]
    assert branches[2] == "v2_v3_elevation_threshold"


def test_empty_formula_has_no_branches():
    assert expression_or_branches("") == []
