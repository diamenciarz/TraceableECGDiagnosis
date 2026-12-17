from pathlib import Path

import numpy as np
import pytest

from graph_building.GraphBuilder import formula_variable_names
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.provenance import SymptomEvaluation

REPO_ROOT = Path(__file__).resolve().parents[2]
# Formulas copied from an earlier KB (run_20261008_210032, now archived) so the test does not depend on stored runs.
SGARBOSSA_FORMULA = '(5 if ((ST_deviation_J_point_lead_I > 1 and T_amplitude_lead_I > 0 and R_amplitude_lead_I + S_amplitude_lead_I > 0) or (ST_deviation_J_point_lead_aVL > 1 and T_amplitude_lead_aVL > 0 and R_amplitude_lead_aVL + S_amplitude_lead_aVL > 0) or (ST_deviation_J_point_lead_V5 > 1 and T_amplitude_lead_V5 > 0 and R_amplitude_lead_V5 + S_amplitude_lead_V5 > 0) or (ST_deviation_J_point_lead_V6 > 1 and T_amplitude_lead_V6 > 0 and R_amplitude_lead_V6 + S_amplitude_lead_V6 > 0)) else 0) + (3 if ((ST_deviation_J_point_lead_V1 < -1 and R_amplitude_lead_V1 + S_amplitude_lead_V1 < 0) or (ST_deviation_J_point_lead_V2 < -1 and R_amplitude_lead_V2 + S_amplitude_lead_V2 < 0) or (ST_deviation_J_point_lead_V3 < -1 and R_amplitude_lead_V3 + S_amplitude_lead_V3 < 0)) else 0) + (2 if ((ST_deviation_J_point_lead_V2 > 5 and R_amplitude_lead_V2 + S_amplitude_lead_V2 < 0) or (ST_deviation_J_point_lead_V3 > 5 and R_amplitude_lead_V3 + S_amplitude_lead_V3 < 0) or (ST_deviation_J_point_lead_V4 > 5 and R_amplitude_lead_V4 + S_amplitude_lead_V4 < 0)) else 0)'
CX_RCA_RATIO_FORMULA = '(abs(min(ST_deviation_J_point_lead_V1, 0)) + abs(min(ST_deviation_J_point_lead_V2, 0)) + abs(min(ST_deviation_J_point_lead_V3, 0))) / (max(ST_deviation_J_point_lead_II, 0) + max(ST_deviation_J_point_lead_III, 0) + max(ST_deviation_J_point_lead_aVF, 0)) if (max(ST_deviation_J_point_lead_II, 0) + max(ST_deviation_J_point_lead_III, 0) + max(ST_deviation_J_point_lead_aVF, 0)) > 0 else 0'


def _eval(formula: str, **variables):
    context = {name: (value, np.array([])) for name, value in variables.items()}
    detector = AnomalyDetector(graph=None)  # type: ignore[arg-type]
    values, indexes = detector.evaluate_formula(formula, context)
    return values, indexes


def test_safe_eval_scalar_and_or_not():
    values, _ = _eval("a and b", a=True, b=False)
    assert values is False

    values, _ = _eval("a or b", a=False, b=True)
    assert values is True

    values, _ = _eval("not a", a=False)
    assert values is True

    values, _ = _eval("a and not b", a=True, b=False)
    assert values is True


def test_safe_eval_array_logical_and():
    a = np.array([True, True, False, False])
    b = np.array([True, False, True, False])
    values, _ = _eval("a and b", a=a, b=b)
    expected = np.array([True, False, False, False])
    assert isinstance(values, np.ndarray)
    np.testing.assert_array_equal(values, expected)


def test_safe_eval_array_logical_or():
    a = np.array([True, True, False, False])
    b = np.array([True, False, True, False])
    values, _ = _eval("a or b", a=a, b=b)
    expected = np.array([True, True, True, False])
    assert isinstance(values, np.ndarray)
    np.testing.assert_array_equal(values, expected)


def test_safe_eval_array_logical_not():
    a = np.array([True, False])
    values, _ = _eval("not a", a=a)
    expected = np.array([False, True])
    assert isinstance(values, np.ndarray)
    np.testing.assert_array_equal(values, expected)


def test_safe_eval_array_comparison_and():
    a = np.array([-1, 0, 1, 2])
    b = np.array([3, -2, 5, 0])
    values, _ = _eval("a > 0 and b > 0", a=a, b=b)
    expected = np.array([False, False, True, False])
    assert isinstance(values, np.ndarray)
    np.testing.assert_array_equal(values, expected)


def test_safe_eval_chained_logical_operators():
    a = np.array([True, True, False])
    b = np.array([True, False, True])
    c = np.array([False, True, True])
    values, _ = _eval("a and b and c", a=a, b=b, c=c)
    expected = np.array([False, False, False])
    np.testing.assert_array_equal(values, expected)

    values, _ = _eval("a or b or c", a=a, b=b, c=c)
    expected = np.array([True, True, True])
    np.testing.assert_array_equal(values, expected)


def test_safe_eval_mixed_scalar_and_array():
    a = np.array([True, False, True])
    values, _ = _eval("a and True", a=a)
    expected = np.array([True, False, True])
    np.testing.assert_array_equal(values, expected)

    values, _ = _eval("False or a", a=a)
    expected = np.array([True, False, True])
    np.testing.assert_array_equal(values, expected)


def test_safe_eval_arithmetic_unchanged():
    values, _ = _eval("a + b * 2", a=1, b=2)
    assert values == 5


def test_safe_eval_division_by_zero_is_unknown():
    values, _ = _eval("a / b", a=1.0, b=0.0)
    assert values is None


def test_safe_eval_index_ranges_computed_from_context():
    idx1 = np.array([[10, 20], [30, 40]])
    idx2 = np.array([[15, 25], [35, 45]])
    context = {
        "a": (np.array([True, False]), idx1),
        "b": (np.array([False, True]), idx2),
    }
    detector = AnomalyDetector(graph=None)  # type: ignore[arg-type]
    values, ranges = detector.evaluate_formula("a and b", context) # type: ignore
    expected_values = np.array([False, False])
    # Per-row min/max across component index ranges: [min(10,15), max(20,25)], ...
    expected_ranges = np.array([[10, 25], [30, 45]])
    np.testing.assert_array_equal(values, expected_values)
    np.testing.assert_array_equal(ranges, expected_ranges)


def test_as_trace_dict_emits_normalized_index_points():
    ev = SymptomEvaluation(
        node_name="amp_ii",
        value=np.array([0.1, 0.2, 0.3]),
        indexes=np.array([10, 30, 50], dtype=int),
        trace={
            "node_name": "amp_ii",
            "source": "metric",
            "lead": "II",
            "indexes": {"kind": "points", "points": [10, 30, 50], "ranges": []},
        },
        beat_ids=np.array([0, 1, 2], dtype=int),
    )
    payload = ev.as_trace_dict()
    assert payload["indexes"] == {"kind": "points", "points": [10, 30, 50], "ranges": []}
    assert payload["lead"] == "II"


def test_safe_eval_scalar_ternary():
    values, _ = _eval("5 if False else 1")
    assert values == 1

    values, _ = _eval("5 if flag else 1", flag=True)
    assert values == 5


def test_safe_eval_array_ternary():
    a = np.array([0.0, 1.0, 2.0])
    values, _ = _eval("5 if a > 1 else 0", a=a)
    np.testing.assert_array_equal(values, np.array([0, 0, 5]))


def test_safe_eval_ternary_with_logical_test():
    a = np.array([0.0, 2.0, 3.0])
    b = np.array([1.0, -1.0, 1.0])
    c = np.array([0.0, 0.0, -2.0])
    values, _ = _eval(
        "(5 if ((a > 1 and b > 0) or (c > 1)) else 0) + (3 if c < -1 else 0)",
        a=a,
        b=b,
        c=c,
    )
    np.testing.assert_array_equal(values, np.array([0, 0, 8]))


def test_safe_eval_ternary_guards_zero_denominator():
    num = np.array([4.0, 5.0, 4.0])
    den = np.array([2.0, 0.0, 4.0])
    values, _ = _eval("num / den if den > 0 else 0", num=num, den=den)
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values, np.array([2.0, 0.0, 1.0]))


def test_safe_eval_scalar_test_keeps_chosen_branch():
    beats = np.array([1.0, 2.0, 3.0])
    values, _ = _eval("5 if True else beats", beats=beats)
    assert values == 5

    values, _ = _eval('5 if sex == "male" else beats', sex="male", beats=beats)
    assert values == 5

    values, _ = _eval('5 if sex == "male" else beats', sex="female", beats=beats)
    np.testing.assert_array_equal(values, beats)


def test_safe_eval_chained_comparison():
    values, _ = _eval("0 < x < 2", x=1)
    assert values is True

    x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
    values, _ = _eval("0 < x < 2", x=x)
    np.testing.assert_array_equal(values, np.array([False, False, True, False, False]))


def test_safe_eval_any_all_bool():
    a = np.array([-1.0, 2.0, 1.0])
    b = np.array([0.0, -3.0, 4.0])
    values, _ = _eval("any([a > 0, b > 0])", a=a, b=b)
    np.testing.assert_array_equal(values, np.array([False, True, True]))

    values, _ = _eval("all([a > 0, b > 0])", a=a, b=b)
    np.testing.assert_array_equal(values, np.array([False, False, True]))

    values, _ = _eval("any(a > 0)", a=a)
    assert values is True

    values, _ = _eval("any(a > 0)", a=np.array([-2.0, -1.0]))
    assert values is False

    values, _ = _eval("bool(a)", a=np.array([0.0, 2.0, 0.0]))
    np.testing.assert_array_equal(values, np.array([False, True, False]))

    values, _ = _eval("bool(flag)", flag=0)
    assert values is False

    values, _ = _eval("any([])")
    assert values is False

    values, _ = _eval("all([])")
    assert values is True


def test_graph_ternary_formulas_on_beat_arrays():
    sgarbossa = SGARBOSSA_FORMULA
    ratio = CX_RCA_RATIO_FORMULA

    score_columns = {name: np.zeros(2) for name in formula_variable_names(sgarbossa)}
    score_columns["ST_deviation_J_point_lead_I"] = np.array([2.0, 0.0])
    score_columns["T_amplitude_lead_I"] = np.array([1.0, 0.0])
    score_columns["R_amplitude_lead_I"] = np.array([1.0, 0.0])
    score_columns["S_amplitude_lead_I"] = np.array([1.0, 0.0])
    score_columns["ST_deviation_J_point_lead_V1"] = np.array([0.0, -2.0])
    score_columns["R_amplitude_lead_V1"] = np.array([0.0, -1.0])
    score_columns["S_amplitude_lead_V1"] = np.array([0.0, -1.0])
    values, _ = _eval(sgarbossa, **score_columns)
    np.testing.assert_array_equal(values, np.array([5, 3]))

    ratio_columns = {name: np.zeros(3) for name in formula_variable_names(ratio)}
    ratio_columns["ST_deviation_J_point_lead_V1"] = np.array([-2.0, -4.0, 0.0])
    ratio_columns["ST_deviation_J_point_lead_V2"] = np.array([-1.0, 0.0, 0.0])
    ratio_columns["ST_deviation_J_point_lead_II"] = np.array([1.0, 0.0, 2.0])
    ratio_columns["ST_deviation_J_point_lead_III"] = np.array([1.0, 0.0, 0.0])
    ratio_columns["ST_deviation_J_point_lead_aVF"] = np.array([1.0, 0.0, 0.0])
    values, _ = _eval(ratio, **ratio_columns)
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values, np.array([1.0, 0.0, 0.0]))


def test_kleene_or_true_and_missing_is_true():
    a = np.array([True], dtype=object)
    b = np.array([None], dtype=object)
    values, _ = _eval("a or b", a=a, b=b)
    assert list(values) == [True]


def test_kleene_or_false_and_missing_is_missing():
    a = np.array([False], dtype=object)
    b = np.array([None], dtype=object)
    values, _ = _eval("a or b", a=a, b=b)
    assert list(values) == [None]


def test_kleene_and_false_and_missing_is_false():
    a = np.array([False], dtype=object)
    b = np.array([None], dtype=object)
    values, _ = _eval("a and b", a=a, b=b)
    assert list(values) == [False]


def test_kleene_and_true_and_missing_is_missing():
    a = np.array([True], dtype=object)
    b = np.array([None], dtype=object)
    values, _ = _eval("a and b", a=a, b=b)
    assert list(values) == [None]


def test_kleene_comparison_on_missing_is_missing():
    a = np.array([2.0, None], dtype=object)
    values, _ = _eval("a >= 1", a=a)
    assert list(values) == [True, None]


def test_kleene_not_missing_is_missing():
    values, _ = _eval("not a", a=np.array([None], dtype=object))
    assert list(values) == [None]
