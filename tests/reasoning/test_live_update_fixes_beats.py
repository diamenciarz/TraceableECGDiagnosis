"""live-update-fixes: per-beat booleans compare on beats aligned by R-peak sample, not window ordinal."""

from __future__ import annotations

from reasoning.rerun import diff_math_nodes
from reasoning.run_scope import beat_alignment, diagnoses_touched_by_math_diff
from tests.reasoning.test_reopen_on_outcome import DX_B, _case, _graph, _snap


def _with_beats(case: dict, peaks: list[int]) -> dict:
    out = dict(case)
    out["fs"] = 250
    out["beat_index"] = {"peak_to_ordinal": {str(p): i for i, p in enumerate(peaks)}, "count": len(peaks)}
    return out


def _touched(before, after, prev_peaks, new_peaks, **kw):
    prev_case = _with_beats(_case(), prev_peaks)
    new_case = _with_beats(_case(), new_peaks)
    changed = diff_math_nodes(before, after)
    return sorted(
        diagnoses_touched_by_math_diff(
            changed, case=new_case, graph=_graph(), outcomes_only=True,
            alignment=beat_alignment(prev_case, new_case), **kw,
        )
    )


def _outputs(snap, rule, outputs):
    snap[rule]["outputs"] = outputs
    return snap


def test_shifted_window_with_same_beats_is_not_a_flip():
    before = _outputs(_snap(), "rule_inner", {"0": True, "1": False, "2": True})
    after = _outputs(_snap(), "rule_inner", {"0": False, "1": True, "2": True})  # first beat left, one entered
    assert _touched(before, after, [100, 300, 500], [302, 503, 700]) == []


def test_real_flip_on_an_aligned_beat_reopens_transitively():
    before = _outputs(_snap(), "rule_inner", {"0": True, "1": False, "2": True})
    after = _outputs(_snap(), "rule_inner", {"0": False, "1": False, "2": True})  # peak 500: True -> False
    assert _touched(before, after, [100, 300, 500], [300, 500, 700]) == [DX_B]


def test_none_vs_false_on_a_beat_in_only_one_window_is_not_a_flip():
    before = _outputs(_snap(), "rule_inner", {"0": False, "1": True})
    after = _outputs(_snap(), "rule_inner", {"0": True, "1": None})  # new beat at 500 has no counterpart
    assert _touched(before, after, [100, 300], [300, 500]) == []


def test_tolerance_and_fallback():
    prev, new = _with_beats(_case(), [100, 300]), _with_beats(_case(), [305, 380])
    assert beat_alignment(prev, new) == {"0": "1"}  # 5 samples apart is the same beat; 80 is not
    assert beat_alignment({}, new) is None  # no beat_index: callers keep the same-key comparison
    before = _outputs(_snap(), "rule_inner", {"1": True})
    after = _outputs(_snap(), "rule_inner", {"1": False})
    changed = diff_math_nodes(before, after)
    assert diagnoses_touched_by_math_diff(changed, case=_case(), graph=_graph(), outcomes_only=True) == [DX_B]


def _real_shaped(peaks: list[int], fs: int = 1000) -> dict:
    """Production shape: fs only under selected_delineation; no top-level fs/sampling_rate/recording."""
    case = _case()
    case.pop("fs", None), case.pop("sampling_rate", None), case.pop("recording", None)
    case["selected_delineation"] = {"fs": fs}
    case["beat_index"] = {"peak_to_ordinal": {str(p): i for i, p in enumerate(peaks)}, "count": len(peaks)}
    return case


def _real_touched(before, after, prev_peaks, new_peaks):
    prev_case, new_case = _real_shaped(prev_peaks), _real_shaped(new_peaks)
    changed = diff_math_nodes(before, after)
    return sorted(
        diagnoses_touched_by_math_diff(
            changed, case=new_case, graph=_graph(), outcomes_only=True,
            alignment=beat_alignment(prev_case, new_case),
        )
    )


def test_fs_from_selected_delineation_aligns_13ms_shift_and_detects_flip():
    prev_peaks = [1000 * i for i in range(1, 12)]  # 11 beats at 1000 Hz
    new_peaks = [p + 13 for p in prev_peaks[1:]] + [12013]  # window slid one beat, peaks 13 ms later
    prev_case, new_case = _real_shaped(prev_peaks), _real_shaped(new_peaks)
    assert "fs" not in new_case and "sampling_rate" not in new_case and "recording" not in new_case
    alignment = beat_alignment(prev_case, new_case)
    assert alignment is not None and len(alignment) == 10  # 50 ms tolerance; 12 ms would match 0 of 11
    assert alignment["0"] == "1"
    before = _outputs(_snap(), "rule_inner", {str(i): i % 2 == 0 for i in range(11)})
    # same booleans on the same beats, ordinals shifted by one: not a flip
    same = _outputs(_snap(), "rule_inner", {str(i): (i + 1) % 2 == 0 for i in range(11)})
    assert _real_touched(before, same, prev_peaks, new_peaks) == []
    # real flip on the beat at 5000 (before "4", after "3")
    flipped = {str(i): (i + 1) % 2 == 0 for i in range(11)}
    flipped["3"] = not flipped["3"]
    assert _real_touched(before, _outputs(_snap(), "rule_inner", flipped), prev_peaks, new_peaks) == [DX_B]


def test_alignment_matching_too_few_beats_falls_back_to_same_key():
    prev_peaks = [1000 * i for i in range(1, 12)]
    new_peaks = [p + 400 for p in prev_peaks]  # 400 ms off: nothing aligns even at 1000 Hz
    assert beat_alignment(_real_shaped(prev_peaks), _real_shaped(new_peaks)) is None
    before = _outputs(_snap(), "rule_inner", {"4": True})
    after = _outputs(_snap(), "rule_inner", {"4": False})
    assert _real_touched(before, after, prev_peaks, new_peaks) == [DX_B]
