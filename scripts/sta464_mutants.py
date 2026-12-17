"""STA-464 red proof: put one reader's old 0..n-1 fallback back and show its pin test fail.

Usage: ``python scripts/sta464_mutants.py [mutant ...]`` (default: all).
Each mutant copies ``src`` to a temp dir and applies one change there: either the old
positional fallback put back inside a single reader function (``READERS``), or an exact text
replacement (``TEXT_MUTANTS``). It then runs the whole STA-464 test file against the mutant
(from the copy, so the copy's ``src`` is the one imported) and lists the failing test ids.
Exit 0 only if every selected mutant turns its named pin test RED. Never touches the working tree.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEST_FILE = "tests/reasoning/test_sta464_beats_without_ids.py"

LEGACY = '''

def _legacy_beat_values(node):
    raw = node.get("value")
    if not isinstance(raw, list):
        return BeatValues((), ())
    beat_ids = node.get("beat_ids") or []
    ids = [int(beat) for beat in beat_ids] if beat_ids else list(range(len(raw)))
    return BeatValues(tuple(zip(ids, raw)), ())
'''

# reader -> (module file, function holding the call, pin test)
READERS = {  # name -> (module file, function holding the call, pin test)
    "case_reads._align_trace_values": ("reasoning/case_reads.py", "_align_trace_values", "test_case_reads_align_trace_values"),
    "case_reads._output_by_beat": ("reasoning/case_reads.py", "_output_by_beat", "test_case_reads_output_by_beat"),
    "report_model.feature_snapshot": ("reasoning/report_model.py", "feature_snapshot", "test_report_model_feature_snapshot"),
    "long_signal._collect_matching_feature": ("reasoning/long_signal.py", "_collect_matching_feature", "test_long_signal_collect_feature_points"),
    "diagnosis_timeline._collect_feature": ("reasoning/diagnosis_timeline.py", "_collect_feature", "test_diagnosis_timeline_feature_trend"),
    "diagnosis_ranking._presence_keys": ("reasoning/diagnosis_ranking.py", "_presence_keys", "test_diagnosis_ranking_truthy_beats"),
    "diagnosis_timeline._reindex_tree": ("reasoning/diagnosis_timeline.py", "_reindex_tree", "test_diagnosis_timeline_reindex_keeps_idless_values_unattributed"),
}

# name -> (module file, [(exact old text, new text)], pin test that must turn red)
PACK_TRACE = "test_pack_trace_pairs_idless_lists_give_no_feature_pairs"
TEXT_MUTANTS = {
    "pack.trace_pairs (enumerate)": (
        "reasoning/pack.py",
        [("    return list(beat_values(trace).attributed)\n\n\ndef window_ordinals", "    return list(enumerate(values or []))\n\n\ndef window_ordinals")],
        PACK_TRACE,
    ),
    "pack.trace_pairs (attributed or enumerate)": (
        "reasoning/pack.py",
        [(
            "    return list(beat_values(trace).attributed)\n\n\ndef window_ordinals",
            "    _s = beat_values(trace)\n    return list(_s.attributed) or list(enumerate(_s.unattributed))\n\n\ndef window_ordinals",
        )],
        PACK_TRACE,
    ),
    "pack.window_ordinals": (
        "reasoning/pack.py",
        [(
            "        for beat, _value in beat_values(rule).attributed:\n            max_id = max(max_id, beat)\n",
            "        if isinstance(rule.get('value'), list) and rule.get('value'):\n            max_id = max(max_id, len(rule['value']) - 1)\n",
        )],
        "test_pack_window_ordinals_are_not_taken_from_idless_value_length",
    ),
    "pack._rule_window_ordinals": (
        "reasoning/pack.py",
        [(
            "    attributed = {beat for beat, _value in beat_values(rule).attributed}\n    if attributed:\n        return {beat for beat in attributed if beat in window}\n",
            "    value = rule.get('value')\n    if isinstance(value, list) and value:\n        return {index for index in range(len(value)) if index in window}\n",
        )],
        "test_pack_rule_window_falls_back_to_the_whole_window",
    ),
    "case_reads._freeze_features (unattributed_values lost)": (
        "reasoning/case_reads.py",
        [("[float(v) for v in beat_values(trace).unattributed if is_numeric_value(v)]", "[]")],
        "test_frozen_case_feature_rows_keep_idless_values",
    ),
    "case_reads._freeze_rules (unattributed_* lost)": (
        "reasoning/case_reads.py",
        [(
            '            "unattributed_outputs": unattributed_outputs,\n            "unattributed_inputs": unattributed_inputs,\n',
            '            "unattributed_outputs": [],\n            "unattributed_inputs": {},\n',
        )],
        "test_frozen_case_rule_rows_keep_idless_outputs_and_inputs",
    ),
    "long_signal scalar through accessor": (
        "reasoning/long_signal.py",
        [("            if isinstance(raw, list):\n                split = beat_values(trace)", "            if raw is not None:\n                split = beat_values(trace)")],
        "test_long_signal_scalar_is_beat_minus_one_as_on_master",
    ),
    "diagnosis_timeline scalar through accessor": (
        "reasoning/diagnosis_timeline.py",
        [("            if isinstance(raw, list):\n                split = beat_values(trace)", "            if raw is not None:\n                split = beat_values(trace)")],
        "test_diagnosis_timeline_scalar_feature_trend_as_on_master",
    ),
    "long_signal feature_series drops unattributed_values": (
        "reasoning/long_signal.py",
        [(
            '    if unattributed_values:\n        payload["unattributed_values"] = list(unattributed_values)\n    if not points:\n        return payload\n',
            "    if not points:\n        return payload\n",
        )],
        "test_feature_series_tool_shows_idless_values_from_the_frozen_case",
    ),
    "long_signal rule_timeline drops unattributed_values": (
        "reasoning/long_signal.py",
        [(
            '    if unattributed_values:\n        payload["unattributed_values"] = list(unattributed_values)\n    if not points:\n        payload["kind"] = "empty"',
            '    if not points:\n        payload["kind"] = "empty"',
        )],
        "test_rule_timeline_tool_shows_idless_values",
    ),
    "long_signal._resolvable_feature_ids ignores id-less values": (
        "reasoning/long_signal.py",
        [(
            ") or collect_unattributed_feature_values(feature=ident, rule_store=rule_store, case=case):",
            "):",
        )],
        "test_feature_series_tool_shows_idless_values_from_the_frozen_case",
    ),
    "long_signal._allowed_leads_for_feature ignores id-less values": (
        "reasoning/long_signal.py",
        [(
            ") or collect_unattributed_feature_values(feature=feature, rule_store=rule_store, case=case):",
            "):",
        )],
        "test_feature_series_tool_shows_idless_values_from_the_frozen_case",
    ),
    "rerun.math_snapshot drops unattributed fields": (
        "reasoning/rerun.py",
        [
            ('        if row.get("unattributed_outputs"):', "        if False:"),
            ('        if row.get("unattributed_inputs"):', "        if False:"),
            ('        if row.get("unattributed_values"):', "        if False:"),
        ],
        "test_math_snapshot_sees_a_changed_idless_value",
    ),
}

# the old positional branch of _reindex_tree, restored as the mutant
REINDEX_LEGACY = '''    elif isinstance(value, list) and value and not beat_ids:
        new_ids = []
        keep = []
        for pos in range(len(value)):
            peak = _resolve_peak(pos, old_peaks)
            if peak is None or peak not in peak_to_new:
                continue
            new_ids.append(peak_to_new[peak])
            keep.append(pos)
'''


def _mutate(path: Path, func: str) -> None:
    text = path.read_text(encoding="utf-8")
    if func == "_reindex_tree":
        marker = "    out: dict[str, Any] = {}\n    for key, item in node.items():"
        assert marker in text
        path.write_text(text.replace(marker, REINDEX_LEGACY + marker, 1), encoding="utf-8")
        return
    start = re.search(rf"^def {func}\(", text, re.M).start()
    nxt = re.search(r"^(def |class )", text[start + 1 :], re.M)
    end = start + 1 + nxt.start() if nxt else len(text)
    body = text[start:end]
    assert "beat_values(" in body, func
    text = text[:start] + body.replace("beat_values(", "_legacy_beat_values(") + text[end:]
    path.write_text(text + LEGACY.replace("BeatValues", "__import__('ecgpipeline.beat_values', fromlist=['x']).BeatValues"), encoding="utf-8")


def main(argv: list[str]) -> int:
    names = argv or [*READERS, *TEXT_MUTANTS]
    survivors = []
    for name in names:
        if name in READERS:
            module, func, test = READERS[name]
        else:
            module, edits, test = TEXT_MUTANTS[name]
            func = None
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            shutil.copytree(REPO / "src", src, ignore=shutil.ignore_patterns("__pycache__"))
            if func is not None:
                _mutate(src / module, func)
            else:
                path = src / module
                text = path.read_text(encoding="utf-8")
                for old, new in edits:
                    assert text.count(old) == 1, (name, old)
                    text = text.replace(old, new)
                path.write_text(text, encoding="utf-8")
            # tests/conftest.py puts <its repo root>/src first, so the tests run from the copy too.
            shutil.copytree(REPO / "tests", Path(tmp) / "tests", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(REPO / "fixtures", Path(tmp) / "fixtures")
            shutil.copytree(REPO / "data" / "reasoning_agents", Path(tmp) / "data" / "reasoning_agents")
            shutil.copy(REPO / "pyproject.toml", Path(tmp) / "pyproject.toml")
            cmd = [sys.executable, "-m", "pytest", TEST_FILE, "-q", "-p", "no:cacheprovider", "-rf"]
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
        failed = re.findall(r"^FAILED \S+?::(\S+)", proc.stdout, re.M)
        errored = re.findall(r"^ERROR \S+?::(\S+)", proc.stdout, re.M)
        if errored:  # a mutant run that cannot even set up proves nothing
            print(f"=== mutant {name}: tests ERRORED, not run: {', '.join(errored)}")
            survivors.append(name)
            continue
        killed = test in failed
        print(f"=== mutant {name}\n    pin {test}\n    red tests: {', '.join(failed) or '(none)'}\n-> {'RED (killed)' if killed else 'GREEN (SURVIVED)'}")
        if not killed:
            survivors.append(name)
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
