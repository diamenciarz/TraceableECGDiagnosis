"""STA-480 mutants: restore the old behaviour in a copy of the tree, expect the named test red.

Run from the repo root: ``python scripts/sta480_mutants.py``. The worktree is never patched in place.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_TEST = "tests/reasoning/test_sta480_beat_attribution_by_id.py"
VITEST = "tests/sta480BeatAttribution.test.ts"

# (ac, file, old, new, test id fragment (-k) or None for vitest)
MUTANTS: list[tuple[str, str, str, str, str | None]] = [
    ("AC1", "src/app/values_snapshots.py",
     "for beat, value in split.attributed:\n                outputs[str(beat)] = value",
     "for beat, value in enumerate(raw):\n                outputs[str(beat)] = value", "test_ac1"),
    ("AC2", "src/app/values_snapshots.py",
     "unattributed_outputs = list(split.unattributed)",
     "unattributed_outputs = list(split.unattributed)\n            outputs.update({str(i): v for i, v in enumerate(raw)} if not outputs else {})", "test_ac2_missing"),
    ("AC3", "src/reasoning/diagnosis_ranking.py",
     "return [beat for beat, _value in beat_values(trace).attributed]",
     "return [beat for beat, _value in beat_values(trace).attributed] or [int(p) for p in ((trace.get('indexes') or {}).get('points') or [])]",
     "test_ac3"),
    ("AC4a points[beat_id]", "src/symptom_detection/signal_eval.py",
     '"point": int(points[idx]),', '"point": int(points[symptom_trace["beat_ids"][idx]]),', "test_ac4_pins or test_ac4_every"),
    ("AC4b points[0]", "src/symptom_detection/signal_eval.py",
     '"point": int(points[idx]),', '"point": int(points[0]),', "test_ac4_pins or test_ac4_every"),
    ("AC4c truthy filter dropped", "src/symptom_detection/signal_eval.py",
     "truthy_indices = [idx for idx, item in enumerate(values) if bool(item)]",
     "truthy_indices = [idx for idx, item in enumerate(values)]", "test_ac4_pins"),
    ("AC4d QTc duration in points", "src/symptom_detection/ecg_features.py",
     "return QTc_Bazett, np.column_stack([R_onsets, T_offsets]), leads_features, heartbeat_indexes",
     "return QTc_Bazett, T_offsets - R_onsets, leads_features, heartbeat_indexes", "test_ac4_live_qtc"),
    ("AC5a points fallback", "src/reasoning/diagnosis_ranking.py",
     "return [beat for beat, _value in beat_values(trace).attributed]",
     "return [beat for beat, _value in beat_values(trace).attributed] or [int(p) for p in ((trace.get('indexes') or {}).get('points') or [])]",
     "test_ac5"),
    ("AC5b elif in peak_set", "src/reasoning/diagnosis_ranking.py",
     "                    math_peaks.add(peaks[int(ordinal)])\n",
     "                    math_peaks.add(peaks[int(ordinal)])\n                elif int(ordinal) in set(peaks):\n                    math_peaks.add(int(ordinal))\n", "test_ac5"),
    ("AC6a rule elif", "src/symptom_detection/AnomalyDetector.py",
     "        for raw_beat, raw_item in beat_values(rule).attributed:\n            if raw_beat == int(beat):\n                item = raw_item\n                found = True\n                break\n",
     "        for raw_beat, raw_item in beat_values(rule).attributed:\n            if raw_beat == int(beat):\n                item = raw_item\n                found = True\n                break\n        if not found and 0 <= int(beat) < len(value):\n            item = value[int(beat)]\n            found = True\n", "test_ac6_mini_from_rule"),
    ("AC6b diagnosis elif", "src/symptom_detection/AnomalyDetector.py",
     "        for raw_beat, raw_item in beat_values(snap).attributed:\n            if raw_beat == int(beat):\n                item = raw_item\n                found = True\n                break\n",
     "        for raw_beat, raw_item in beat_values(snap).attributed:\n            if raw_beat == int(beat):\n                item = raw_item\n                found = True\n                break\n        if not found and 0 <= int(beat) < len(value):\n            item = value[int(beat)]\n            found = True\n", "test_ac6_mini_from_diagnosis"),
    ("AC7 sample accepted", "src/reasoning/diagnosis_timeline.py",
     "        return int(peaks[int(ordinal)])\n    return None",
     "        return int(peaks[int(ordinal)])\n    if int(ordinal) in {int(peak) for peak in peaks}:\n        return int(ordinal)\n    return None", "test_ac7"),
    ("AC8 elif known", "src/reasoning/report_model.py",
     "                    bucket[str(peaks[ordinal])] = value\n",
     "                    bucket[str(peaks[ordinal])] = value\n                elif ordinal in {p for p in peaks if p >= 0}:\n                    bucket[str(ordinal)] = value\n", "test_ac8"),
    ("AC9 beat_ids [0]", "src/reasoning/case_builder.py",
     '"value": [bool(satisfied)],\n                    "beat_ids": [],', '"value": [bool(satisfied)],\n                    "beat_ids": [0],', "test_ac9"),
    ("AC10 copy active_r_peaks", "src/app/values_snapshots.py",
     "active_ordinals = sorted({ordinals[int(peak)] for peak in active if int(peak) in ordinals})",
     "active_ordinals = active", "test_ac10_stub"),
    ("AC11 hand-rolled parse", "src/reasoning/case_builder.py",
     "    attributed = beat_values(rule).attributed\n    return list(attributed) if attributed else None\n",
     "    keys = []\n    for beat in rule.get('beat_ids') or []:\n        try:\n            keys.append(int(beat))\n        except (TypeError, ValueError):\n            continue\n    return list(zip(keys, rule['value'])) if keys and len(keys) == len(rule['value']) else None\n", "test_ac11"),
    ("AC12 ids.length ? ids : 0..n-1", "apps/viewer/src/utils/signalTrace.ts",
     "  if (!Array.isArray(value) || !Array.isArray(beatIds) || beatIds.length !== value.length) {\n    return null;\n  }",
     "  if (!Array.isArray(value)) {\n    return null;\n  }\n  if (!Array.isArray(beatIds) || beatIds.length === 0) {\n    return value.map((_, index) => index);\n  }", None),
    ("AC13 walk every beat id", "src/evaluation/staff_eval.py",
     "if AnomalyDetector.reduce_stored_rule_value(value) is True", "if True", "test_ac13_only"),
]


def main() -> int:
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "tree"
        shutil.copytree(ROOT / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        shutil.copytree(ROOT / "tests", work / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(
            ROOT / "apps" / "viewer", work / "apps" / "viewer",
            ignore=shutil.ignore_patterns("node_modules", "dist", ".stryker-tmp"),
        )
        os.symlink(ROOT / "apps" / "viewer" / "node_modules", work / "apps" / "viewer" / "node_modules")
        shutil.copytree(ROOT / "docs", work / "docs", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        for ac, rel, old, new, selector in MUTANTS:
            target = work / rel
            original = target.read_text(encoding="utf-8")
            if original.count(old) != 1:
                print(f"{ac}: PATTERN NOT FOUND ({original.count(old)}) in {rel}")
                bad += 1
                continue
            target.write_text(original.replace(old, new), encoding="utf-8")
            try:
                if selector is None:
                    cmd = ["npx", "vitest", "run", VITEST]
                    cwd = work / "apps" / "viewer"
                    env = dict(os.environ)
                else:
                    cmd = [sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider",
                           PY_TEST, "-k", selector]
                    cwd = work
                    env = dict(os.environ, PYTHONPATH=str(work / "src"))
                done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
                red = done.returncode != 0
                print(f"{ac}: {'RED (killed)' if red else 'GREEN (SURVIVED)'}  [{selector or VITEST}]")
                bad += 0 if red else 1
            finally:
                target.write_text(original, encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
