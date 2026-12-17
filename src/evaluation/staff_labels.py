"""Expected ischaemia for STAFF III recordings.

Rule (thesis, rules-alone baseline): a whole occlusion (balloon inflation)
recording counts as expected ischaemia. The stored inflation times are ignored.
The label text is fixed per occluded artery, so the KB label map can cover it.
A baseline or post-occlusion recording expects no ischaemia: it gets one
``must_not_call`` row with one fixed text. It says nothing about prior
infarction, which many STAFF III patients carry at baseline.

``label.json`` of a STAFF III or demo record gets this list in ``diagnoses``,
written by ``build_staff_label_payload`` on import and by
``python -m evaluation.staff_labels <datasets root>`` for records already in a
dataset folder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

from ecgpipeline.atomic_io import write_path_atomic
from ecgpipeline.signal_labels import MUST_NOT_CALL_GROUP

OCCLUSION_PHASE = "inflation"
OCCLUSION_GROUP = "balloon occlusion"
# The artery spellings ``occluded_artery`` takes: ``normalize_staff_artery`` in
# ``evaluation.common`` collapses the raw text ("prox LAD", "dist circ", ...) to
# one of these. Anything else is refused, not guessed.
OCCLUSION_LABELS: dict[str, str] = {
    "LAD": "myocardial ischaemia during balloon occlusion: LAD",
    "RCA": "myocardial ischaemia during balloon occlusion: RCA",
    "LCX": "myocardial ischaemia during balloon occlusion: LCX",
    "LM": "myocardial ischaemia during balloon occlusion: LM",
}
# Recordings made before or after the occlusions. They expect no ischaemia.
NO_ISCHAEMIA_PHASES = ("baseline_room", "baseline_cathlab", "post_room", "post_cathlab")
NO_ISCHAEMIA_ID = "no_ischaemia_balloon_baseline_or_post"
NO_ISCHAEMIA_LABEL = "no myocardial ischaemia (balloon baseline or post-occlusion recording)"
STAFF_DATASETS = ("staff_iii", "demo")


def staff_diagnoses(phase: object, inflations: Iterable[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Expected diagnoses of one recording from its phase and its inflation rows."""
    name = str(phase or "").strip()
    if name in NO_ISCHAEMIA_PHASES:
        return [{"id": NO_ISCHAEMIA_ID, "label": NO_ISCHAEMIA_LABEL, "group": MUST_NOT_CALL_GROUP}]
    if name != OCCLUSION_PHASE:
        return []
    arteries: list[str] = []
    for item in inflations or []:
        artery = str(item.get("occluded_artery") or "").strip().upper() if isinstance(item, Mapping) else ""
        if artery and artery not in arteries:
            arteries.append(artery)
    if not arteries:
        raise ValueError("an inflation recording has no occluded artery")
    rows = []
    for artery in arteries:
        if artery not in OCCLUSION_LABELS:
            raise ValueError(f"no occlusion label for artery {artery!r}")
        rows.append({
            "id": f"balloon_occlusion_{artery.lower()}",
            "label": OCCLUSION_LABELS[artery],
            "group": OCCLUSION_GROUP,
        })
    return rows


def apply_to_label(raw: dict[str, Any]) -> bool:
    """Set ``diagnoses`` of one parsed label.json from its ground truth. True when it changed."""
    truth = raw.get("ground_truth") if isinstance(raw.get("ground_truth"), dict) else {}
    if truth.get("crop"):
        # A crop keeps its parent's diagnoses; it carries no inflation rows to derive them from.
        return False
    wanted = staff_diagnoses(truth.get("phase"), truth.get("inflations"))
    if raw.get("diagnoses") == wanted:
        return False
    raw["diagnoses"] = wanted
    return True


def apply_to_datasets(datasets_root: Path) -> list[str]:
    """Rewrite ``diagnoses`` in every STAFF III and demo ``label.json``. Returns changed record paths."""
    changed: list[str] = []
    for name in STAFF_DATASETS:
        records = Path(datasets_root) / name / "records"
        if not records.is_dir():
            continue
        for label_path in sorted(records.glob("*/label.json")):
            raw = json.loads(label_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not apply_to_label(raw):
                continue
            payload = (json.dumps(raw, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            write_path_atomic(label_path, lambda tmp, payload=payload: tmp.write_bytes(payload))
            changed.append(f"{name}/{label_path.parent.name}")
    return changed


def main(argv: Iterable[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m evaluation.staff_labels <datasets root>", file=sys.stderr)
        return 2
    for item in apply_to_datasets(Path(args[0])):
        print(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
