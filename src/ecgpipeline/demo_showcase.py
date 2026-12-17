"""Build the showcase scenario records of the ``demo`` dataset (crops and signal-only twins).

``python -m ecgpipeline demo build-showcase`` (or ``python -m kb.make_demo_showcase``)
reads the parent records that are already committed and writes new records next to
them. The committed records are this tool's output; a test rebuilds into a temporary
folder and compares bytes. Every text edit is data in this file with an assertion
that the source line it edits is the one expected, so a changed source fails loudly.

Out of scope here: no resampling, no filtering. A crop is ``parent[:, start:end]``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ecgpipeline.paths import DATASETS_ROOT, REPO_ROOT
from ecgpipeline.signal_labels import MUST_NOT_CALL_GROUP

DEMO_DATASET = "demo"
SIGNAL_FILE = "signal.npy"
LABEL_FILE = "label.json"
CONTEXT_FILE = "context.txt"
CROP_SECONDS = 10

# The no-ischaemia diagnosis row of a C0 crop. These must equal evaluation.staff_labels.NO_ISCHAEMIA_ID,
# NO_ISCHAEMIA_LABEL and MUST_NOT_CALL_GROUP; that module is layer 1 and cannot be imported from here.
# tests/ecgpipeline/test_demo_showcase.py fails if they drift.
NO_ISCHAEMIA_ID = "no_ischaemia_balloon_baseline_or_post"
NO_ISCHAEMIA_LABEL = "no myocardial ischaemia (balloon baseline or post-occlusion recording)"
NO_ISCHAEMIA_GROUP = MUST_NOT_CALL_GROUP


class ShowcaseError(Exception):
    """Refused to build the showcase records."""


@dataclass(frozen=True)
class CropSpec:
    scenario: str
    crop_id: str
    parent: str
    start_sample: int
    end_sample: int
    patient: str


CROPS: tuple[CropSpec, ...] = (
    CropSpec("A", "039c-t644", "039c", 644000, 654000, "Demo_patient_A"),
    CropSpec("B", "077c-t243", "077c", 243000, 253000, "Demo_patient_B"),
    CropSpec("C", "096c-t378", "096c", 378000, 388000, "Demo_patient_C"),
    CropSpec("C0", "096c-t0", "096c", 0, 10000, "Demo_patient_C"),
    CropSpec("D", "039b-t0", "039b", 0, 10000, "Demo_patient_D"),
)

TWIN_SUFFIX = "-sig"

# Text edits of the crop contexts. Wording belongs to the scenario proposal.
A_ANCHOR = "and a parent who died suddenly in their fifties.\n"
A_EXTRA = "He had a heart attack several years ago."
D_ANCHOR = "Admission note"
D_NOTE = (
    "He has been admitted for a planned procedure on his heart arteries. "
    "He had a heart attack several years ago. "
    "Today he has no chest pain, breathlessness or sweating. "
    "Blood pressure is 128/78 mmHg and the pulse is 68 per minute."
)


# Scenario F: full-context side of ptb_xl/09010_hr. The signal-only side is the existing
# ptb_xl record. Two chest-wall lines of the first proposal were removed on review; the
# guard below refuses them (and any chest-wall wording) in the generated text.
F_RECORD_ID = "09010_hr-ctx"
F_PARENT = ("ptb_xl", "09010_hr")
F_PATIENT = "Demo_patient_F"
F_HEADING = "Emergency department note"
F_NOTE = (
    "Seen in the emergency department with two days of sharp pain on the left side of the chest "
    "that began after he moved furniture.",
    "The pain is not brought on by walking or exertion.",
    "No breathlessness, sweating or fainting.",
    "Treated high blood pressure, non-smoker.",
    "Heart sounds normal, no rub.",
    "Blood pressure 134/80 mmHg, pulse 64 per minute.",
)
F_FORBIDDEN = (
    r"worse when he twists or presses on the chest wall",
    r"tender over the left lower ribs",
    r"tender",
    r"chest wall",
)


def assert_f_note_clean(text: str) -> None:
    """Raise when the F context holds a removed chest-wall line or chest-wall wording (case-insensitive)."""
    for pattern in F_FORBIDDEN:
        if re.search(pattern, text, flags=re.IGNORECASE):
            raise ShowcaseError(f"scenario F context contains removed wording: {pattern!r}")


def f_context_text(parent_context: str) -> str:
    """The ptb_xl age/sex head, then the emergency department note. Guarded."""
    head_lines = parent_context.rstrip("\n").split("\n")
    _require_age_sex_head(parent_context, F_PARENT[1])
    if len(head_lines) != 2:
        raise ShowcaseError(f"{F_PARENT[1]}: context is not exactly the age and sex lines")
    text = "\n".join(head_lines) + "\n\n" + F_HEADING + "\n" + "\n".join(F_NOTE) + "\n"
    assert_f_note_clean(text)
    return text


# Scenario E: the LUDB 55 signal with the Run 12 documents, giveaways removed.
E_RECORD_ID = "E55"
E_PARENT = ("ludb", "55")
E_PATIENT = "Demo_patient_E"
E_FIXTURE = Path("data/demo/E")
E_DOCS_DIR = "documents"
E_SCRUBBED_DOCUMENT = "demo-e-06-cardiology-admission-clerking.txt"
E_SOURCE_LINES = 79

_Edit = tuple[int, str, str | None]
# (line number in the frozen document, expected start of that line, replacement or None to delete).
# A replacement written as ("old text", "new text") inside the tuple below is done by _E_SUBSTITUTIONS.
E_LINE_EDITS: tuple[_Edit, ...] = (
    (4, "Date: 2 November 2026, 13:00 (written after handover to the cath lab team)",
     "Date: 2 November 2026, 13:00 (written after cardiology review)"),
    (40, "12-lead ECG at 11:44, reviewed by me at 11:55: sinus rhythm 62/min. ST elevation",
     "12-lead ECG at 11:44, tracing attached for formal reporting. No previous ECG available for comparison."),
    (44, "- 12:50 (on arrival in the cath lab, before the procedure): 131 ng/L", "- 12:50: 131 ng/L"),
    (45, "The troponin is rising, not stable or falling: a rise of 73 ng/L", None),
    (62, "Anteroseptal STEMI (LAD territory). Ongoing ischaemic-type chest pain", "Assessment pending ECG report."),
    (64, "There is no anaemia, low blood pressure, low oxygen level or fast heart rhythm to suggest a supply-demand mismatch. Pericarditis is unlikely: the pain is not positional or pleuritic and there is no rub.",
     "There is no anaemia, low blood pressure, low oxygen level or fast heart rhythm. The pain is not positional or pleuritic and there is no rub."),
    (66, "Management does not depend on it, but whether this is within 28 days", None),
    (69, "- EMERGENCY: primary PCI pathway. Cath lab activated at 11:58", "- Cardiology review under way."),
    (70, "- Ticagrelor 180 mg loading dose given at 12:05.", None),
    (71, "- Unfractionated heparin intravenously", None),
    (72, "- Procedure findings to follow in the separate procedure note.", None),
    (73, "- Continuous cardiac monitoring. Repeat troponin and ECG after the procedure.", "- Continuous cardiac monitoring."),
)
# (line number, text that must occur exactly once in that line, its replacement)
E_SUBSTITUTIONS: tuple[tuple[int, str, str], ...] = (
    (18, "These dates fall either side of 28 days. The date of the index infarction is therefore not confirmed.",
     "The date of the index infarction is not confirmed."),
    (57, "Cardiac monitoring since 11:45: sinus rhythm throughout. No ventricular", "Cardiac monitoring since 11:45. No ventricular"),
    (76, "- Advise ENT review if nosebleeds recur after ticagrelor is restarted.", "- Advise ENT review if nosebleeds recur."),
    (77, "atorvastatin 80 mg. Hold metformin around contrast.", "atorvastatin 80 mg. Hold metformin."),
)
# What the scrubbed set must still hold: the planted date conflict and the raw troponin values.
E_KEPT = (
    ("demo-e-03-nursing-note-collateral-history-a.txt", "30 September 2026"),
    ("demo-e-04-nursing-note-collateral-history-b.txt", "9 October 2026"),
    (E_SCRUBBED_DOCUMENT, "58 ng/L"),
    (E_SCRUBBED_DOCUMENT, "131 ng/L"),
)
# The giveaway grep: a hit in any document the agent can read, or any ludb/55 label string, fails the build.
E_GIVEAWAYS = (
    r"\bLAD\b", r"STEMI", r"ST elevation", r"ST-elevation", r"reciprocal", r"rising", r"ischaemic-type",
    r"primary PCI", r"anteroseptal", r"stent thrombosis", r"reinfarction", r"28 day", r"rise of", r"126%",
    r"cath lab", r"loading dose", r"heparin", r"procedure", r"contrast", r"repeat troponin", r"supply-demand",
    r"Pericarditis is unlikely",
)


def scrub_cardiology_note(text: str) -> str:
    """Apply the listed edits to the frozen cardiology admission note. Each source line is asserted first."""
    lines = text.split("\n")
    if len(lines) != E_SOURCE_LINES + 1 or lines[-1] != "":
        raise ShowcaseError(f"{E_SCRUBBED_DOCUMENT}: expected {E_SOURCE_LINES} newline-terminated lines")
    for number, old, new in E_SUBSTITUTIONS:
        line = lines[number - 1]
        if line.count(old) != 1:
            raise ShowcaseError(f"{E_SCRUBBED_DOCUMENT} line {number}: expected text not found exactly once")
        lines[number - 1] = line.replace(old, new)
    deleted: set[int] = set()
    for number, expected, new in E_LINE_EDITS:
        line = lines[number - 1]
        if not line.startswith(expected):
            raise ShowcaseError(f"{E_SCRUBBED_DOCUMENT} line {number}: expected line not found")
        if new is None:
            deleted.add(number)
        else:
            lines[number - 1] = new
    return "\n".join(line for number, line in enumerate(lines, 1) if number not in deleted)


def assert_e55_clean(documents: dict[str, str], label_strings: list[str]) -> None:
    """Raise on a giveaway phrase or a ludb/55 label string in any text the agent can read, or on a lost fact."""
    for name, text in documents.items():
        for pattern in E_GIVEAWAYS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                raise ShowcaseError(f"{name}: giveaway {pattern!r}")
        for label in label_strings:
            if label.lower() in text.lower():
                raise ShowcaseError(f"{name}: contains the label string {label!r}")
    for name, needle in E_KEPT:
        if needle not in documents.get(name, ""):
            raise ShowcaseError(f"{name}: {needle!r} must be kept")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _clip(item: dict[str, Any], start: int, end: int) -> dict[str, Any] | None:
    lo = max(int(item["start_sample"]), start)
    hi = min(int(item["end_sample"]), end)
    if lo >= hi:
        return None
    clipped = dict(item)
    clipped["start_sample"] = lo - start
    clipped["end_sample"] = hi - start
    return clipped


def crop_label(parent_label: dict[str, Any], spec: CropSpec) -> dict[str, Any]:
    """The parent label with only the changes a crop needs. See the PR for the field list."""
    start, end = spec.start_sample, spec.end_sample
    label = json.loads(json.dumps(parent_label))
    truth = label.get("ground_truth")
    if not isinstance(truth, dict):
        raise ShowcaseError(f"{spec.parent}: label has no ground_truth block")
    if int(label["n_samples"]) < end:
        raise ShowcaseError(f"{spec.parent}: record is shorter than the crop end {end}")
    label["record_id"] = spec.crop_id
    label["n_samples"] = end - start
    truth["regions"] = [c for c in (_clip(x, start, end) for x in truth.get("regions", [])) if c]
    truth["territories"] = [c for c in (_clip(x, start, end) for x in truth.get("territories", [])) if c]
    truth["events"] = [
        dict(x, sample=int(x["sample"]) - start)
        for x in truth.get("events", [])
        if start <= int(x["sample"]) < end
    ]
    for key in ("regions", "territories", "events"):
        if not truth[key]:
            del truth[key]
    # Parent time frame only: the crop is a window of its own.
    for key in ("inflations", "phase_slot"):
        truth.pop(key, None)
    truth["duration_s"] = (end - start) / label["fs"]
    if spec.scenario == "C0":
        # The parent phase and artery describe the balloon inflation later in the record.
        truth["phase"] = "pre_inflation"
        # The parent diagnosis is the later balloon occlusion; the window itself has no ischaemia.
        label["diagnoses"] = [
            {"id": NO_ISCHAEMIA_ID, "label": NO_ISCHAEMIA_LABEL, "group": NO_ISCHAEMIA_GROUP}
        ]
        for key in ("occluded_artery", "occluded_artery_raw"):
            truth.pop(key, None)
    truth["crop"] = {
        "source_record": spec.parent,
        "start_sample": start,
        "end_sample": end,
        "source_n_samples": parent_label["n_samples"],
    }
    return label


def crop_context(spec: CropSpec, parent_context: str) -> str:
    """Context of a crop. B, C and C0 keep the parent text; A and D carry one edit each."""
    if spec.scenario == "A":
        if parent_context.count(A_ANCHOR) != 1:
            raise ShowcaseError(f"{spec.parent}: context line before the added sentence not found exactly once")
        text = parent_context.replace(A_ANCHOR, A_ANCHOR + A_EXTRA + "\n")
        if A_EXTRA not in text:
            raise ShowcaseError("scenario A sentence missing after the edit")
        return text
    if spec.scenario == "D":
        if parent_context.count(D_ANCHOR) != 1:
            raise ShowcaseError(f"{spec.parent}: 'Admission note' heading not found exactly once")
        head = parent_context.split(D_ANCHOR)[0]
        _require_age_sex_head(head, spec.parent)
        return head + D_ANCHOR + "\n" + D_NOTE + "\n"
    return parent_context


def _require_age_sex_head(text: str, owner: str) -> list[str]:
    lines = text.split("\n")
    if len(lines) < 2 or not lines[0].startswith("age:") or not lines[1].startswith("sex:"):
        raise ShowcaseError(f"{owner}: context does not start with 'age:' and 'sex:' lines")
    return lines[:2]


def twin_context(parent_context: str, owner: str) -> str:
    """The signal-only twin sees age and sex only: the first two lines of the parent context."""
    return "\n".join(_require_age_sex_head(parent_context, owner)) + "\n"


@dataclass(frozen=True)
class Roots:
    datasets: Path
    out_dataset: Path

    @property
    def demo_src(self) -> Path:
        return self.datasets / DEMO_DATASET

    def record_src(self, dataset: str, record: str) -> Path:
        return self.datasets / dataset / "records" / record


def _build_crops(roots: Roots) -> tuple[list[str], list[dict[str, str]]]:
    parent_rows = {r["record_id"]: r for r in _read_rows(roots.demo_src / "records.csv")[1]}
    written: list[str] = []
    rows: list[dict[str, str]] = []
    for spec in CROPS:
        parent_dir = roots.record_src(DEMO_DATASET, spec.parent)
        signal = np.load(parent_dir / SIGNAL_FILE, mmap_mode="r")
        if signal.dtype != np.float64 or signal.ndim != 2 or signal.shape[1] < spec.end_sample:
            raise ShowcaseError(f"{spec.parent}: unexpected signal {signal.dtype} {signal.shape}")
        parent_label = _read_json(parent_dir / LABEL_FILE)
        parent_context = _read_text(parent_dir / CONTEXT_FILE)
        label = crop_label(parent_label, spec)
        crop_dir = roots.out_dataset / "records" / spec.crop_id
        twin_id = spec.crop_id + TWIN_SUFFIX
        twin_dir = roots.out_dataset / "records" / twin_id
        crop_dir.mkdir(parents=True, exist_ok=True)
        twin_dir.mkdir(parents=True, exist_ok=True)
        np.save(crop_dir / SIGNAL_FILE, np.ascontiguousarray(signal[:, spec.start_sample : spec.end_sample]))
        _write_json(crop_dir / LABEL_FILE, label)
        _write_text(crop_dir / CONTEXT_FILE, crop_context(spec, parent_context))
        # The twin is derived from its crop: the same signal bytes and label, the age/sex lines only.
        shutil.copyfile(crop_dir / SIGNAL_FILE, twin_dir / SIGNAL_FILE)
        _write_json(twin_dir / LABEL_FILE, dict(_read_json(crop_dir / LABEL_FILE), record_id=twin_id))
        _write_text(twin_dir / CONTEXT_FILE, twin_context(parent_context, spec.parent))
        for record_id in (spec.crop_id, twin_id):
            row = dict(parent_rows[spec.parent])
            row.update(
                record_id=record_id,
                patient_id=spec.patient,
                source_record=spec.parent,
                n_samples=str(spec.end_sample - spec.start_sample),
                duration_s=str((spec.end_sample - spec.start_sample) / 1000),
            )
            if spec.scenario == "C0":
                row.update(phase="pre_inflation", occluded_artery="")
            rows.append(row)
        written += [spec.crop_id, twin_id]
    return written, rows


def _build_f(roots: Roots, columns: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    parent = roots.record_src(*F_PARENT)
    out = roots.out_dataset / "records" / F_RECORD_ID
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(parent / SIGNAL_FILE, out / SIGNAL_FILE)
    label = _read_json(parent / LABEL_FILE)
    if not isinstance(label.get("ground_truth"), dict):
        raise ShowcaseError(f"{F_PARENT[1]}: label has no ground_truth block")
    label["record_id"] = F_RECORD_ID
    label["ground_truth"]["source"] = {"dataset": F_PARENT[0], "record_id": F_PARENT[1]}
    _write_json(out / LABEL_FILE, label)
    _write_text(out / CONTEXT_FILE, f_context_text(_read_text(parent / CONTEXT_FILE)))
    row = {column: "" for column in columns}
    row.update(
        record_id=F_RECORD_ID,
        patient_id=F_PATIENT,
        source_dataset=F_PARENT[0],
        source_record=F_PARENT[1],
        fs=str(label["fs"]),
        n_samples=str(label["n_samples"]),
        duration_s=str(label["n_samples"] / label["fs"]),
    )
    return [F_RECORD_ID], [row]


def _build_e55(roots: Roots, columns: list[str], fixture: Path) -> tuple[list[str], list[dict[str, str]]]:
    parent = roots.record_src(*E_PARENT)
    out = roots.out_dataset / "records" / E_RECORD_ID
    (out / E_DOCS_DIR).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(parent / SIGNAL_FILE, out / SIGNAL_FILE)
    shutil.copyfile(parent / CONTEXT_FILE, out / CONTEXT_FILE)
    label = _read_json(parent / LABEL_FILE)
    label["record_id"] = E_RECORD_ID
    label.setdefault("ground_truth", {})["source"] = {"dataset": E_PARENT[0], "record_id": E_PARENT[1]}
    _write_json(out / LABEL_FILE, label)
    entry = _read_json(fixture / "patient_entry.json")
    texts: dict[str, str] = {}
    index: list[dict[str, str]] = []
    for doc in entry["documents"]:
        file_name = Path(doc["link"]).name
        text = _read_text(fixture / "uploaded" / doc["link"])
        if file_name == E_SCRUBBED_DOCUMENT:
            text = scrub_cardiology_note(text)
        _write_text(out / E_DOCS_DIR / file_name, text)
        texts[file_name] = text
        index.append({"file": file_name, "name": doc["name"]})
    if E_SCRUBBED_DOCUMENT not in texts:
        raise ShowcaseError(f"{E_SCRUBBED_DOCUMENT} is not listed in patient_entry.json")
    _write_json(out / E_DOCS_DIR / "index.json", index)
    texts["context.txt"] = _read_text(out / CONTEXT_FILE)
    assert_e55_clean(texts, [str(d["label"]) for d in label.get("diagnoses", [])])
    row = {column: "" for column in columns}
    row.update(
        record_id=E_RECORD_ID,
        patient_id=E_PATIENT,
        source_dataset=E_PARENT[0],
        source_record=E_PARENT[1],
        fs=str(label["fs"]),
        n_samples=str(label["n_samples"]),
        duration_s=str(label["n_samples"] / label["fs"]),
    )
    return [E_RECORD_ID], [row]


def _read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def generated_record_ids() -> list[str]:
    ids: list[str] = []
    for spec in CROPS:
        ids += [spec.crop_id, spec.crop_id + TWIN_SUFFIX]
    ids += [F_RECORD_ID, E_RECORD_ID]
    return ids


def build_showcase(
    out_dataset: Path | None = None,
    *,
    datasets_root: Path | None = None,
    force: bool = False,
    e_fixture: Path | None = None,
) -> list[str]:
    """Write the generated records into ``out_dataset`` and return their ids.

    ``datasets_root`` holds the parents (``demo``, and the other datasets later parts read).
    ``e_fixture`` is the frozen Run 12 folder whose documents E55 copies (default ``data/demo/E``).
    ``out_dataset`` defaults to ``<datasets_root>/demo``. A record folder that already exists
    is refused unless ``force``; no other record is touched. ``records.csv`` is rewritten from the
    parent rows plus the generated rows.
    """
    datasets = Path(datasets_root) if datasets_root is not None else DATASETS_ROOT
    out = Path(out_dataset) if out_dataset is not None else datasets / DEMO_DATASET
    roots = Roots(datasets=datasets, out_dataset=out)
    ids = generated_record_ids()
    existing = [i for i in ids if (out / "records" / i).exists()]
    if existing and not force:
        raise ShowcaseError(f"records exist (pass --force to rebuild them): {', '.join(existing)}")
    for record_id in existing:
        shutil.rmtree(out / "records" / record_id)
    (out / "records").mkdir(parents=True, exist_ok=True)
    columns, source_rows = _read_rows(roots.demo_src / "records.csv")
    kept = [r for r in source_rows if r["record_id"] not in set(ids)]
    written, new_rows = _build_crops(roots)
    f_ids, f_rows = _build_f(roots, columns)
    written += f_ids
    new_rows += f_rows
    e_ids, e_rows = _build_e55(roots, columns, Path(e_fixture) if e_fixture is not None else REPO_ROOT / E_FIXTURE)
    written += e_ids
    new_rows += e_rows
    if written != ids:
        raise ShowcaseError("generated record ids differ from the declared ids")
    if out != roots.demo_src and not (out / "dataset.json").exists():
        shutil.copyfile(roots.demo_src / "dataset.json", out / "dataset.json")
    with (out / "records.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept + new_rows)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build-showcase",
        description="Build the showcase crops and twins of the demo dataset from the committed parents.",
    )
    parser.add_argument("--out", default="", help="Output dataset folder. Default: <datasets>/demo")
    parser.add_argument("--datasets", default="", help="Datasets root holding the parents. Default: data/datasets")
    parser.add_argument("--force", action="store_true", help="Rebuild records that already exist")
    args = parser.parse_args(argv)
    try:
        written = build_showcase(
            Path(args.out) if args.out else None,
            datasets_root=Path(args.datasets) if args.datasets else None,
            force=bool(args.force),
        )
    except (ShowcaseError, OSError) as exc:
        print(f"build-showcase: {exc}")
        return 2
    print("\n".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
