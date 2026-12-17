"""Load the committed demo fixture for patient E into the app stores (STA-342).

The fixture under ``data/demo/E/`` is read-only on master. Loading is one copy
into ``data/uploaded`` and ``data/generated``. The loader refuses when the
active KB hash differs from ``meta.json`` / the README.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ecgpipeline.paths import GENERATED_ROOT, REPO_ROOT, UPLOADED_ROOT

CASE_ID = "E"
FIXTURE_REL = Path("data/demo") / CASE_ID
META_NAME = "meta.json"
PATIENT_ENTRY_NAME = "patient_entry.json"
EXPECTED_KB_HASH = "kb1:68531e4f7f391e9a"


class DemoFixtureError(Exception):
    """Refused to load the demo fixture."""


def fixture_dir(root: Path | None = None) -> Path:
    return (Path(root) if root is not None else REPO_ROOT) / FIXTURE_REL


def load_meta(case_dir: Path | None = None) -> dict[str, Any]:
    folder = Path(case_dir) if case_dir is not None else fixture_dir()
    path = folder / META_NAME
    if not path.is_file():
        raise DemoFixtureError(f"missing {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DemoFixtureError(f"unreadable {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DemoFixtureError(f"{path} must be a JSON object")
    return payload


def expected_kb_hash(case_dir: Path | None = None) -> str:
    meta = load_meta(case_dir)
    value = str(meta.get("kb_hash") or "").strip()
    if not value:
        raise DemoFixtureError("meta.json is missing kb_hash")
    return value


def _copy_tree(src: Path, dest: Path) -> int:
    """Copy files from ``src`` into ``dest``. Returns the number of files written."""
    if not src.is_dir():
        raise DemoFixtureError(f"missing fixture tree {src}")
    count = 0
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        count += 1
    return count


def _upsert_patient(uploaded_root: Path, entry: dict[str, Any]) -> None:
    registry_path = Path(uploaded_root) / "patients.json"
    if registry_path.is_file():
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DemoFixtureError(f"unreadable {registry_path}: {exc}") from exc
    else:
        registry = {"schema_version": 1, "patients": []}
    if not isinstance(registry, dict):
        raise DemoFixtureError(f"{registry_path} must be a JSON object")
    patients = registry.get("patients")
    if not isinstance(patients, list):
        patients = []
        registry["patients"] = patients
    patient_id = str(entry.get("id") or "").strip()
    if not patient_id:
        raise DemoFixtureError("patient_entry.json is missing id")
    replaced = False
    for index, row in enumerate(patients):
        if isinstance(row, dict) and str(row.get("id") or "") == patient_id:
            patients[index] = dict(entry)
            replaced = True
            break
    if not replaced:
        patients.append(dict(entry))
    registry.setdefault("schema_version", 1)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def load_demo_fixture(
    *,
    active_kb_hash: str,
    case_dir: Path | None = None,
    uploaded_root: Path | None = None,
    generated_root: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Copy ``data/demo/E`` into the normal uploaded and generated stores.

    Refuses when ``active_kb_hash`` differs from the fixture's ``kb_hash``.
    Makes no network calls and never reads ``API_KEY``.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    folder = Path(case_dir) if case_dir is not None else (root / FIXTURE_REL)
    if not folder.is_dir():
        raise DemoFixtureError(f"fixture folder missing: {folder}")
    meta = load_meta(folder)
    expected = str(meta.get("kb_hash") or "").strip()
    if not expected:
        raise DemoFixtureError("meta.json is missing kb_hash")
    live = str(active_kb_hash or "").strip()
    if live != expected:
        raise DemoFixtureError(
            f"active KB hash {live!r} does not match demo fixture {expected!r}; "
            "build or select run_20261028_175641_sex_enum (python -m kb.make_sex_enum_kb) first"
        )

    uploaded = Path(uploaded_root) if uploaded_root is not None else UPLOADED_ROOT
    generated = Path(generated_root) if generated_root is not None else GENERATED_ROOT
    entry_path = folder / PATIENT_ENTRY_NAME
    if not entry_path.is_file():
        raise DemoFixtureError(f"missing {entry_path}")
    try:
        entry = json.loads(entry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DemoFixtureError(f"unreadable {entry_path}: {exc}") from exc
    if not isinstance(entry, dict):
        raise DemoFixtureError("patient_entry.json must be a JSON object")

    uploaded_files = _copy_tree(folder / "uploaded", uploaded)
    generated_files = _copy_tree(folder / "generated", generated)
    _upsert_patient(uploaded, entry)

    return {
        "case_id": str(meta.get("case_id") or CASE_ID),
        "patient_id": str(entry.get("id") or ""),
        "kb_hash": expected,
        "uploaded_root": str(uploaded),
        "generated_root": str(generated),
        "uploaded_files": uploaded_files,
        "generated_files": generated_files,
        "reasoning_run_id": str(meta.get("reasoning_run_id") or ""),
        "commit": str(meta.get("commit") or ""),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``python -m ecgpipeline.demo_fixture --kb-hash kb1:...``."""
    import argparse

    parser = argparse.ArgumentParser(description="Load data/demo/E into the app stores (STA-342)")
    parser.add_argument(
        "--kb-hash",
        required=True,
        help="Active KB hash (must match the fixture meta.json)",
    )
    parser.add_argument("--fixture", default="", help="Override fixture directory")
    parser.add_argument("--uploaded-root", default="", help="Override data/uploaded")
    parser.add_argument("--generated-root", default="", help="Override data/generated")
    args = parser.parse_args(argv)
    try:
        result = load_demo_fixture(
            active_kb_hash=str(args.kb_hash),
            case_dir=Path(args.fixture) if args.fixture else None,
            uploaded_root=Path(args.uploaded_root) if args.uploaded_root else None,
            generated_root=Path(args.generated_root) if args.generated_root else None,
        )
    except DemoFixtureError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
