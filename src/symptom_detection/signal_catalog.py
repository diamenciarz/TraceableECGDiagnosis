"""ECG recordings on disk: ``uploaded/<patient>/<signal>/{signal.npy,label.json,context.txt}``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException, status

from ecgpipeline.paths import (
    UPLOADED_CONTEXT_FILENAME,
    UPLOADED_CONTEXT_ORIGINAL_FILENAME,
    UPLOADED_LABEL_FILENAME,
    UPLOADED_SIGNAL_FILENAME,
)
from ecgpipeline.signal_ids import is_safe_component, parse_signal_id

SIGNAL_FILENAME = UPLOADED_SIGNAL_FILENAME
LABEL_FILENAME = UPLOADED_LABEL_FILENAME
CONTEXT_FILENAME = UPLOADED_CONTEXT_FILENAME
CONTEXT_ORIGINAL_FILENAME = UPLOADED_CONTEXT_ORIGINAL_FILENAME
CONTEXT_FORMAT_FILENAME = "context.format"

_SKIP_DATASET_NAMES = {"documents"}
PREFERRED_SIGNAL_ID = "uploaded:ptb_xl/00400_hr"
_PREFERRED_CANDIDATES = ("dataset:ptb_xl/00400_hr", PREFERRED_SIGNAL_ID)


@dataclass(frozen=True)
class SignalRecord:
    kind: str
    dataset: str
    name: str
    npy_path: Path | None
    json_path: Path | None
    context_path: Path | None = None

    @property
    def signal_id(self) -> str:
        return encode_signal_id(self.kind, self.dataset, self.name)

    @property
    def selectable(self) -> bool:
        return self.npy_path is not None and self.json_path is not None

    @property
    def has_context(self) -> bool:
        return self.context_path is not None and self.context_path.is_file()

    @property
    def corrupt_reason(self) -> str | None:
        if self.npy_path is None and self.json_path is None:
            return "signal missing"
        if self.npy_path is None:
            return "signal missing"
        if self.json_path is None:
            return "label missing"
        return None

    def to_api(self) -> dict:
        payload = {
            "name": self.name,
            "dataset": self.dataset,
            "source_kind": self.kind,
            "signal_id": self.signal_id if self.selectable else None,
            "selectable": self.selectable,
            "label": self.name,
            "relative_path": _record_relative_path(self.kind, self.dataset, self.name),
            "has_context": self.has_context,
        }
        if self.corrupt_reason:
            payload["corrupt_reason"] = self.corrupt_reason
        return payload


def _record_relative_path(kind: str, dataset: str, name: str) -> str:
    if kind == "dataset":
        return f"datasets/{dataset}/records/{name}"
    return f"{kind}/{dataset}/{name}"


def encode_signal_id(kind: str, dataset: str, name: str) -> str:
    return f"{kind}:{dataset}/{name}"


def decode_signal_id(signal_id: str) -> tuple[str, str, str]:
    try:
        sid = parse_signal_id(signal_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return sid.kind, sid.group, sid.name


def sanitize_dataset_name(raw: str) -> str:
    name = (raw or "").strip()
    if not name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dataset name is required",
        )
    _require_safe(name, "dataset")
    return name


def _require_safe(value: str, label: str) -> None:
    if not is_safe_component(value):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} '{value}'",
        )


def recording_dir(root: Path, dataset: str, name: str) -> Path:
    return Path(root) / dataset / name


def npy_path(root: Path, dataset: str, name: str) -> Path:
    return recording_dir(root, dataset, name) / SIGNAL_FILENAME


def json_path(root: Path, dataset: str, name: str) -> Path:
    return recording_dir(root, dataset, name) / LABEL_FILENAME


def context_path(root: Path, dataset: str, name: str) -> Path:
    return recording_dir(root, dataset, name) / CONTEXT_FILENAME


def context_original_path(root: Path, dataset: str, name: str) -> Path:
    return recording_dir(root, dataset, name) / CONTEXT_ORIGINAL_FILENAME


def context_format_path(root: Path, dataset: str, name: str) -> Path:
    """Sibling of ``context.txt`` recording the upload format (markdown, pdf, text, docx)."""
    return recording_dir(root, dataset, name) / CONTEXT_FORMAT_FILENAME


def _record_at(kind: str, root: Path, dataset: str, name: str) -> SignalRecord:
    npy = npy_path(root, dataset, name)
    js = json_path(root, dataset, name)
    ctx = context_path(root, dataset, name)
    return SignalRecord(
        kind=kind,
        dataset=dataset,
        name=name,
        npy_path=npy if npy.is_file() else None,
        json_path=js if js.is_file() else None,
        context_path=ctx if ctx.is_file() else None,
    )


def _scan_kind(kind: str, root: Path) -> list[SignalRecord]:
    if not root.exists():
        return []
    records: list[SignalRecord] = []
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        dataset = dataset_dir.name
        if dataset in _SKIP_DATASET_NAMES or not is_safe_component(dataset):
            continue
        for signal_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
            name = signal_dir.name
            if not is_safe_component(name):
                continue
            npy = signal_dir / SIGNAL_FILENAME
            js = signal_dir / LABEL_FILENAME
            ctx = signal_dir / CONTEXT_FILENAME
            if not npy.is_file() and not js.is_file() and not ctx.is_file():
                continue
            records.append(
                SignalRecord(
                    kind=kind,
                    dataset=dataset,
                    name=name,
                    npy_path=npy if npy.is_file() else None,
                    json_path=js if js.is_file() else None,
                    context_path=ctx if ctx.is_file() else None,
                )
            )
    return records


def _scan_datasets(root: Path) -> list[SignalRecord]:
    """``data/datasets/<name>/records/<id>/`` (STA-278), kind ``dataset``."""
    if not root.is_dir():
        return []
    records: list[SignalRecord] = []
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        dataset = dataset_dir.name
        if dataset.startswith(".") or not is_safe_component(dataset):
            continue
        records_dir = dataset_dir / "records"
        if not records_dir.is_dir():
            continue
        for signal_dir in sorted(path for path in records_dir.iterdir() if path.is_dir()):
            name = signal_dir.name
            if name.startswith(".") or not is_safe_component(name):
                continue
            npy = signal_dir / SIGNAL_FILENAME
            js = signal_dir / LABEL_FILENAME
            ctx = signal_dir / CONTEXT_FILENAME
            if not npy.is_file() and not js.is_file() and not ctx.is_file():
                continue
            records.append(
                SignalRecord(
                    kind="dataset",
                    dataset=dataset,
                    name=name,
                    npy_path=npy if npy.is_file() else None,
                    json_path=js if js.is_file() else None,
                    context_path=ctx if ctx.is_file() else None,
                )
            )
    return records


def list_records(
    builtin_root: Path,
    uploaded_root: Path,
    datasets_root: Path | None = None,
) -> list[SignalRecord]:
    del builtin_root
    records = _scan_kind("uploaded", uploaded_root)
    if datasets_root is not None:
        records.extend(_scan_datasets(datasets_root))
    return records


def _datasets_root() -> Path:
    from ecgpipeline import paths as pathmod

    return pathmod.DATASETS_ROOT


def find_record(signal_id: str, builtin_root: Path, uploaded_root: Path) -> SignalRecord:
    del builtin_root
    kind, dataset, name = decode_signal_id(signal_id)
    if kind == "dataset":
        folder = _datasets_root() / dataset / "records" / name
        npy = folder / SIGNAL_FILENAME
        js = folder / LABEL_FILENAME
        ctx = folder / CONTEXT_FILENAME
        record = SignalRecord(
            kind=kind,
            dataset=dataset,
            name=name,
            npy_path=npy if npy.is_file() else None,
            json_path=js if js.is_file() else None,
            context_path=ctx if ctx.is_file() else None,
        )
    elif kind != "uploaded":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Signal '{signal_id}' is not selectable (signal missing)",
        )
    else:
        record = _record_at(kind, uploaded_root, dataset, name)
    if not record.selectable:
        missing = record.corrupt_reason or "signal missing"
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Signal '{signal_id}' is not selectable ({missing})",
        )
    return record


def _default_signal_id(records: list[SignalRecord]) -> str | None:
    selectable = [item for item in records if item.selectable]
    by_id = {item.signal_id: item for item in selectable}
    for candidate in _PREFERRED_CANDIDATES:
        if candidate in by_id:
            return candidate
    return selectable[0].signal_id if selectable else None


def _grouped(records: list[SignalRecord]) -> list[dict]:
    by_dataset: dict[str, list[SignalRecord]] = {}
    for record in records:
        by_dataset.setdefault(record.dataset, []).append(record)
    return [
        {"name": dataset, "records": [item.to_api() for item in items]}
        for dataset, items in by_dataset.items()
    ]


def list_signal_tree(
    builtin_root: Path,
    uploaded_root: Path,
    datasets_root: Path | None = None,
) -> dict:
    records = list_records(builtin_root, uploaded_root, datasets_root)
    selectable = [item for item in records if item.selectable]
    default_id = _default_signal_id(records)
    roots = []
    uploaded_records = [item for item in records if item.kind == "uploaded"]
    dataset_records = [item for item in records if item.kind == "dataset"]
    if uploaded_records or not dataset_records:
        roots.append({"kind": "uploaded", "datasets": _grouped(uploaded_records)})
    if dataset_records:
        roots.append({"kind": "dataset", "datasets": _grouped(dataset_records)})
    signals = [
        {
            "signal_id": item.signal_id,
            "source_kind": item.kind,
            "label": f"{item.kind}/{item.dataset}/{item.name}",
            "relative_path": _record_relative_path(item.kind, item.dataset, item.name),
            "dataset": item.dataset,
            "name": item.name,
            "has_context": item.has_context,
        }
        for item in selectable
    ]
    return {
        "roots": roots,
        "signals": signals,
        "default_signal_id": default_id,
    }
