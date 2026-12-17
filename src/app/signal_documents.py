"""Shared patient-context documents under data/uploaded/documents/."""

from __future__ import annotations

import hashlib
import re
from io import BytesIO
from pathlib import Path
from typing import Any

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
TEXT_SUFFIXES = {".txt", ".md"}
DOCUMENT_SUFFIXES = TEXT_SUFFIXES | {".pdf"}


def documents_root(uploaded_root: Path) -> Path:
    return Path(uploaded_root) / "documents"


def sanitize_doc_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = _SAFE.sub("_", stem).strip("._-") or "document"
    return cleaned[:80]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pdf_text(data: bytes) -> str:
    """Plain text of a PDF. Empty when the pages have no extractable text."""
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is required to read PDFs") from exc
    chunks: list[str] = []
    with pdfplumber.open(BytesIO(data)) as doc:
        for page in doc.pages:
            chunks.append(page.extract_text() or "")
    return "\n\n".join(chunk.strip() for chunk in chunks if chunk and chunk.strip())


def store_document(uploaded_root: Path, filename: str, data: bytes) -> dict[str, str]:
    """Store the original bytes and return pointers ``{name, link, text_link}``.

    ``text_link`` is the file the reasoning agent reads. For a PDF it is a
    sibling ``.extract.txt`` produced with pdfplumber, not the PDF itself.
    """
    if not data:
        raise ValueError("Uploaded document is empty")
    root = documents_root(uploaded_root)
    root.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename).suffix.lower()
    if suffix not in DOCUMENT_SUFFIXES:
        raise ValueError("Only .txt, .md, and .pdf documents can be uploaded")
    stem = sanitize_doc_stem(filename)
    dest = root / f"{stem}{suffix}"
    incoming = _digest(data)
    if dest.is_file():
        existing = dest.read_bytes()
        if _digest(existing) == incoming:
            _snapshot_text_original(dest, existing)
            return _stored_row(dest, data)
        index = 2
        while True:
            dest = root / f"{stem}_{index}{suffix}"
            if not dest.is_file():
                break
            if _digest(dest.read_bytes()) == incoming:
                _snapshot_text_original(dest, dest.read_bytes())
                return _stored_row(dest, data)
            index += 1
    dest.write_bytes(data)
    created_original = False
    try:
        if suffix in TEXT_SUFFIXES and not original_sidecar(dest).is_file():
            original_sidecar(dest).write_bytes(data)
            created_original = True
        return _stored_row(dest, data)
    except Exception:
        dest.unlink(missing_ok=True)
        if created_original:
            original_sidecar(dest).unlink(missing_ok=True)
        raise


def _extract_path(pdf_path: Path) -> Path:
    return pdf_path.with_name(f"{pdf_path.stem}.extract.txt")


def original_sidecar(path: Path) -> Path:
    """Upload snapshot for a text file. PDFs keep their original bytes instead."""
    return path.with_name(path.name + ".original")


def _snapshot_text_original(path: Path, data: bytes) -> None:
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return
    sidecar = original_sidecar(path)
    if not sidecar.is_file():
        sidecar.write_bytes(data)


def _stored_row(dest: Path, data: bytes) -> dict[str, str]:
    link = f"documents/{dest.name}"
    if dest.suffix.lower() != ".pdf":
        return {"name": dest.stem, "link": link, "text_link": link}
    extract = _extract_path(dest)
    text = extract_pdf_text(data)
    extract.write_text(text, encoding="utf-8")
    row = {"name": dest.stem, "link": link, "text_link": f"documents/{extract.name}"}
    if not text.strip():
        row["warning"] = "This PDF has no extractable text."
    return row


def save_document_text(uploaded_root: Path, link: str, text: str) -> str:
    """Overwrite the readable text. The uploaded bytes stay available for reset.

    A PDF keeps its bytes. The edit is written to the sibling extract. A text
    file copies its current bytes to ``name.original`` once, then stores the
    new text. An empty string is a real save.
    """
    path = resolve_document(uploaded_root, link)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        _extract_path(path).write_text(text, encoding="utf-8")
        return text
    if suffix not in TEXT_SUFFIXES:
        raise ValueError("Only .txt, .md, and .pdf documents can be edited")
    _snapshot_text_original(path, path.read_bytes())
    path.write_text(text, encoding="utf-8")
    return text


def reset_document_text(uploaded_root: Path, link: str) -> str:
    """Restore the uploaded text. A PDF is extracted again; its bytes stay."""
    path = resolve_document(uploaded_root, link)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = extract_pdf_text(path.read_bytes())
        _extract_path(path).write_text(text, encoding="utf-8")
        return text
    if suffix not in TEXT_SUFFIXES:
        raise ValueError("Only .txt, .md, and .pdf documents can be edited")
    sidecar = original_sidecar(path)
    if not sidecar.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    data = sidecar.read_bytes()
    path.write_bytes(data)
    return data.decode("utf-8", errors="replace")


def resolve_document(uploaded_root: Path, link: str) -> Path:
    name = Path(str(link).replace("\\", "/")).name
    path = documents_root(uploaded_root) / name
    if not path.is_file():
        raise FileNotFoundError(link)
    return path


def merge_subject_documents(label: dict[str, Any] | None, docs: list[dict[str, str]]) -> dict[str, Any]:
    """Attach document links on top-level ``documents``.

    ``label`` is a recording label. A list nested under ``subject`` is lifted.
    ``subject`` is not written.
    """
    merged = dict(label or {})
    subject = merged.pop("subject", None)
    nested = None
    if isinstance(subject, dict) and "documents" in subject:
        nested = subject.get("documents")
    existing = merged.get("documents")
    if not isinstance(existing, list):
        existing = nested if isinstance(nested, list) else []
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    if isinstance(existing, list):
        for item in existing:
            if not isinstance(item, dict):
                continue
            link = str(item.get("link") or "")
            name = str(item.get("name") or Path(link).stem)
            if link and link not in seen:
                rows.append({"name": name, "link": link})
                seen.add(link)
    for item in docs:
        link = str(item.get("link") or "")
        if not link or link in seen:
            continue
        rows.append({"name": str(item.get("name") or Path(link).stem), "link": link})
        seen.add(link)
    merged["documents"] = rows
    return merged
