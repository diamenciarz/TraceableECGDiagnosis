"""Extractor file routes use a temporary package, never data/literature."""

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from ecgpipeline.paths import REPO_ROOT
from literature.docx_split import write_interface_py
from literature.extractor.docx_io import write_docx

client = TestClient(app)

FOURTH = "Fourth_Definition_of_MI_2018"
WELLENS = "ECG_Emergency_Decision_Making"
_REAL_V2 = REPO_ROOT / "data" / "literature" / FOURTH / "generated_documents" / "V2"
_REAL_NAMES = ("page_objects.json", "book_documents.jsonl", "raw_source.docx", "source.docx")


def _pdf(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(2, 2))
    figure.text(0.2, 0.5, "synthetic page")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="pdf")
    plt.close(figure)


def _use_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr("app.extractor_service.LITERATURE_ROOT", tmp_path)
    return tmp_path


def _fourth(root: Path) -> Path:
    version = root / FOURTH / "generated_documents" / "V2"
    version.mkdir(parents=True)
    write_docx(version / "raw_source.docx", "PAGE body line\nalpha threshold is 1 mm.")
    write_docx(version / "source.docx", "# Thresholds\nalpha threshold is 1 mm.")
    write_interface_py(version, "Synthetic guideline")
    (version / "book_documents.jsonl").write_text(
        json.dumps(
            {
                "page_content": "alpha threshold is 1 mm.",
                "metadata": {
                    "index": 0,
                    "title": "Thresholds",
                    "heading_level": 1,
                    "heading_path": "Thresholds",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _pdf(root / FOURTH / "original.pdf")
    return version


def _real_v2_snapshot() -> dict[str, bytes | None]:
    snap: dict[str, bytes | None] = {}
    for name in _REAL_NAMES:
        path = _REAL_V2 / name
        snap[name] = path.read_bytes() if path.is_file() else None
    return snap


def _assert_real_v2_unchanged(before: dict[str, bytes | None]) -> None:
    for name, payload in before.items():
        path = _REAL_V2 / name
        if payload is None:
            assert not path.exists()
        else:
            assert path.read_bytes() == payload


def test_raw_source_get_renamed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _use_tmp(monkeypatch, tmp_path)
    _fourth(root)
    response = client.get(f"/api/extractor/sources/{FOURTH}/raw?version=V2")
    assert response.status_code == 200
    payload = response.json()
    assert payload["exists"] is True
    assert "PAGE" in payload["text"]


def test_raw_source_regenerate_from_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _use_tmp(monkeypatch, tmp_path)
    version = _fourth(root)
    before = _real_v2_snapshot()
    started = client.post(
        f"/api/extractor/sources/{FOURTH}/raw/regenerate",
        json={"version": "V2"},
    )
    assert started.status_code == 200
    job_id = started.json()["id"]
    payload = None
    for _ in range(80):
        status = client.get(f"/api/extractor/raw-jobs/{job_id}")
        assert status.status_code == 200
        payload = status.json()
        if payload["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.25)
    assert payload is not None
    assert payload["status"] == "completed", payload
    assert payload["exists"] is True
    assert "PAGE 1" in (payload.get("text") or "")
    sidecar = version / "page_objects.json"
    assert sidecar.is_file()
    pages = json.loads(sidecar.read_text(encoding="utf-8"))
    assert pages[0]["page"] == 1
    assert sidecar.is_relative_to(tmp_path)
    _assert_real_v2_unchanged(before)


def test_package_documents_are_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _use_tmp(monkeypatch, tmp_path)
    _fourth(root)
    response = client.get(f"/api/extractor/sources/{FOURTH}/documents")
    assert response.status_code == 200
    documents = response.json()["documents"]
    assert documents
    assert documents[0]["file_name"] == FOURTH
    assert documents[0]["sections"]


def test_source_docx_get_and_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _use_tmp(monkeypatch, tmp_path)
    version = _fourth(root)
    before = _real_v2_snapshot()
    response = client.get(f"/api/extractor/sources/{FOURTH}/source?version=V2")
    assert response.status_code == 200
    assert response.json()["exists"] is True
    rebuilt = client.post(
        f"/api/extractor/sources/{FOURTH}/rebuild",
        json={"version": "V2"},
    )
    assert rebuilt.status_code == 200
    assert rebuilt.json()["n_documents"] > 0
    assert (version / "book_documents.jsonl").is_file()
    assert (version / "book_documents.jsonl").is_relative_to(tmp_path)
    _assert_real_v2_unchanged(before)


def test_original_pdf_is_served_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _use_tmp(monkeypatch, tmp_path)
    package = root / WELLENS
    _pdf(package / "original.pdf")
    response = client.get(f"/api/extractor/sources/{WELLENS}/file")
    assert response.status_code == 200
    assert "application/pdf" in response.headers["content-type"]
    disposition = response.headers.get("content-disposition", "")
    assert "inline" in disposition.lower()
    assert "attachment" not in disposition.lower()
