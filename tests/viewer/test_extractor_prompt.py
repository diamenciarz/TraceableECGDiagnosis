from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from literature.extractor.store import DEFAULT_AGENT_FILENAME

client = TestClient(app)


def test_prompt_get_seeds_and_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    transcribe = tmp_path / "extractor_defaults" / "prompts" / "transcribe.md"
    transcribe.parent.mkdir(parents=True)
    transcribe.write_text("# Default formatting\n", encoding="utf-8")
    package = tmp_path / "Demo"
    package.mkdir()
    (package / "original.pdf").write_bytes(b"%PDF-1.4 dummy")
    (package / "generated_documents" / "V1").mkdir(parents=True)
    monkeypatch.setattr("app.extractor_service.LITERATURE_ROOT", tmp_path)
    monkeypatch.setattr("literature.extractor.store.LITERATURE_ROOT", tmp_path)

    seeded = client.get("/api/extractor/sources/Demo/prompt", params={"version": "V1"})
    assert seeded.status_code == 200
    assert seeded.json()["filename"] == DEFAULT_AGENT_FILENAME
    assert seeded.json()["path"] == DEFAULT_AGENT_FILENAME
    assert seeded.json()["text"] == "# Default formatting\n"
    assert seeded.json()["version"] == "V1"
    assert (package / "generated_documents" / "V1" / "agents" / "prompts" / "transcribe.md").is_file()

    saved = client.put(
        "/api/extractor/sources/Demo/prompt",
        json={"text": "# Custom\n", "version": "V1", "path": DEFAULT_AGENT_FILENAME},
    )
    assert saved.status_code == 200
    assert saved.json()["text"] == "# Custom\n"

    reset = client.post(
        "/api/extractor/sources/Demo/prompt/reset",
        json={"version": "V1"},
    )
    assert reset.status_code == 200
    assert reset.json()["text"] == "# Default formatting\n"
