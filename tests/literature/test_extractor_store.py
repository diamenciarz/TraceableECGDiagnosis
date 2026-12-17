from pathlib import Path

import pytest

from literature.extractor.store import (
    DEFAULT_AGENT_FILENAME,
    ensure_agent_prompt,
    load_agent_prompt,
    package_payload,
    reset_agent_prompt,
    save_agent_prompt,
    save_upload,
    slug_name,
)


def test_slug_and_upload(tmp_path: Path):
    assert slug_name("My Paper (2018).pdf") == "My_Paper_2018"
    package = save_upload(tmp_path, "Demo Source.pdf", b"%PDF-1.4 dummy")
    assert (package / "original.pdf").is_file()
    assert not (package / "draft").exists()


def test_package_payload_original_format(tmp_path: Path):
    guide = tmp_path / "Guide"
    guide.mkdir()
    (guide / "original.md").write_text("# Synthetic\n", encoding="utf-8")
    markdown = package_payload(guide)
    assert markdown["original"] == "original.md"
    assert markdown["original_kind"] == "md"
    assert markdown["original_format"] == "markdown"

    scan = tmp_path / "Scan"
    scan.mkdir()
    (scan / "original.pdf").write_bytes(b"%PDF-1.4")
    assert package_payload(scan)["original_format"] == "pdf"
    assert package_payload(scan)["original_kind"] == "pdf"

    notes = tmp_path / "Notes"
    notes.mkdir()
    (notes / "original.txt").write_text("plain\n", encoding="utf-8")
    assert package_payload(notes)["original_format"] == "text"

    empty = tmp_path / "Empty" / "generated_documents"
    empty.mkdir(parents=True)
    assert package_payload(empty.parent)["original_format"] == "text"
    assert package_payload(empty.parent)["original"] is None


def test_save_upload_keeps_markdown_as_original_md(tmp_path: Path):
    package = save_upload(tmp_path, "note.md", b"# Title\n\n- one\n")
    assert (package / "original.md").read_bytes() == b"# Title\n\n- one\n"
    assert not (package / "original.txt").exists()
    assert package_payload(package)["original_format"] == "markdown"


def test_agent_prompt_seeds_and_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    transcribe = tmp_path / "extractor_defaults" / "prompts" / "transcribe.md"
    transcribe.parent.mkdir(parents=True)
    transcribe.write_text("# Default formatting\n", encoding="utf-8")
    monkeypatch.setattr("literature.extractor.store.LITERATURE_ROOT", tmp_path)
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    seeded = ensure_agent_prompt(package, "V1")
    assert seeded.name == "transcribe.md"
    assert seeded.read_text(encoding="utf-8") == "# Default formatting\n"
    payload = load_agent_prompt(package, "V1")
    assert payload["path"] == DEFAULT_AGENT_FILENAME
    save_agent_prompt(package, "# Edited\n", "V1")
    assert load_agent_prompt(package, "V1")["text"] == "# Edited\n"
    ensure_agent_prompt(package, "V1")
    assert load_agent_prompt(package, "V1")["text"] == "# Edited\n"
    reset_agent_prompt(package, "V1")
    assert load_agent_prompt(package, "V1")["text"] == "# Default formatting\n"


def test_save_agent_tree_texts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    transcribe = tmp_path / "extractor_defaults" / "prompts" / "transcribe.md"
    skip = tmp_path / "extractor_defaults" / "skills" / "skip.md"
    transcribe.parent.mkdir(parents=True)
    skip.parent.mkdir(parents=True)
    transcribe.write_text("transcribe\n", encoding="utf-8")
    skip.write_text("skip\n", encoding="utf-8")
    monkeypatch.setattr("literature.extractor.store.LITERATURE_ROOT", tmp_path)
    package = tmp_path / "Demo"
    (package / "generated_documents" / "V1").mkdir(parents=True)
    from literature.extractor.store import load_agent_tree_texts, save_agent_tree_texts

    ensure_agent_prompt(package, "V1")
    texts = load_agent_tree_texts(package, "V1")
    assert "prompts/transcribe.md" in texts
    assert "skills/skip.md" in texts
    save_agent_tree_texts(package, {"skills/skip.md": "skip figures\n"}, "V1")
    assert load_agent_tree_texts(package, "V1")["skills/skip.md"] == "skip figures\n"
    assert load_agent_tree_texts(package, "V1")["prompts/transcribe.md"] == "transcribe\n"
    save_agent_tree_texts(package, {"skills/extra.md": "new skill\n"}, "V1")
    assert "skills/extra.md" in load_agent_tree_texts(package, "V1")
    save_agent_tree_texts(package, {}, "V1", deletions=["skills/extra.md"])
    assert "skills/extra.md" not in load_agent_tree_texts(package, "V1")
