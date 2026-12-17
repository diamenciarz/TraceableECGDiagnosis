from pathlib import Path

from literature.docx_split import (
    is_page_break,
    merge_content_lines,
    parse_heading,
    parse_page_marker,
    write_interface_py,
)
from literature.extractor.docx_io import edit_docx, read_docx, write_docx
from literature.packages import discover_packages


def test_heading_and_page_break():
    assert parse_heading("## Introduction") == (2, "Introduction")
    assert parse_page_marker("===== PAGE 23 =====") == 23
    assert is_page_break("===== PAGE 23 =====")
    assert parse_page_marker("--- PAGE BREAK ---") is None
    assert not is_page_break("--- PAGE BREAK ---")


def test_article_lines_keep_newlines():
    text = merge_content_lines(
        [r"\article{1} First.", r"\article{2} Second."]
    )
    assert "\n" in text


def test_raw_pdf_dump_uses_page_banners_only(tmp_path: Path):
    from literature.extractor.pdf import write_raw_from_original

    original = tmp_path / "original.txt"
    original.write_text("hello\nworld\n", encoding="utf-8")
    dest = tmp_path / "raw_source.docx"
    text = write_raw_from_original(original, dest)
    assert text is not None
    assert "PAGE BREAK" not in text
    assert "hello" in text
    assert not (tmp_path / "page_objects.json").exists()


def test_write_and_edit_docx(tmp_path: Path):
    path = tmp_path / "source.docx"
    write_docx(path, "# Title\n===== PAGE 2 =====\nBody on page two")
    page_two = read_docx(path, start_page=2, end_page=2)
    assert "page two" in page_two
    assert "===== PAGE 2 =====" not in page_two
    edit_docx(path, "Corrected line", start_page=2, end_page=2)
    assert "Corrected line" in read_docx(path)


def test_write_interface_py(tmp_path: Path):
    path = write_interface_py(tmp_path, 'Book "One"')
    assert path.is_file()
    assert "BOOK_TITLE" in path.read_text(encoding="utf-8")


def test_discover_finds_migrated_packages():
    from ecgpipeline.paths import LITERATURE_ROOT

    names = {path.name for path in discover_packages(LITERATURE_ROOT)}
    assert "ECG_Emergency_Decision_Making" in names
    assert "Fourth_Definition_of_MI_2018" in names
