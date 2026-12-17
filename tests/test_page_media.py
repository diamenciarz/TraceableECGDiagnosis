"""Synthetic-PDF tests for table/figure recovery (no copyrighted content)."""

import json

import pdfplumber

from literature.extractor import page_media as pm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _pdf(tmp_path, *, table=False, image=False):
    """Matplotlib PDF: real text layer, vector rectangles, optional raster image."""
    path = tmp_path / "s.pdf"
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.1, 0.95, "Synthetic page with value 42 units")
    if table:
        fig.text(0.1, 0.9, "Table 2 stands in the caption")
    if table:
        rows = [["Group", "Cut-off"], ["Alpha", "3.5 mm"], ["Beta", "7 mm"]]
        w, h = 0.2, 0.03
        for r, row in enumerate(rows):
            for k, val in enumerate(row):
                x, y = 0.1 + k * w, 0.85 - r * h
                fig.add_artist(plt.Rectangle((x, y), w, h, fill=False, lw=1, transform=fig.transFigure))
                fig.text(x + 0.01, y + 0.008, val)
    if image:
        ax = fig.add_axes([0.1, 0.2, 0.4, 0.25])
        ax.imshow(np.random.default_rng(0).random((60, 90)), interpolation="nearest")
        ax.axis("off")
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def invoke(self, messages):
        self.calls.append(messages)

        class R:
            content = self.answer
            usage_metadata = {"input_tokens": 10, "output_tokens": 5}

        return R()


def test_table_to_bullets():
    assert pm.table_to_bullets([["Group", "Cut-off"], ["Alpha", "3.5 mm"]]) == ["- Alpha: Cut-off: 3.5 mm"]
    assert pm.table_to_bullets([]) == []


def test_vector_table_is_extracted_without_llm(tmp_path):
    with pdfplumber.open(_pdf(tmp_path, table=True)) as pdf:
        result = pm.extract_page(pdf, 1, llm=None)
        assert "- Alpha: Cut-off: 3.5 mm" in result.table_lines
        assert "- Beta: Cut-off: 7 mm" in result.table_lines
        assert not result.used_vision
        assert pm.completeness_report(pdf, [result]) == []


def test_image_page_goes_to_vision_and_marks_figures(tmp_path):
    answer = pm.IMAGE_TABLE_HEADER + "\n- Gamma: 9\n" + pm.FIGURE_OPEN + "a box with text]"
    llm = FakeLLM(answer)
    with pdfplumber.open(_pdf(tmp_path, image=True)) as pdf:
        assert pm.has_images(pdf.pages[0])
        result = pm.extract_page(pdf, 1, llm=llm)
    assert result.used_vision and len(llm.calls) == 1
    parts = llm.calls[0][1].content
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    doc = "\n".join(result.lines())
    assert pm.quote_provenance(doc, "a box with text") == "extractor"
    assert pm.quote_provenance(doc, "Gamma: 9") == "source"
    assert pm.is_extractor_text(pm.FIGURE_OPEN + "x]")


def test_layout_object_numbers_ignore_caption_prose(tmp_path):
    from literature.extractor.pdf import write_raw_from_original

    class Table:
        def __init__(self, number):
            self.number = number

        def extract(self):
            return [["H1", "H2"], ["a", "b"], ["c", "d"]]

    class Page:
        def __init__(self, tables):
            self._tables = tables

        def find_tables(self):
            return self._tables

    numbered = pm.layout_page_objects(Page([Table("4")]))
    assert numbered == {"tables": [{"origin": "layout", "number": "4"}], "figures": []}
    caption = pm.layout_page_objects(Page([Table("Table 2")]))
    assert caption["tables"][0]["number"] is None
    missing = pm.layout_page_objects(Page([Table(None)]))
    assert missing["tables"][0]["number"] is None

    src = _pdf(tmp_path, table=True)
    dest = tmp_path / "raw_source.docx"
    text = write_raw_from_original(src, dest)
    assert text is not None
    assert "Table 2" in text
    payload = json.loads((tmp_path / "page_objects.json").read_text(encoding="utf-8"))
    assert payload[0]["tables"]
    assert all(row["number"] is None for row in payload[0]["tables"])
    assert payload[0]["figures"] == []

    cancel_dir = tmp_path / "cancel"
    cancel_dir.mkdir()
    cancelled = cancel_dir / "raw_source.docx"
    assert write_raw_from_original(src, cancelled, cancelled=lambda: True) is None
    assert not cancelled.exists()
    assert not (cancel_dir / "page_objects.json").exists()


def test_layout_tables_agree_with_image_headers_and_the_prompt_omits_a_blank_slot():
    assert pm.object_numbers(pm.image_table_header("2") + "\n- a\n", layout_tables=["2"]) == ("2", None)
    assert pm.object_numbers(pm.image_table_header("2") + "\n- a\n", layout_tables=["3"])[0] is None
    assert pm.object_numbers(pm.image_table_header("2") + "\n- a\n", layout_tables=[None])[0] is None
    assert pm.object_numbers("prose only", layout_tables=["4", "4"]) == ("4", None)
    assert pm.object_numbers("prose only", layout_tables=["4", "5"])[0] is None
    assert pm.object_numbers(pm.figure_line("a box", "8"), layout_tables=["4"]) == ("4", "8")

    rows = [
        {"page": 2, "tables": [{"origin": "layout", "number": "4"}, {"origin": "other", "number": "9"}], "figures": []},
        {"page": 3, "tables": [{"origin": "layout", "number": None}], "figures": []},
        {"page": 4, "tables": [{"origin": "layout", "number": "Table 2"}], "figures": []},
    ]
    assert pm.layout_table_numbers(rows, 2, 2) == ["4"]
    assert pm.layout_table_numbers(rows, 2, 4) == ["4", None, None]
    assert pm.layout_table_numbers(rows, 5, 6) == []
    assert pm.read_page_objects(None) is None

    assert "Leave the number slot out when no number is printed on the page." in pm.VISION_PROMPT
    assert "Table 2" not in pm.VISION_PROMPT
    assert "Figure 1" not in pm.VISION_PROMPT


def test_text_only_page_skips_vision(tmp_path):
    llm = FakeLLM("should not be used")
    with pdfplumber.open(_pdf(tmp_path)) as pdf:
        result = pm.extract_page(pdf, 1, llm=llm)
    assert not llm.calls and not result.used_vision


def test_completeness_report_flags_missing_numbers(tmp_path):
    with pdfplumber.open(_pdf(tmp_path, table=True)) as pdf:
        result = pm.extract_page(pdf, 1)
        result.text, result.table_lines = "nothing", []
        missing = pm.completeness_report(pdf, [result])
        assert missing and missing[0]["page"] == 1
        assert {"42", "3.5", "7"} <= set(missing[0]["missing"])
        summary = pm.write_page_outputs(tmp_path / "out", pdf, [result])
    assert summary["missing_numbers"] == missing
    assert (tmp_path / "out" / "pages.txt").is_file()
