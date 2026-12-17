import json
from pathlib import Path

from app.literature import load_jsonl


def test_load_jsonl_skips_a_torn_line(tmp_path: Path):
    path = tmp_path / "book_documents.jsonl"
    good = {"page_content": "hello", "metadata": {"index": 0, "title": "Intro"}}
    path.write_text(
        json.dumps(good) + "\n" + '{"page_content": "torn"\n' + json.dumps(
            {"page_content": "next", "metadata": {"index": 2, "title": "Later"}}
        ) + "\n",
        encoding="utf-8",
    )
    rows = load_jsonl(path, "Book", "V1")
    assert [row["page_content"] for row in rows] == ["hello", "next"]
    assert rows[0]["metadata"]["source_id"] == "Book/V1/0"
    assert rows[1]["metadata"]["source_id"] == "Book/V1/2"
