# Literature (phase 1)

Literature packages live in `data/literature/<package>/`.

Ingest is **verbatim two-pass extraction** from a **pdfplumber text-layer dump** (`raw_source.docx`) — **not OCR**. Scanned pages with no text layer yield an empty body under the page marker. Opt-in `python -m ecgpipeline documents ingest-scans <package>` sends only those near-empty pages through the vision model and writes `scanned_sections.jsonl`.

Each package has `original.pdf` (or `.txt`) at the package root. Each `generated_documents/V{n}/` holds `raw_source.docx`, `source.docx`, `interface.py`, splitter JSONL, `agents/` (copied from `data/literature/extractor_defaults/`), and optional `extraction/` logs. `python -m ecgpipeline documents build` rebuilds in place.

**Preferred edition** for knowledge-base building: operator-selected (`extractor_selected_versions`) if that folder still has `book_documents.jsonl`; otherwise highest `Vn`.

Thesis inventory: `thesis/SourceExtractor.md`.
