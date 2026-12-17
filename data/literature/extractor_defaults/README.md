# Literature extractor

Transcribe `raw_source.docx` into `source.docx`. Copy wording. Do not paraphrase, summarize, or rewrite.

Two passes, both one page at a time:

1. **Table of Contents** — read-only scan. Writes a heading skeleton into `source.docx` (`#` / `##` / … under `===== PAGE n =====`). No body prose. The user may edit that skeleton.
2. **Start extraction** — copy each page’s wording into `source.docx`. Heading hashes must match the **current** skeleton in `source.docx` (user edits win). Do not invent a new `#` count.

Skip-mode and the heading stack carry forward so a skipped chapter that started earlier stays skipped until a new non-skip heading starts.

Shared memory is outline + short comments, not past page prose. Page 10 may leave a note that page 20 will see.

The run reads only `raw_source.docx`. Edit or delete pages there before starting if you do not want them extracted.

