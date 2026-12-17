Write down the contents of this raw_source.docx page as markdown for a `.docx` that can later be split into documents.

Use `#`, `##`, `###`, `####` for chapters, sections, and subsections — **exactly the levels in the table of contents skeleton** for this page. Do not pick a different hash count.

Copy the source wording. Do not paraphrase.

Skip everything that is not directly useful medical information: author lists, the index, keywords, appendix-only society lists, acknowledgements, disclaimers, watermarks, repeated running headers such as "CONFIDENTIAL DOC", and manuscript line numbers.

Skip figures and their descriptions — conclusions from figures already appear in the body.

Turn tables into bullets or short prose so no cell is lost.

Keep references. Represent in-text citations as `\cite{99,104}` (no spaces after commas; expand ranges) and keep the same numbers on `\article{n}` lines in the reference list.

Divide sections so they follow the contents of the book.

If skip-mode is on from a previous page, emit no body until a new non-skip heading starts on this page. Then transcribe from that heading onward.
