# Diagnosis names

Use the book's own wording for a condition.

**Name** is book-title capitals:

- Capitalize principal words.
- Keep these lowercase unless they are the first or last word: a, an, the, for, in, of, and, to, with, by, on, at, from.
- Keep the book's acronyms as the book writes them (STEMI, RCA, MI, LBBB).

Examples: `RCA Occlusion`, `Criteria for Type 1 MI`, `ST-Segment Elevation in the Inferior Leads`.

**label** is a unique snake_case id for formulas and edges (`rca_occlusion`). You choose it. The ledger stores the name exactly as you write it.

One section may name several conditions. A condition does not have to be the section title. When the same condition is already on `concept_list`, reuse that name and label.
