# Headings

Type markdown hashes at the start of a Normal paragraph (not Word heading styles). There must be a space after the hashes. The rest of the line is the title.

Hash meaning comes from the run’s `heading_scheme` and the table of contents skeleton, not from this file. Typical patterns:

- paper: `#` title, `##` Abstract/Methods/Results, `###` subheads
- book: `#` part, `##` chapter, `###` section
- numbered guideline: `##` `1`, `###` `1.1`, `####` `1.1.1`
- mixed consensus document: `#` document title, `##` numbered sections, `###` criteria / “What’s new” boxes

On **Table of Contents**, only collect titles and a role guess. Do not assign hashes.

On **Start extraction**, copy the skeleton’s hash count for each title. If a heading is missing from the skeleton, insert it next to the nearest neighbor with a consistent level. Do not relabel headings the user already set.

