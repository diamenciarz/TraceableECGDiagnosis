---
when: When a waveform picture would make a finding clearer.
tools:
  - describe_figure
---

# Figures

`describe_figure` validates a lead and beat span and returns a preview of that strip. Place the picture with a `figure` or `strip` embed from the report skill, next to the claim it supports.

Pick the lead and beats the deciding evidence names. A rhythm or interval claim usually lives on a quiet run of beats on one lead. A morphology claim may need the lead the criterion names, sometimes a second lead on the same beats. Two leads are two calls, then two embeds.

`beats` is a span or list in this window (`2-4`, `4,8`, `all`). One call is one lead.

Example: `{"lead": "L", "beats": "2-4"}`
