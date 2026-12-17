import { describe, expect, it } from "vitest";

import { formatSpanDisplay, quoteRows } from "../src/utils/quoteDisplay";

describe("formatSpanDisplay", () => {
  it("quotes only verbatim spans", () => {
    expect(formatSpanDisplay({ span_kind: "verbatim", text: "1 mm" })).toBe('"1 mm"');
    expect(formatSpanDisplay({
      span_kind: "table_transcription",
      table_number: "2",
      page: 4,
    })).toBe("transcribed from Table 2, p. 4");
    expect(formatSpanDisplay({
      span_kind: "figure_description",
      figure_number: "3",
      page: 9,
    })).toBe("described from Figure 3, p. 9");
    expect(formatSpanDisplay({
      span_kind: "page_transcription",
      text: "scan line",
      page: 6,
    })).toBe("transcribed from p. 6");
    expect(formatSpanDisplay({ span_kind: "page_transcription", text: "scan line" })).toBe(
      "transcribed from a page",
    );
    expect(formatSpanDisplay({ span_kind: "table_transcription", page: 4 })).toBe(
      "transcribed from a table, p. 4",
    );
    expect(formatSpanDisplay({ span_kind: "figure_description", figure_number: "3" })).toBe(
      "described from Figure 3",
    );
    expect(formatSpanDisplay({ span_kind: "table_transcription" })).toBe("transcribed from a table");
    expect(formatSpanDisplay({ span_kind: "figure_description" })).toBe("described from a figure");
  });

  it("ignores excerpt maps and uses span text for highlights", () => {
    expect(quoteRows({ "Pkg/V1/0": "exact sentence" })).toEqual([]);
    expect(quoteRows([
      {
        section_id: "Pkg/V1/0",
        span_kind: "verbatim",
        text: "1 mm",
      },
    ])).toEqual([
      { sourceId: "Pkg/V1/0", display: '"1 mm"', highlight: "1 mm" },
    ]);
  });
});
