import { describe, expect, it } from "vitest";

import type { BookSection } from "../src/types";
import { collectSectionSearchResults, compareSearchResults } from "../src/utils/bookSearch";

const historySection: BookSection = {
  metadata: {
    index: 8,
    heading_level: 1,
    title: "Myocardial injury",
    heading_path: "Myocardial injury",
    chunk_type: "section",
    source_id: "book/V2/8",
  },
  page_content: "Body text without the chip phrase.",
  agent_reasoning: [
    {
      role: "created",
      content: "",
      details: {
        kind: "node_history",
        event_id: "e1",
        op: "created",
        graph_writes: ["myocardial_injury"],
        quote_spans: ["The term myocardial injury should be used when there is evidence of elevated cardiac troponin values."],
        updated_at: "2026-09-14T20:36:00+00:00",
      },
    },
  ],
};

describe("collectSectionSearchResults history", () => {
  it("matches phrases that span the role chip and node name", () => {
    const results = collectSectionSearchResults(historySection, "created myocardial_injury", false, true);
    expect(results).toHaveLength(1);
    expect(results[0]?.reasoningPart).toBe("role");
    expect(results[0]?.snippet.toLowerCase()).toContain("created myocardial_injury");
    expect(results[0]?.key).toContain("-role-");
  });

  it("indexes visible history fields in screen order and skips dates and labels", () => {
    const results = collectSectionSearchResults(historySection, "myocardial_injury", false, true)
      .slice()
      .sort(compareSearchResults);

    expect(results.map((item) => item.reasoningPart)).toEqual(["write"]);
    expect(results.some((item) => item.snippet.includes("Quoted"))).toBe(false);
    expect(results.some((item) => item.snippet.includes("Wrote to graph"))).toBe(false);

    const dateHits = collectSectionSearchResults(historySection, "20:36", false, true);
    expect(dateHits).toEqual([]);
    const isoHits = collectSectionSearchResults(historySection, "2026-09-14", false, true);
    expect(isoHits).toEqual([]);
    const labelHits = collectSectionSearchResults(historySection, "quoted", false, true);
    expect(labelHits).toEqual([]);
  });
});
