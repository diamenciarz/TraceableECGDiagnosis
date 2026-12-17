import { describe, expect, it } from "vitest";

import { joinVisitSearchFields, visitFromMessage, visitSearchFields } from "../src/utils/sectionReasoning";

describe("visitSearchFields", () => {
  it("joins the visible header in screen order: role, node, quotes", () => {
    const fields = visitSearchFields(visitFromMessage({
      role: "created",
      content: "",
      details: {
        kind: "node_history",
        op: "created",
        graph_writes: ["myocardial_injury"],
        quote_spans: ["The term myocardial injury should be used when there is evidence of elevated cardiac troponin values."],
        updated_at: "2026-09-14T20:36:00+00:00",
      },
    }));
    expect(fields.map((field) => field.kind)).toEqual(["role", "write", "quote"]);
    expect(joinVisitSearchFields(fields).haystack.toLowerCase()).toContain("created myocardial_injury");
  });
});
