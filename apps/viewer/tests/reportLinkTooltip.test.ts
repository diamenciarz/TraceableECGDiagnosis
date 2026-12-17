import { describe, expect, it } from "vitest";

import type { GraphResponse } from "../src/types";
import { reportLinkTooltip } from "../src/utils/reportLinkTooltip";

const graph: GraphResponse = {
  meta: { path: "g.graphml", node_count: 3, edge_count: 0 },
  nodes: [
    {
      id: "age_cutoff",
      label: "age_cutoff",
      type: "Qualifier",
      sources: [],
      attrs: { text: "STE cutoffs rise after age 40.", description: "not used" },
    },
    {
      id: "STEMI",
      label: "STEMI",
      type: "Diagnosis",
      sources: [],
      attrs: { description: "Acute ST elevation MI." },
    },
    {
      id: "ST_deviation_J_point_lead_II",
      label: "ST_deviation_J_point_lead_II",
      type: "ECG",
      sources: [],
      attrs: { description: "J-point STE in lead II (mm)." },
    },
  ],
  edges: [],
  source_to_nodes: {},
  source_to_edges: {},
};

describe("reportLinkTooltip", () => {
  it("uses Qualifier text and description for other nodes", () => {
    expect(reportLinkTooltip(graph, { scheme: "node", id: "age_cutoff" })).toBe(
      "STE cutoffs rise after age 40.",
    );
    expect(reportLinkTooltip(graph, { scheme: "node", id: "STEMI" })).toBe("Acute ST elevation MI.");
    expect(reportLinkTooltip(graph, { scheme: "feature", id: "ST_deviation_J_point_lead_II" })).toBe(
      "J-point STE in lead II (mm).",
    );
  });

  it("returns null for plot and source schemes", () => {
    expect(reportLinkTooltip(graph, { scheme: "ecg", id: "" })).toBeNull();
    expect(reportLinkTooltip(graph, { scheme: "beat", id: "4" })).toBeNull();
    expect(reportLinkTooltip(graph, { scheme: "source", id: "Book/V2/1" })).toBeNull();
  });
});
