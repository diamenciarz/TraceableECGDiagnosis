import { describe, expect, it } from "vitest";

import { collectChildrenSubgraph, findNodeMatches } from "../src/hooks/useHighlightController";
import type { GraphResponse } from "../src/types";

const graphFixture: GraphResponse = {
  meta: { path: "sample.graphml", node_count: 3, edge_count: 0 },
  nodes: [
    { id: "Rule_One", label: "Rule One", type: "Rule", sources: ["1"], attrs: {} },
    { id: "Diagnosis_One", label: "Main Diagnosis", type: "Diagnosis", sources: ["2"], attrs: {} },
    { id: "Symptom_A", label: "Chest Pain", type: "ECG", sources: ["1"], attrs: {} },
  ],
  edges: [],
  source_to_nodes: { "1": ["Rule_One", "Symptom_A"], "2": ["Diagnosis_One"] },
  source_to_edges: {},
};

describe("findNodeMatches", () => {
  it("matches by id and label, case-insensitive", () => {
    expect(findNodeMatches(graphFixture, "rule")).toEqual(["Rule_One"]);
    expect(findNodeMatches(graphFixture, "diagnosis")).toEqual(["Diagnosis_One"]);
    expect(findNodeMatches(graphFixture, "pain")).toEqual(["Symptom_A"]);
  });

  it("returns empty list on blank query", () => {
    expect(findNodeMatches(graphFixture, "   ")).toEqual([]);
  });
});

// Edges point toward dependents: D -> C -> B -> A, plus side branch E -> B.
const childrenGraphFixture: GraphResponse = {
  meta: { path: "sample.graphml", node_count: 5, edge_count: 4 },
  nodes: [
    { id: "A", label: "Alpha", type: "Rule", sources: [], attrs: {} },
    { id: "B", label: "Bravo", type: "ECG", sources: [], attrs: {} },
    { id: "C", label: "Charlie", type: "ECG", sources: [], attrs: {} },
    { id: "D", label: "Delta", type: "ECG", sources: [], attrs: {} },
    { id: "E", label: "Echo", type: "ECG", sources: [], attrs: {} },
  ],
  edges: [
    { id: "e1", from: "B", to: "A", sources: [], attrs: {} },
    { id: "e2", from: "C", to: "B", sources: [], attrs: {} },
    { id: "e3", from: "D", to: "C", sources: [], attrs: {} },
    { id: "e4", from: "E", to: "B", sources: [], attrs: {} },
  ],
  source_to_nodes: {},
  source_to_edges: {},
};

describe("collectChildrenSubgraph", () => {
  it("returns the target node and all recursive predecessors (incoming edges)", () => {
    const result = collectChildrenSubgraph(childrenGraphFixture, "Alpha");
    expect(result.seedIds).toEqual(["A"]);
    expect(result.nodeIds.sort()).toEqual(["A", "B", "C", "D", "E"]);
    expect(result.edgeIds.sort()).toEqual(["e1", "e2", "e3", "e4"]);
  });

  it("does not include downstream dependents of the target", () => {
    // Searching for Bravo should not pull in Alpha (B -> A).
    const result = collectChildrenSubgraph(childrenGraphFixture, "Bravo");
    expect(result.seedIds).toEqual(["B"]);
    expect(result.nodeIds.sort()).toEqual(["B", "C", "D", "E"]);
    expect(result.edgeIds.sort()).toEqual(["e2", "e3", "e4"]);
  });

  it("returns empty result when no node matches", () => {
    const result = collectChildrenSubgraph(childrenGraphFixture, "Missing");
    expect(result.seedIds).toEqual([]);
    expect(result.nodeIds).toEqual([]);
    expect(result.edgeIds).toEqual([]);
  });

  it("does not fuzzy-match substrings for the seed name", () => {
    // Substring of "Alpha" / "Charlie" etc., but not an exact id or label.
    const result = collectChildrenSubgraph(childrenGraphFixture, "lph");
    expect(result.seedIds).toEqual([]);
    expect(result.nodeIds).toEqual([]);
    expect(result.edgeIds).toEqual([]);
  });

  it("matches seed by exact id or label (case-insensitive full string)", () => {
    const byId = collectChildrenSubgraph(childrenGraphFixture, "A");
    expect(byId.seedIds).toEqual(["A"]);

    const byLabelCi = collectChildrenSubgraph(childrenGraphFixture, "alpha");
    expect(byLabelCi.seedIds).toEqual(["A"]);
    expect(byLabelCi.nodeIds.sort()).toEqual(["A", "B", "C", "D", "E"]);
  });
});
