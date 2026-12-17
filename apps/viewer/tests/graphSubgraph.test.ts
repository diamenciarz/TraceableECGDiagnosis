import { describe, expect, it } from "vitest";

import { filterGraphToNodeIds } from "../src/utils/graphSubgraph";
import type { GraphResponse } from "../src/types";

const graphFixture: GraphResponse = {
  meta: {
    path: "fixture.graphml",
    node_count: 4,
    edge_count: 3,
  },
  nodes: [
    { id: "a", label: "A", type: "ECG", sources: ["1"], attrs: {} },
    { id: "b", label: "B", type: "Rule", sources: [], attrs: {} },
    { id: "c", label: "C", type: "Diagnosis", sources: [], attrs: {} },
    { id: "d", label: "D", type: "Diagnosis", sources: [], attrs: {} },
  ],
  edges: [
    { id: "e1", from: "a", to: "b", sources: [], attrs: {} },
    { id: "e2", from: "b", to: "c", sources: [], attrs: {} },
    { id: "e3", from: "a", to: "d", sources: [], attrs: {} },
  ],
  source_to_nodes: {
    "1": ["a", "d"],
  },
  source_to_edges: {},
};

describe("filterGraphToNodeIds", () => {
  it("keeps only listed nodes and edges with both endpoints kept", () => {
    const subgraph = filterGraphToNodeIds(graphFixture, ["a", "b", "c"]);
    expect(subgraph?.nodes.map((node) => node.id).sort()).toEqual(["a", "b", "c"]);
    expect(subgraph?.edges.map((edge) => edge.id).sort()).toEqual(["e1", "e2"]);
    expect(subgraph?.source_to_nodes["1"]).toEqual(["a"]);
  });

  it("returns null for a null graph", () => {
    expect(filterGraphToNodeIds(null, ["a"])).toBeNull();
  });

  it("drops edges when an endpoint is missing", () => {
    const subgraph = filterGraphToNodeIds(graphFixture, ["a", "d"]);
    expect(subgraph?.edges.map((edge) => edge.id)).toEqual(["e3"]);
  });
});
