import { describe, expect, it } from "vitest";

import type { GraphResponse } from "../src/types";
import {
  buildFoldedDisplayGraph,
  expandFoldType,
  expansionForIncomingSubtree,
  expansionFromVisibleNodes,
  foldClusterAwayFromRoot,
  foldCounterId,
  shortestPathFromVisible,
  foldNodeExpansion,
  counterPopupNodes,
  counterPopupPlacement,
  pointInCounterPopupKeepAlive,
  hitTestCounterSegment,
  hitTestCounterSegmentEntry,
  incomingChildrenByType,
  unfoldParentId,
  emptyFoldExpansion,
} from "../src/utils/graphFold";

const graph: GraphResponse = {
  meta: { path: "fold.graphml", node_count: 7, edge_count: 6 },
  nodes: [
    { id: "metric", label: "metric", type: "ECG", sources: [], attrs: {} },
    { id: "formula", label: "formula", type: "ECG", sources: [], attrs: {} },
    { id: "rule_a", label: "Rule A", type: "Rule", sources: [], attrs: {} },
    { id: "rule_b", label: "Rule B", type: "Rule", sources: [], attrs: {} },
    { id: "qualifier", label: "Q", type: "Qualifier", sources: [], attrs: {} },
    { id: "dx_a", label: "Dx A", type: "Diagnosis", sources: [], attrs: {} },
    { id: "dx_b", label: "Dx B", type: "Diagnosis", sources: [], attrs: {} },
  ],
  edges: [
    { id: "e1", from: "metric", to: "formula", sources: [], attrs: {} },
    { id: "e2", from: "formula", to: "rule_a", sources: [], attrs: {} },
    { id: "e3", from: "rule_a", to: "dx_a", sources: [], attrs: {} },
    { id: "e4", from: "qualifier", to: "rule_a", sources: [], attrs: {} },
    { id: "e5", from: "rule_b", to: "qualifier", sources: [], attrs: {} },
    { id: "e6", from: "rule_b", to: "dx_b", sources: [], attrs: {} },
  ],
  source_to_nodes: {},
  source_to_edges: {},
};

describe("incomingChildrenByType", () => {
  it("groups direct incoming children by canonical type", () => {
    expect(incomingChildrenByType(graph, "rule_a")).toEqual([
      { type: "ECG", count: 1, childIds: ["formula"] },
      { type: "Qualifier", count: 1, childIds: ["qualifier"] },
    ]);
  });
});

describe("buildFoldedDisplayGraph", () => {
  it("shows only the root and a counter of direct children", () => {
    const folded = buildFoldedDisplayGraph(graph, "dx_a");
    const ids = folded?.nodes.map((node) => node.id).sort() ?? [];
    expect(ids).toEqual(["dx_a", foldCounterId("dx_a")].sort());
    const counter = folded?.nodes.find((node) => node.id === foldCounterId("dx_a"));
    expect(counter?.attrs).toMatchObject({
      parentId: "dx_a",
      segments: [{ type: "Rule", count: 1, childIds: ["rule_a"] }],
    });
    expect(folded?.nodes.map((node) => node.id)).not.toContain("rule_a");
    expect(folded?.nodes.map((node) => node.id)).not.toContain("rule_b");
  });

  it("adds folded children when a counter segment is expanded", () => {
    const expansion = expandFoldType(emptyFoldExpansion(), "dx_a", "Rule");
    const folded = buildFoldedDisplayGraph(graph, "dx_a", expansion);
    const ids = new Set(folded?.nodes.map((node) => node.id));
    expect(ids.has("dx_a")).toBe(true);
    expect(ids.has("rule_a")).toBe(true);
    expect(ids.has(foldCounterId("dx_a"))).toBe(false);
    expect(ids.has(foldCounterId("rule_a"))).toBe(true);
    expect(ids.has("formula")).toBe(false);
    expect(ids.has("qualifier")).toBe(false);
    expect(ids.has("rule_b")).toBe(false);
  });

  it("removes an unfolded type from the parent counter", () => {
    const expansion = expandFoldType(emptyFoldExpansion(), "rule_a", "Qualifier");
    const folded = buildFoldedDisplayGraph(graph, "rule_a", expansion);
    const counter = folded?.nodes.find((node) => node.id === foldCounterId("rule_a"));
    expect(folded?.nodes.map((node) => node.id)).toContain("qualifier");
    expect(counter?.attrs.segments).toEqual([
      { type: "ECG", count: 1, childIds: ["formula"] },
    ]);
  });

  it("does not count already revealed children on a qualifier counter", () => {
    const withBackEdge: GraphResponse = {
      ...graph,
      edges: [
        ...graph.edges,
        { id: "e7", from: "rule_a", to: "qualifier", sources: [], attrs: {} },
      ],
    };
    const expansion = expandFoldType(
      expandFoldType(emptyFoldExpansion(), "dx_a", "Rule"),
      "rule_a",
      "Qualifier",
    );
    const folded = buildFoldedDisplayGraph(withBackEdge, "dx_a", expansion);
    const ids = folded?.nodes.map((node) => node.id) ?? [];
    expect(ids).toContain("rule_a");
    expect(ids).toContain("qualifier");
    expect(ids).not.toContain("rule_b");
    const counter = folded?.nodes.find((node) => node.id === foldCounterId("qualifier"));
    expect(counter?.attrs.segments).toEqual([
      { type: "Rule", count: 1, childIds: ["rule_b"] },
    ]);
  });

  it("does not auto-expand a foreign rule's children", () => {
    const expansion = expandFoldType(
      expandFoldType(expandFoldType(emptyFoldExpansion(), "dx_a", "Rule"), "rule_a", "Qualifier"),
      "qualifier",
      "Rule",
    );
    const folded = buildFoldedDisplayGraph(graph, "dx_a", expansion);
    const ids = new Set(folded?.nodes.map((node) => node.id));
    expect(ids.has("rule_b")).toBe(true);
    expect(ids.has(foldCounterId("rule_b"))).toBe(false);
    expect(ids.has("dx_b")).toBe(false);
    expect(ids.has("metric")).toBe(false);
  });

  it("shows a parent counter for hidden parents and unfolds them", () => {
    const folded = buildFoldedDisplayGraph(graph, "rule_b");
    const parentCounter = folded?.nodes.find(
      (node) => node.id === foldCounterId("rule_b", "parents"),
    );
    expect(folded?.nodes.map((node) => node.id)).toContain("rule_b");
    expect(folded?.nodes.map((node) => node.id)).not.toContain("dx_b");
    expect(parentCounter?.attrs).toMatchObject({
      parentId: "rule_b",
      side: "parents",
      segments: [
        { type: "Diagnosis", count: 1, childIds: ["dx_b"] },
        { type: "Qualifier", count: 1, childIds: ["qualifier"] },
      ],
    });

    const expanded = expandFoldType(emptyFoldExpansion(), "rule_b", "Diagnosis", "parents");
    const withParent = buildFoldedDisplayGraph(graph, "rule_b", expanded);
    const ids = withParent?.nodes.map((node) => node.id) ?? [];
    expect(ids).toContain("dx_b");
    expect(ids).not.toContain("qualifier");
    const remaining = withParent?.nodes.find(
      (node) => node.id === foldCounterId("rule_b", "parents"),
    );
    expect(remaining?.attrs.segments).toEqual([
      { type: "Qualifier", count: 1, childIds: ["qualifier"] },
    ]);
  });

  it("puts child and parent counters on a newly chosen root", () => {
    const expansion = expansionFromVisibleNodes(graph, ["dx_a", "rule_a"]);
    const folded = buildFoldedDisplayGraph(graph, "rule_a", expansion, ["dx_a", "rule_a"]);
    const childCounter = folded?.nodes.find((node) => node.id === foldCounterId("rule_a"));
    const parentCounter = folded?.nodes.find(
      (node) => node.id === foldCounterId("rule_a", "parents"),
    );
    expect(childCounter?.attrs.segments).toEqual([
      { type: "ECG", count: 1, childIds: ["formula"] },
      { type: "Qualifier", count: 1, childIds: ["qualifier"] },
    ]);
    expect(parentCounter).toBeUndefined();
  });

  it("still counts hidden neighbors after some of the same type are visible", () => {
    const withExtraRule: GraphResponse = {
      ...graph,
      nodes: [
        ...graph.nodes,
        { id: "rule_c", label: "Rule C", type: "Rule", sources: [], attrs: {} },
      ],
      edges: [
        ...graph.edges,
        { id: "e8", from: "rule_c", to: "dx_a", sources: [], attrs: {} },
      ],
    };
    const expansion = expansionFromVisibleNodes(withExtraRule, ["dx_a", "rule_a"]);
    const folded = buildFoldedDisplayGraph(
      withExtraRule,
      "dx_a",
      expansion,
      ["dx_a", "rule_a"],
    );
    const counter = folded?.nodes.find((node) => node.id === foldCounterId("dx_a"));
    expect(counter?.attrs.segments).toEqual([
      { type: "Rule", count: 1, childIds: ["rule_c"] },
    ]);
  });

  it("rebuilds child/parent expansion from the visible graph", () => {
    const expansion = expansionFromVisibleNodes(graph, ["dx_a", "rule_a"]);
    expect(expansion.children.dx_a).toEqual(["Rule"]);
    expect(expansion.parents.rule_a).toEqual(["Diagnosis"]);
    expect(expansion.children.rule_a).toBeUndefined();
  });

  it("folds a non-root visible node away from the new root", () => {
    const hide = foldClusterAwayFromRoot(
      graph,
      "dx_a",
      new Set(["dx_a", "rule_a"]),
      new Set(["rule_a"]),
    );
    expect([...hide].sort()).toEqual(["dx_a"]);
  });

  it("folds a tentacle beyond the clicked node regardless of edge direction", () => {
    const visible = new Set(["dx_a", "rule_a", "formula", "metric"]);
    const hide = foldClusterAwayFromRoot(graph, "formula", visible, new Set(["dx_a"]));
    expect([...hide].sort()).toEqual(["formula", "metric"]);

    const fromLeaf = foldClusterAwayFromRoot(
      graph,
      "formula",
      visible,
      new Set(["metric"]),
    );
    expect([...fromLeaf].sort()).toEqual(["dx_a", "formula", "rule_a"]);
  });

  it("keeps nodes that still reach the root on a cycle that bypasses the folded node", () => {
    const withCycle: GraphResponse = {
      ...graph,
      edges: [
        ...graph.edges,
        { id: "e_cycle", from: "formula", to: "dx_a", sources: [], attrs: {} },
      ],
    };
    const visible = new Set(["dx_a", "rule_a", "formula", "metric"]);
    const hide = foldClusterAwayFromRoot(withCycle, "rule_a", visible, new Set(["dx_a"]));
    expect([...hide].sort()).toEqual(["rule_a"]);
  });

  it("folds every node that would be cut off after the clicked node is removed", () => {
    const visible = new Set(["dx_a", "rule_a", "formula", "metric", "qualifier", "rule_b"]);
    const hide = foldClusterAwayFromRoot(graph, "rule_a", visible, new Set(["dx_a"]));
    expect([...hide].sort()).toEqual(["formula", "metric", "qualifier", "rule_a", "rule_b"]);
  });

  it("keeps pinned nodes visible after the fold root changes", () => {
    const expansion = expandFoldType(emptyFoldExpansion(), "dx_a", "Rule");
    const first = buildFoldedDisplayGraph(graph, "dx_a", expansion);
    const pinned = (first?.nodes ?? [])
      .filter((node) => node.type !== "FoldCounter")
      .map((node) => node.id);
    const rerooted = buildFoldedDisplayGraph(graph, "rule_a", emptyFoldExpansion(), pinned);
    const ids = new Set(rerooted?.nodes.map((node) => node.id) ?? []);
    expect(ids.has("dx_a")).toBe(true);
    expect(ids.has("rule_a")).toBe(true);
  });

  it("does not count already visible parents on the parent counter", () => {
    const expansion = expandFoldType(emptyFoldExpansion(), "dx_a", "Rule");
    const folded = buildFoldedDisplayGraph(graph, "dx_a", expansion);
    const parentCounter = folded?.nodes.find(
      (node) => node.id === foldCounterId("rule_a", "parents"),
    );
    expect(folded?.nodes.map((node) => node.id)).toContain("dx_a");
    expect(parentCounter).toBeUndefined();
  });

  it("folds a node back to its counter", () => {
    const opened = expandFoldType(emptyFoldExpansion(), "dx_a", "Rule");
    const foldedBack = foldNodeExpansion(graph, "dx_a", opened, "dx_a");
    const folded = buildFoldedDisplayGraph(graph, "dx_a", foldedBack);
    expect(folded?.nodes.map((node) => node.id).sort()).toEqual(
      ["dx_a", foldCounterId("dx_a")].sort(),
    );
  });
});

describe("expansionForIncomingSubtree", () => {
  it("expands every incoming descendant type from a seed", () => {
    const expansion = expansionForIncomingSubtree(graph, "dx_a");
    const folded = buildFoldedDisplayGraph(graph, "dx_a", expansion);
    const ids = new Set(folded?.nodes.map((node) => node.id) ?? []);
    expect(ids.has("dx_a")).toBe(true);
    expect(ids.has("rule_a")).toBe(true);
    expect(ids.has("formula")).toBe(true);
    expect(ids.has("metric")).toBe(true);
    expect(ids.has("qualifier")).toBe(true);
    expect(ids.has("rule_b")).toBe(true);
    expect(ids.has("dx_b")).toBe(false);
  });
});

describe("shortestPathFromVisible", () => {
  it("returns the target when it is already visible", () => {
    expect(shortestPathFromVisible(graph, ["dx_a", "rule_a"], "rule_a")).toEqual(["rule_a"]);
  });

  it("finds a chain from a revealed node without unfolding side branches", () => {
    expect(shortestPathFromVisible(graph, ["dx_a"], "metric")).toEqual([
      "dx_a",
      "rule_a",
      "formula",
      "metric",
    ]);
  });

  it("returns null when no path exists", () => {
    const disconnected: GraphResponse = {
      ...graph,
      nodes: [
        ...graph.nodes,
        { id: "orphan", label: "Orphan", type: "Diagnosis", sources: [], attrs: {} },
      ],
    };
    expect(shortestPathFromVisible(disconnected, ["dx_a"], "orphan")).toBeNull();
  });
});

describe("unfoldParentId", () => {
  it("uses the existing node a new child points to", () => {
    expect(unfoldParentId(graph, "rule_a", new Set(["dx_a"]))).toBe("dx_a");
    expect(unfoldParentId(graph, foldCounterId("rule_a"), new Set(["rule_a"]))).toBe("rule_a");
  });
});

describe("hitTestCounterSegment", () => {
  it("maps a pointer to the colored segment type", () => {
    const segments = [
      { type: "Rule", count: 3, childIds: ["a", "b", "c"] },
      { type: "ECG", count: 2, childIds: ["d", "e"] },
    ];
    expect(hitTestCounterSegment(0, 42, segments)).toBe("Rule");
    expect(hitTestCounterSegment(60, 42, segments)).toBe("ECG");
    expect(hitTestCounterSegment(-20, 42, segments)).toBeNull();
    expect(hitTestCounterSegmentEntry(0, 42, segments)?.childIds).toEqual(["a", "b", "c"]);
  });
});

describe("counter popup placement", () => {
  it("opens to the right when the counter is on the left half", () => {
    expect(counterPopupPlacement({ left: 10, right: 40, top: 20, bottom: 50 }, 400)).toEqual({
      side: "right",
      x: 40,
      y: 35,
    });
  });

  it("opens to the left when the counter is on the right half", () => {
    expect(counterPopupPlacement({ left: 300, right: 340, top: 20, bottom: 50 }, 400)).toEqual({
      side: "left",
      x: 300,
      y: 35,
    });
  });

  it("keeps the list open while the pointer crosses from the counter onto it", () => {
    const counter = { left: 10, right: 40, top: 40, bottom: 70 };
    const popup = { left: 40, right: 180, top: 8, bottom: 140 };
    expect(pointInCounterPopupKeepAlive(43, 55, counter, popup)).toBe(true);
    expect(pointInCounterPopupKeepAlive(90, 100, counter, popup)).toBe(true);
    expect(pointInCounterPopupKeepAlive(25, 55, counter, popup)).toBe(true);
    expect(pointInCounterPopupKeepAlive(300, 55, counter, popup)).toBe(false);
  });
});

describe("counterPopupNodes", () => {
  it("labels counted nodes from the catalog", () => {
    const nodes = counterPopupNodes(
      { type: "Rule", count: 2, childIds: ["rule_c", "rule_a"] },
      new Map([
        ["rule_a", { id: "rule_a", label: "Rule A", type: "Rule", sources: [], attrs: {} }],
        ["rule_c", { id: "rule_c", label: "Rule C", type: "Rule", sources: [], attrs: {} }],
      ]),
    );
    expect(nodes.map((node) => node.id)).toEqual(["rule_a", "rule_c"]);
    expect(nodes[0]?.label).toBe("Rule A");
  });
});
