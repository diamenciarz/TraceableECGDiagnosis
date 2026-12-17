import { describe, expect, it, vi } from "vitest";

import { drawRootPin, drawSubtypeHull, edgeStyle, nodeStyle, subtypeFamilies, subtypeHullBox } from "../src/components/GraphCanvas";
import type { GraphEdge, GraphNode } from "../src/types";
import { nodeTypeColor } from "../src/constants";

describe("nodeStyle root pin", () => {
  const node: GraphNode = {
    id: "dx_a",
    label: "Dx A",
    type: "Diagnosis",
    sources: [],
    attrs: {},
  };

  it("grows node size with the label slider", () => {
    const atMin = nodeStyle(node, 18, false);
    const atMax = nodeStyle(node, 38, false);
    expect(atMax.size).toBeGreaterThan(atMin.size);
    expect(atMax.size / atMin.size).toBeCloseTo(38 / 18);
  });

  it("grows fold-counter size with the label slider", () => {
    const counter: GraphNode = {
      id: "__fold_counter__:dx_a",
      label: "",
      type: "FoldCounter",
      sources: [],
      attrs: {
        parentId: "dx_a",
        side: "children",
        segments: [{ type: "Rule", count: 1, childIds: ["rule_a"] }],
      },
    };
    const atMin = nodeStyle(counter, 18);
    const atMax = nodeStyle(counter, 38);
    expect(atMax.size).toBeGreaterThan(atMin.size);
    expect(atMax.size / atMin.size).toBeCloseTo(38 / 18);
  });

  it("fixes the root node at the graph origin", () => {
    const styled = nodeStyle(node, 18, true);
    expect(styled.x).toBe(0);
    expect(styled.y).toBe(0);
    expect(styled.fixed).toEqual({ x: true, y: true });
  });

  it("leaves other nodes free to move", () => {
    const styled = nodeStyle(node, 18, false);
    expect(styled.x).toBeUndefined();
    expect(styled.y).toBeUndefined();
    expect(styled.fixed).toEqual({ x: false, y: false });
  });

  it("draws a pin without throwing", () => {
    const ctx = {
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      closePath: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      stroke: vi.fn(),
    } as unknown as CanvasRenderingContext2D;
    expect(() => drawRootPin(ctx, 10, 20)).not.toThrow();
  });
});

describe("edgeStyle", () => {
  it("uses the source node type color", () => {
    const nodesById = new Map<string, GraphNode>([
      ["rule", { id: "rule", label: "Rule", type: "Rule", sources: [], attrs: {} }],
      ["dx", { id: "dx", label: "Dx", type: "Diagnosis", sources: [], attrs: {} }],
    ]);
    const edge: GraphEdge = { id: "e1", from: "rule", to: "dx", sources: [], attrs: {} };
    const styled = edgeStyle(edge, nodesById);
    expect(styled.color.color).toBe(nodeTypeColor("Rule"));
    expect(styled.color.color).not.toBe(nodeTypeColor("Diagnosis"));
  });

  it("draws a diagnosis to diagnosis subtype_of edge as a normal arrow", () => {
    const child: GraphNode = {
      id: "specific",
      label: "Specific",
      type: "Diagnosis",
      sources: [],
      attrs: {},
    };
    const parent: GraphNode = {
      id: "broad",
      label: "Broad",
      type: "Diagnosis",
      sources: [],
      attrs: {},
    };
    const nodesById = new Map<string, GraphNode>([
      [child.id, child],
      [parent.id, parent],
    ]);
    const edge: GraphEdge = {
      id: "sub",
      from: "specific",
      to: "broad",
      relation: "subtype_of",
      sources: [],
      attrs: { relationship: "subtype_of", relation: "subtype_of" },
    };
    const styled = edgeStyle(edge, nodesById);
    expect(styled.from).toBe("specific");
    expect(styled.to).toBe("broad");
    expect(styled.label).toBe("subtype_of");
    expect(styled.arrows).toBe("to");
    expect(styled.dashes).toBe(false);
    expect(styled.width).toBeGreaterThan(0);
    expect(styled.color.color).toBe(nodeTypeColor("Diagnosis"));
    const childStyle = nodeStyle(child, 18, false);
    const parentStyle = nodeStyle(parent, 18, false);
    expect(childStyle.shape).toBe("box");
    expect(parentStyle.shape).toBe("box");
    expect(Number.isFinite(childStyle.size)).toBe(true);
    expect(Number.isFinite(parentStyle.size)).toBe(true);
  });
});

function diagnosis(id: string): GraphNode {
  return { id, label: id, type: "Diagnosis", sources: [], attrs: {} };
}

function subtypeEdge(from: string, to: string, relation = "subtype_of"): GraphEdge {
  return {
    id: `${from}->${to}`,
    from,
    to,
    relation,
    sources: [],
    attrs: relation === "subtype_of" ? {} : { relationship: relation },
  };
}

describe("subtype families", () => {
  it("groups a parent with its subtypes and keeps a separate family apart", () => {
    const graph = {
      nodes: ["STEMI", "inferior STEMI", "anterior STEMI", "septal STEMI", "Flutter", "NSTEMI", "rule"].map((id) => (
        id === "rule"
          ? { id, label: id, type: "Rule", sources: [], attrs: {} }
          : diagnosis(id)
      )),
      edges: [
        subtypeEdge("inferior STEMI", "STEMI"),
        subtypeEdge("anterior STEMI", "STEMI"),
        subtypeEdge("septal STEMI", "anterior STEMI"),
        subtypeEdge("NSTEMI", "Flutter"),
        { id: "ruled", from: "rule", to: "STEMI", relation: "results_in", sources: [], attrs: {} },
      ],
    };
    expect(subtypeFamilies(graph)).toEqual([
      ["Flutter", "NSTEMI"],
      ["STEMI", "anterior STEMI", "inferior STEMI", "septal STEMI"],
    ]);
  });

  it("reads subtype_of from edge attributes when relation is empty", () => {
    const graph = {
      nodes: [diagnosis("child"), diagnosis("parent")],
      edges: [{
        id: "sub",
        from: "child",
        to: "parent",
        relation: "",
        sources: [],
        attrs: { relationship: "subtype_of" },
      }],
    };
    expect(subtypeFamilies(graph)).toEqual([["child", "parent"]]);
  });

  it("draws one padded hull around two or more boxes", () => {
    expect(subtypeHullBox([{ left: 0, top: 0, right: 10, bottom: 10 }])).toBeNull();
    expect(subtypeHullBox([
      { left: 0, top: 2, right: 8, bottom: 9 },
      { left: 12, top: 0, right: 20, bottom: 14 },
    ])).toEqual({ left: -16, top: -16, right: 36, bottom: 30 });
    const ctx = {
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      arcTo: vi.fn(),
      closePath: vi.fn(),
      fill: vi.fn(),
      stroke: vi.fn(),
      setLineDash: vi.fn(),
    } as unknown as CanvasRenderingContext2D;
    drawSubtypeHull(ctx, { left: 0, top: 0, right: 40, bottom: 20 });
    expect(ctx.fill).toHaveBeenCalled();
    expect(ctx.stroke).toHaveBeenCalled();
  });
});
