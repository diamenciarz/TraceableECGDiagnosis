import { describe, expect, it } from "vitest";

import {
  createWikiTabState,
  WIKI_GRAPH_TAB_ID,
} from "../src/components/wiki/wikiTabs";
import {
  GRAPH_TAB_ROOT_ID,
  graphSubtreeTabTarget,
  graphTabViewLabel,
  graphWidgetTabTarget,
  isDefaultGraphTabView,
  resolveGraphTabDisplay,
  wikiActiveGraphTabView,
  wikiOpenGraphView,
  wikiTargetForGraphNode,
} from "../src/components/wiki/wikiGraphTab";
import type { GraphResponse } from "../src/types";

const graph: GraphResponse = {
  meta: { path: "g.graphml", node_count: 2, edge_count: 1 },
  nodes: [
    { id: "a", label: "A", type: "ECG", sources: [], attrs: {} },
    { id: "b", label: "B", type: "Rule", sources: [], attrs: {} },
  ],
  edges: [{ id: "e1", from: "a", to: "b", sources: [], attrs: {} }],
  source_to_nodes: {},
  source_to_edges: {},
};

describe("wikiGraphTab", () => {
  it("treats only the unscoped graph root as the default view", () => {
    expect(isDefaultGraphTabView(null)).toBe(true);
    expect(isDefaultGraphTabView({ type: "graph", id: GRAPH_TAB_ROOT_ID })).toBe(true);
    expect(isDefaultGraphTabView({ type: "graph", id: GRAPH_TAB_ROOT_ID, nodeIds: ["a"] })).toBe(false);
    expect(isDefaultGraphTabView({ type: "graph", id: GRAPH_TAB_ROOT_ID, foldRootId: "dx" })).toBe(false);
    expect(isDefaultGraphTabView({ type: "diagnosis", id: "STEMI" })).toBe(false);
    expect(graphTabViewLabel({ type: "graph", id: GRAPH_TAB_ROOT_ID })).toBe("Graph");
    expect(graphTabViewLabel({ type: "graph", id: "nodes:a", label: "Only A" })).toBe("Only A");
    expect(graphTabViewLabel({ type: "graph", id: "nodes:a", label: "  " })).toBe("nodes:a");
  });

  it("records widget views in the graph tab history", () => {
    const view = graphWidgetTabTarget(["b", "a"], "Widget");
    const next = wikiOpenGraphView(createWikiTabState(), view);
    expect(next.activeTabId).toBe(WIKI_GRAPH_TAB_ID);
    expect(wikiActiveGraphTabView(next)).toEqual(view);
  });

  it("navigates subtree targets on the graph tab", () => {
    const subtree = graphSubtreeTabTarget("dx", "STEMI");
    const next = wikiOpenGraphView(createWikiTabState(), subtree);
    const tab = next.tabs.find((entry) => entry.id === WIKI_GRAPH_TAB_ID);
    expect(tab?.history).toHaveLength(2);
    expect(tab?.cursor).toBe(1);
  });

  it("scopes display graphs from node ids on the active view", () => {
    const display = resolveGraphTabDisplay({
      view: graphWidgetTabTarget(["a"], "Only A"),
      scopedGraph: graph,
      fullGraph: graph,
      defaultFoldRootId: null,
    });
    expect(display.graph?.nodes.map((node) => node.id)).toEqual(["a"]);
    expect(display.fitNodeIds).toEqual(["a"]);
  });

  it("maps graph node types through the wiki index table", () => {
    expect(wikiTargetForGraphNode({ id: "qrs", label: "QRS", type: "ECG" })).toEqual({
      type: "feature",
      id: "qrs",
      label: "QRS",
    });
    expect(wikiTargetForGraphNode({ id: "wide", label: "Wide QRS", type: "Rule" })).toEqual({
      type: "rule",
      id: "wide",
      label: "Wide QRS",
    });
    expect(wikiTargetForGraphNode({ id: "x", label: "", type: "  " })).toEqual({
      type: "entity",
      id: "x",
      label: "x",
    });
  });
});
