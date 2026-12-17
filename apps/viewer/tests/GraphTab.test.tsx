import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { GraphTab } from "../src/components/graph/GraphTab";
import { handleTabFindShortcut, searchRegistry } from "../src/searchRegistry";
import type { GraphResponse } from "../src/types";

vi.mock("../src/components/GraphCanvas", () => ({
  GraphCanvas: ({
    onNodeClick,
    graph,
  }: {
    onNodeClick: (nodeId: string) => void;
    graph: { nodes: Array<{ id: string; label: string; type: string }> } | null;
  }) => (
    <div data-testid="graph-canvas">
      {(graph?.nodes ?? []).map((node) => (
        <button
          key={node.id}
          type="button"
          data-testid={`canvas-node-${node.id}`}
          onClick={() => onNodeClick(node.id)}
        >
          {node.label}
        </button>
      ))}
    </div>
  ),
}));

const graph: GraphResponse = {
  meta: { path: "g.graphml", node_count: 2, edge_count: 0 },
  nodes: [
    { id: "dx1", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
    { id: "rule1", label: "Rule", type: "Rule", sources: [], attrs: {} },
  ],
  edges: [],
  source_to_nodes: {},
  source_to_edges: {},
};

const baseProps = {
  selectedGraphPath: "g.graphml",
  display: { graph, foldRootId: null, fitNodeIds: null },
  searchGraph: graph,
  loading: false,
  error: null,
  sources: {},
  selectedEntity: null,
  externalHighlightedNodeIds: new Set<string>(),
  externalHighlightedEdgeIds: new Set<string>(),
  externalFitRequest: { ids: [], token: 0 },
  onNodeClick: vi.fn(),
  onEdgeClick: vi.fn(),
  onCanvasClick: vi.fn(),
};

describe("GraphTab", () => {
  afterEach(() => {
    cleanup();
    searchRegistry.clear();
    vi.clearAllMocks();
  });

  it("does not render the graph tab toolbar", () => {
    const { rerender } = render(<GraphTab {...baseProps} />);
    expect(screen.queryByTestId("graph-tab-search-toggle")).not.toBeInTheDocument();
    expect(document.querySelector(".graph-tab-toolbar")).not.toBeInTheDocument();
    rerender(
      <GraphTab
        {...baseProps}
        selectedEntity={{ kind: "node", node: graph.nodes[0] }}
      />,
    );
    expect(document.querySelector(".graph-tab-toolbar")).not.toBeInTheDocument();
  });

  it("reveals collapsed search on Ctrl+F", () => {
    render(<GraphTab {...baseProps} searchHotkeyEnabled />);
    expect(screen.getByTestId("graph-search-chrome")).toHaveAttribute("aria-hidden", "true");
    expect(screen.queryByLabelText("Search graph nodes")).not.toBeInTheDocument();
    act(() => {
      handleTabFindShortcut(
        new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true }),
        "graph",
      );
    });
    expect(screen.getByTestId("graph-search-chrome")).toHaveAttribute("aria-hidden", "false");
    expect(screen.getByLabelText("Search graph nodes")).toBeInTheDocument();
  });

  it("does not render an in-graph details panel when a node is selected", () => {
    render(
      <GraphTab
        {...baseProps}
        selectedEntity={{ kind: "node", node: graph.nodes[0] }}
      />,
    );
    expect(screen.queryByTestId("graph-tab-details")).not.toBeInTheDocument();
    expect(screen.queryByTestId("details-panel")).not.toBeInTheDocument();
  });

  it("opens the Details tab when the header button is clicked", () => {
    const onOpenDetailsTab = vi.fn();
    render(<GraphTab {...baseProps} onOpenDetailsTab={onOpenDetailsTab} />);
    fireEvent.click(screen.getByTestId("graph-tab-open-details"));
    expect(onOpenDetailsTab).toHaveBeenCalledTimes(1);
  });

  it("does not open Details when only selecting a node", () => {
    const onOpenDetailsTab = vi.fn();
    const onNodeClick = vi.fn();
    render(
      <GraphTab
        {...baseProps}
        onNodeClick={onNodeClick}
        onOpenDetailsTab={onOpenDetailsTab}
      />,
    );
    fireEvent.click(screen.getByTestId("canvas-node-dx1"));
    expect(onNodeClick).toHaveBeenCalledWith("dx1");
    expect(onOpenDetailsTab).not.toHaveBeenCalled();
  });
});
