import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("../src/components/GraphCanvas", async () => {
  const React = await import("react");
  return {
    GraphCanvas: ({
      graph,
      nodeFontSize,
      fitRequest,
      onNodeClick,
      onNodeDoubleClick,
      onNodeMiddleClick,
      onNodeRightClick,
      onCounterSegmentClick,
      onCounterNodeClick,
    }: {
      graph: {
        nodes: Array<{
          id: string;
          type?: string;
          attrs?: {
            parentId?: string;
            side?: string;
            segments?: Array<{ type: string; childIds?: string[] }>;
          };
        }>;
      } | null;
      nodeFontSize?: number;
      fitRequest?: { ids: string[]; token: number };
      onNodeClick: (nodeId: string) => void;
      onNodeDoubleClick?: (nodeId: string) => void;
      onNodeMiddleClick?: (nodeId: string) => void;
      onNodeRightClick?: (nodeId: string) => void;
      onCounterSegmentClick?: (parentId: string, type: string, side?: string) => void;
      onCounterNodeClick?: (parentId: string, nodeId: string, side?: string) => void;
    }) => {
      const [hoverKey, setHoverKey] = React.useState<string | null>(null);
      const hover = (graph?.nodes ?? []).flatMap((node) => (
        (node.attrs?.segments ?? []).map((segment) => ({ node, segment }))
      )).find(({ node, segment }) => `${node.id}:${segment.type}` === hoverKey);
      return (
        <div
          data-testid="graph-canvas"
          data-node-font-size={String(nodeFontSize ?? "")}
          data-node-ids={(graph?.nodes ?? []).map((node) => node.id).join(",")}
          data-fit-ids={(fitRequest?.ids ?? []).join(",")}
          data-fit-token={String(fitRequest?.token ?? 0)}
        >
          {(graph?.nodes ?? []).map((node) => (
            <button
              key={node.id}
              type="button"
              data-testid={`canvas-node-${node.id}`}
              onClick={() => onNodeClick(node.id)}
              onDoubleClick={() => onNodeDoubleClick?.(node.id)}
              onMouseDown={(event) => {
                if (event.button === 1) {
                  onNodeMiddleClick?.(node.id);
                }
              }}
              onContextMenu={(event) => {
                event.preventDefault();
                onNodeRightClick?.(node.id);
              }}
            >
              {node.id}
            </button>
          ))}
          {(graph?.nodes ?? []).flatMap((node) => (
            (node.attrs?.segments ?? []).map((segment) => (
              <button
                key={`${node.id}-${segment.type}`}
                type="button"
                data-testid={`counter-seg-${node.attrs?.side === "parents" ? "parents-" : ""}${node.attrs?.parentId}-${segment.type}`}
                onMouseEnter={() => setHoverKey(`${node.id}:${segment.type}`)}
                onClick={() => onCounterSegmentClick?.(
                  String(node.attrs?.parentId),
                  segment.type,
                  node.attrs?.side,
                )}
              >
                {segment.type}
              </button>
            ))
          ))}
          {hover ? (
            <div data-testid="counter-segment-popup">
              {(hover.segment.childIds ?? []).map((id) => (
                <button
                  key={id}
                  type="button"
                  data-testid={`counter-popup-node-${id}`}
                  onClick={() => onCounterNodeClick?.(
                    String(hover.node.attrs?.parentId),
                    id,
                    hover.node.attrs?.side,
                  )}
                >
                  {id}
                </button>
              ))}
            </div>
          ) : null}
        </div>
      );
    },
  };
});

import { GraphMainPane } from "../src/components/GraphMainPane";
import { nodeTypeColor } from "../src/constants";
import { splitTrackTemplate } from "../src/utils/uiPreferences";

describe("GraphMainPane", () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    window.localStorage.removeItem("graph-viewer.node-label-size");
  });

  it("hides only isolated ECG nodes when enabled", () => {
    render(
      <GraphMainPane
        selectedGraphPath="sample.graphml"
        loading={false}
        error={null}
        selectedNodeId={null}
        selectedEdgeId={null}
        externalHighlightedNodeIds={new Set()}
        externalHighlightedEdgeIds={new Set()}
        externalFitRequest={{ ids: [], token: 0 }}
        onNodeClick={vi.fn()}
        onEdgeClick={vi.fn()}
        onCanvasClick={vi.fn()}
        graph={{
          meta: { path: "sample", node_count: 4, edge_count: 1 },
          nodes: [
            { id: "n1", label: "Connected symptom", type: "ECG", sources: [], attrs: {} },
            { id: "n2", label: "Connected diagnosis", type: "Diagnosis", sources: [], attrs: {} },
            { id: "n3", label: "Isolated symptom", type: "ECG", sources: [], attrs: {} },
            { id: "n4", label: "Isolated diagnosis", type: "Diagnosis", sources: [], attrs: {} },
          ],
          edges: [{ id: "e1", from: "n1", to: "n2", sources: [], attrs: {} }],
          source_to_nodes: {},
          source_to_edges: {},
        }}
      />,
    );

    const canvas = screen.getByTestId("graph-canvas");
    expect(canvas).toHaveAttribute("data-node-ids", "n1,n2,n4");
    expect(screen.queryByLabelText("Hide single nodes")).not.toBeInTheDocument();
  });

  it("shows a loading bar while the graph is not displayed", () => {
    render(
      <GraphMainPane
        selectedGraphPath="sample.graphml"
        loading
        error={null}
        selectedNodeId={null}
        selectedEdgeId={null}
        externalHighlightedNodeIds={new Set()}
        externalHighlightedEdgeIds={new Set()}
        externalFitRequest={{ ids: [], token: 0 }}
        onNodeClick={vi.fn()}
        onEdgeClick={vi.fn()}
        onCanvasClick={vi.fn()}
        graph={null}
      />,
    );

    expect(screen.getByTestId("graph-loading")).toBeInTheDocument();
    expect(screen.getByText("Loading graph")).toBeInTheDocument();
    expect(screen.queryByText("Loading graph...")).not.toBeInTheDocument();
  });

  it("changes node label size from the slider above the legend", () => {
    render(
      <GraphMainPane
        selectedGraphPath="sample.graphml"
        loading={false}
        error={null}
        selectedNodeId={null}
        selectedEdgeId={null}
        externalHighlightedNodeIds={new Set()}
        externalHighlightedEdgeIds={new Set()}
        externalFitRequest={{ ids: [], token: 0 }}
        onNodeClick={vi.fn()}
        onEdgeClick={vi.fn()}
        onCanvasClick={vi.fn()}
        graph={{
          meta: { path: "sample", node_count: 1, edge_count: 0 },
          nodes: [
            { id: "n1", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
          ],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
        }}
      />,
    );

    const slider = screen.getByLabelText("Node size");
    expect(slider).toBeInTheDocument();
    fireEvent.change(slider, { target: { value: "22" } });
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-node-font-size", "22");
  });

  it("searches the full graph catalog without selecting the node in details", () => {
    vi.useFakeTimers();
    const onNodeClick = vi.fn();
    const scoped = {
      meta: { path: "sample", node_count: 2, edge_count: 1 },
      nodes: [
        { id: "stemi_rule", label: "STEMI rule", type: "Rule", sources: [], attrs: {} },
        { id: "stemi", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
      ],
      edges: [{ id: "e1", from: "stemi_rule", to: "stemi", sources: [], attrs: {} }],
      source_to_nodes: {},
      source_to_edges: {},
    };
    const full = {
      ...scoped,
      meta: { path: "sample", node_count: 4, edge_count: 2 },
      nodes: [
        ...scoped.nodes,
        { id: "unrelated_rule", label: "Unrelated rule", type: "Rule", sources: [], attrs: {} },
        { id: "unrelated_dx", label: "Unrelated", type: "Diagnosis", sources: [], attrs: {} },
      ],
      edges: [
        ...scoped.edges,
        { id: "e2", from: "unrelated_rule", to: "unrelated_dx", sources: [], attrs: {} },
      ],
    };

    render(
      <GraphMainPane
        selectedGraphPath="sample.graphml"
        loading={false}
        error={null}
        selectedNodeId={null}
        selectedEdgeId={null}
        externalHighlightedNodeIds={new Set()}
        externalHighlightedEdgeIds={new Set()}
        externalFitRequest={{ ids: [], token: 0 }}
        onNodeClick={onNodeClick}
        onEdgeClick={vi.fn()}
        onCanvasClick={vi.fn()}
        graph={scoped}
        searchGraph={full}
      />,
    );

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "Unrelated" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });

    const result = screen.getByRole("option", { name: "Unrelated" });
    expect(result).toBeInTheDocument();
    fireEvent.click(result);
    expect(onNodeClick).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("canvas-node-unrelated_dx"));
    expect(onNodeClick).toHaveBeenCalledWith("unrelated_dx");
    vi.useRealTimers();
  });

  it("fills the search box from an external search request", () => {
    render(
      <GraphMainPane
        selectedGraphPath="sample.graphml"
        loading={false}
        error={null}
        selectedNodeId={null}
        selectedEdgeId={null}
        externalHighlightedNodeIds={new Set()}
        externalHighlightedEdgeIds={new Set()}
        externalFitRequest={{ ids: [], token: 0 }}
        externalSearchRequest={{ query: "Proximal_LAD_occlusion", token: 1 }}
        onNodeClick={vi.fn()}
        onEdgeClick={vi.fn()}
        onCanvasClick={vi.fn()}
        graph={{
          meta: { path: "sample", node_count: 1, edge_count: 0 },
          nodes: [
            { id: "n1", label: "Proximal_LAD_occlusion", type: "Diagnosis", sources: [], attrs: {} },
          ],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
        }}
      />,
    );

    expect(screen.getByLabelText("Search graph nodes")).toHaveValue("Proximal_LAD_occlusion");
  });

  it("reveals only a path to an external node from currently visible nodes", () => {
    render(
      <GraphMainPane
        {...foldPaneProps}
        externalNodeFocusRequest={{ id: "formula", token: 1 }}
      />,
    );

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(ids).toContain("dx_a");
    expect(ids).toContain("rule_a");
    expect(ids).toContain("formula");
    expect(ids).not.toContain("metric");
    expect(ids).not.toContain("rule_b");
  });

  it("re-roots only when an external node has no path from the visible graph", () => {
    render(
      <GraphMainPane
        {...foldPaneProps}
        graph={{
          ...foldGraph,
          nodes: [
            ...foldGraph.nodes,
            { id: "orphan", label: "Orphan", type: "Diagnosis", sources: [], attrs: {} },
          ],
        }}
        externalNodeFocusRequest={{ id: "orphan", token: 1 }}
      />,
    );

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(ids).toContain("orphan");
    expect(ids).not.toContain("dx_a");
    expect(ids).not.toContain("rule_a");
  });

  it("focuses an external node without filling the search box", () => {
    render(
      <GraphMainPane
        selectedGraphPath="sample.graphml"
        loading={false}
        error={null}
        selectedNodeId={null}
        selectedEdgeId={null}
        externalHighlightedNodeIds={new Set()}
        externalHighlightedEdgeIds={new Set()}
        externalFitRequest={{ ids: [], token: 0 }}
        externalNodeFocusRequest={{ id: "n1", token: 1 }}
        onNodeClick={vi.fn()}
        onEdgeClick={vi.fn()}
        onCanvasClick={vi.fn()}
        graph={{
          meta: { path: "sample", node_count: 1, edge_count: 0 },
          nodes: [
            { id: "n1", label: "Proximal_LAD_occlusion", type: "Diagnosis", sources: [], attrs: {} },
          ],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
        }}
      />,
    );

    expect(screen.getByLabelText("Search graph nodes")).toHaveValue("");
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-node-ids", "n1");
  });

  const foldGraph = {
    meta: { path: "sample.graphml", node_count: 5, edge_count: 4 },
    nodes: [
      { id: "metric", label: "metric", type: "ECG", sources: [], attrs: {} },
      { id: "formula", label: "formula", type: "ECG", sources: [], attrs: {} },
      { id: "rule_a", label: "Rule A", type: "Rule", sources: [], attrs: {} },
      { id: "rule_b", label: "Rule B", type: "Rule", sources: [], attrs: {} },
      { id: "dx_a", label: "Dx A", type: "Diagnosis", sources: [], attrs: {} },
    ],
    edges: [
      { id: "e1", from: "metric", to: "formula", sources: [], attrs: {} },
      { id: "e2", from: "formula", to: "rule_a", sources: [], attrs: {} },
      { id: "e3", from: "rule_a", to: "dx_a", sources: [], attrs: {} },
      { id: "e4", from: "rule_b", to: "rule_a", sources: [], attrs: {} },
    ],
    source_to_nodes: {},
    source_to_edges: {},
  };

  const foldPaneProps = {
    selectedGraphPath: "sample.graphml",
    loading: false,
    error: null,
    selectedNodeId: null,
    selectedEdgeId: null,
    externalHighlightedNodeIds: new Set<string>(),
    externalHighlightedEdgeIds: new Set<string>(),
    externalFitRequest: { ids: [], token: 0 },
    onNodeClick: vi.fn(),
    onEdgeClick: vi.fn(),
    onCanvasClick: vi.fn(),
    graph: foldGraph,
    foldRootId: "dx_a",
  };

  it("shows only the fold root and a child-count placeholder", () => {
    render(<GraphMainPane {...foldPaneProps} />);

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids")?.split(",") ?? [];
    expect(ids).toContain("dx_a");
    expect(ids.some((id) => id.includes("dx_a") && id.includes("fold_counter"))).toBe(true);
    expect(ids).not.toContain("rule_a");
    expect(ids).not.toContain("rule_b");
    expect(ids).not.toContain("formula");
  });

  it("adds folded children when a counter segment is clicked", () => {
    render(<GraphMainPane {...foldPaneProps} />);

    fireEvent.click(screen.getByTestId("counter-seg-dx_a-Rule"));

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids")?.split(",") ?? [];
    expect(ids).toContain("rule_a");
    expect(ids).not.toContain("formula");
    expect(ids).not.toContain("rule_b");
    expect(screen.queryByTestId("counter-seg-dx_a-Rule")).not.toBeInTheDocument();
    expect(screen.getByTestId("counter-seg-rule_a-Rule")).toBeInTheDocument();
    expect(screen.getByTestId("counter-seg-rule_a-ECG")).toBeInTheDocument();
  });

  it("lists counted nodes on counter hover and unfolds only the clicked one", () => {
    const twoRules = {
      ...foldGraph,
      meta: { ...foldGraph.meta, node_count: 6, edge_count: 5 },
      nodes: [
        ...foldGraph.nodes,
        { id: "rule_c", label: "Rule C", type: "Rule", sources: [], attrs: {} },
      ],
      edges: [
        ...foldGraph.edges,
        { id: "e5", from: "rule_c", to: "dx_a", sources: [], attrs: {} },
      ],
    };
    render(<GraphMainPane {...foldPaneProps} graph={twoRules} />);

    fireEvent.mouseEnter(screen.getByTestId("counter-seg-dx_a-Rule"));
    expect(screen.getByTestId("counter-segment-popup")).toBeInTheDocument();
    expect(screen.getByTestId("counter-popup-node-rule_a")).toBeInTheDocument();
    expect(screen.getByTestId("counter-popup-node-rule_c")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("counter-popup-node-rule_c"));
    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids")?.split(",") ?? [];
    expect(ids).toContain("rule_c");
    expect(ids).not.toContain("rule_a");
    expect(screen.getByTestId("counter-seg-dx_a-Rule")).toBeInTheDocument();
  });

  it("still unfolds every counted node when the counter segment is clicked", () => {
    const twoRules = {
      ...foldGraph,
      meta: { ...foldGraph.meta, node_count: 6, edge_count: 5 },
      nodes: [
        ...foldGraph.nodes,
        { id: "rule_c", label: "Rule C", type: "Rule", sources: [], attrs: {} },
      ],
      edges: [
        ...foldGraph.edges,
        { id: "e5", from: "rule_c", to: "dx_a", sources: [], attrs: {} },
      ],
    };
    render(<GraphMainPane {...foldPaneProps} graph={twoRules} />);

    fireEvent.click(screen.getByTestId("counter-seg-dx_a-Rule"));
    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids")?.split(",") ?? [];
    expect(ids).toContain("rule_a");
    expect(ids).toContain("rule_c");
    expect(screen.queryByTestId("counter-seg-dx_a-Rule")).not.toBeInTheDocument();
  });

  it("drops the unfolded type from a counter that still has other children", () => {
    render(<GraphMainPane {...foldPaneProps} />);

    fireEvent.click(screen.getByTestId("counter-seg-dx_a-Rule"));
    fireEvent.click(screen.getByTestId("counter-seg-rule_a-Rule"));

    expect(screen.queryByTestId("counter-seg-rule_a-Rule")).not.toBeInTheDocument();
    expect(screen.getByTestId("counter-seg-rule_a-ECG")).toBeInTheDocument();
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("rule_b");
  });

  it("folds the farther tentacle from the root and keeps an alternate path", () => {
    render(<GraphMainPane {...foldPaneProps} />);

    fireEvent.click(screen.getByTestId("counter-seg-dx_a-Rule"));
    fireEvent.click(screen.getByTestId("counter-seg-rule_a-ECG"));
    fireEvent.click(screen.getByTestId("counter-seg-formula-ECG"));
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("metric");

    fireEvent.contextMenu(screen.getByTestId("canvas-node-formula"));
    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(ids).toContain("dx_a");
    expect(ids).toContain("rule_a");
    expect(ids).not.toContain("formula");
    expect(ids).not.toContain("metric");
  });

  it("folds a node on right-click and expands incoming children on middle-click", () => {
    vi.useFakeTimers();
    render(<GraphMainPane {...foldPaneProps} />);

    fireEvent.click(screen.getByTestId("counter-seg-dx_a-Rule"));
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("rule_a");

    fireEvent.contextMenu(screen.getByTestId("canvas-node-dx_a"));
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).not.toContain("rule_a");

    const fitTokenBefore = screen.getByTestId("graph-canvas").getAttribute("data-fit-token");
    fireEvent.mouseDown(screen.getByTestId("canvas-node-dx_a"), { button: 1 });
    act(() => {
      vi.advanceTimersByTime(500);
    });
    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids")?.split(",") ?? [];
    expect(ids).toContain("rule_a");
    expect(ids).toContain("formula");
    expect(ids).toContain("metric");
    expect(ids).toContain("rule_b");
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-token", fitTokenBefore);
    vi.useRealTimers();
  });

  it("unfolds children when a left-panel children search is requested", () => {
    render(
      <GraphMainPane
        {...foldPaneProps}
        externalSearchRequest={{ query: "children:Dx A", token: 1 }}
      />,
    );

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids")?.split(",") ?? [];
    expect(ids).toContain("dx_a");
    expect(ids).toContain("rule_a");
    expect(ids).toContain("formula");
    expect(ids).toContain("metric");
    expect(ids).toContain("rule_b");
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-token", "0");
  });

  it("uses the persisted search results height when middle-clicking a node", () => {
    render(<GraphMainPane {...foldPaneProps} searchResultsHeightRatio={0.7} />);

    fireEvent.mouseDown(screen.getByTestId("canvas-node-dx_a"), { button: 1 });

    const body = document.querySelector(".graph-body") as HTMLElement;
    expect(body).toHaveClass("has-search-results");
    expect(body.style.gridTemplateRows).toBe(splitTrackTemplate(0.7));
    expect(screen.getByTestId("search-results-split")).toBeInTheDocument();
  });

  it("shows a parent counter and unfolds hidden parents", () => {
    render(<GraphMainPane {...foldPaneProps} foldRootId="rule_b" />);

    expect(screen.getByTestId("counter-seg-parents-rule_b-Rule")).toBeInTheDocument();
    expect(screen.queryByTestId("graph-canvas")?.getAttribute("data-node-ids")).not.toContain("rule_a");

    fireEvent.click(screen.getByTestId("counter-seg-parents-rule_b-Rule"));

    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("rule_a");
    expect(screen.queryByTestId("counter-seg-parents-rule_b-Rule")).not.toBeInTheDocument();
  });

  it("double-clicking a node re-roots without hiding visible nodes", () => {
    render(<GraphMainPane {...foldPaneProps} />);
    fireEvent.click(screen.getByTestId("counter-seg-dx_a-Rule"));
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("rule_a");
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("dx_a");

    fireEvent.doubleClick(screen.getByTestId("canvas-node-rule_a"));

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(ids).toContain("rule_a");
    expect(ids).toContain("dx_a");
    expect(ids).toContain("__fold_counter__:rule_a");

    fireEvent.contextMenu(screen.getByTestId("canvas-node-dx_a"));
    const afterFold = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(afterFold).toContain("rule_a");
    expect(afterFold).not.toContain("dx_a");
  });

  it("reveals a path to a search candidate instead of re-rooting", () => {
    vi.useFakeTimers();
    render(<GraphMainPane {...foldPaneProps} />);

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "Rule B" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("option", { name: "Rule B" }));

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids")?.split(",") ?? [];
    expect(ids).toContain("rule_b");
    expect(ids).toContain("dx_a");
    expect(ids).toContain("rule_a");
    expect(ids).not.toContain("formula");
    vi.useRealTimers();
  });

  it("selects children when middle-clicking a search result", () => {
    vi.useFakeTimers();
    render(<GraphMainPane {...foldPaneProps} />);

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "Dx A" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.mouseDown(screen.getByRole("option", { name: "Dx A" }), { button: 1 });
    act(() => {
      vi.advanceTimersByTime(500);
    });

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids")?.split(",") ?? [];
    expect(ids).toContain("dx_a");
    expect(ids).toContain("rule_a");
    expect(ids).toContain("formula");
    expect(ids).toContain("metric");
    expect(ids).toContain("rule_b");
    expect(screen.getByLabelText("Search graph nodes")).toHaveValue("children:Dx A");
    vi.useRealTimers();
  });

  it("pins a search result on double-click like a graph node", () => {
    vi.useFakeTimers();
    render(<GraphMainPane {...foldPaneProps} />);
    fireEvent.click(screen.getByTestId("counter-seg-dx_a-Rule"));
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("rule_a");

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "Rule A" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.doubleClick(screen.getByRole("option", { name: "Rule A" }));

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(ids).toContain("rule_a");
    expect(ids).toContain("dx_a");
    expect(ids).toContain("__fold_counter__:rule_a");
    expect(screen.getByLabelText("Search graph nodes")).toHaveValue("Rule A");

    fireEvent.contextMenu(screen.getByTestId("canvas-node-dx_a"));
    const afterFold = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(afterFold).toContain("rule_a");
    expect(afterFold).not.toContain("dx_a");
    vi.useRealTimers();
  });

  it("pins from an external pin request like a graph node double-click", () => {
    const { rerender } = render(<GraphMainPane {...foldPaneProps} />);
    fireEvent.click(screen.getByTestId("counter-seg-dx_a-Rule"));
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("rule_a");
    expect(screen.getByTestId("graph-canvas").getAttribute("data-node-ids")).toContain("dx_a");

    rerender(
      <GraphMainPane
        {...foldPaneProps}
        externalPinRequest={{ id: "rule_a", token: 1 }}
      />,
    );

    const ids = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(ids).toContain("rule_a");
    expect(ids).toContain("dx_a");
    expect(ids).toContain("__fold_counter__:rule_a");

    fireEvent.contextMenu(screen.getByTestId("canvas-node-dx_a"));
    const afterFold = screen.getByTestId("graph-canvas").getAttribute("data-node-ids") ?? "";
    expect(afterFold).toContain("rule_a");
    expect(afterFold).not.toContain("dx_a");
  });

  it("labels source chips with section titles instead of source paths", () => {
    render(
      <GraphMainPane
        selectedGraphPath="sample.graphml"
        loading={false}
        error={null}
        selectedNodeId={null}
        selectedEdgeId={null}
        externalHighlightedNodeIds={new Set()}
        externalHighlightedEdgeIds={new Set()}
        externalFitRequest={{ ids: [], token: 0 }}
        onNodeClick={vi.fn()}
        onEdgeClick={vi.fn()}
        onCanvasClick={vi.fn()}
        sources={{
          "ECG_Emergency_Decision_Making/V1/12": {
            id: "ECG_Emergency_Decision_Making/V1/12",
            title: "Anterior STEMI mimics",
            heading_path: "Chapter 4 > Anterior STEMI mimics",
            page_content: "text",
            html: "",
            metadata: {},
          },
        }}
        graph={{
          meta: { path: "sample", node_count: 1, edge_count: 0 },
          nodes: [
            {
              id: "dx",
              label: "STEMI",
              type: "Diagnosis",
              sources: ["ECG_Emergency_Decision_Making/V1/12"],
              attrs: {},
            },
          ],
          edges: [],
          source_to_nodes: { "ECG_Emergency_Decision_Making/V1/12": ["dx"] },
          source_to_edges: {},
        }}
      />,
    );

    const chip = screen.getByTestId("top-source-chip-ECG_Emergency_Decision_Making/V1/12");
    expect(chip).toHaveTextContent("Anterior STEMI mimics");
    expect(chip).not.toHaveTextContent("ECG_Emergency_Decision_Making/V1/12");
  });

  it("colors source chips from the most common type in the full catalog", () => {
    render(
      <GraphMainPane
        selectedGraphPath="sample.graphml"
        loading={false}
        error={null}
        selectedNodeId={null}
        selectedEdgeId={null}
        externalHighlightedNodeIds={new Set()}
        externalHighlightedEdgeIds={new Set()}
        externalFitRequest={{ ids: [], token: 0 }}
        onNodeClick={vi.fn()}
        onEdgeClick={vi.fn()}
        onCanvasClick={vi.fn()}
        graph={{
          meta: { path: "sample", node_count: 1, edge_count: 0 },
          nodes: [
            { id: "dx", label: "STEMI", type: "Diagnosis", sources: ["s1"], attrs: {} },
          ],
          edges: [],
          source_to_nodes: { s1: ["dx"] },
          source_to_edges: {},
        }}
        searchGraph={{
          meta: { path: "sample", node_count: 4, edge_count: 0 },
          nodes: [
            { id: "dx", label: "STEMI", type: "Diagnosis", sources: ["s1"], attrs: {} },
            { id: "r1", label: "Rule A", type: "Rule", sources: ["s1"], attrs: {} },
            { id: "r2", label: "Rule B", type: "Rule", sources: ["s1"], attrs: {} },
            { id: "r3", label: "Rule C", type: "Rule", sources: ["s1"], attrs: {} },
          ],
          edges: [],
          source_to_nodes: { s1: ["dx", "r1", "r2", "r3"] },
          source_to_edges: {},
        }}
      />,
    );

    expect(screen.getByTestId("top-source-chip-s1")).toHaveStyle({
      backgroundColor: nodeTypeColor("Rule"),
    });
  });
});
