import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { GraphMainPane } from "../src/components/GraphMainPane";
import { SearchPanel } from "../src/components/SearchPanel";
import { handleTabFindShortcut, searchRegistry } from "../src/searchRegistry";

vi.mock("../src/components/GraphCanvas", () => ({
  GraphCanvas: ({
    fitRequest,
  }: {
    fitRequest?: { ids: string[]; token: number };
  }) => (
    <div
      data-testid="graph-canvas"
      data-fit-ids={(fitRequest?.ids ?? []).join(",")}
      data-fit-token={String(fitRequest?.token ?? 0)}
    />
  ),
}));

const status = "Showing 16 node(s) and 15 edge(s) for children query.";

const paneProps = {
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
  graph: {
    meta: { path: "sample.graphml", node_count: 2, edge_count: 0 },
    nodes: [
      { id: "n1", label: "Rule A", type: "Rule", sources: [], attrs: {} },
      { id: "n2", label: "Rule B", type: "Rule", sources: [], attrs: {} },
    ],
    edges: [],
    source_to_nodes: {},
    source_to_edges: {},
  },
};

describe("SearchPanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("keeps the status visible when results are shown", () => {
    render(
      <SearchPanel
        value="children:foo"
        onChange={() => undefined}
        onClear={() => undefined}
        status={status}
      />,
    );

    expect(screen.getByText(status)).toBeInTheDocument();
    expect(screen.queryByTestId("search-results-split")).not.toBeInTheDocument();
  });
});

function dispatchGraphFind() {
  const event = new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true });
  act(() => {
    handleTabFindShortcut(event, "graph");
  });
  return event;
}

describe("graph search results split", () => {
  afterEach(() => {
    cleanup();
    searchRegistry.clear();
    vi.useRealTimers();
  });

  it("hides node size and legend with the graph when the split is fully down", () => {
    const { rerender } = render(
      <GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />,
    );

    expect(screen.getByTestId("graph-floating-legend")).toHaveAttribute("aria-hidden", "false");
    expect(screen.getByTestId("graph-legend")).toBeInTheDocument();
    expect(screen.getByLabelText("Node size")).toBeInTheDocument();

    rerender(<GraphMainPane {...paneProps} searchResultsHeightRatio={1} />);

    expect(screen.queryByTestId("graph-floating-legend")).not.toBeInTheDocument();
    expect(document.querySelector(".content-grid")).toHaveClass("is-collapsed");
  });

  it("stows node size and legend drawers against the right edge", () => {
    render(<GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />);

    const nodeSize = screen.getByTestId("node-size-drawer");
    const legend = screen.getByTestId("legend-drawer");
    expect(nodeSize).toHaveAttribute("data-open", "true");
    expect(legend).toHaveAttribute("data-open", "true");

    fireEvent.click(screen.getByRole("button", { name: "Hide node size" }));
    expect(nodeSize).toHaveAttribute("data-open", "false");
    expect(screen.getByRole("button", { name: "Show node size" })).toHaveTextContent("<");
    expect(legend).toHaveAttribute("data-open", "true");

    fireEvent.click(screen.getByRole("button", { name: "Hide legend" }));
    expect(legend).toHaveAttribute("data-open", "false");
    expect(screen.getByRole("button", { name: "Show legend" })).toHaveTextContent("<");

    fireEvent.click(screen.getByRole("button", { name: "Show node size" }));
    expect(nodeSize).toHaveAttribute("data-open", "true");
    expect(screen.getByRole("button", { name: "Hide node size" })).toHaveTextContent(">");
  });

  it("always shows the search split so the chrome can be dragged to the top", () => {
    render(<GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />);

    expect(screen.getByTestId("search-results-split")).toBeInTheDocument();
    expect(screen.getByTestId("graph-search-chrome")).toHaveAttribute("aria-hidden", "false");
    expect(screen.getByLabelText("Search graph nodes")).toBeInTheDocument();
    expect(screen.getByTestId("search-candidate-list")).toBeInTheDocument();
  });

  it("hides sources, search, and results when the split is closed", () => {
    vi.useFakeTimers();
    const { rerender } = render(
      <GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />,
    );

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "Rule" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });

    expect(screen.getByText(/node\(s\)/)).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Rule A" })).toBeInTheDocument();
    expect(screen.getByTestId("search-results-split")).toHaveAttribute("role", "separator");

    rerender(<GraphMainPane {...paneProps} searchResultsHeightRatio={0} />);

    expect(screen.getByTestId("graph-search-chrome")).toHaveAttribute("aria-hidden", "true");
    expect(screen.queryByTestId("search-candidate-list")).not.toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "Rule A" })).not.toBeInTheDocument();
    expect(screen.getByTestId("search-results-split")).toBeInTheDocument();
  });

  it("drags the results split like the details/signal pane splitter", () => {
    vi.useFakeTimers();
    const onHeightRatioChange = vi.fn();
    const onHeightRatioCommit = vi.fn();
    render(
      <GraphMainPane
        {...paneProps}
        searchResultsHeightRatio={0.25}
        onSearchResultsHeightRatioChange={onHeightRatioChange}
        onSearchResultsHeightRatioCommit={onHeightRatioCommit}
      />,
    );

    const body = document.querySelector(".graph-body") as HTMLElement;
    body.getBoundingClientRect = () => ({
      top: 0,
      bottom: 400,
      height: 400,
      left: 0,
      right: 400,
      width: 400,
      x: 0,
      y: 0,
      toJSON() {
        return {};
      },
    });

    const split = screen.getByTestId("search-results-split");
    fireEvent.pointerDown(split, { pointerId: 1, clientY: 40 });
    fireEvent.pointerUp(split, { pointerId: 1, clientY: 40 });
    expect(onHeightRatioChange).toHaveBeenCalled();
    expect(onHeightRatioCommit).toHaveBeenCalled();
  });

  it("opens the last search height and selects the box on Ctrl+F when collapsed", () => {
    const onHeightRatioChange = vi.fn();
    const onHeightRatioCommit = vi.fn();
    render(
      <GraphMainPane
        {...paneProps}
        searchResultsHeightRatio={0}
        searchResultsOpenHeightRatio={0.55}
        onSearchResultsHeightRatioChange={onHeightRatioChange}
        onSearchResultsHeightRatioCommit={onHeightRatioCommit}
      />,
    );

    dispatchGraphFind();
    expect(onHeightRatioChange).toHaveBeenCalledWith(0.55);
    expect(onHeightRatioCommit).toHaveBeenCalled();
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-token", "1");
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-ids", "");
  });

  it("zooms out to the whole graph on Ctrl+F while search is already open", () => {
    render(<GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />);

    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-token", "0");
    dispatchGraphFind();
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-token", "1");
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-ids", "");
  });

  it("does not move the camera when Esc clears the search box", () => {
    vi.useFakeTimers();
    render(<GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />);

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "Rule" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });
    const tokenAfterSearch = screen.getByTestId("graph-canvas").getAttribute("data-fit-token");
    expect(Number(tokenAfterSearch)).toBeGreaterThan(0);

    fireEvent.keyDown(window, { key: "Escape" });
    act(() => {
      vi.advanceTimersByTime(500);
    });

    expect(screen.getByLabelText("Search graph nodes")).toHaveValue("");
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-token", tokenAfterSearch);
    vi.useRealTimers();
  });

  it("does not move the camera when the search contents are deleted", () => {
    vi.useFakeTimers();
    render(<GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />);

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "Rule" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });
    const tokenAfterSearch = screen.getByTestId("graph-canvas").getAttribute("data-fit-token");
    expect(Number(tokenAfterSearch)).toBeGreaterThan(0);

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });

    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-token", tokenAfterSearch);
    vi.useRealTimers();
  });

  it("does not move the camera for a children: search", () => {
    vi.useFakeTimers();
    render(<GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />);

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "children:Rule A" },
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });

    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-token", "0");
    vi.useRealTimers();
  });

  it("deselects the details node on Escape while children: search is focused", () => {
    const onCanvasClick = vi.fn();
    const onDismissSelection = vi.fn();
    const onHeightRatioChange = vi.fn();
    render(
      <GraphMainPane
        {...paneProps}
        selectedNodeId="n1"
        searchResultsHeightRatio={0.25}
        onCanvasClick={onCanvasClick}
        onDismissSelection={onDismissSelection}
        onSearchResultsHeightRatioChange={onHeightRatioChange}
      />,
    );

    const input = screen.getByLabelText("Search graph nodes");
    fireEvent.change(input, { target: { value: "children:Rule A" } });
    input.focus();
    fireEvent.keyDown(input, { key: "Escape" });

    expect(onCanvasClick).toHaveBeenCalledTimes(1);
    expect(onDismissSelection).toHaveBeenCalledTimes(1);
    expect(input).toHaveValue("children:Rule A");
    expect(onHeightRatioChange).not.toHaveBeenCalled();
  });

  it("clears search and hides the search chrome on Escape when nothing is selected", () => {
    const onCanvasClick = vi.fn();
    const onHeightRatioChange = vi.fn();
    const onHeightRatioCommit = vi.fn();
    render(
      <GraphMainPane
        {...paneProps}
        selectedNodeId={null}
        searchResultsHeightRatio={0.25}
        onCanvasClick={onCanvasClick}
        onSearchResultsHeightRatioChange={onHeightRatioChange}
        onSearchResultsHeightRatioCommit={onHeightRatioCommit}
      />,
    );

    const input = screen.getByLabelText("Search graph nodes");
    fireEvent.change(input, { target: { value: "children:Rule A" } });
    fireEvent.keyDown(input, { key: "Escape" });

    expect(onCanvasClick).not.toHaveBeenCalled();
    expect(input).toHaveValue("");
    expect(onHeightRatioChange).toHaveBeenCalledWith(0);
    expect(onHeightRatioCommit).toHaveBeenCalled();
  });

  it("consumes Escape before deselecting when sticky guides are present", () => {
    const onCanvasClick = vi.fn();
    const onDismissSelection = vi.fn();
    let sticky = true;
    render(
      <GraphMainPane
        {...paneProps}
        selectedNodeId="n1"
        searchResultsHeightRatio={0.25}
        onCanvasClick={onCanvasClick}
        onDismissSelection={onDismissSelection}
        onBeforeDismissSelection={() => {
          if (!sticky) {
            return false;
          }
          sticky = false;
          return true;
        }}
      />,
    );

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onCanvasClick).not.toHaveBeenCalled();
    expect(onDismissSelection).not.toHaveBeenCalled();

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onCanvasClick).toHaveBeenCalledTimes(1);
    expect(onDismissSelection).toHaveBeenCalledTimes(1);
  });

  it("hides search on a second Escape before selection props update", () => {
    const onCanvasClick = vi.fn();
    const onDismissSelection = vi.fn();
    const onHeightRatioChange = vi.fn();
    const onHeightRatioCommit = vi.fn();
    render(
      <GraphMainPane
        {...paneProps}
        selectedNodeId="n1"
        searchResultsHeightRatio={0.25}
        onCanvasClick={onCanvasClick}
        onDismissSelection={onDismissSelection}
        onSearchResultsHeightRatioChange={onHeightRatioChange}
        onSearchResultsHeightRatioCommit={onHeightRatioCommit}
      />,
    );

    const input = screen.getByLabelText("Search graph nodes");
    fireEvent.change(input, { target: { value: "AMI" } });
    fireEvent.keyDown(window, { key: "Escape" });

    expect(onCanvasClick).toHaveBeenCalledTimes(1);
    expect(onDismissSelection).toHaveBeenCalledTimes(1);
    expect(onHeightRatioChange).not.toHaveBeenCalled();
    expect(input).toHaveValue("AMI");

    fireEvent.keyDown(window, { key: "Escape" });

    expect(onCanvasClick).toHaveBeenCalledTimes(1);
    expect(onHeightRatioChange).toHaveBeenCalledWith(0);
    expect(onHeightRatioCommit).toHaveBeenCalled();
    expect(input).toHaveValue("");
  });

  it("hides search on Escape from the window when the search box is not focused", () => {
    const onHeightRatioChange = vi.fn();
    const onHeightRatioCommit = vi.fn();
    render(
      <GraphMainPane
        {...paneProps}
        selectedNodeId={null}
        searchResultsHeightRatio={0.25}
        onSearchResultsHeightRatioChange={onHeightRatioChange}
        onSearchResultsHeightRatioCommit={onHeightRatioCommit}
      />,
    );

    fireEvent.change(screen.getByLabelText("Search graph nodes"), {
      target: { value: "Rule" },
    });
    fireEvent.keyDown(window, { key: "Escape" });

    expect(onHeightRatioChange).toHaveBeenCalledWith(0);
    expect(onHeightRatioCommit).toHaveBeenCalled();
    expect(screen.getByLabelText("Search graph nodes")).toHaveValue("");
  });

  it("does not intercept Ctrl+F when the graph pane is closed", () => {
    const onHeightRatioChange = vi.fn();
    render(
      <GraphMainPane
        {...paneProps}
        searchResultsHeightRatio={0}
        searchHotkeyEnabled={false}
        onSearchResultsHeightRatioChange={onHeightRatioChange}
      />,
    );

    const event = dispatchGraphFind();
    expect(onHeightRatioChange).not.toHaveBeenCalled();
    expect(event.defaultPrevented).toBe(false);
  });

  it("does not preventDefault on Ctrl+F when the focused tab has no search box", () => {
    render(<GraphMainPane {...paneProps} searchResultsHeightRatio={0.25} />);
    const event = new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true });
    expect(handleTabFindShortcut(event, "signal")).toBe(false);
    expect(event.defaultPrevented).toBe(false);
    const graphEvent = new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true });
    expect(handleTabFindShortcut(graphEvent, "graph")).toBe(true);
    expect(graphEvent.defaultPrevented).toBe(true);
    expect(screen.getByLabelText("Search graph nodes")).toBeInTheDocument();
  });
});
