import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphResponse } from "../src/types";

const mocks = vi.hoisted(() => ({
  saveActiveKb: vi.fn(),
  deleteKnowledgeBase: vi.fn(),
  useGraphData: vi.fn(),
}));

vi.mock("../src/services/api", () => ({
  saveActiveKb: mocks.saveActiveKb,
  deleteKnowledgeBase: mocks.deleteKnowledgeBase,
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "a.graphml", source: "stored" })),
}));

vi.mock("../src/hooks/useGraphData", () => ({
  useGraphData: mocks.useGraphData,
}));

vi.mock("../src/components/GraphMainPane", () => ({
  GraphMainPane: ({
    selectedGraphPath,
    graph,
    onNodeClick,
  }: {
    selectedGraphPath: string;
    graph: { nodes: Array<{ id: string; label: string }> } | null;
    onNodeClick: (nodeId: string) => void;
  }) => (
    <div data-testid="graph-pane" data-path={selectedGraphPath}>
      {(graph?.nodes ?? []).map((node) => (
        <button key={node.id} type="button" onClick={() => onNodeClick(node.id)}>
          {`graph-node-${node.id}`}
        </button>
      ))}
    </div>
  ),
}));

import { SelectKnowledgeBaseWindow } from "../src/components/home/SelectKnowledgeBaseWindow";

const graph: GraphResponse = {
  meta: { path: "a.graphml", node_count: 1, edge_count: 0 },
  nodes: [{ id: "age", label: "Age", type: "Patient", sources: [], attrs: {} }],
  edges: [],
  source_to_nodes: {},
  source_to_edges: {},
};

describe("SelectKnowledgeBaseWindow", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    mocks.saveActiveKb.mockReset();
    mocks.saveActiveKb.mockImplementation(async (path: string) => ({ path, source: "stored" }));
    mocks.deleteKnowledgeBase.mockReset();
    mocks.deleteKnowledgeBase.mockImplementation(async (path: string) => ({
      path,
      graphs: ["a.graphml"],
    }));
    mocks.useGraphData.mockImplementation((graphPath: string | null) => ({
      graph: graphPath ? { ...graph, meta: { ...graph.meta, path: graphPath } } : null,
      loading: false,
      error: null,
    }));
  });

  it("lists the same knowledge bases as Diagnose Patient and publishes as active", async () => {
    const onPublished = vi.fn();
    render(
      <SelectKnowledgeBaseWindow
        open
        graphs={["a.graphml", "b.graphml"]}
        activePath="a.graphml"
        onPublished={onPublished}
        onClose={vi.fn()}
      />,
    );
    const panel = screen.getByTestId("select-knowledge-base-window");
    expect(within(panel).getByTestId("select-kb-open-picker")).toHaveTextContent("a.graphml");
    expect(within(panel).getByTestId("graph-pane")).toHaveAttribute("data-path", "a.graphml");
    expect(within(panel).getByTestId("details-panel")).toBeInTheDocument();
    expect(within(panel).getByTestId("select-kb-split")).toBeInTheDocument();

    fireEvent.click(within(panel).getByTestId("select-kb-open-picker"));
    expect(screen.getByTestId("graph-browser-file-a.graphml")).toBeInTheDocument();
    expect(screen.getByTestId("graph-browser-file-b.graphml")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("graph-browser-file-b.graphml"));
    expect(within(panel).getByTestId("graph-pane")).toHaveAttribute("data-path", "b.graphml");

    fireEvent.click(within(panel).getByText("graph-node-age"));
    expect(within(panel).getByTestId("details-panel")).toHaveTextContent("Node Details");

    fireEvent.click(within(panel).getByTestId("publish-active-kb"));
    await waitFor(() => {
      expect(mocks.saveActiveKb).toHaveBeenCalledWith("b.graphml");
    });
    expect(onPublished).toHaveBeenCalledWith("b.graphml");
    expect(within(panel).getByTestId("publish-active-kb-note")).toHaveTextContent("Active KB set to b.graphml.");
  });

  it("disables Delete for the active KB and asks for confirmation for the others", async () => {
    const onDeleted = vi.fn();
    render(
      <SelectKnowledgeBaseWindow
        open
        graphs={["a.graphml", "b.graphml"]}
        activePath="a.graphml"
        onPublished={vi.fn()}
        onDeleted={onDeleted}
        onClose={vi.fn()}
      />,
    );
    const panel = screen.getByTestId("select-knowledge-base-window");
    const activeDelete = within(panel).getByTestId("delete-kb");
    expect(activeDelete).toBeDisabled();
    expect(screen.getByTitle("Publish another knowledge base first.")).toContainElement(activeDelete);

    fireEvent.click(within(panel).getByTestId("select-kb-open-picker"));
    fireEvent.click(screen.getByTestId("graph-browser-file-b.graphml"));
    const otherDelete = within(panel).getByTestId("delete-kb");
    expect(otherDelete).toBeEnabled();
    expect(screen.queryByTitle("Publish another knowledge base first.")).not.toBeInTheDocument();

    fireEvent.click(otherDelete);
    expect(screen.getByTestId("delete-kb-dialog")).toHaveTextContent("This cannot be undone.");
    expect(mocks.deleteKnowledgeBase).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("delete-kb-cancel"));
    expect(screen.queryByTestId("delete-kb-dialog")).not.toBeInTheDocument();
    expect(mocks.deleteKnowledgeBase).not.toHaveBeenCalled();

    fireEvent.click(within(panel).getByTestId("delete-kb"));
    fireEvent.click(screen.getByTestId("delete-kb-confirm"));
    await waitFor(() => {
      expect(mocks.deleteKnowledgeBase).toHaveBeenCalledWith("b.graphml");
    });
    expect(onDeleted).toHaveBeenCalledWith(["a.graphml"]);
    expect(screen.queryByTestId("delete-kb-dialog")).not.toBeInTheDocument();
  });
});
