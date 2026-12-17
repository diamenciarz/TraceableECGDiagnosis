import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { GraphWidget } from "../src/components/graph/GraphWidget";
import type { GraphResponse } from "../src/types";

vi.mock("../src/components/GraphCanvas", () => ({
  GraphCanvas: ({
    graph,
    fitRequest,
  }: {
    graph: { nodes: Array<{ id: string }> } | null;
    fitRequest?: { ids: string[]; token: number };
  }) => (
    <div
      data-testid="graph-canvas"
      data-node-ids={(graph?.nodes ?? []).map((node) => node.id).join(",")}
      data-fit-ids={(fitRequest?.ids ?? []).join(",")}
      data-fit-token={String(fitRequest?.token ?? 0)}
    />
  ),
}));

const graph: GraphResponse = {
  meta: { path: "g.graphml", node_count: 3, edge_count: 1 },
  nodes: [
    { id: "n1", label: "One", type: "ECG", sources: [], attrs: {} },
    { id: "n2", label: "Two", type: "Rule", sources: [], attrs: {} },
    { id: "n3", label: "Three", type: "Diagnosis", sources: [], attrs: {} },
  ],
  edges: [
    { id: "e1", from: "n1", to: "n2", sources: [], attrs: {} },
  ],
  source_to_nodes: {},
  source_to_edges: {},
};

describe("GraphWidget", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders only the requested nodes and fits to them", () => {
    render(<GraphWidget graph={graph} nodeIds={["n1", "n2"]} title="Scope" />);
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-node-ids", "n1,n2");
    expect(screen.getByTestId("graph-canvas")).toHaveAttribute("data-fit-ids", "n1,n2");
    expect(screen.queryByLabelText("Search graph nodes")).not.toBeInTheDocument();
  });

  it("bumps fit token on reset view", () => {
    render(<GraphWidget graph={graph} nodeIds={["n1"]} />);
    const canvas = screen.getByTestId("graph-canvas");
    expect(canvas).toHaveAttribute("data-fit-token", "0");
    fireEvent.click(screen.getByTestId("graph-widget-reset"));
    expect(canvas).toHaveAttribute("data-fit-token", "1");
  });

  it("calls onOpenAsTab from the detach control", () => {
    const onOpenAsTab = vi.fn();
    render(
      <GraphWidget graph={graph} nodeIds={["n1"]} onOpenAsTab={onOpenAsTab} />,
    );
    fireEvent.click(screen.getByTestId("graph-widget-open-tab"));
    expect(onOpenAsTab).toHaveBeenCalledTimes(1);
  });
});
