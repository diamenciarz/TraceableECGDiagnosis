import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { GraphBrowserDialog } from "../src/components/GraphBrowserDialog";

const graphs = [
  "run_x/Graph.graphml",
  "run_x/checkpoints/0002_phase/Graph.graphml",
  "loose.graphml",
];

describe("GraphBrowserDialog", () => {
  afterEach(() => {
    cleanup();
  });

  it("selects a nested graphml after unfolding folders", () => {
    const onSelect = vi.fn();
    const onClose = vi.fn();
    render(
      <GraphBrowserDialog
        open
        graphs={graphs}
        selectedGraphPath="run_x/Graph.graphml"
        onSelect={onSelect}
        onClose={onClose}
      />,
    );

    expect(screen.getByTestId("graph-browser-file-run_x/Graph.graphml")).toBeInTheDocument();
    expect(screen.queryByTestId("graph-browser-file-run_x/checkpoints/0002_phase/Graph.graphml")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Expand checkpoints" }));
    fireEvent.click(screen.getByRole("button", { name: "Expand 0002_phase" }));
    fireEvent.click(screen.getByTestId("graph-browser-file-run_x/checkpoints/0002_phase/Graph.graphml"));
    expect(onSelect).toHaveBeenCalledWith("run_x/checkpoints/0002_phase/Graph.graphml");
    expect(onClose).toHaveBeenCalled();
  });

  it("shift-clicks a run folder to unfold nested checkpoints", () => {
    render(
      <GraphBrowserDialog
        open
        graphs={graphs}
        selectedGraphPath="loose.graphml"
        onSelect={vi.fn()}
        onClose={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Collapse run_x" }));
    fireEvent.click(screen.getByTestId("graph-browser-toggle-run_x"), { shiftKey: true });
    expect(screen.getByTestId("graph-browser-file-run_x/checkpoints/0002_phase/Graph.graphml")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("graph-browser-fold-all"));
    expect(screen.queryByTestId("graph-browser-file-run_x/Graph.graphml")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("graph-browser-unfold-all"));
    expect(screen.getByTestId("graph-browser-file-run_x/checkpoints/0002_phase/Graph.graphml")).toBeInTheDocument();
  });

  it("puts Empty graph in the same folder tree", () => {
    const onSelect = vi.fn();
    const onClose = vi.fn();
    render(
      <GraphBrowserDialog
        open
        graphs={graphs}
        selectedGraphPath="empty"
        allowEmpty
        onSelect={onSelect}
        onClose={onClose}
      />,
    );
    const empty = screen.getByTestId("graph-browser-empty");
    expect(empty.closest(".selection-tree")).not.toBeNull();
    expect(empty.closest(".signal-browser-row")).toHaveClass("is-selected");
    fireEvent.click(empty);
    expect(onSelect).toHaveBeenCalledWith("empty");
    expect(onClose).toHaveBeenCalled();
  });

  it("closes on Escape", () => {
    const onClose = vi.fn();
    render(
      <GraphBrowserDialog
        open
        graphs={graphs}
        selectedGraphPath="loose.graphml"
        onSelect={vi.fn()}
        onClose={onClose}
      />,
    );

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
