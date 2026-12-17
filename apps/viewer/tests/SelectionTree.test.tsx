import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { SelectionTree } from "../src/components/SelectionTree";
import { itemsFromPaths } from "../src/utils/selectionTree";

const paths = [
  "run_a/Graph.graphml",
  "run_a/checkpoints/0001_dx/Graph.graphml",
];

describe("SelectionTree", () => {
  afterEach(() => {
    cleanup();
  });

  it("keeps unfolded folders when it rerenders with a new items array", () => {
    const onSelect = vi.fn();
    const view = render(
      <SelectionTree
        items={itemsFromPaths(paths)}
        selectedValue="run_a/Graph.graphml"
        testIdPrefix="keep"
        onSelect={onSelect}
      />,
    );

    expect(screen.queryByTestId("keep-file-run_a/checkpoints/0001_dx/Graph.graphml")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("keep-toggle-run_a/checkpoints"));
    fireEvent.click(screen.getByTestId("keep-toggle-run_a/checkpoints/0001_dx"));
    expect(screen.getByTestId("keep-file-run_a/checkpoints/0001_dx/Graph.graphml")).toBeInTheDocument();

    view.rerender(
      <SelectionTree
        items={itemsFromPaths(paths)}
        selectedValue="run_a/Graph.graphml"
        testIdPrefix="keep"
        onSelect={onSelect}
      />,
    );
    expect(screen.getByTestId("keep-file-run_a/checkpoints/0001_dx/Graph.graphml")).toBeInTheDocument();
  });

  it("renders custom item content in a leaf", () => {
    render(
      <SelectionTree
        items={[{
          key: "note",
          label: "note.txt",
          value: "note.txt",
          content: <span data-testid="custom-leaf">ward note</span>,
        }]}
        selectedValue=""
        testIdPrefix="any"
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId("custom-leaf")).toHaveTextContent("ward note");
    expect(screen.getByTestId("any-file-note.txt")).toHaveAttribute("aria-label", "note.txt");
  });

  it("selects a folder from the name and expands from the gold triangle", () => {
    const onSelect = vi.fn();
    render(
      <SelectionTree
        items={[{
          key: "rec",
          label: "rec",
          value: "uploaded:demo/rec",
          emptyMessage: "No signal context",
          children: [],
        }]}
        selectedValue=""
        testIdPrefix="patient-signal"
        onSelect={onSelect}
      />,
    );
    expect(screen.getByText("No signal context")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-signal-file-uploaded:demo/rec"));
    expect(onSelect).toHaveBeenCalledWith("uploaded:demo/rec");
    fireEvent.click(screen.getByTestId("patient-signal-toggle-rec"));
    expect(screen.queryByText("No signal context")).not.toBeInTheDocument();
  });

  it("shift-clicks a folder to unfold descendants and Fold all / Unfold all work", () => {
    render(
      <SelectionTree
        items={itemsFromPaths(paths)}
        selectedValue=""
        testIdPrefix="tree"
        onSelect={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByTestId("tree-fold-all"));
    expect(screen.queryByTestId("tree-file-run_a/Graph.graphml")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("tree-toggle-run_a"), { shiftKey: true });
    expect(screen.getByTestId("tree-file-run_a/Graph.graphml")).toBeInTheDocument();
    expect(screen.getByTestId("tree-file-run_a/checkpoints/0001_dx/Graph.graphml")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("tree-toggle-run_a"), { shiftKey: true });
    expect(screen.queryByTestId("tree-file-run_a/Graph.graphml")).not.toBeInTheDocument();
    expect(screen.queryByTestId("tree-file-run_a/checkpoints/0001_dx/Graph.graphml")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("tree-unfold-all"));
    expect(screen.getByTestId("tree-file-run_a/Graph.graphml")).toBeInTheDocument();
    expect(screen.getByTestId("tree-file-run_a/checkpoints/0001_dx/Graph.graphml")).toBeInTheDocument();
  });
});
