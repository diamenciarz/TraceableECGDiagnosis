import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { groupWorkersByKind, WorkersPanel } from "../src/components/inspector/WorkersPanel";
import type { InspectorWorker } from "../src/components/inspector/inspectorTypes";

const emptyTokens = { prompt: 1, completion: 1, cached: 0, total: 2 };

function worker(partial: Partial<InspectorWorker> & Pick<InspectorWorker, "id" | "kind">): InspectorWorker {
  return {
    parentId: "V7",
    status: "finished",
    turns: 1,
    callCount: 2,
    costUsd: 0.05,
    tokens: emptyTokens,
    ...partial,
  };
}

describe("WorkersPanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("groups inspector workers by kind", () => {
    const groups = groupWorkersByKind([
      worker({ id: "signal_check:a", kind: "signal_check" }),
      worker({ id: "tree:Long_QT", kind: "tree" }),
      worker({ id: "tree:STEMI", kind: "tree" }),
    ]);
    expect(groups.map((group) => [group.kind, group.workers.map((row) => row.id)])).toEqual([
      ["signal_check", ["signal_check:a"]],
      ["tree", ["tree:Long_QT", "tree:STEMI"]],
    ]);
  });

  it("selects a worker from the inspector lanes", () => {
    const onSelectWorker = vi.fn();
    render(
      <WorkersPanel
        workers={[
          worker({ id: "tree:Long_QT", kind: "tree", diagnosisId: "Long_QT" }),
        ]}
        onSelectWorker={onSelectWorker}
      />,
    );
    expect(screen.getByTestId("inspector-workers-panel")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("inspector-worker-select"));
    expect(onSelectWorker).toHaveBeenCalledWith("tree:Long_QT");
  });
});
