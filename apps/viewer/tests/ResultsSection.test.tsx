import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ResultsSection } from "../src/components/evaluation/ResultsSection";

const { rerunStopped } = vi.hoisted(() => ({ rerunStopped: vi.fn() }));

const state = {
  active: {
    folder: "job-1",
    status: "stopped_cost_cap",
    setup_id: "setup-1",
    tests: [{ signal_id: "dataset:synth/rec1", id: "dataset:synth/rec1", set: "tune", order: 0 }],
    modes: [],
    inspector_run_id: null,
  },
  job: null,
  runs: [],
  tests: [],
  datasets: [],
  setFilter: "all",
  verdictFilter: "all",
  datasetFilter: "all",
  evaluationSplits: null,
  splitSets: { sets: {} },
  judge: null,
  costLimit: "10",
  delineator: "GroundTruthLudb",
};

vi.mock("../src/components/evaluation/state", () => ({
  useEvaluation: () => ({
    state,
    actions: {
      setSetFilter: vi.fn(),
      setVerdictFilter: vi.fn(),
      setDatasetFilter: vi.fn(),
      openRun: vi.fn(),
      rerunStopped,
    },
    fold: {
      isOpen: () => true,
      toggle: () => undefined,
      foldAll: () => undefined,
      unfoldAll: () => undefined,
    },
    setupReady: true,
  }),
}));

afterEach(() => {
  cleanup();
});

describe("stopped cost cap", () => {
  it("test_stopped_label shows the cap banner", () => {
    render(<ResultsSection onOpenStoredRun={() => undefined} />);
    expect(screen.getByTestId("evaluation-stopped-banner")).toHaveTextContent("stopped: cost cap reached");
  });

  it("test_rerun_stopped_sends_rerun_of_and_the_new_cap", () => {
    render(<ResultsSection onOpenStoredRun={() => undefined} />);
    expect(screen.getByTestId("evaluation-rerun-cost")).toHaveValue("2");
    fireEvent.change(screen.getByTestId("evaluation-rerun-cost"), { target: { value: "4" } });
    fireEvent.click(screen.getByTestId("evaluation-rerun-stopped"));
    expect(rerunStopped).toHaveBeenCalledWith(4);
    expect(screen.getByTestId("evaluation-rerun-stopped")).toHaveTextContent("Rerun stopped items");
  });

  it("an empty rerun field asks the provider for null, not 0", () => {
    render(<ResultsSection onOpenStoredRun={() => undefined} />);
    fireEvent.change(screen.getByTestId("evaluation-rerun-cost"), { target: { value: "" } });
    fireEvent.click(screen.getByTestId("evaluation-rerun-stopped"));
    expect(rerunStopped).toHaveBeenCalledWith(null);
  });
});
