import { useState } from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { EvaluationPage } from "../src/components/evaluation/EvaluationPage";
import { EvaluationProvider } from "../src/components/evaluation/state";
import type { UiPreferences } from "../src/utils/uiPreferences";

const mocks = vi.hoisted(() => ({
  fetchEvaluationTests: vi.fn(),
  fetchEvaluationDatasets: vi.fn(),
  fetchEvaluationCoverage: vi.fn(),
  uploadEvaluationDataset: vi.fn(),
  fetchEvaluationCells: vi.fn(),
  fetchEvaluationPlan: vi.fn(),
  fetchEvaluationAgents: vi.fn(),
  fetchEvaluationSetup: vi.fn(),
  putEvaluationSetup: vi.fn(),
  fetchEvaluationCost: vi.fn(),
  fetchEvaluations: vi.fn(),
  fetchEvaluation: vi.fn(),
  fetchEvaluationRunTest: vi.fn(async () => ({ reasoning_run_id: null, metadata: {}, context_text: null, log: null })),
  fetchEvaluationJudge: vi.fn(),
  startEvaluation: vi.fn(),
  fetchDelineationStrategies: vi.fn(),
  fetchUiPreferences: vi.fn(),
  saveUiPreferences: vi.fn(async (_updates: Partial<UiPreferences>) => ({})),
  fetchDatasetSplits: vi.fn(async () => ({ splits: [], default_column: "record_id", columns: [] })),
  proposeDatasetSplit: vi.fn(async () => ({ tune: [], held_out: [], version: "", counts: { tune: 0, held_out: 0 }, warnings: [] })),
  saveDatasetSplit: vi.fn(async () => ({ version: "" })),
  resolveEvaluationSplits: vi.fn(async () => ({ sets: {}, counts: {}, warnings: [] })),
}));

vi.mock("../src/services/api", () => mocks);

const STEPS = [
  { id: "delineation", label: "Delineation", paid: false },
  { id: "rules", label: "Rules", paid: true },
  { id: "reasoning", label: "Reasoning", paid: true },
  { id: "judge", label: "Judge", paid: true },
];

const AGENTS = {
  patient_values: { versions: [{ version: "v1", default: true }], models: ["m"], default_model: "m" },
  reasoning: { versions: [{ version: "V6", default: true }], models: ["m"], default_model: "m" },
  judge: { versions: [{ version: "v1", default: true }], models: ["m"], default_model: "m" },
};

const setupA = {
  setup_id: "su1-a",
  kb: "kb_a/Graph.graphml",
  kb_hash: "kb1:aaaa1111bbbb2222",
  agents: {
    patient_values: { version: "v1", model: "m" },
    reasoning: { version: "V6", model: "m" },
    judge: { version: "v1", model: "m" },
  },
};

const setupB = {
  ...setupA,
  setup_id: "su1-b",
  kb: "kb_b/Graph.graphml",
  kb_hash: "kb1:cccc3333dddd4444",
};

const tests = [
  {
    signal_id: "dataset:tiny/r1",
    dataset: "tiny",
    patient_id: "r1",
    record_id: "r1",
    ground_truth: { diagnoses: [{ label: "STEMI" }] },
  },
];

const runA = {
  folder: "a/20261102",
  kb: setupA.kb,
  kb_hash: setupA.kb_hash,
  tests: [{ id: "r1", signal_id: "dataset:tiny/r1", set: "tune", order: 0, free: { verdict: "pass" }, reasoning: null }],
};
const runB = {
  folder: "b/20261102",
  kb: setupB.kb,
  kb_hash: setupB.kb_hash,
  tests: [{ id: "r1", signal_id: "dataset:tiny/r1", set: "held-out", order: 0, free: { verdict: "fail" }, reasoning: null }],
};

function OpenBackHarness() {
  const [open, setOpen] = useState(true);
  return (
    <EvaluationProvider activeKb={setupA.kb}>
      <button type="button" onClick={() => setOpen(false)}>close-eval</button>
      <button type="button" onClick={() => setOpen(true)}>open-eval</button>
      <EvaluationPage open={open} onClose={() => setOpen(false)} onOpenStoredRun={vi.fn()} />
    </EvaluationProvider>
  );
}

function KbSwitchHarness() {
  const [kb, setKb] = useState(setupA.kb);
  return (
    <>
      <button type="button" onClick={() => setKb(setupB.kb)}>switch-kb</button>
      <EvaluationProvider activeKb={kb}>
        <EvaluationPage open onClose={vi.fn()} onOpenStoredRun={vi.fn()} />
      </EvaluationProvider>
    </>
  );
}

afterEach(() => {
  cleanup();
});

beforeEach(() => {
  vi.clearAllMocks();
  mocks.fetchEvaluationTests.mockResolvedValue({ tests });
  mocks.fetchEvaluationDatasets.mockResolvedValue({
    datasets: [{ name: "tiny", title: "Tiny", records: 1, patients: 1, columns: [], status: "ok", problems: [] }],
  });
  mocks.fetchEvaluationCoverage.mockResolvedValue({ uncovered: [] });
  mocks.fetchEvaluationAgents.mockResolvedValue({ agents: AGENTS });
  mocks.fetchEvaluationSetup.mockResolvedValue(setupA);
  mocks.fetchEvaluationCells.mockResolvedValue({
    kb: setupA.kb,
    kb_hash: setupA.kb_hash,
    steps: STEPS,
    status: { "dataset:tiny/r1": { delineation: "none", rules: "none", reasoning: "none", judge: "none" } },
  });
  mocks.fetchEvaluationCost.mockResolvedValue({ kb_hash: setupA.kb_hash, by_phase: {}, usd_known: true });
  mocks.fetchEvaluations.mockResolvedValue({ evaluations: [runA] });
  mocks.fetchEvaluation.mockResolvedValue(runA);
  mocks.fetchEvaluationJudge.mockResolvedValue({ folder: runA.folder, latest: null });
  mocks.fetchDelineationStrategies.mockResolvedValue({ strategies: [], default_strategy: "" });
  mocks.fetchUiPreferences.mockResolvedValue({
  });
  mocks.fetchEvaluationPlan.mockResolvedValue({ cells: [], counts: { done: 0, compute: 0, rejected: 0, paid: {} } });
});

describe("Evaluation state (STA-269/STA-273)", () => {
  it("keeps filters after close and does not reload the catalog on Back", async () => {
    render(<OpenBackHarness />);
    await screen.findByTestId("evaluation-page");
    fireEvent.change(screen.getByTestId("evaluation-verdict-filter"), { target: { value: "fail" } });
    const loads = mocks.fetchEvaluationTests.mock.calls.length;
    fireEvent.click(screen.getByText("close-eval"));
    expect(screen.queryByTestId("evaluation-page")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("open-eval"));
    await screen.findByTestId("evaluation-page");
    expect(screen.getByTestId("evaluation-verdict-filter")).toHaveValue("fail");
    expect(mocks.fetchEvaluationTests).toHaveBeenCalledTimes(loads);
  });

  it("refetches cells and runs on active KB switch and shows the new KB line", async () => {
    mocks.fetchEvaluationSetup.mockImplementation(async () => (
      mocks.fetchEvaluationSetup.mock.calls.length > 1 ? setupB : setupA
    ));
    mocks.fetchEvaluationCells.mockImplementation(async () => {
      const kbB = mocks.fetchEvaluationCells.mock.calls.length > 1;
      return {
        kb: kbB ? setupB.kb : setupA.kb,
        kb_hash: kbB ? setupB.kb_hash : setupA.kb_hash,
        steps: STEPS,
        status: {
          "dataset:tiny/r1": kbB
            ? { delineation: "done", rules: "done", reasoning: "done", judge: "none" }
            : { delineation: "none", rules: "none", reasoning: "none", judge: "none" },
        },
      };
    });
    mocks.fetchEvaluations.mockImplementation(async () => (
      { evaluations: mocks.fetchEvaluations.mock.calls.length > 1 ? [runB] : [runA] }
    ));
    mocks.fetchEvaluation.mockImplementation(async (folder: string) => (
      folder.includes("b/") ? runB : runA
    ));
    render(<KbSwitchHarness />);
    await screen.findByTestId("evaluation-active-kb");
    expect(screen.getByTestId("evaluation-active-kb")).toHaveTextContent("aaaa1111");
    const cellsBefore = mocks.fetchEvaluationCells.mock.calls.length;
    const runsBefore = mocks.fetchEvaluations.mock.calls.length;
    const costBefore = mocks.fetchEvaluationCost.mock.calls.length;
    fireEvent.click(screen.getByText("switch-kb"));
    await waitFor(() => {
      expect(mocks.fetchEvaluationCells.mock.calls.length).toBe(cellsBefore + 1);
      expect(mocks.fetchEvaluations.mock.calls.length).toBe(runsBefore + 1);
      expect(mocks.fetchEvaluationCost.mock.calls.length).toBe(costBefore + 1);
    });
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-active-kb")).toHaveTextContent("cccc3333");
    });
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-reasoning")).toHaveAttribute("data-status", "done");
    expect(screen.queryByLabelText("Evaluation KB")).not.toBeInTheDocument();
  });
});
