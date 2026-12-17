import { useState } from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { EvaluationPage } from "../src/components/evaluation/EvaluationPage";
import { EvaluationProvider } from "../src/components/evaluation/state";
import type { EvaluationCoverage } from "../src/types";
import type { UiPreferences } from "../src/utils/uiPreferences";

const mocks = vi.hoisted(() => ({
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "kb_a/Graph.graphml", source: "stored" })),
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
  fetchDatasetSplits: vi.fn(),
  proposeDatasetSplit: vi.fn(),
  saveDatasetSplit: vi.fn(),
  resolveEvaluationSplits: vi.fn(),
  saveActiveKb: vi.fn(),
  fetchPatients: vi.fn(),
}));

vi.mock("../src/services/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../src/services/api")>()),
  ...mocks,
}));

const STEPS = [
  { id: "delineation", label: "Delineation", paid: false },
  { id: "rules", label: "Rules", paid: true },
  { id: "reasoning", label: "Reasoning", paid: true },
  { id: "judge", label: "Judge", paid: true },
];

const AGENTS = {
  patient_values: {
    versions: [{ version: "v3", default: true }],
    models: ["fake-pv"],
    default_model: "fake-pv",
  },
  reasoning: {
    versions: [{ version: "V6", default: true }],
    models: ["fake-rs"],
    default_model: "fake-rs",
  },
  judge: {
    versions: [{ version: "v2", default: true }],
    models: ["fake-jg"],
    default_model: "fake-jg",
  },
};

const setupA = {
  setup_id: "su1-a",
  kb: "kb_a/Graph.graphml",
  kb_hash: "kb1:aaaa1111bbbb2222",
  agents: {
    patient_values: { version: "v3", model: "fake-pv" },
    reasoning: { version: "V6", model: "fake-rs" },
    judge: { version: "v2", model: "fake-jg" },
  },
};

const setupB = {
  ...setupA,
  setup_id: "su1-b",
  kb: "kb_b/Graph.graphml",
  kb_hash: "kb1:cccc3333dddd4444",
};

function coverageFor(kb: string): EvaluationCoverage {
  if (kb.includes("kb_b")) {
    return { uncovered: [{ diagnosis: "STEMI", dataset: "tiny", record_count: 3 }] };
  }
  return { uncovered: [{ diagnosis: "LBBB", dataset: "tiny", record_count: 2 }] };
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

function mockPanel() {
  mocks.fetchEvaluationTests.mockResolvedValue({
    tests: [{
      signal_id: "dataset:tiny/r1",
      dataset: "tiny",
      patient_id: "r1",
      record_id: "r1",
      split: null,
      ground_truth: { diagnoses: [{ label: "STEMI" }] },
      record_hash: "rh1:r1",
    }],
  });
  mocks.fetchEvaluationDatasets.mockResolvedValue({
    datasets: [{
      name: "tiny",
      title: "Tiny",
      records: 3,
      patients: 3,
      columns: ["age"],
      status: "ok",
      problems: [],
      patient_id_column: null,
    }],
  });
  mocks.fetchEvaluationCoverage.mockImplementation(async (kb: string) => coverageFor(kb));
  mocks.fetchEvaluationAgents.mockResolvedValue({ agents: AGENTS });
  mocks.fetchEvaluationSetup.mockResolvedValue(setupA);
  mocks.fetchEvaluationCells.mockResolvedValue({
    kb: setupA.kb,
    kb_hash: setupA.kb_hash,
    setup_id: setupA.setup_id,
    steps: STEPS,
    status: {},
  });
  mocks.fetchEvaluationCost.mockResolvedValue({
    kb_hash: setupA.kb_hash,
    by_phase: {},
    total: 0,
    usd_known: true,
  });
  mocks.fetchEvaluations.mockResolvedValue({ evaluations: [] });
  mocks.fetchEvaluation.mockResolvedValue({
    folder: "",
    kb: setupA.kb,
    kb_hash: setupA.kb_hash,
    modes: [],
    tests: [],
  });
  mocks.fetchEvaluationJudge.mockResolvedValue({ folder: "", latest: null });
  mocks.fetchDelineationStrategies.mockResolvedValue({ strategies: [], default_strategy: "" });
  mocks.fetchUiPreferences.mockResolvedValue({
    evaluation_splits: {},
  });
  mocks.fetchDatasetSplits.mockResolvedValue({ splits: [], default_column: "record_id", columns: [] });
  mocks.proposeDatasetSplit.mockResolvedValue({
    tune: [],
    held_out: [],
    version: "",
    counts: { tune: 0, held_out: 0 },
    warnings: [],
  });
  mocks.saveDatasetSplit.mockResolvedValue({ version: "" });
  mocks.resolveEvaluationSplits.mockResolvedValue({ sets: {}, counts: {}, warnings: [] });
  mocks.fetchEvaluationPlan.mockResolvedValue({
    kb: setupA.kb,
    kb_hash: setupA.kb_hash,
    setup_id: setupA.setup_id,
    cells: [],
    counts: { done: 0, compute: 0, rejected: 0, paid: {} },
  });
  mocks.putEvaluationSetup.mockResolvedValue(setupA);
  mocks.startEvaluation.mockResolvedValue({
    folder: "",
    kb: setupA.kb,
    kb_hash: setupA.kb_hash,
    modes: [],
    tests: [],
  });
  mocks.fetchWikiIndex.mockResolvedValue([]);
  mocks.fetchActiveKb.mockResolvedValue({ path: setupA.kb, source: "stored" });
  mocks.saveActiveKb.mockResolvedValue({ path: setupA.kb, source: "stored" });
  mocks.fetchPatients.mockResolvedValue([]);
}

afterEach(() => {
  cleanup();
});

beforeEach(() => {
  cleanup();
  for (const mock of Object.values(mocks)) {
    mock.mockReset();
    mock.mockClear();
  }
  mockPanel();
});

describe("STA-283 evaluation coverage warning", () => {
  it("shows the uncovered list from the setup KB, not a later active KB switch", async () => {
    render(<KbSwitchHarness />);
    const warning = await screen.findByTestId("evaluation-coverage-warning");
    const firstRows = await screen.findAllByTestId("evaluation-coverage-row-tiny-LBBB");
    expect(warning).toHaveTextContent("LBBB");
    expect(warning).toHaveTextContent("tiny");
    expect(warning).toHaveTextContent("2");
    expect(firstRows).toHaveLength(1);
    expect(screen.queryByTestId("evaluation-coverage-row-tiny-STEMI")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(mocks.fetchEvaluationCoverage).toHaveBeenCalledWith(setupA.kb, ["tiny"]);
    });

    fireEvent.click(screen.getByText("switch-kb"));
    await waitFor(() => {
      expect(mocks.fetchEvaluationSetup).toHaveBeenCalled();
    });
    expect(await screen.findByTestId("evaluation-coverage-warning")).toHaveTextContent("LBBB");
    expect(screen.queryByTestId("evaluation-coverage-row-tiny-STEMI")).not.toBeInTheDocument();
    expect(mocks.fetchEvaluationCoverage).not.toHaveBeenCalledWith(setupB.kb, ["tiny"]);
  });

  it("uses the accepted setup KB even when the app active KB is a different one", async () => {
    mocks.fetchEvaluationSetup.mockResolvedValue(setupB);
    mocks.fetchEvaluationCells.mockResolvedValue({
      kb: setupB.kb,
      kb_hash: setupB.kb_hash,
      setup_id: setupB.setup_id,
      steps: STEPS,
      status: {},
    });
    render(
      <EvaluationProvider activeKb={setupA.kb}>
        <EvaluationPage open onClose={vi.fn()} onOpenStoredRun={vi.fn()} />
      </EvaluationProvider>,
    );
    const warning = await screen.findByTestId("evaluation-coverage-warning");
    expect(warning).toHaveTextContent("STEMI");
    expect(screen.queryByTestId("evaluation-coverage-row-tiny-LBBB")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(mocks.fetchEvaluationCoverage).toHaveBeenCalledWith(setupB.kb, ["tiny"]);
    });
    expect(mocks.fetchEvaluationCoverage).not.toHaveBeenCalledWith(setupA.kb, ["tiny"]);
  });
});
