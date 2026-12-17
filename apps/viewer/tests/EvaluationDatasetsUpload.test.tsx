import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { EvaluationPage } from "../src/components/evaluation/EvaluationPage";
import { EvaluationProvider } from "../src/components/evaluation/state";
import type { DatasetImportResult, DatasetSummary } from "../src/types";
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

const SETUP = {
  setup_id: "su1-abc",
  kb: "kb_a/Graph.graphml",
  kb_hash: "kb1:deadbeefcafebabe",
  agents: {
    patient_values: { version: "v3", model: "fake-pv" },
    reasoning: { version: "V6", model: "fake-rs" },
    judge: { version: "v2", model: "fake-jg" },
  },
};

const FORMAT_HELP = [
  "Dataset format",
  "- dataset.json — manifest",
  "- records.csv — record_id first",
  "- records/<record_id>/signal.npy — 2-D numeric array",
  "- records/<record_id>/label.json — ground truth",
  "- fs: integer",
].join("\n");

const TINY: DatasetSummary = {
  name: "tiny",
  title: "Tiny",
  records: 3,
  patients: 3,
  source_url: "https://ex.test",
  license: "CC",
  columns: ["age", "sex"],
  status: "ok",
  problems: [],
  patient_id_column: null,
};

const IMPORTED: DatasetSummary = {
  name: "imported",
  title: "Imported",
  records: 1,
  patients: 1,
  columns: ["age"],
  status: "ok",
  problems: [],
  patient_id_column: null,
};

function renderPage() {
  return render(
    <EvaluationProvider activeKb={SETUP.kb}>
      <EvaluationPage open onClose={vi.fn()} onOpenStoredRun={vi.fn()} />
    </EvaluationProvider>,
  );
}

function mockPanel(datasets: DatasetSummary[] = [TINY]) {
  mocks.fetchEvaluationTests.mockResolvedValue({ tests: [] });
  mocks.fetchEvaluationDatasets.mockResolvedValue({ datasets, format_help: FORMAT_HELP });
  mocks.fetchEvaluationCoverage.mockResolvedValue({ uncovered: [] });
  mocks.fetchEvaluationAgents.mockResolvedValue({ agents: AGENTS });
  mocks.fetchEvaluationSetup.mockResolvedValue(SETUP);
  mocks.fetchEvaluationCells.mockResolvedValue({
    kb: SETUP.kb,
    kb_hash: SETUP.kb_hash,
    setup_id: SETUP.setup_id,
    steps: STEPS,
    status: {},
  });
  mocks.fetchEvaluationCost.mockResolvedValue({ kb_hash: SETUP.kb_hash, by_phase: {}, total: 0, usd_known: true });
  mocks.fetchEvaluations.mockResolvedValue({ evaluations: [] });
  mocks.fetchEvaluation.mockResolvedValue({
    folder: "",
    kb: SETUP.kb,
    kb_hash: SETUP.kb_hash,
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
    kb: SETUP.kb,
    kb_hash: SETUP.kb_hash,
    setup_id: SETUP.setup_id,
    cells: [],
    counts: { done: 0, compute: 0, rejected: 0, paid: {} },
  });
  mocks.fetchWikiIndex.mockResolvedValue([]);
  mocks.fetchActiveKb.mockResolvedValue({ path: SETUP.kb, source: "stored" });
  mocks.fetchPatients.mockResolvedValue([]);
}

async function pickZip() {
  const input = await screen.findByTestId("evaluation-dataset-upload-input");
  const file = new File([new Uint8Array([1, 2, 3])], "tiny.zip", { type: "application/zip" });
  fireEvent.change(input, { target: { files: [file] } });
  return file;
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

describe("STA-279 dataset upload", () => {
  it("shows Dataset format help generated for the section", async () => {
    renderPage();
    const help = await screen.findByTestId("evaluation-dataset-format");
    await waitFor(() => expect(help).toHaveTextContent("Dataset format"));
    expect(help).toHaveTextContent("dataset.json");
    expect(help).toHaveTextContent("records.csv");
    expect(help).toHaveTextContent("signal.npy");
    expect(help).toHaveTextContent("fs: integer");
    expect(screen.getByTestId("evaluation-dataset-upload-input")).toHaveAttribute("accept", ".zip,application/zip");
  });

  it("lists error paths and messages after a failed upload", async () => {
    const failed: DatasetImportResult = {
      ok: false,
      status: 400,
      errors: [
        {
          path: "records/99/label.json#ground_truth.events[2].sample",
          message: "6000 ≥ n_samples 5000",
        },
      ],
      warnings: [{ path: "records.csv", message: "record 99 column age is blank" }],
    };
    mocks.uploadEvaluationDataset.mockResolvedValue(failed);
    renderPage();
    await screen.findByTestId("evaluation-dataset-tiny");
    await pickZip();
    const list = await screen.findByTestId("evaluation-dataset-errors");
    await waitFor(() => {
      expect(list).toHaveTextContent("records/99/label.json#ground_truth.events[2].sample");
    });
    expect(list).toHaveTextContent("6000 ≥ n_samples 5000");
    expect(list).toHaveTextContent("records.csv");
    expect(list).toHaveTextContent("record 99 column age is blank");
    expect(screen.getByTestId("evaluation-dataset-tiny")).toBeInTheDocument();
  });

  it("refreshes the dataset list and shows warnings after a successful upload", async () => {
    const success: DatasetImportResult = {
      ok: true,
      status: 201,
      dataset: IMPORTED,
      errors: [],
      warnings: [{ path: "records.csv", message: "record rec-b column age is blank" }],
    };
    mocks.uploadEvaluationDataset.mockResolvedValue(success);
    renderPage();
    await screen.findByTestId("evaluation-dataset-tiny");
    expect(screen.queryByTestId("evaluation-dataset-imported")).not.toBeInTheDocument();
    mocks.fetchEvaluationDatasets.mockResolvedValue({
      datasets: [TINY, IMPORTED],
      format_help: FORMAT_HELP,
    });
    mocks.fetchEvaluationTests.mockResolvedValue({
      tests: [{
        signal_id: "dataset:imported/r1",
        dataset: "imported",
        patient_id: "r1",
        record_id: "r1",
        split: null,
        ground_truth: { diagnoses: [] },
        record_hash: "rh1:r1",
      }],
    });
    await pickZip();
    await waitFor(() => expect(screen.getByTestId("evaluation-dataset-imported")).toHaveTextContent("Imported"));
    const warning = await screen.findByTestId("evaluation-dataset-warning-0");
    expect(warning).toHaveTextContent("records.csv");
    expect(warning).toHaveTextContent("record rec-b column age is blank");
    expect(mocks.uploadEvaluationDataset).toHaveBeenCalledTimes(1);
  });
});
