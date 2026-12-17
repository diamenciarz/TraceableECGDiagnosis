import { existsSync, readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { EvaluationPage } from "../src/components/evaluation/EvaluationPage";
import { EvaluationProvider } from "../src/components/evaluation/state";
import type { EvaluationRunRequest } from "../src/types";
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

vi.mock("../src/services/api", () => mocks);

const STEPS = [
  { id: "delineation", label: "Delineation", paid: false },
  { id: "rules", label: "Rules", paid: true },
  { id: "reasoning", label: "Reasoning", paid: true },
  { id: "judge", label: "Judge", paid: true },
];

const AGENTS = {
  patient_values: {
    versions: [
      { version: "v1", default: false },
      { version: "v3", default: true },
    ],
    models: ["fake-pv", "gpt-x"],
    default_model: "fake-pv",
  },
  reasoning: {
    versions: [
      { version: "V8", default: false },
      { version: "V6", default: true },
    ],
    models: ["fake-rs", "model-y"],
    default_model: "fake-rs",
  },
  judge: {
    versions: [
      { version: "v1", default: false },
      { version: "v2", default: true },
    ],
    models: ["fake-jg", "model-z"],
    default_model: "fake-jg",
  },
};

const SETUP = {
  setup_id: "su1-abc",
  kb: "kb_a/Graph.graphml",
  kb_hash: "kb1:deadbeefcafebabe",
  agents: {
    patient_values: { version: "v3", model: "gpt-x" },
    reasoning: { version: "V6", model: "model-y" },
    judge: { version: "v2", model: "model-z" },
  },
};

function catalogRow(record: string, dataset = "tiny", patient?: string) {
  return {
    signal_id: `dataset:${dataset}/${record}`,
    dataset,
    patient_id: patient ?? record,
    record_id: record,
    split: null,
    ground_truth: { diagnoses: [{ label: "STEMI" }] },
    record_hash: `rh1:${record}`,
  };
}

const RECORDS = [catalogRow("r1"), catalogRow("r2"), catalogRow("r3")];

function noneStatus() {
  return { delineation: "none", rules: "none", reasoning: "none", judge: "none" };
}

function cellsPayload(status: Record<string, object>, kb = SETUP.kb, kbHash = SETUP.kb_hash) {
  return { kb, kb_hash: kbHash, setup_id: SETUP.setup_id, steps: STEPS, status };
}

const COST = {
  kb_hash: SETUP.kb_hash,
  by_phase: {
    rules: { usd: 0.02, usd_known: true },
    reasoning: { usd: 1.4, usd_known: true },
    judge: { usd: 0.1, usd_known: true },
  },
  total: 1.52,
  usd_known: true,
};

const RUN = {
  folder: "kb1/20261102T120000Z",
  kb: SETUP.kb,
  kb_hash: SETUP.kb_hash,
  modes: ["free", "reasoning"],
  delineator: "NeurokitProminence",
  splits: { tiny: "sp1-old" },
  split_current: { tiny: false },
  cost: COST,
  totals: {
    tests: 3,
    free_diagnosis: {
      semi_as_match: { accuracy: 0.5, precision: 0.5, recall: 0.5 },
      semi_as_miss: { accuracy: 0.25, precision: 0.25, recall: 0.25 },
    },
    reasoning_diagnosis: {
      semi_as_match: { accuracy: 1, precision: 1, recall: 1 },
      semi_as_miss: { accuracy: 0, precision: 0, recall: 0 },
    },
  },
  tests: [
    {
      id: "r1",
      signal_id: "dataset:tiny/r1",
      dataset: "tiny",
      set: "tune",
      order: 0,
      free: { verdict: "pass" },
      reasoning: { verdict: "pass" },
      record_changed: false,
    },
    {
      id: "r2",
      signal_id: "dataset:tiny/r2",
      dataset: "tiny",
      set: "held-out",
      order: 1,
      free: { verdict: "fail" },
      reasoning: { verdict: "pass" },
      record_changed: true,
    },
    {
      id: "r3",
      signal_id: "dataset:tiny/r3",
      dataset: "tiny",
      set: "tune",
      order: 2,
      free: { verdict: "pass" },
      reasoning: { verdict: "reasoning skipped (budget)" },
      record_changed: false,
    },
  ],
};

function httpError(status: number, detail: string) {
  return Object.assign(new Error(detail), {
    isAxiosError: true,
    response: { status, data: { detail } },
  });
}

function renderPage(onClose = vi.fn(), activeKb = SETUP.kb) {
  return {
    onClose,
    ...render(
      <EvaluationProvider activeKb={activeKb}>
        <EvaluationPage open onClose={onClose} onOpenStoredRun={vi.fn()} />
      </EvaluationProvider>,
    ),
  };
}

function mockReadyPanel(status?: Record<string, object>) {
  const cellStatus = status ?? {
    "dataset:tiny/r1": noneStatus(),
    "dataset:tiny/r2": noneStatus(),
    "dataset:tiny/r3": noneStatus(),
  };
  mocks.fetchEvaluationTests.mockResolvedValue({ tests: RECORDS });
  mocks.fetchEvaluationCoverage.mockResolvedValue({ uncovered: [] });
  mocks.fetchEvaluationDatasets.mockResolvedValue({
    datasets: [
      {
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
      },
      {
        name: "broken",
        title: "Broken",
        records: 0,
        patients: 0,
        source_url: null,
        license: null,
        columns: [],
        status: "invalid",
        problems: ["records.csv: missing"],
        patient_id_column: null,
      },
    ],
  });
  mocks.fetchEvaluationAgents.mockResolvedValue({ agents: AGENTS });
  mocks.fetchEvaluationSetup.mockResolvedValue(SETUP);
  mocks.fetchEvaluationCells.mockResolvedValue(cellsPayload(cellStatus));
  mocks.fetchEvaluationCost.mockResolvedValue(COST);
  mocks.fetchEvaluations.mockResolvedValue({ evaluations: [RUN] });
  mocks.fetchEvaluation.mockResolvedValue(RUN);
  mocks.fetchEvaluationJudge.mockResolvedValue({ folder: RUN.folder, latest: null });
  mocks.fetchDelineationStrategies.mockResolvedValue({ strategies: [], default_strategy: "" });
  mocks.fetchUiPreferences.mockResolvedValue({
    evaluation_splits: { tiny: "sp1-current" },
  });
  mocks.fetchDatasetSplits.mockResolvedValue({
    splits: [
      { version: "sp1-old", created_at: "2026-11-01T00:00:00Z", note: "v1", counts: { tune: 2, held_out: 1 } },
      { version: "sp1-current", created_at: "2026-11-02T00:00:00Z", note: "v2", counts: { tune: 1, held_out: 2 } },
    ],
    default_column: "record_id",
    columns: [
      {
        name: "record_id",
        values: [
          { value: "r1", count: 1 },
          { value: "r2", count: 1 },
          { value: "r3", count: 1 },
          { value: "unknown", count: 0 },
        ],
      },
    ],
  });
  mocks.proposeDatasetSplit.mockResolvedValue({
    tune: ["r1", "r3"],
    held_out: ["r2"],
    version: "sp1-newnewnew",
    counts: { tune: 2, held_out: 1 },
    warnings: [],
    made_from: { column: "record_id", held_out_values: ["r2"] },
  });
  mocks.saveDatasetSplit.mockResolvedValue({ version: "sp1-newnewnew" });
  mocks.resolveEvaluationSplits.mockResolvedValue({
    sets: {
      "dataset:tiny/r1": "tune",
      "dataset:tiny/r2": "held-out",
      "dataset:tiny/r3": "tune",
    },
    counts: { tiny: { tune: 2, held_out: 1 } },
    warnings: [],
  });
  mocks.fetchEvaluationPlan.mockImplementation(async (body: EvaluationRunRequest) => {
    const cells = body.cells ?? [];
    return {
      kb: SETUP.kb,
      kb_hash: SETUP.kb_hash,
      setup_id: SETUP.setup_id,
      cells: cells.map((cell) => ({ ...cell, action: "compute" as const })),
      counts: { done: 0, compute: cells.length, rejected: 0, paid: { reasoning: cells.filter((c) => c.step === "reasoning").length } },
    };
  });
  mocks.startEvaluation.mockResolvedValue(RUN);
  mocks.putEvaluationSetup.mockResolvedValue(SETUP);
  mocks.saveUiPreferences.mockResolvedValue({});
  mocks.fetchWikiIndex.mockResolvedValue([]);
  mocks.fetchActiveKb.mockResolvedValue({ path: "kb_a/Graph.graphml", source: "stored" });
  mocks.saveActiveKb.mockResolvedValue({ path: "kb_a/Graph.graphml", source: "stored" });
  mocks.fetchPatients.mockResolvedValue([]);
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.clearAllTimers();
});

beforeEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.clearAllTimers();
  for (const mock of Object.values(mocks)) {
    mock.mockReset();
    mock.mockClear();
  }
  mockReadyPanel();
});

describe("Evaluation panel (STA-273)", () => {
  it("header, group, row and cell clicks produce RunRequest cells without kb, mode or step", async () => {
    const bodies: EvaluationRunRequest[] = [];
    mocks.startEvaluation.mockImplementation(async (body: EvaluationRunRequest) => {
      bodies.push(body);
      return RUN;
    });
    renderPage();
    await screen.findByTestId("evaluation-matrix");
    fireEvent.click(screen.getByTestId("evaluation-cell-dataset:tiny/r1-delineation").querySelector("input")!);
    fireEvent.click(screen.getByTestId("evaluation-run-ticked"));
    await waitFor(() => expect(bodies.length).toBeGreaterThan(0));
    expect(bodies[0].cells).toEqual([{ signal_id: "dataset:tiny/r1", step: "delineation" }]);
    expect(bodies[0]).not.toHaveProperty("kb");
    expect(bodies[0]).not.toHaveProperty("mode");
    expect(bodies[0]).not.toHaveProperty("step");
    expect(bodies[0]).not.toHaveProperty("sets");

    fireEvent.click(screen.getByRole("button", { name: /Reasoning \(paid\)/ }));
    fireEvent.click(screen.getByTestId("evaluation-run-ticked"));
    await waitFor(() => expect(bodies.length).toBe(2));
    expect((bodies[1].cells ?? []).some((cell) => cell.step === "reasoning")).toBe(true);

    fireEvent.click(screen.getByTestId("evaluation-dataset-check-tiny"));
    fireEvent.click(screen.getByLabelText("Select dataset:tiny/r2"));
    fireEvent.click(screen.getByTestId("evaluation-run-ticked"));
    await waitFor(() => expect(bodies.length).toBe(3));
    expect(bodies[2].setup_id).toBe("su1-abc");
  });

  it("uses four columns in server order and marks paid phases; ticking Reasoning auto-ticks Rules", async () => {
    renderPage();
    await screen.findByTestId("evaluation-matrix-header");
    const columns = ["delineation", "rules", "reasoning", "judge"].map((id) => screen.getByTestId(`evaluation-column-${id}`));
    expect(columns.map((node) => node.getAttribute("data-testid"))).toEqual([
      "evaluation-column-delineation",
      "evaluation-column-rules",
      "evaluation-column-reasoning",
      "evaluation-column-judge",
    ]);
    expect(screen.getByTestId("evaluation-column-delineation")).toHaveAttribute("data-paid", "false");
    expect(screen.getByTestId("evaluation-column-rules")).toHaveAttribute("data-paid", "true");
    expect(screen.getByTestId("evaluation-column-reasoning")).toHaveAttribute("data-paid", "true");
    expect(screen.getByTestId("evaluation-column-judge")).toHaveAttribute("data-paid", "true");
    fireEvent.click(screen.getByTestId("evaluation-cell-dataset:tiny/r1-reasoning").querySelector("input")!);
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-delineation").querySelector("input")).toBeChecked();
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-rules").querySelector("input")).toBeChecked();
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-reasoning").querySelector("input")).toBeChecked();
  });

  it("shows job and KB cost, unknown spend, run-list costs, and live updates", async () => {
    mocks.fetchEvaluationCost.mockResolvedValueOnce(COST);
    mocks.startEvaluation.mockImplementation(async () => {
      mocks.fetchEvaluationCost.mockResolvedValue({
        ...COST,
        by_phase: {
          rules: { usd: 0.05, usd_known: true },
          reasoning: { usd: 2, usd_known: false },
          judge: { usd: 0.1, usd_known: true },
        },
        usd_known: false,
      });
      mocks.fetchEvaluation.mockResolvedValue({
        ...RUN,
        cost: {
          by_phase: {
            rules: { usd: 0.05, usd_known: true },
            reasoning: { usd_known: false },
            judge: { usd: 0.1, usd_known: true },
          },
        },
      });
      return { status: "running", kb: SETUP.kb, kb_hash: SETUP.kb_hash, setup_id: SETUP.setup_id };
    });
    renderPage();
    await screen.findByTestId("evaluation-cost-counter");
    expect(screen.getByTestId("evaluation-job-cost")).toHaveTextContent("This job");
    expect(screen.getByTestId("evaluation-kb-cost")).toHaveTextContent("Rules $0.02");
    expect(screen.getByTestId("evaluation-kb-cost")).toHaveTextContent("Reasoning $1.40");
    expect(screen.getByTestId(`evaluation-run-cost-${RUN.folder}`)).toHaveTextContent("Rules $0.02");
    fireEvent.click(screen.getByTestId("evaluation-cell-dataset:tiny/r1-rules").querySelector("input")!);
    fireEvent.click(screen.getByTestId("evaluation-run-ticked"));
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-kb-cost").textContent).toMatch(/unknown|2\.00|0\.05/);
    });
    mocks.fetchEvaluationCost.mockResolvedValue({
      kb_hash: SETUP.kb_hash,
      by_phase: {
        rules: { usd_known: false },
        reasoning: { usd_known: false },
        judge: { usd_known: false },
      },
      usd_known: false,
    });
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-kb-cost")).toHaveTextContent("unknown");
    });
  });

  it("disables Select/Run/Results before Accept, defaults to latest versions, then shows a read-only setup line", async () => {
    mocks.fetchEvaluationSetup.mockResolvedValue({ setup: null, kb: SETUP.kb, kb_hash: SETUP.kb_hash });
    mocks.putEvaluationSetup.mockResolvedValue(SETUP);
    renderPage();
    await screen.findByTestId("evaluation-setup-accept");
    expect(screen.getByTestId("evaluation-select")).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByTestId("evaluation-run")).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByTestId("evaluation-results")).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByLabelText("Patient values version")).toHaveValue("v3");
    expect(screen.getByLabelText("Reasoning version")).toHaveValue("V6");
    expect(screen.getByLabelText("Judge version")).toHaveValue("v2");
    expect(screen.queryByText(/mixed-version|prompt versions/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("evaluation-setup-accept"));
    await screen.findByTestId("evaluation-setup-line");
    expect(screen.getByTestId("evaluation-setup-line")).toHaveTextContent("patient values v3 / gpt-x");
    expect(screen.getByTestId("evaluation-setup-line")).toHaveTextContent("reasoning V6 / model-y");
    expect(screen.queryByLabelText("Patient values version")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("evaluation-new-setup"));
    expect(screen.getByTestId("evaluation-setup-accept")).toBeInTheDocument();
  });

  it("shows models and surfaces a 409 when accept fails", async () => {
    mocks.fetchEvaluationSetup.mockResolvedValue({ setup: null, kb: SETUP.kb, kb_hash: SETUP.kb_hash });
    mocks.putEvaluationSetup.mockRejectedValue(
      httpError(409, "reasoning V6 is not in the registry"),
    );
    renderPage();
    await screen.findByTestId("evaluation-setup-agent-reasoning");
    expect(screen.getByLabelText("Patient values model")).toBeInTheDocument();
    expect(screen.getByLabelText("Reasoning model")).toBeInTheDocument();
    expect(screen.getByTestId("evaluation-setup-accept")).not.toBeDisabled();
    fireEvent.click(screen.getByTestId("evaluation-setup-accept"));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/not in the registry/);
    });
  });

  it("reloads setup and shows a notice on a stale-setup 409", async () => {
    mocks.startEvaluation.mockRejectedValue(httpError(409, "setup changed; reload"));
    mocks.fetchEvaluationSetup
      .mockResolvedValueOnce(SETUP)
      .mockResolvedValue({ ...SETUP, setup_id: "su1-new" });
    renderPage();
    await screen.findByTestId("evaluation-matrix");
    fireEvent.click(screen.getByTestId("evaluation-cell-dataset:tiny/r1-delineation").querySelector("input")!);
    fireEvent.click(screen.getByTestId("evaluation-run-ticked"));
    await waitFor(() => {
      expect(screen.getByText("setup changed; reload")).toBeInTheDocument();
    });
    expect(mocks.fetchEvaluationSetup.mock.calls.length).toBeGreaterThan(1);
  });

  it("sends only records without a done reasoning result", async () => {
    mockReadyPanel({
      "dataset:tiny/r1": { ...noneStatus(), reasoning: "done", rules: "done", delineation: "done" },
      "dataset:tiny/r2": { ...noneStatus(), reasoning: "done", rules: "done", delineation: "done" },
      "dataset:tiny/r3": noneStatus(),
    });
    let body: EvaluationRunRequest | null = null;
    mocks.startEvaluation.mockImplementation(async (payload: EvaluationRunRequest) => {
      body = payload;
      return RUN;
    });
    renderPage();
    await screen.findByTestId("evaluation-matrix");
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-reasoning")).toHaveAttribute("data-status", "done");
    fireEvent.click(screen.getByRole("button", { name: /Reasoning \(paid\)/ }));
    fireEvent.click(screen.getByTestId("evaluation-run-column-reasoning"));
    await waitFor(() => expect(body).not.toBeNull());
    expect(body!.cells).toEqual([
      { signal_id: "dataset:tiny/r3", step: "reasoning" },
    ]);
  });

  it("disables Judge without done reasoning, skips it on column ticks, and enables it after a job", async () => {
    mockReadyPanel({
      "dataset:tiny/r1": { delineation: "none", rules: "none", reasoning: "none", judge: "none" },
      "dataset:tiny/r2": { delineation: "done", rules: "done", reasoning: "outdated", judge: "none" },
      "dataset:tiny/r3": { delineation: "done", rules: "done", reasoning: "legacy", judge: "none" },
    });
    mocks.startEvaluation.mockImplementation(async () => {
      mocks.fetchEvaluationCells.mockResolvedValue(cellsPayload({
        "dataset:tiny/r1": { delineation: "done", rules: "done", reasoning: "done", judge: "none" },
        "dataset:tiny/r2": { delineation: "done", rules: "done", reasoning: "outdated", judge: "none" },
        "dataset:tiny/r3": { delineation: "done", rules: "done", reasoning: "legacy", judge: "none" },
      }));
      return { status: "running", kb: SETUP.kb, kb_hash: SETUP.kb_hash, setup_id: SETUP.setup_id };
    });
    renderPage();
    await screen.findByTestId("evaluation-matrix");
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-judge")).toHaveAttribute("data-disabled", "true");
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-judge").title).toMatch(/needs a reasoning result first/);
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r2-judge")).toHaveAttribute("data-disabled", "true");
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r3-judge")).toHaveAttribute("data-disabled", "true");
    fireEvent.click(screen.getByRole("button", { name: /Judge \(paid\)/ }));
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-judge").querySelector("input")).not.toBeChecked();
    fireEvent.click(screen.getByTestId("evaluation-cell-dataset:tiny/r1-reasoning").querySelector("input")!);
    expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-judge")).toHaveAttribute("data-disabled", "true");
    fireEvent.click(screen.getByTestId("evaluation-run-ticked"));
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-cell-dataset:tiny/r1-judge")).toHaveAttribute("data-disabled", "false");
    });
  });

  it("lists datasets with counts and problems and has no ground-truth edit control", async () => {
    renderPage();
    await screen.findByTestId("evaluation-dataset-tiny");
    expect(screen.getByTestId("evaluation-dataset-tiny")).toHaveTextContent("3 records");
    expect(screen.getByTestId("evaluation-dataset-tiny")).toHaveTextContent("one per record");
    expect(screen.getByTestId("evaluation-dataset-tiny")).toHaveTextContent("CC");
    expect(screen.getByTestId("evaluation-dataset-problems-broken")).toHaveTextContent("records.csv: missing");
    expect(screen.queryByRole("button", { name: /save labels/i })).not.toBeInTheDocument();
    expect(document.querySelector(".evaluation-label-input")).toBeNull();
  });

  it("does not show Manage Patient Context patients in the matrix or results", async () => {
    mocks.fetchPatients.mockResolvedValue({
      patients: [{ id: "clinic", name: "Clinic Patient Z", kind: "user", signal_ids: [], documents: [], datasets: [] }],
    });
    renderPage();
    await screen.findByTestId("evaluation-matrix");
    expect(mocks.fetchPatients).not.toHaveBeenCalled();
    expect(screen.queryByText("Clinic Patient Z")).not.toBeInTheDocument();
    expect(screen.getByTestId("evaluation-result-tree").textContent).not.toContain("Clinic Patient Z");
  });

  it("marks a record_changed row and has no banner or Re-score button", async () => {
    renderPage();
    await screen.findByTestId("evaluation-record-changed");
    expect(screen.getByTestId("evaluation-record-changed")).toHaveTextContent("record changed since this run");
    expect(screen.queryByRole("button", { name: /re-score/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/labels changed|stale labels|re-score/i)).not.toBeInTheDocument();
  });

  it("lays out independently scrolling sections", async () => {
    renderPage();
    await screen.findByTestId("evaluation-layout");
    expect(screen.getByTestId("evaluation-datasets")).toHaveClass("evaluation-area-datasets");
    expect(screen.getByTestId("evaluation-select")).toHaveClass("evaluation-area-select");
    expect(screen.getByTestId("evaluation-run")).toHaveClass("evaluation-area-run");
    expect(screen.getByTestId("evaluation-results")).toHaveClass("evaluation-area-results");
  });

  it("has no KB select and no per-record set select", async () => {
    renderPage();
    await screen.findByTestId("evaluation-active-kb");
    expect(screen.getByTestId("evaluation-active-kb")).toHaveTextContent("KB:");
    expect(screen.getByTestId("evaluation-active-kb")).toHaveTextContent("deadbeef");
    expect(screen.queryByLabelText("Evaluation KB")).not.toBeInTheDocument();
    expect(document.querySelector(".evaluation-set-select")).toBeNull();
    expect(screen.getByTestId("evaluation-split-selector")).toHaveAttribute("data-dataset", "tiny");
  });

  it("filters results by the run's stored set and marks held-out metrics when split_current is false", async () => {
    renderPage();
    await screen.findByTestId("evaluation-metrics");
    await screen.findAllByTestId("evaluation-result-row");
    fireEvent.change(screen.getByTestId("evaluation-set-filter"), { target: { value: "held-out" } });
    const rows = screen.getAllByTestId("evaluation-result-row");
    expect(rows).toHaveLength(1);
    expect(rows[0]).toHaveAttribute("data-signal-id", "dataset:tiny/r2");
    fireEvent.change(screen.getByTestId("evaluation-set-filter"), { target: { value: "all" } });
    fireEvent.change(screen.getByTestId("evaluation-dataset-filter"), { target: { value: "broken" } });
    expect(screen.queryAllByTestId("evaluation-result-row")).toHaveLength(0);
    fireEvent.change(screen.getByTestId("evaluation-dataset-filter"), { target: { value: "tiny" } });
    expect(screen.getAllByTestId("evaluation-result-row")).toHaveLength(3);
    expect(screen.getByTestId("evaluation-split-unclean-tiny")).toHaveTextContent(
      "held-out under split sp1-old, current split is sp1-current",
    );
    expect(screen.getByTestId("evaluation-run-ticked")).not.toBeDisabled();
    expect(screen.queryByText(/mixed-version/i)).not.toBeInTheDocument();
  });

  it("keeps EvaluationPage.tsx under 150 lines", () => {
    const relative = "src/components/evaluation/EvaluationPage.tsx";
    const fromCwd = path.resolve(process.cwd(), relative);
    const fromViewer = path.resolve(process.cwd(), "apps/viewer", relative);
    const file = existsSync(fromCwd) ? fromCwd : fromViewer;
    const source = readFileSync(file, "utf8");
    expect(source.split("\n").length).toBeLessThanOrEqual(150);
  });

  it("closes on Escape", async () => {
    const { onClose } = renderPage();
    await screen.findByTestId("evaluation-page");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalled();
  });
});

describe("Evaluation splits (STA-275)", () => {
  it("restores the selected version and PUTs the whole evaluation_splits map", async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-split-version")).toHaveValue("sp1-current");
    });
    fireEvent.change(screen.getByTestId("evaluation-split-version"), { target: { value: "sp1-old" } });
    await waitFor(() => {
      expect(mocks.saveUiPreferences).toHaveBeenCalled();
    }, { timeout: 1500 });
    const payload = mocks.saveUiPreferences.mock.calls.at(-1)?.[0] as Partial<UiPreferences>;
    expect(payload.evaluation_splits).toEqual({ tiny: "sp1-old" });
    expect(payload.evaluation_splits).not.toHaveProperty("tune");
    expect(payload).not.toHaveProperty("evaluate_after_build");
  });

  it("shows the reminder in New split and never disables Save because of it", async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-split-version")).toHaveValue("sp1-current");
    });
    fireEvent.click(screen.getByTestId("evaluation-split-new"));
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-split-reminder")).toHaveTextContent(
        "Choose the held-out records before looking at their results.",
      );
    });
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-split-chip-unknown")).toBeInTheDocument();
    });
    const save = screen.getByTestId("evaluation-split-save");
    expect(save).not.toBeDisabled();
    fireEvent.click(save);
    await waitFor(() => expect(mocks.saveDatasetSplit).toHaveBeenCalled());
  });

  it("marks held-out metrics and rows under another split, lists changed records, and leaves controls enabled", async () => {
    mocks.resolveEvaluationSplits.mockResolvedValue({
      sets: {
        "dataset:tiny/r1": "held-out",
        "dataset:tiny/r2": "tune",
        "dataset:tiny/r3": "tune",
      },
      counts: { tiny: { tune: 2, held_out: 1 } },
      warnings: [],
    });
    renderPage();
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-row-set-dataset:tiny/r1")).toHaveTextContent("held-out");
      expect(screen.getByTestId("evaluation-row-set-dataset:tiny/r2")).toHaveTextContent("tune");
    });
    await waitFor(() => {
      const metric = screen.getByTestId("evaluation-split-unclean-tiny");
      expect(metric).toHaveTextContent("held-out under split sp1-old, current split is sp1-current");
      expect(metric.getAttribute("title")).toContain("dataset:tiny/r1");
      expect(metric.getAttribute("title")).toContain("dataset:tiny/r2");
    });
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-split-row-marker-dataset:tiny/r2")).toHaveTextContent(
        "held-out under split sp1-old, current split is sp1-current",
      );
    });
    expect(screen.queryByTestId("evaluation-split-row-marker-dataset:tiny/r1")).not.toBeInTheDocument();
    expect(screen.getByTestId("evaluation-run-ticked")).not.toBeDisabled();
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-split-version")).not.toBeDisabled();
    });
  });

  it("shows no marker for the current split and split unknown when a run has no version", async () => {
    mocks.fetchUiPreferences.mockResolvedValue({
        evaluation_splits: { tiny: "sp1-current" },
    });
    mocks.fetchEvaluation.mockResolvedValue({
      ...RUN,
      splits: { tiny: "sp1-current" },
      split_current: { tiny: true },
    });
    renderPage();
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-row-set-dataset:tiny/r2")).toHaveTextContent("held-out");
      expect(screen.getByTestId("evaluation-split-version")).toHaveValue("sp1-current");
    });
    expect(screen.queryByTestId("evaluation-split-unclean-tiny")).not.toBeInTheDocument();
    expect(screen.queryByTestId("evaluation-split-row-marker-dataset:tiny/r2")).not.toBeInTheDocument();
  });

  it("marks held-out numbers as split unknown when the run stored no version", async () => {
    mocks.fetchEvaluation.mockResolvedValue({
      ...RUN,
      splits: {},
      split_current: {},
    });
    renderPage();
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-split-unclean-tiny")).toHaveTextContent("split unknown");
    });
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-split-row-marker-dataset:tiny/r2")).toHaveTextContent("split unknown");
    });
    expect(screen.getByTestId("evaluation-run-ticked")).not.toBeDisabled();
  });

  it("sends the selected split versions on RunRequest and shows row set labels", async () => {
    let body: EvaluationRunRequest | null = null;
    mocks.startEvaluation.mockImplementation(async (payload: EvaluationRunRequest) => {
      body = payload;
      return RUN;
    });
    renderPage();
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-row-set-dataset:tiny/r2")).toHaveTextContent("held-out");
    });
    fireEvent.click(screen.getByTestId("evaluation-cell-dataset:tiny/r1-delineation").querySelector("input")!);
    fireEvent.click(screen.getByTestId("evaluation-run-ticked"));
    await waitFor(() => expect(body).not.toBeNull());
    expect(body!.splits).toEqual({ tiny: "sp1-current" });
    expect(body!.cost_limit_usd).toBe(2);
  });

  it("an empty evaluation cost field sends null, not 0", async () => {
    let body: EvaluationRunRequest | null = null;
    mocks.startEvaluation.mockImplementation(async (payload: EvaluationRunRequest) => {
      body = payload;
      return RUN;
    });
    renderPage();
    await screen.findByTestId("evaluation-matrix");
    const field = screen.getByLabelText("Cost limit for the whole evaluation ($)");
    expect(field).toHaveValue("2");
    fireEvent.change(field, { target: { value: "" } });
    fireEvent.click(screen.getByTestId("evaluation-cell-dataset:tiny/r1-delineation").querySelector("input")!);
    fireEvent.click(screen.getByTestId("evaluation-run-ticked"));
    await waitFor(() => expect(body).not.toBeNull());
    expect(body!.cost_limit_usd).toBeNull();
  });
});
