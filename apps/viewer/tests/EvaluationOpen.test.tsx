import { useState } from "react";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import axios from "axios";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DiagnosisReasoningWindow } from "../src/components/DiagnosisReasoningWindow";
import { EvaluationPage } from "../src/components/evaluation/EvaluationPage";
import { EvaluationProvider } from "../src/components/evaluation/state";
import { fetchEvaluationRunTest } from "../src/services/api";
import type { EvaluationSource } from "../src/types";
import { buildEvaluationSource } from "../src/utils/evaluationFormat";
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
  fetchEvaluationRunTest: vi.fn(),
  fetchEvaluationJudge: vi.fn(),
  startEvaluation: vi.fn(),
  savePatientAssignmentCache: vi.fn(),
  setReasoningApplied: vi.fn(),
  fetchDelineationStrategies: vi.fn(),
  fetchUiPreferences: vi.fn(),
  saveUiPreferences: vi.fn(async (_updates: Partial<UiPreferences>) => ({})),
  fetchDatasetSplits: vi.fn(async () => ({ splits: [], default_column: "record_id", columns: [] })),
  proposeDatasetSplit: vi.fn(),
  saveDatasetSplit: vi.fn(),
  resolveEvaluationSplits: vi.fn(async () => ({ sets: {}, counts: {}, warnings: [] })),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "kb_a/Graph.graphml", source: "stored" })),
  fetchReasoningAgents: vi.fn(async () => [{ name: "V5", description: "V5" }]),
  fetchReasoningAgentCatalog: vi.fn(async () => ({ description: "", agents: [] })),
  fetchReasoningRun: vi.fn(),
  fetchReasoningRunAgentDocs: vi.fn(async () => ({ name: "V5", readme: "", preview: false, prompts: [], skills: [], tools: [] })),
  fetchReasoningHistory: vi.fn(),
  fetchReasoningWorkers: vi.fn(),
  fetchReasoningDecisionChanges: vi.fn(async () => ({ decision_changes: [] })),
  fetchReasoningCase: vi.fn(),
  fetchReasoningReport: vi.fn(),
  fetchReasoningCoverage: vi.fn(async () => ({ ledger_rows: [], section_visits: [] })),
  fetchReasoningMemory: vi.fn(async () => ({ memory: [], tasks: [] })),
  fetchReasoningTurnContext: vi.fn(),
  fetchBuilderGraphStats: vi.fn(),
  fetchBuilderTurnContext: vi.fn(),
  fetchBuilderHistory: vi.fn(),
  startReasoningRun: vi.fn(),
  continueReasoningRun: vi.fn(),
  stopReasoningRun: vi.fn(),
  fetchLlmSettings: vi.fn(async () => ({
    provider: "openrouter",
    local_base: "",
    local_api_key: "",
    default_model: "",
    models: {},
    favorites: [],
    openrouter_base: "",
    openrouter_key_set: false,
    use_cases: [],
  })),
  fetchLlmModels: vi.fn(async () => ({ provider: "openrouter", base_url: "", models: [] })),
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
  patient_values: { versions: [{ version: "v1", default: true }], models: ["m"], default_model: "m" },
  reasoning: { versions: [{ version: "V8", default: true }], models: ["m"], default_model: "m" },
  judge: { versions: [{ version: "v1", default: true }], models: ["m"], default_model: "m" },
};

const SETUP = {
  setup_id: "su1-a",
  kb: "kb_a/Graph.graphml",
  kb_hash: "kb1:aaaa1111bbbb2222",
  agents: {
    patient_values: { version: "v1", model: "m" },
    reasoning: { version: "V8", model: "m" },
    judge: { version: "v1", model: "m" },
  },
};

const OLD_PATH = "evaluation:by-digest/old/attempts/a1/work/reasoning";
const NEW_PATH = "evaluation:by-digest/new/attempts/a1/work/reasoning";

const runOld = {
  folder: "old/20261102T110000Z",
  kb: SETUP.kb,
  kb_hash: SETUP.kb_hash,
  tests: [{
    id: "r1",
    signal_id: "dataset:tiny/r1",
    dataset: "tiny",
    set: "tune",
    order: 0,
    free: { verdict: "pass" },
    reasoning: { verdict: "pass" },
  }],
};

const runNew = {
  folder: "new/20261102T120000Z",
  kb: SETUP.kb,
  kb_hash: SETUP.kb_hash,
  tests: [{
    id: "r1",
    signal_id: "dataset:tiny/r1",
    dataset: "tiny",
    set: "held-out",
    order: 0,
    free: { verdict: "fail" },
    reasoning: { verdict: "pass" },
  }],
};

function payloadFor(path: string, marker: string) {
  return {
    reasoning_run_id: path,
    log: null,
    metadata: {
      age: { known: false },
      sex: { known: true, value: "M" },
    },
    context_text: `${marker}-context`,
  };
}

function runStatus(path: string, marker: string) {
  return {
    id: path,
    status: "completed",
    history: { checkpoints: [{ index: 0, name: marker, turn_count: 1 }] },
    cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
    progress: {},
    subagents: { workers: [] },
  };
}

function OpenStoredHarness() {
  const [evalOpen, setEvalOpen] = useState(true);
  const [source, setSource] = useState<EvaluationSource | null>(null);
  return (
    <EvaluationProvider activeKb={SETUP.kb}>
      {evalOpen ? (
        <EvaluationPage
          open
          onClose={() => setEvalOpen(false)}
          onOpenStoredRun={(selection) => {
            void (async () => {
              const payload = await fetchEvaluationRunTest(selection.folder, selection.signalId);
              setSource(buildEvaluationSource(selection, payload));
              setEvalOpen(false);
            })();
          }}
        />
      ) : null}
      <DiagnosisReasoningWindow
        open={source != null}
        graphPath={null}
        signalId={source?.signalId ?? null}
        runPath={source?.runPath ?? null}
        evaluationSource={source}
        savedLog={null}
        onLog={() => undefined}
        onFinished={() => undefined}
        onClose={() => {
          setSource(null);
          setEvalOpen(true);
        }}
      />
    </EvaluationProvider>
  );
}

async function openFirstResultRow() {
  const rows = await screen.findAllByTestId("evaluation-result-row");
  fireEvent.click(within(rows[0]).getByRole("button", { name: "Open" }));
}

function mutatingMockCalls() {
  return {
    startReasoningRun: mocks.startReasoningRun.mock.calls.length,
    continueReasoningRun: mocks.continueReasoningRun.mock.calls.length,
    stopReasoningRun: mocks.stopReasoningRun.mock.calls.length,
    startEvaluation: mocks.startEvaluation.mock.calls.length,
    putEvaluationSetup: mocks.putEvaluationSetup.mock.calls.length,
    saveUiPreferences: mocks.saveUiPreferences.mock.calls.length,
    saveDatasetSplit: mocks.saveDatasetSplit.mock.calls.length,
    proposeDatasetSplit: mocks.proposeDatasetSplit.mock.calls.length,
    fetchEvaluationPlan: mocks.fetchEvaluationPlan.mock.calls.length,
    resolveEvaluationSplits: mocks.resolveEvaluationSplits.mock.calls.length,
    savePatientAssignmentCache: mocks.savePatientAssignmentCache.mock.calls.length,
    setReasoningApplied: mocks.setReasoningApplied.mock.calls.length,
  };
}

function writeHttpCalls(spy: { mock: { calls: unknown[][] } }): unknown[][] {
  return spy.mock.calls.filter((args) => {
    const init = args[1];
    const method = (
      init && typeof init === "object" && "method" in init
        ? String((init as { method?: string }).method || "GET")
        : "GET"
    ).toUpperCase();
    return method === "POST" || method === "PUT" || method === "PATCH" || method === "DELETE";
  });
}

describe("STA-274 open a stored dataset run", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    vi.clearAllMocks();
    vi.spyOn(globalThis, "fetch");
    vi.spyOn(axios, "request");
    vi.spyOn(axios, "post");
    vi.spyOn(axios, "put");
    vi.spyOn(axios, "patch");
    vi.spyOn(axios, "delete");
    mocks.fetchEvaluationTests.mockResolvedValue({
      tests: [{
        signal_id: "dataset:tiny/r1",
        dataset: "tiny",
        patient_id: "r1",
        record_id: "r1",
        ground_truth: { diagnoses: [{ label: "STEMI" }] },
      }],
    });
    mocks.fetchEvaluationDatasets.mockResolvedValue({
      datasets: [{ name: "tiny", title: "Tiny", records: 1, patients: 1, columns: ["age", "sex"], status: "ok", problems: [] }],
    });
    mocks.fetchEvaluationCoverage.mockResolvedValue({ uncovered: [] });
    mocks.fetchEvaluationAgents.mockResolvedValue({ agents: AGENTS });
    mocks.fetchEvaluationSetup.mockResolvedValue(SETUP);
    mocks.fetchEvaluationCells.mockResolvedValue({
      kb: SETUP.kb,
      kb_hash: SETUP.kb_hash,
      steps: STEPS,
      status: { "dataset:tiny/r1": { delineation: "done", rules: "done", reasoning: "done", judge: "none" } },
    });
    mocks.fetchEvaluationCost.mockResolvedValue({ kb_hash: SETUP.kb_hash, by_phase: {}, usd_known: true });
    mocks.fetchEvaluations.mockResolvedValue({ evaluations: [runNew, runOld] });
    mocks.fetchEvaluation.mockImplementation(async (folder: string) => (
      folder === runOld.folder ? runOld : runNew
    ));
    mocks.fetchEvaluationJudge.mockResolvedValue({ folder: runNew.folder, latest: null });
    mocks.fetchDelineationStrategies.mockResolvedValue({ strategies: [], default_strategy: "" });
    mocks.fetchUiPreferences.mockResolvedValue({
      });
    mocks.fetchEvaluationPlan.mockResolvedValue({ cells: [], counts: { done: 0, compute: 0, rejected: 0, paid: {} } });
    mocks.fetchEvaluationRunTest.mockImplementation(async (folder: string) => (
      folder === runOld.folder ? payloadFor(OLD_PATH, "first-run") : payloadFor(NEW_PATH, "second-run")
    ));
    mocks.fetchReasoningRun.mockImplementation(async (path: string) => (
      path === OLD_PATH ? runStatus(OLD_PATH, "first-run") : runStatus(NEW_PATH, "second-run")
    ));
    mocks.fetchReasoningWorkers.mockImplementation(async (path: string) => ({
      workers: [{
        id: "STEMI",
        diagnosis: path === OLD_PATH ? "first-run-worker" : "second-run-worker",
        state: "finished",
        events: [],
      }],
      wait_edges: [],
    }));
    mocks.fetchReasoningReport.mockImplementation(async (path: string) => ({
      submitted: true,
      draft: false,
      sections: {},
      document: {
        sections: [{
          id: "findings",
          title: "Findings",
          body: path === OLD_PATH ? "first-run-report" : "second-run-report",
        }],
      },
    }));
    mocks.fetchReasoningHistory.mockImplementation(async (path: string) => ({
      turns: [{
        turn: 1,
        items: [{
          kind: "thought",
          title: path === OLD_PATH ? "Thought for first-run-trace" : "Thought for second-run-trace",
          body: path === OLD_PATH ? "first-run-trace" : "second-run-trace",
        }],
      }],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 0,
    }));
    mocks.fetchReasoningCoverage.mockResolvedValue({ ledger_rows: [], section_visits: [] });
  });

  it("opens the selected run's trace, workers and report after a newer run on the same record", async () => {
    render(<OpenStoredHarness />);
    await screen.findByTestId("evaluation-page");
    fireEvent.click(screen.getByText(runOld.folder));
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-results")).toHaveTextContent(runOld.folder);
    });
    await openFirstResultRow();
    fireEvent.click(await screen.findByTestId("reasoning-center-progress"));
    await waitFor(() => {
      expect(screen.getByTestId("reasoning-workers-panel")).toHaveTextContent("first-run-worker");
    });
    await waitFor(() => {
      expect(screen.getByTestId("reasoning-event-list")).toHaveTextContent("first-run-trace");
    });
    fireEvent.click(screen.getByTestId("reasoning-center-report"));
    await waitFor(() => {
      expect(screen.getByTestId("reasoning-report-panel")).toHaveTextContent("first-run-report");
    });
    expect(screen.queryByText("second-run-worker")).not.toBeInTheDocument();
    expect(screen.queryByText("second-run-report")).not.toBeInTheDocument();
    expect(mocks.fetchEvaluationRunTest).toHaveBeenCalledWith(runOld.folder, "dataset:tiny/r1");
  });

  it("labels the opened run as an evaluation report and starts on the Report tab", async () => {
    render(<OpenStoredHarness />);
    await screen.findByTestId("evaluation-page");
    fireEvent.click(screen.getByText(runOld.folder));
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-results")).toHaveTextContent(runOld.folder);
    });
    await openFirstResultRow();
    await waitFor(() => {
      expect(screen.getByTestId("reasoning-report-panel")).toHaveTextContent("first-run-report");
    });
    expect(mocks.fetchReasoningReport).toHaveBeenCalledWith(OLD_PATH);
    expect(OLD_PATH.startsWith("evaluation:")).toBe(true);
    expect(screen.getByTestId("diagnosis-reasoning-title")).toHaveTextContent("Evaluation reasoning report");
    expect(screen.getByTestId("evaluation-origin-badge")).toHaveTextContent("Evaluation run · read-only");
    expect(screen.getByTestId("reasoning-center-report")).toHaveClass("is-active");
  });

  it("shows the empty state when no reasoning run was stored", async () => {
    mocks.fetchEvaluationRunTest.mockImplementation(async () => ({ ...payloadFor(NEW_PATH, "x"), reasoning_run_id: null }));
    render(<OpenStoredHarness />);
    await screen.findByTestId("evaluation-page");
    await openFirstResultRow();
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-no-report")).toHaveTextContent("No reasoning report was stored");
    });
    expect(mocks.fetchReasoningReport).not.toHaveBeenCalled();
  });

  it("does not start a reasoning job or send POST/PUT on Open", async () => {
    render(<OpenStoredHarness />);
    await screen.findByTestId("evaluation-page");
    await waitFor(() => {
      expect(screen.getAllByTestId("evaluation-result-row").length).toBeGreaterThan(0);
    });
    await waitFor(() => {
      expect(mocks.resolveEvaluationSplits).toHaveBeenCalled();
    });
    const before = mutatingMockCalls();
    await openFirstResultRow();
    fireEvent.click(await screen.findByTestId("reasoning-center-progress"));
    await waitFor(() => {
      expect(screen.getByTestId("reasoning-workers-panel")).toHaveTextContent("second-run-worker");
    });
    await waitFor(() => {
      expect(screen.getByTestId("dataset-metadata-pane")).toHaveTextContent("unknown");
    });
    expect(mutatingMockCalls()).toEqual(before);
    expect(writeHttpCalls(globalThis.fetch as unknown as { mock: { calls: unknown[][] } })).toEqual([]);
    expect(writeHttpCalls(axios.request as unknown as { mock: { calls: unknown[][] } })).toEqual([]);
    expect(axios.post).not.toHaveBeenCalled();
    expect(axios.put).not.toHaveBeenCalled();
    expect(axios.patch).not.toHaveBeenCalled();
    expect(axios.delete).not.toHaveBeenCalled();
    expect(mocks.fetchEvaluationRunTest).toHaveBeenCalled();
    expect(mocks.fetchLlmSettings).not.toHaveBeenCalled();
    expect(mocks.fetchLlmModels).not.toHaveBeenCalled();
    expect(screen.queryByTestId("run-reasoning")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Continue" })).not.toBeInTheDocument();
  });

  it("shows dataset metadata read-only with unknown for blank fields", async () => {
    render(<OpenStoredHarness />);
    await screen.findByTestId("evaluation-page");
    fireEvent.click(screen.getByText(runOld.folder));
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-results")).toHaveTextContent(runOld.folder);
    });
    await openFirstResultRow();
    await waitFor(() => {
      expect(screen.getByTestId("dataset-metadata-unknown-age")).toHaveTextContent("unknown");
    });
    await waitFor(() => {
      expect(screen.getByTestId("dataset-metadata-field-sex")).toHaveTextContent("M");
    });
    await waitFor(() => {
      expect(screen.getByTestId("dataset-metadata-context")).toHaveTextContent("first-run-context");
    });
    expect(screen.getByTestId("dataset-metadata-pane").querySelector("input, textarea, select, [contenteditable]")).toBeNull();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  });

  it("restores the same run, filters, folds and scroll on Back", async () => {
    render(<OpenStoredHarness />);
    await screen.findByTestId("evaluation-page");
    fireEvent.click(screen.getByText(runOld.folder));
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-results")).toHaveTextContent(runOld.folder);
    });
    fireEvent.change(screen.getByTestId("evaluation-verdict-filter"), { target: { value: "pass" } });
    fireEvent.change(screen.getByTestId("evaluation-set-filter"), { target: { value: "tune" } });
    fireEvent.click(screen.getByTestId("evaluation-result-fold-all"));
    expect(screen.getByTestId("patient-node-dataset:tiny")).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByTestId("patient-node-results-dataset:tiny")).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(screen.getByTestId("patient-fold-results-dataset:tiny"));
    expect(screen.getByTestId("patient-node-results-dataset:tiny")).toHaveAttribute("aria-expanded", "true");
    const results = screen.getByTestId("evaluation-results");
    results.scrollTop = 48;
    fireEvent.scroll(results);
    await openFirstResultRow();
    await waitFor(() => {
      expect(screen.getByTestId("back-to-evaluation")).toHaveTextContent("Back to Evaluation");
    });
    await waitFor(() => {
      expect(screen.getByTestId("dataset-metadata-unknown-age")).toHaveTextContent("unknown");
    });
    fireEvent.click(screen.getByTestId("back-to-evaluation"));
    await waitFor(() => {
      expect(screen.getByTestId("evaluation-results")).toHaveTextContent(runOld.folder);
    });
    expect(screen.getByTestId("evaluation-verdict-filter")).toHaveValue("pass");
    expect(screen.getByTestId("evaluation-set-filter")).toHaveValue("tune");
    expect(screen.getByTestId("patient-node-dataset:tiny")).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByTestId("patient-node-results-dataset:tiny")).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("evaluation-results").scrollTop).toBe(48);
  });
});
