import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { OpenInInspectorLink } from "../src/components/inspector/OpenInInspectorLink";
import { setInspectorOpener } from "../src/components/inspector/inspectorNavigation";
import {
  AppHistory,
  cloneScreenState,
  createMemoryHistory,
  defaultScreenState,
  parseScreenState,
  screenStatesEqual,
  type ScreenState,
} from "../src/appHistory";
import { BuildKbWindow } from "../src/components/kb/BuildKbWindow";
import { DiagnosisReasoningWindow } from "../src/components/DiagnosisReasoningWindow";
import { ResultsSection } from "../src/components/evaluation/ResultsSection";
import { DiagnosePatientWindow } from "../src/components/home/DiagnosePatientWindow";
import { PatientContextDocuments } from "../src/components/patient/PatientContextDocuments";
import { InspectorWindow } from "../src/components/inspector/InspectorWindow";

const harness = vi.hoisted(() => ({
  opened: [] as string[],
  builderRun: {
    id: "run_20261028_175641",
    status: "completed",
    inspector_run_id: "build:run_20261028_175641",
  } as { inspector_run_id?: string | null; id: string; status: string },
  reasoningRun: {
    id: "job-1",
    status: "completed",
    inspector_run_id: "reasoning:job-1",
  } as { inspector_run_id?: string | null; id: string; status: string },
  evaluation: {
    state: {
      active: {
        folder: "/tmp/runs/job-9",
        inspector_run_id: "evaluation:runs/job-9",
        tests: [
          {
            signal_id: "uploaded:ludb/55",
            status: "complete",
            inspector_run_id: "reasoning:patient-e/run",
          },
          {
            signal_id: "uploaded:ludb/56",
            status: "complete",
            inspector_run_id: null,
          },
        ],
      },
      tests: [],
      datasets: [],
      runs: [],
      setFilter: "all",
      verdictFilter: "all",
      datasetFilter: "all",
      evaluationSplits: {},
      splitSets: { sets: {} },
    },
    actions: {
      openRun: () => undefined,
      setSetFilter: () => undefined,
      setVerdictFilter: () => undefined,
      setDatasetFilter: () => undefined,
    },
    fold: { isOpen: () => true, toggle: () => undefined, foldAll: () => undefined, unfoldAll: () => undefined },
    setupReady: true,
  },
}));

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchBuilderAgents: async () => ({ description: "", agents: [] }),
    fetchBuilderRuns: async () => [],
    fetchBuilderRun: async () => harness.builderRun,
    fetchBuilderGraphStats: async () => ({ node_count: 0, edge_count: 0 }),
    fetchLlmSettings: async () => ({ use_cases: [], models: {}, provider: "openrouter" }),
    fetchLlmModels: async () => ({ models: [] }),
    fetchReasoningAgents: async () => [],
    fetchReasoningAgentCatalog: async () => ({ agents: [] }),
    fetchReasoningRun: async () => harness.reasoningRun,
    fetchReasoningRunAgentDocs: async () => null,
    fetchReasoningDecisionChanges: async () => ({ decision_changes: [] }),
    fetchReasoningHistory: async () => [],
    fetchReasoningWorkers: async () => ({ workers: [] }),
    fetchReasoningMemory: async () => null,
    fetchInspectorRuns: async () => ({
      runs: [
        {
          run_id: "build:listed",
          kind: "kb_build",
          status: "completed",
          kb_hash: null,
          signal_id: null,
          setup_id: null,
          agent_version: null,
          dataset: null,
          path_kind: null,
          cost_usd: null,
          tokens: { prompt: 0, completion: 0, cached: 0, total: 0 },
          stop: null,
          error: null,
          phase_count: 0,
          agent_count: 0,
        },
      ],
    }),
    fetchInspectorRunTree: async (runId: string) => {
      if (runId === "build:missing") {
        const axios = (await import("axios")).default;
        throw new axios.AxiosError("missing", "ERR_BAD_REQUEST", undefined, undefined, {
          status: 404,
          statusText: "Not Found",
          headers: {},
          config: {} as never,
          data: {},
        });
      }
      return {
        run_id: runId,
        phases: [],
        cost_usd: 0,
        kind: "kb_build",
        status: "completed",
      };
    },
    fetchInspectorAgentCalls: async () => ({ calls: [], total: 0, offset: 0, limit: 50 }),
  };
});

vi.mock("../src/components/evaluation/state", () => ({
  useEvaluation: () => harness.evaluation,
}));

function buildWindowProps() {
  return {
    open: true,
    liveRunId: "run_20261028_175641",
    leftRatio: 0.25,
    rightRatio: 0.25,
    sourceListRatio: 0.3,
    selectedSource: "",
    selectedVersions: {},
    enabledSources: [],
    onLiveRunIdChange: () => undefined,
    onLayoutChange: () => undefined,
    onSourceListRatioChange: () => undefined,
    onSourceSelectionChange: () => undefined,
    onClose: () => undefined,
  };
}

function screenState(inspectorRunId: string | null): ScreenState {
  const base = defaultScreenState();
  if (!inspectorRunId) {
    return base;
  }
  return {
    ...base,
    flags: { ...base.flags, inspectorOpen: true },
    inspectorRunId,
  };
}

describe("Open in inspector", () => {
  beforeEach(() => {
    harness.opened = [];
    setInspectorOpener((runId) => {
      harness.opened.push(runId);
    });
    harness.builderRun = {
      id: "run_20261028_175641",
      status: "completed",
      inspector_run_id: "build:run_20261028_175641",
    };
    harness.reasoningRun = {
      id: "job-1",
      status: "completed",
      inspector_run_id: "reasoning:job-1",
    };
  });

  afterEach(() => {
    cleanup();
    setInspectorOpener(() => undefined);
  });

  it("renders nothing without a run id and opens the id it is given", () => {
    const { rerender } = render(<OpenInInspectorLink runId={null} />);
    expect(screen.queryByTestId("open-in-inspector")).toBeNull();
    rerender(<OpenInInspectorLink runId="build:run_20261028_175641" />);
    fireEvent.click(screen.getByTestId("open-in-inspector"));
    expect(harness.opened).toEqual(["build:run_20261028_175641"]);
  });

  it("places the link on the KB build window", async () => {
    render(<BuildKbWindow {...buildWindowProps()} />);
    const link = await screen.findByTestId("open-in-inspector");
    fireEvent.click(link);
    expect(harness.opened).toEqual(["build:run_20261028_175641"]);
  });

  it("omits the build link when the run has no inspector id", async () => {
    harness.builderRun = { id: "run_20261028_175641", status: "completed", inspector_run_id: null };
    render(<BuildKbWindow {...buildWindowProps()} />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Build Knowledge Base" })).toBeTruthy();
    });
    expect(screen.queryByTestId("open-in-inspector")).toBeNull();
  });

  it("places the link on the diagnosis reasoning window", async () => {
    render(
      <DiagnosisReasoningWindow
        open
        graphPath="Graph.graphml"
        signalId="uploaded:ludb/55"
        runPath="reasoning:job-1"
        onLog={() => undefined}
        onFinished={() => undefined}
        onClose={() => undefined}
      />,
    );
    const link = await screen.findByTestId("open-in-inspector");
    fireEvent.click(link);
    expect(harness.opened).toEqual(["reasoning:job-1"]);
  });

  it("places the link on the evaluation job and on each test row that has a run", () => {
    render(<ResultsSection onOpenStoredRun={() => undefined} />);
    const links = screen.getAllByTestId("open-in-inspector");
    expect(links).toHaveLength(2);
    fireEvent.click(links[0]);
    fireEvent.click(links[1]);
    expect(harness.opened).toEqual(["evaluation:runs/job-9", "reasoning:patient-e/run"]);
  });

  it("places the link on Diagnose Patient", () => {
    const { rerender } = render(
      <DiagnosePatientWindow
        open
        patients={[]}
        inspectorRunId="case:patient-e/session"
        onAccept={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(screen.getByTestId("open-in-inspector"));
    expect(harness.opened).toEqual(["case:patient-e/session"]);
    rerender(
      <DiagnosePatientWindow
        open
        patients={[]}
        inspectorRunId={null}
        onAccept={() => undefined}
        onClose={() => undefined}
      />,
    );
    expect(screen.queryByTestId("open-in-inspector")).toBeNull();
  });

  it("places the link on a patient-context document that has a mapping run", () => {
    render(
      <PatientContextDocuments
        documents={[
          {
            document_id: "doc-a",
            document_name: "Note A",
            status: "ready",
            cards: [],
            inspector_run_id: "mapping:doc-a",
          },
          {
            document_id: "doc-b",
            document_name: "Note B",
            status: "ready",
            cards: [],
            inspector_run_id: null,
          },
        ]}
      />,
    );
    const links = screen.getAllByTestId("open-in-inspector");
    expect(links).toHaveLength(1);
    fireEvent.click(links[0]);
    expect(harness.opened).toEqual(["mapping:doc-a"]);
  });

  it("keeps the inspector target in history and shows a missing run", async () => {
    const parsed = parseScreenState(screenState("build:run_20261028_175641"));
    expect(parsed?.inspectorRunId).toBe("build:run_20261028_175641");
    expect(screenStatesEqual(screenState("build:a"), screenState("build:b"))).toBe(false);
    expect("inspectorRunId" in screenState(null).flags).toBe(false);

    const applied: ScreenState[] = [];
    let history!: AppHistory;
    const memory = createMemoryHistory((state) => {
      history.handlePopState(state);
    });
    history = new AppHistory(memory, {
      apply: (next) => {
        applied.push(cloneScreenState(next));
      },
      defaultSnapshot: () => screenState(null),
    });
    const host = {
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      history: memory,
    } as unknown as Window & { history: typeof memory };
    history.bind(screenState(null), host);
    history.navigate(screenState("reasoning:job-1"));
    memory.back();
    memory.forward();
    expect(applied.map((row) => row.inspectorRunId ?? null)).toEqual([
      "reasoning:job-1",
      null,
      "reasoning:job-1",
    ]);

    render(<InspectorWindow open initialRunId="build:missing" onClose={() => undefined} />);
    expect(await screen.findByTestId("inspector-run-missing")).toHaveTextContent("Run no longer exists");
    expect(screen.getByText("build:listed")).toBeTruthy();
  });
});
