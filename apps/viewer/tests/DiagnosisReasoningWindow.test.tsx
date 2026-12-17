import { type ReactElement } from "react";
import { act, cleanup, fireEvent, render as rtlRender, screen, waitFor } from "@testing-library/react";
import axios from "axios";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { EvaluationSource, ReasoningLog } from "../src/types";
import type {
  BuilderHistoryOutline,
  BuilderHistoryTurn,
  ReasoningDecisionChange,
  ReasoningReportPayload,
  ReasoningRunStatus,
  ReasoningWorkerIndex,
} from "../src/services/api";

type MockReasoningRun = {
  id: string;
  status: string;
  agent?: string;
  history: { checkpoints: BuilderHistoryOutline["checkpoints"] };
  cost: { points: ReasoningRunStatus["cost"]["points"]; cost_known: boolean; prompt_tokens: number; completion_tokens: number };
  progress: Record<string, unknown>;
  subagents: { workers: NonNullable<ReasoningRunStatus["subagents"]>["workers"] };
  runtime?: { running: boolean; elapsed_s?: number };
};

const mocks = vi.hoisted(() => ({
  fetchReasoningAgents: vi.fn(async () => [
    { name: "V8", description: "V8" },
    { name: "V9", description: "V9" },
    { name: "V10", description: "V10" },
  ]),
  fetchLatestReasoningRun: vi.fn(async (): Promise<{ id: string; status: string; agent?: string } | null> => null),
  fetchLiveSession: vi.fn(async () => ({ id: "session-1", last_reasoning_run_id: null as string | null })),
  runLiveSession: vi.fn(async () => ({ id: "session-1", last_reasoning_run_id: "demo/live-run" })),
  fetchReasoningAgentCatalog: vi.fn(async () => ({
    description: "Reasoning agents",
    agents: [{ name: "V10", readme: "V10 readme", prompts: [], skills: [], tools: [] }],
  })),
  fetchReasoningRun: vi.fn(async (): Promise<MockReasoningRun> => ({
    id: "",
    status: "idle",
    history: { checkpoints: [] as BuilderHistoryOutline["checkpoints"] },
    cost: { points: [] as ReasoningRunStatus["cost"]["points"], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
    progress: {},
    subagents: { workers: [] as NonNullable<ReasoningRunStatus["subagents"]>["workers"] },
  })),
  fetchReasoningRunAgentDocs: vi.fn(async () => ({
    name: "V5",
    readme: "",
    preview: false,
    prompts: [],
    skills: [],
    tools: [],
  })),
  fetchReasoningHistory: vi.fn(async (): Promise<{
    turns: BuilderHistoryTurn[];
    checkpoint: number;
    from_turn: number;
    to_turn: number;
  }> => ({ turns: [], checkpoint: 0, from_turn: 0, to_turn: 0 })),
  fetchReasoningWorkers: vi.fn(async (): Promise<ReasoningWorkerIndex> => ({ workers: [], wait_edges: [] })),
  fetchReasoningDecisionChanges: vi.fn(async (): Promise<{ decision_changes: ReasoningDecisionChange[] }> => ({
    decision_changes: [],
  })),
  fetchReasoningCase: vi.fn(async () => ({
    signal_id: "",
    graph_path: "",
    slot_range: "",
    evaluability: {},
    case_facts: [],
    candidates: [],
    patient_fields: { available: [], missing: [] },
    documents: [],
  })),
  fetchReasoningReport: vi.fn(async (): Promise<ReasoningReportPayload> => ({
    submitted: false,
    draft: true,
    sections: {},
  })),
  fetchReasoningCoverage: vi.fn(async () => ({ ledger_rows: [], section_visits: [] })),
  fetchReasoningMemory: vi.fn(async () => ({ memory: [], tasks: [] })),
  setReasoningApplied: vi.fn(),
  startReasoningRun: vi.fn(async () => ({ id: "fresh/v5/run", status: "running" })),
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
  fetchLlmModels: vi.fn(async () => ({
    provider: "openrouter",
    base_url: "",
    models: [] as Array<{ id: string; context_length: number | null; [key: string]: unknown }>,
  })),
}));

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchWikiIndex: vi.fn(async () => []),
    fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
    ...mocks,
  };
});

import {
  DiagnosisReasoningWindow,
  graphRunKey,
  isEndedLegacyReasoningStatus,
  signalRunParts,
  slotRangeFromWindow,
  usesReasoningRunState,
} from "../src/components/DiagnosisReasoningWindow";

function render(ui: ReactElement) {
  return rtlRender(ui);
}

/** Microtasks only — safe with `vi.useFakeTimers()` (unlike findBy / waitFor). */
async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

const savedLog: ReasoningLog = {
  status: "committed",
  events: [
    { kind: "thought", content: { text: "review STE", duration_s: 1.2 } },
    { kind: "tool", content: { name: "list_diagnoses", args: {} } },
  ],
  diagnoses: [
    {
      name: "STEMI",
      math_active: true,
      overlay_active: true,
      math_r_peaks: [100],
      overlay_r_peaks: [100],
      change: "unchanged",
      impact: 0,
      beat_delta: { added: [], removed: [] },
      motivations: [],
    },
  ],
};

const baseProps = {
  open: true,
  graphPath: "sample.graphml",
  signalId: "builtin:ptb_xl/00400_hr",
  onLog: () => undefined,
  onFinished: () => undefined,
  onClose: () => undefined,
};

describe("DiagnosisReasoningWindow cache", () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
    vi.useRealTimers();
    mocks.fetchReasoningAgents.mockResolvedValue([
      { name: "V8", description: "V8" },
      { name: "V9", description: "V9" },
      { name: "V10", description: "V10" },
    ]);
    mocks.fetchLiveSession.mockResolvedValue({ id: "session-1", last_reasoning_run_id: null });
    mocks.fetchLatestReasoningRun.mockResolvedValue(null);
    mocks.runLiveSession.mockResolvedValue({ id: "session-1", last_reasoning_run_id: "demo/live-run" });
    mocks.fetchReasoningRun.mockResolvedValue({
      id: "",
      status: "idle",
      history: { checkpoints: [] },
      cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
      progress: {},
      subagents: { workers: [] },
    });
  });

  it("hides developer LLM controls when hideDeveloperControls is set", async () => {
    mocks.fetchLlmSettings.mockResolvedValue({
      provider: "openrouter",
      default_model: "openai/gpt-4",
      models: { diagnosis_reasoning: "openai/gpt-4" },
      favorites: [],
      use_cases: [],
      openrouter_base: "",
      openrouter_key_set: true,
      local_base: "",
      local_api_key: "",
    });
    mocks.fetchLlmModels.mockResolvedValue({
      provider: "openrouter",
      base_url: "",
      models: [],
    });
    render(<DiagnosisReasoningWindow {...baseProps} hideDeveloperControls />);
    await flush();
    expect(screen.queryByTestId("reasoning-context-limit")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnosis-reasoning-agent-select")).not.toBeInTheDocument();
    expect(screen.queryByTestId("reasoning-center-agent")).not.toBeInTheDocument();
  });

  it("shows the agent history on the Progress pane", async () => {
    render(<DiagnosisReasoningWindow {...baseProps} savedLog={savedLog} />);
    const start = screen.getByTestId("run-reasoning");
    expect(start).toHaveTextContent("Start");
    expect(screen.getByRole("button", { name: "Start" })).toBe(start);
    expect(screen.queryByRole("button", { name: "Run reasoning" })).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnosis-reasoning-events")).toBeInTheDocument();
    expect(screen.getByText("Thought for 1.2s")).toBeInTheDocument();
    expect(screen.getByTestId("reasoning-case-panel")).toBeInTheDocument();
    expect(screen.getByTestId("reasoning-right-coverage")).toBeInTheDocument();
    expect(screen.queryByTestId("reasoning-right-subagents")).not.toBeInTheDocument();
  });

  it("shows feedback tool output in the reasoning history", async () => {
    const suggestion = "inspect_qrs — QRS duration per beat. Needed for the wide-complex fold.";
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        savedLog={{
          status: "committed",
          events: [
            { kind: "tool", content: { name: "feedback", args: { tools_to_add: suggestion } } },
            { kind: "tool_result", content: { name: "feedback", output: suggestion } },
          ],
        }}
      />,
    );
    expect(await screen.findByText("Called feedback")).toBeInTheDocument();
    expect(screen.getByText("feedback returned")).toBeInTheDocument();
    expect(screen.getAllByText(suggestion).length).toBeGreaterThan(0);
    fireEvent.click(screen.getByText("feedback returned"));
    expect(screen.getByTestId("builder-event-body")).toHaveTextContent("inspect_qrs");
  });

  it("shows last history from savedLog after a restart", async () => {
    render(<DiagnosisReasoningWindow {...baseProps} savedLog={savedLog} />);
    expect(await screen.findByText("Thought for 1.2s")).toBeInTheDocument();
    expect(screen.getByText("Called list_diagnoses")).toBeInTheDocument();
  });


  it("keeps V10 when it is listed", async () => {
    mocks.fetchReasoningAgents.mockResolvedValue([
      { name: "V8", description: "V8" },
      { name: "V9", description: "V9" },
      { name: "V10", description: "V10" },
    ]);
    render(<DiagnosisReasoningWindow {...baseProps} savedLog={savedLog} />);
    const select = await screen.findByLabelText("Agent");
    expect(select).toHaveValue("V10");
  });

  it("keeps Start and history and does not show the math ranking toggle", async () => {
    render(<DiagnosisReasoningWindow {...baseProps} savedLog={savedLog} />);
    expect(await screen.findByText("Thought for 1.2s")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Use math ranking" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Use reasoning overlay" })).not.toBeInTheDocument();
  });

  it("confirms wipe when a cached report exists without diagnoses", async () => {
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        savedLog={{
          status: "committed",
          report: [{ type: "text", markdown: "# Impression\nMath stands." }],
          diagnoses: [],
        }}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    expect(screen.getByTestId("reasoning-replace-confirm")).toBeInTheDocument();
  });

  it("closes the replace confirm on Escape without closing the overlay", async () => {
    const onClose = vi.fn();
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        savedLog={{
          status: "committed",
          report: [{ type: "text", markdown: "# Impression\nMath stands." }],
          diagnoses: [],
        }}
        onClose={onClose}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    expect(screen.getByTestId("reasoning-replace-confirm")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("reasoning-replace-confirm")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnosis-reasoning-window")).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
  });




  it("does not refetch agents when savedLog identity changes while idle", async () => {
    const { rerender } = render(<DiagnosisReasoningWindow {...baseProps} savedLog={savedLog} />);
    await waitFor(() => {
      expect(mocks.fetchReasoningAgents).toHaveBeenCalledTimes(1);
    });
    rerender(<DiagnosisReasoningWindow {...baseProps} savedLog={{ ...savedLog }} />);
    await act(async () => {
      await Promise.resolve();
    });
    expect(mocks.fetchReasoningAgents).toHaveBeenCalledTimes(1);
  });


  it("hides the Max context slider at or below 256k and shows 256k steps for the reasoning model", async () => {
    const settings = {
      provider: "openrouter",
      local_base: "",
      local_api_key: "",
      default_model: "reasoner",
      models: { diagnosis_reasoning: "reasoner" },
      favorites: [],
      openrouter_base: "",
      openrouter_key_set: false,
      use_cases: [],
    };
    function catalog(contextLength: number) {
      return {
        provider: "openrouter",
        base_url: "",
        models: [{
          id: "reasoner",
          name: "Reasoner",
          description: "",
          context_length: contextLength,
          max_completion_tokens: null,
          pricing_prompt_per_million: null,
          pricing_completion_per_million: null,
          input_modalities: ["text"],
          output_modalities: ["text"],
          tokenizer: null,
          instruct_type: null,
          reasoning: false,
          owned_by: null,
        }],
      };
    }
    for (const contextLength of [128_000, 200_000, 262_144]) {
      let resolveModels: (value: ReturnType<typeof catalog>) => void = () => undefined;
      mocks.fetchLlmSettings.mockResolvedValueOnce(settings);
      mocks.fetchLlmModels.mockReturnValueOnce(new Promise((resolve) => {
        resolveModels = resolve;
      }));
      const view = render(
        <DiagnosisReasoningWindow {...baseProps} contextTokens={524_288} />,
      );
      await waitFor(() => {
        expect(mocks.fetchLlmModels).toHaveBeenCalled();
      });
      await act(async () => {
        resolveModels(catalog(contextLength));
      });
      expect(screen.queryByTestId("reasoning-context-limit")).not.toBeInTheDocument();
      view.unmount();
      mocks.fetchLlmModels.mockClear();
      mocks.fetchLlmSettings.mockClear();
    }

    const onChange = vi.fn();
    mocks.fetchLlmSettings.mockResolvedValueOnce(settings);
    mocks.fetchLlmModels.mockResolvedValueOnce(catalog(1_000_000));
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        contextTokens={524_288}
        onContextTokensChange={onChange}
      />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("reasoning-context-eighths")).toHaveTextContent("512k");
    });
    const slider = screen.getByTestId("reasoning-context-limit");
    expect(slider).toHaveAttribute("max", "3");
    expect(slider).toHaveValue("1");
    fireEvent.change(slider, { target: { value: "0" } });
    fireEvent.blur(slider);
    expect(onChange).toHaveBeenCalledWith(262_144);
    fireEvent.change(slider, { target: { value: "3" } });
    fireEvent.blur(slider);
    expect(onChange).toHaveBeenCalledWith(null);
  });

  it("shows interrupted when the run is still marked running and the process is gone", async () => {
    mocks.fetchReasoningRun.mockResolvedValue({
      id: "demo/uploaded/demo/rec/V10",
      status: "running",
      runtime: { running: false },
      history: { checkpoints: [] },
      cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
      progress: {},
      subagents: { workers: [] },
    });
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        runPath="demo/uploaded/demo/rec/V10"
        savedLog={null}
      />,
    );
    expect(await screen.findByText(/Status: interrupted/)).toBeInTheDocument();
  });

  it("marks an in-progress V5 report as draft on the Report tab", async () => {
    mocks.fetchReasoningRun.mockResolvedValue({
      id: "g1/offline/ds1/run_a",
      status: "running",
      history: { checkpoints: [] },
      cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
      progress: {},
      subagents: { workers: [] },
    });
    mocks.fetchReasoningReport.mockResolvedValue({
      submitted: false,
      draft: true,
      sections: { findings: "Borderline [[Long_QT]]" },
    });
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        runPath="g1/offline/ds1/run_a"
        savedLog={null}
      />,
    );
    fireEvent.click(screen.getByTestId("reasoning-center-report"));
    expect(await screen.findByTestId("reasoning-report-draft-label")).toHaveTextContent("not submitted");
  });

  it("maps a viewer window onto the startReasoningRun fields a fresh V5 Start posts", () => {
    expect(usesReasoningRunState("V8")).toBe(true);
    expect(usesReasoningRunState("V9")).toBe(true);
    expect(usesReasoningRunState("V10")).toBe(true);
    expect(usesReasoningRunState("rules_only")).toBe(false);
    expect(graphRunKey("demo/Graph.graphml")).toBe("demo");
    expect(signalRunParts("uploaded:demo/zero_beat_039c")).toEqual({
      kind: "uploaded",
      dataset: "demo",
      name: "zero_beat_039c",
    });
    expect(slotRangeFromWindow(0, 5000)).toBe("0-5000");
    expect(slotRangeFromWindow(undefined, 5000)).toBe("");
  });

  it("sends a fresh V5 Start through startReasoningRun", async () => {
    mocks.fetchReasoningAgents.mockResolvedValue([
      { name: "V8", description: "V8" },
      { name: "V9", description: "V9" },
      { name: "V10", description: "V10" },
    ]);
    mocks.startReasoningRun.mockResolvedValue({
      id: "sample.graphml/builtin/ptb_xl/00400_hr",
      status: "running",
    });
    mocks.fetchReasoningRun.mockResolvedValue({
      id: "sample.graphml/builtin/ptb_xl/00400_hr",
      status: "running",
      history: { checkpoints: [] },
      cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
      progress: {},
      subagents: { workers: [] },
    });
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        savedLog={null}
        windowStartSample={0}
        windowEndSample={5000}
      />,
    );
    await flush();
    expect(screen.getByTestId("diagnosis-reasoning-agent-select")).toHaveValue("V10");
    expect(screen.queryByTestId("reasoning-replace-confirm")).not.toBeInTheDocument();
    await act(async () => {
      fireEvent.click(screen.getByTestId("run-reasoning"));
    });
    await flush();
    expect(mocks.startReasoningRun).toHaveBeenCalledTimes(1);
    expect(mocks.runLiveSession).not.toHaveBeenCalled();
    expect(mocks.startReasoningRun).toHaveBeenCalledWith({
      agent: "V10",
      graphRunKey: graphRunKey(baseProps.graphPath),
      ...signalRunParts(baseProps.signalId),
      recordingId: baseProps.signalId,
      graphPath: baseProps.graphPath,
      slotRange: slotRangeFromWindow(0, 5000),
      operatorGoal: "",
      costLimitUsd: 2,
    });
  });

  it("an empty signal-reasoning cost field sends null, not 0", async () => {
    mocks.fetchReasoningAgents.mockResolvedValue([
      { name: "V8", description: "V8" },
      { name: "V9", description: "V9" },
      { name: "V10", description: "V10" },
    ]);
    mocks.startReasoningRun.mockResolvedValue({ id: "run-empty", status: "running" });
    mocks.fetchReasoningRun.mockResolvedValue({
      id: "run-empty",
      status: "running",
      history: { checkpoints: [] },
      cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
      progress: {},
      subagents: { workers: [] },
    });
    render(<DiagnosisReasoningWindow {...baseProps} savedLog={null} />);
    await flush();
    fireEvent.change(screen.getByTestId("reasoning-cost-limit"), { target: { value: "" } });
    await act(async () => {
      fireEvent.click(screen.getByTestId("run-reasoning"));
    });
    await flush();
    expect(mocks.startReasoningRun).toHaveBeenCalledWith(expect.objectContaining({
      costLimitUsd: null,
    }));
  });

  it("starts a live session through the live run endpoint", async () => {
    mocks.runLiveSession.mockResolvedValue({
      id: "session-1",
      last_reasoning_run_id: "demo/live-run",
    });
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        signalId="uploaded:live/session-1"
        savedLog={null}
      />,
    );
    await flush();
    expect(screen.getByTestId("diagnosis-reasoning-agent-select")).toBeDisabled();
    expect(screen.getByTestId("reasoning-cost-limit")).toBeDisabled();
    expect(screen.getByTestId("diagnosis-reasoning-status")).toHaveTextContent(
      "Live runs use the session's runner and default agent.",
    );
    await act(async () => {
      fireEvent.click(screen.getByTestId("run-reasoning"));
    });
    await flush();
    expect(mocks.runLiveSession).toHaveBeenCalledWith("session-1");
    expect(mocks.startReasoningRun).not.toHaveBeenCalled();
    await waitFor(() => {
      expect(mocks.fetchReasoningRun).toHaveBeenCalledWith("demo/live-run");
    });
  });

  it("opens the live session's last reasoning run without starting another", async () => {
    mocks.fetchLiveSession.mockResolvedValue({
      id: "session-1",
      last_reasoning_run_id: "demo/from-session",
    });
    mocks.fetchReasoningRun.mockResolvedValue({
      id: "demo/from-session",
      status: "running",
      history: { checkpoints: [] },
      cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
      progress: {},
      subagents: { workers: [] },
      runtime: { running: true, elapsed_s: 1 },
    });
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        signalId="uploaded:live/session-1"
        savedLog={null}
      />,
    );
    await waitFor(() => {
      expect(mocks.fetchLiveSession).toHaveBeenCalledWith("session-1");
      expect(mocks.fetchReasoningRun).toHaveBeenCalledWith("demo/from-session");
    });
    expect(mocks.fetchLatestReasoningRun).not.toHaveBeenCalled();
    expect(mocks.runLiveSession).not.toHaveBeenCalled();
    expect(await screen.findByTestId("diagnosis-reasoning-status")).toHaveTextContent("Status: running");
  });

  it("shows the live 409 detail and does not open a run", async () => {
    const detail = "Live reasoning is not ready: the analysed stretch still has gaps or the previous run is too recent";
    mocks.runLiveSession.mockRejectedValue(new axios.AxiosError(
      "Conflict",
      "ERR_BAD_REQUEST",
      undefined,
      undefined,
      {
        status: 409,
        statusText: "Conflict",
        headers: {},
        config: { headers: new axios.AxiosHeaders() },
        data: { detail },
      },
    ));
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        signalId="uploaded:live/session-1"
        savedLog={null}
      />,
    );
    await flush();
    await act(async () => {
      fireEvent.click(screen.getByTestId("run-reasoning"));
    });
    expect(await screen.findByTestId("diagnosis-reasoning-status")).toHaveTextContent(detail);
    expect(mocks.startReasoningRun).not.toHaveBeenCalled();
    expect(mocks.fetchReasoningRun).not.toHaveBeenCalled();
  });

  it("opens the latest run when the window has no run path", async () => {
    mocks.fetchLatestReasoningRun.mockResolvedValue({
      id: "demo/uploaded/demo/spiky/V10",
      status: "completed",
      agent: "V10",
    });
    mocks.fetchReasoningRun.mockResolvedValue({
      id: "demo/uploaded/demo/spiky/V10",
      status: "completed",
      history: { checkpoints: [] },
      cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
      progress: {},
      subagents: { workers: [] },
      runtime: { running: false, elapsed_s: 1 },
    });
    render(<DiagnosisReasoningWindow {...baseProps} savedLog={null} />);
    await waitFor(() => {
      expect(mocks.fetchLatestReasoningRun).toHaveBeenCalledWith({
        graphPath: baseProps.graphPath,
        recordingId: baseProps.signalId,
      });
      expect(mocks.fetchReasoningRun).toHaveBeenCalledWith("demo/uploaded/demo/spiky/V10");
    });
    expect(await screen.findByTestId("diagnosis-reasoning-status")).toHaveTextContent("Status: completed");
  });

  it("shows Stop End of Turn and Stop Immediately on a live V8 run", async () => {
    mocks.fetchReasoningAgents.mockResolvedValue([
      { name: "V8", description: "V8" },
      { name: "V9", description: "V9" },
      { name: "V10", description: "V10" },
    ]);
    mocks.startReasoningRun.mockResolvedValue({
      id: "sample.graphml/builtin/ptb_xl/00400_hr",
      status: "running",
    });
    mocks.fetchReasoningRun.mockResolvedValue({
      id: "sample.graphml/builtin/ptb_xl/00400_hr",
      status: "running",
      history: { checkpoints: [] },
      cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
      progress: {},
      subagents: { workers: [] },
    });
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        savedLog={null}
        windowStartSample={0}
        windowEndSample={5000}
      />,
    );
    await flush();
    await act(async () => {
      fireEvent.click(screen.getByTestId("run-reasoning"));
    });
    await flush();
    expect(screen.getByTestId("reasoning-stop-end-of-turn")).toHaveTextContent("Stop End of Turn");
    expect(screen.getByTestId("reasoning-stop-immediate")).toHaveTextContent("Stop Immediately");
    expect(screen.queryByTestId("reasoning-stop-checkpoint")).not.toBeInTheDocument();
    await act(async () => {
      fireEvent.click(screen.getByTestId("reasoning-stop-end-of-turn"));
    });
    expect(mocks.stopReasoningRun).toHaveBeenCalledWith(
      "sample.graphml/builtin/ptb_xl/00400_hr",
      "end_of_turn",
    );
    await act(async () => {
      fireEvent.click(screen.getByTestId("reasoning-stop-immediate"));
    });
    expect(mocks.stopReasoningRun).toHaveBeenCalledWith(
      "sample.graphml/builtin/ptb_xl/00400_hr",
      "immediate",
    );
  });
});

const costStoppedLog: ReasoningLog = {
  status: "stopped",
  stop_reason: "cost limit",
  incomplete: true,
  applied: "math",
  report: [{ type: "text", markdown: "partial draft" }],
  events: [{ kind: "thought", content: { text: "drafting", duration_s: 0.4 } }],
  diagnoses: [],
};

describe("DiagnosisReasoningWindow cost-stop (STA-318)", () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
    vi.useRealTimers();
  });

  it("treats stopped as a terminal post-commit status", () => {
    expect(isEndedLegacyReasoningStatus("stopped")).toBe(true);
    expect(isEndedLegacyReasoningStatus("committed")).toBe(true);
    expect(isEndedLegacyReasoningStatus("error")).toBe(true);
    expect(isEndedLegacyReasoningStatus("running")).toBe(false);
  });

  it("shows a cost-stopped post-commit run as an incomplete draft with the reason", async () => {
    render(<DiagnosisReasoningWindow {...baseProps} savedLog={costStoppedLog} />);
    expect(screen.getByTestId("diagnosis-reasoning-status")).toHaveTextContent("Status: stopped");
    expect(screen.getByTestId("diagnosis-reasoning-status")).not.toHaveTextContent("error");
    expect(screen.getByTestId("diagnosis-reasoning-status")).not.toHaveTextContent("did not commit");
    fireEvent.click(screen.getByTestId("reasoning-center-report"));
    expect(await screen.findByTestId("reasoning-report-incomplete-label")).toHaveTextContent(
      "Incomplete report — cost limit",
    );
    expect(screen.getByTestId("reasoning-report-panel")).toHaveAttribute("data-incomplete", "true");
    expect(screen.getByTestId("reasoning-report-panel")).toHaveAttribute("data-draft", "false");
    expect(screen.queryByTestId("reasoning-report-draft-label")).not.toBeInTheDocument();
    expect(screen.queryByText(/did not commit/i)).not.toBeInTheDocument();
    expect(screen.getByTestId("reasoning-report-legacy")).toHaveTextContent("partial draft");
  });

  it("leaves a committed post-commit run unchanged", async () => {
    render(<DiagnosisReasoningWindow {...baseProps} savedLog={savedLog} />);
    expect(screen.getByTestId("diagnosis-reasoning-status")).toHaveTextContent("Status: committed");
    expect(screen.getByTestId("diagnosis-reasoning-status")).not.toHaveTextContent("cost limit");
    fireEvent.click(screen.getByTestId("reasoning-center-report"));
    await flush();
    expect(screen.queryByTestId("reasoning-report-incomplete-label")).not.toBeInTheDocument();
    expect(screen.getByTestId("reasoning-report-panel")).toHaveAttribute("data-incomplete", "false");
  });

});

describe("DiagnosisReasoningWindow decisions tab", () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
  });

  it("shows decision changes on the Decisions tab and not on Progress", async () => {
    mocks.fetchReasoningDecisionChanges.mockResolvedValue({
      decision_changes: [
        { diagnosis: "Long_QT", from: "open", to: "present", by: "agent" },
      ],
    });
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        runPath="g1/offline/ds1/run_a"
        savedLog={null}
      />,
    );
    await flush();

    expect(screen.queryByTestId("reasoning-decision-changes")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("reasoning-center-decisions"));
    expect(screen.getByTestId("reasoning-decision-changes")).toHaveTextContent("Long_QT");
    expect(screen.getByTestId("reasoning-decision-changes")).toHaveTextContent("open");
    expect(screen.getByTestId("reasoning-decision-changes")).toHaveTextContent("present");

    fireEvent.click(screen.getByTestId("reasoning-center-progress"));
    expect(screen.queryByTestId("reasoning-decision-changes")).not.toBeInTheDocument();
  });

  it("shows the empty state on the Decisions tab when there are no changes", async () => {
    mocks.fetchReasoningDecisionChanges.mockResolvedValue({ decision_changes: [] });
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        runPath="g1/offline/ds1/run_a"
        savedLog={null}
      />,
    );
    await flush();
    fireEvent.click(screen.getByTestId("reasoning-center-decisions"));
    expect(screen.getByTestId("reasoning-decision-changes-empty")).toHaveTextContent("No decision changes yet");
  });
});

const storedRun: EvaluationSource = {
  folder: "old/20261102",
  signalId: "dataset:tiny/r1",
  runPath: "evaluation:by-digest/old/attempts/a1/work/reasoning",
  log: null,
  metadata: {
    age: { known: false },
    sex: { known: true, value: "M" },
  },
  contextText: "admission note",
  dataset: "tiny",
  recordId: "r1",
};

describe("DiagnosisReasoningWindow evaluation source (STA-274)", () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
    vi.useRealTimers();
  });

  beforeEach(() => {
    vi.clearAllMocks();
    const storedStatus = {
      id: storedRun.runPath ?? "",
      status: "completed",
      history: { checkpoints: [{ index: 0, name: "c0", turn_count: 1 }] as BuilderHistoryOutline["checkpoints"] },
      cost: {
        points: [] as ReasoningRunStatus["cost"]["points"],
        cost_known: false,
        prompt_tokens: 0,
        completion_tokens: 0,
      },
      progress: {},
      subagents: { workers: [] as NonNullable<ReasoningRunStatus["subagents"]>["workers"] },
    };
    mocks.fetchReasoningRun.mockResolvedValue(storedStatus);
    const storedWorkers: ReasoningWorkerIndex = {
      workers: [{ id: "STEMI", diagnosis: "stored-worker", state: "finished", events: [] }],
      wait_edges: [],
    };
    mocks.fetchReasoningWorkers.mockResolvedValue(storedWorkers);
    const storedReport: ReasoningReportPayload = {
      submitted: true,
      draft: false,
      sections: {},
      document: { sections: [{ id: "findings", title: "Findings", body: "stored-report" }] },
    };
    mocks.fetchReasoningReport.mockResolvedValue(storedReport);
    const storedHistory: {
      turns: BuilderHistoryTurn[];
      checkpoint: number;
      from_turn: number;
      to_turn: number;
    } = {
      turns: [{ turn: 1, items: [{ kind: "thought", title: "Thought for stored-trace", body: "stored-trace" }] }],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 0,
    };
    mocks.fetchReasoningHistory.mockResolvedValue(storedHistory);
  });

  it("opens a stored run read-only with metadata and no Start control", async () => {
    render(
      <DiagnosisReasoningWindow
        {...baseProps}
        graphPath={null}
        signalId={storedRun.signalId}
        runPath={storedRun.runPath}
        evaluationSource={storedRun}
        savedLog={null}
      />,
    );
    await flush();
    await waitFor(() => {
      expect(screen.getByTestId("back-to-evaluation")).toHaveTextContent("Back to Evaluation");
    });
    expect(screen.queryByTestId("run-reasoning")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Start" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Continue" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("reasoning-context-limit")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnosis-reasoning-agent-select")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId("dataset-metadata-unknown-age")).toHaveTextContent("unknown");
    });
    expect(screen.getByTestId("dataset-metadata-pane").querySelector("input, textarea, select, [contenteditable]")).toBeNull();
    expect(screen.queryByTestId("reasoning-case-panel")).not.toBeInTheDocument();
    expect(mocks.startReasoningRun).not.toHaveBeenCalled();
    expect(mocks.continueReasoningRun).not.toHaveBeenCalled();
    expect(mocks.fetchLlmSettings).not.toHaveBeenCalled();
    expect(mocks.fetchLlmModels).not.toHaveBeenCalled();
    expect(mocks.fetchReasoningRunAgentDocs).not.toHaveBeenCalled();
  });
});
