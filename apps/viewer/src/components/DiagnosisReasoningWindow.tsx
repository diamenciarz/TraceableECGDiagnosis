import { isOutOfDate } from "../utils/updateReportLogic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { DEFAULT_COST_LIMIT_USD } from "../constants";
import { costLimitFromField } from "../utils/costLimit";

import {
  continueReasoningRun,
  fetchLatestReasoningRun,
  fetchLiveSession,
  fetchReasoningAgentCatalog,
  fetchReasoningAgents,
  fetchReasoningRunAgentDocs,
  fetchReasoningDecisionChanges,
  fetchReasoningHistory,
  fetchReasoningMemory,
  fetchReasoningRun,
  fetchReasoningTurnContext,
  fetchReasoningWorkers,
  runLiveSession,
  startReasoningRun,
  stopReasoningRun,
  type BuilderAgent,
  type ReasoningDecisionChange,
  type ReasoningRunStatus,
  type ReasoningWorkerIndex,
} from "../services/api";
import type { DiagnosisRankingEntry, EvaluationSource, ReasoningLog } from "../types";
import { OpenInInspectorLink } from "./inspector/OpenInInspectorLink";
import { DatasetMetadataPane } from "./evaluation/DatasetMetadataPane";
import { formatApiError } from "../utils/apiError";
import { liveSessionIdFromSignal } from "../utils/livePlot";
import {
  fillHumanTask,
  HUMAN_PROMPT_PENDING_NOTE,
  humanPromptReady,
  humanTaskDefaults,
} from "../utils/reasoningPrompt";
import { useEscapeToClose } from "../hooks/useEscapeToClose";
import {
  AgentHistory,
  BuilderHistory,
  ToolHistoryFilter,
  historyFromReasoningEvents,
  toolNamesFromOutline,
  type FoldRequest,
  type SelectedTurn,
} from "./AgentHistory";
import { ContextTokensField, useLlmUseCaseContextLength } from "./ContextTokensField";
import { FoldAllButtons } from "./FoldAllButtons";
import { AgentDocsTree } from "./kb/AgentDocsTree";
import { RunCostPanel } from "./kb/RunCostPanel";
import { TurnContextPanel } from "./kb/TurnContextPanel";
import {
  AgentWindowCenterToolbar,
  AgentWindowRightToolbar,
  AgentWindowShell,
  useAgentWindowPaneDrag,
  type AgentWindowLayout,
} from "./kb/AgentWindowShell";
import { RunTimer, isEndedRunStatus } from "./kb/agentRunDisplay";
import { ReasoningCasePanel } from "./reasoning/ReasoningCasePanel";
import { ReasoningDecisionChangesPanel } from "./reasoning/ReasoningDecisionChangesPanel";
import { ReasoningEvidenceCoveragePanel } from "./reasoning/ReasoningEvidenceCoveragePanel";
import { ReasoningMemoryTasksPanel } from "./reasoning/ReasoningMemoryTasksPanel";
import {
  ReasoningReportPanel,
  type ReasoningReportPanelHandle,
} from "./reasoning/ReasoningReportPanel";
import {
  ReasoningWorkersPanel,
  type ReasoningWorkersPanelHandle,
} from "./reasoning/ReasoningWorkersPanel";
import { reasoningWorkersPanelVisible } from "../utils/reasoningWorkers";

const REASONING_MODEL_USE_CASE = "diagnosis_reasoning";

type CenterView = "report" | "progress" | "decisions" | "agent";
type RightView = "coverage" | "costs" | "context" | "memory";

type DiagnosisReasoningWindowProps = {
  open: boolean;
  graphPath: string | null;
  signalId: string | null;
  delineationStrategy?: string;
  windowStartSample?: number;
  windowEndSample?: number;
  savedLog?: ReasoningLog | null;
  contextTokens?: number | null;
  runPath?: string | null;
  hideDeveloperControls?: boolean;
  leftRatio?: number;
  rightRatio?: number;
  onLog: (log: ReasoningLog | null) => void;
  onFinished: (ranking?: DiagnosisRankingEntry[]) => void;
  onClose: () => void;
  onContextTokensChange?: (value: number | null) => void;
  onLayoutChange?: (next: AgentWindowLayout) => void;
  onLayoutCommit?: (next: AgentWindowLayout) => void;
  requestedJobId?: string | null;
  evaluationSource?: EvaluationSource | null;
};

/** Every listed reasoning package starts through POST /api/reasoning/runs. */
export function usesReasoningRunState(agentName: string | null | undefined): boolean {
  return /^V\d+$/.test(String(agentName || "").trim());
}

/** A run is interrupted when its status is still running and the process is gone. */
export function reasoningRunIsInterrupted(
  run: { status?: string; runtime?: { running?: boolean } | null } | null | undefined,
): boolean {
  return String(run?.status || "") === "running" && run?.runtime?.running === false;
}

/** V3/V4/rules_only jobs end as committed, error, or cost-stopped. */
export function isEndedLegacyReasoningStatus(status: string | undefined): boolean {
  return status === "committed" || status === "error" || status === "stopped";
}

function isCostStoppedLegacyLog(log: ReasoningLog | null | undefined): boolean {
  return Boolean(
    log
    && log.status === "stopped"
    && log.incomplete
    && String(log.stop_reason || "").trim() === "cost limit",
  );
}

export function graphRunKey(graphPath: string | null | undefined): string {
  const path = String(graphPath || "").replace(/\\/g, "/");
  if (!path) {
    return "";
  }
  const parts = path.split("/");
  if (parts.length === 2 && parts[1] === "Graph.graphml") {
    return parts[0];
  }
  return parts[0] || path;
}

export function signalRunParts(signalId: string | null | undefined): { kind: string; dataset: string; name: string } {
  const raw = String(signalId || "").trim();
  if (!raw) {
    return { kind: "offline", dataset: "default", name: "window" };
  }
  const colon = raw.indexOf(":");
  if (colon < 0) {
    return { kind: "offline", dataset: "default", name: raw };
  }
  const kind = raw.slice(0, colon) || "uploaded";
  const rest = raw.slice(colon + 1);
  const slash = rest.indexOf("/");
  if (slash >= 0) {
    return { kind, dataset: rest.slice(0, slash), name: rest.slice(slash + 1) };
  }
  return { kind, dataset: "default", name: rest };
}

/** Sample span the analysis window has selected; empty when the viewer has no window yet. */
export function slotRangeFromWindow(start?: number, end?: number): string {
  if (typeof start !== "number" || typeof end !== "number" || !Number.isFinite(start) || !Number.isFinite(end)) {
    return "";
  }
  return `${start}-${end}`;
}

/** Logged run docs replace the Start preview only once prompts, tools, or skills exist. */
function reasoningRunAgentDocsUsable(docs: BuilderAgent | null | undefined): docs is BuilderAgent {
  if (!docs) {
    return false;
  }
  return (
    (docs.prompts?.length ?? 0) > 0
    || (docs.tools?.length ?? 0) > 0
    || (docs.skills?.length ?? 0) > 0
  );
}

function legacyReportMarkdown(log: ReasoningLog | null): string {
  if (!log?.report?.length) {
    return "";
  }
  return log.report
    .map((block) => {
      if (block && typeof block === "object" && "markdown" in block) {
        return String((block as { markdown?: string }).markdown || "");
      }
      return "";
    })
    .filter(Boolean)
    .join("\n\n");
}

export function DiagnosisReasoningWindow({
  open,
  graphPath,
  signalId,
  windowStartSample,
  windowEndSample,
  savedLog = null,
  contextTokens = null,
  runPath: runPathProp = null,
  leftRatio = 0.22,
  rightRatio = 0.24,
  onLog,
  onFinished,
  onClose,
  onContextTokensChange,
  onLayoutChange,
  onLayoutCommit,
  requestedJobId = null,
  hideDeveloperControls = false,
  evaluationSource = null,
}: DiagnosisReasoningWindowProps) {
  const evaluationMode = evaluationSource != null;
  const modelContextLength = useLlmUseCaseContextLength(
    REASONING_MODEL_USE_CASE,
    open && !evaluationMode,
  );
  const [agents, setAgents] = useState<Array<{ name: string; description: string }>>([]);
  const [agentCatalog, setAgentCatalog] = useState<BuilderAgent[]>([]);
  const [runAgentDocs, setRunAgentDocs] = useState<BuilderAgent | null>(null);
  const [agentName, setAgentName] = useState("V10");
  const [liveRunPath, setLiveRunPath] = useState("");
  const [run, setRun] = useState<ReasoningRunStatus | null>(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState<string | null>(null);
  const [events, setEvents] = useState<Array<{ at?: string; kind?: string; content?: unknown }>>([]);
  const [log, setLog] = useState<ReasoningLog | null>(null);
  const [confirmReplace, setConfirmReplace] = useState(false);
  const [centerView, setCenterView] = useState<CenterView>("progress");
  const [rightView, setRightView] = useState<RightView>("coverage");
  const [selectedTurn, setSelectedTurn] = useState<SelectedTurn | null>(null);
  const [historyFold, setHistoryFold] = useState<FoldRequest | null>(null);
  const [toolFilter, setToolFilter] = useState("");
  const [diagnosisFilter, setDiagnosisFilter] = useState("");
  const [decisionChanges, setDecisionChanges] = useState<ReasoningDecisionChange[]>([]);
  const [operatorGoal, setOperatorGoal] = useState("");
  const [starting, setStarting] = useState(false);
  const [runCost, setRunCost] = useState(String(DEFAULT_COST_LIMIT_USD));
  const [stopError, setStopError] = useState(false);
  const historyFoldToken = useRef(0);
  const reportRef = useRef<ReasoningReportPanelHandle | null>(null);
  const workersPanelRef = useRef<ReasoningWorkersPanelHandle | null>(null);
  const [workerIndex, setWorkerIndex] = useState<ReasoningWorkerIndex | null>(null);
  const [highlightWorkerId, setHighlightWorkerId] = useState("");
  const onLogRef = useRef(onLog);
  const onFinishedRef = useRef(onFinished);
  const agentNameRef = useRef(agentName);
  const adoptedJobRef = useRef<string | null>(null);
  onLogRef.current = onLog;
  onFinishedRef.current = onFinished;
  agentNameRef.current = agentName;

  const readOnly = evaluationMode || hideDeveloperControls;
  const historyPath = (liveRunPath || runPathProp || evaluationSource?.runPath || "").trim();
  const useV5Run = Boolean(historyPath);
  const layout = { left: leftRatio, right: rightRatio };
  const { drag, bodyRef, beginDrag, applyDrag, endDrag } = useAgentWindowPaneDrag({
    layout,
    showSidePanes: true,
    onLayoutChange: onLayoutChange ?? (() => undefined),
    onLayoutCommit,
  });

  useEscapeToClose(open, onClose);
  useEscapeToClose(open && confirmReplace, () => setConfirmReplace(false));

  const requestHistoryFold = useCallback((mode: "open" | "closed") => {
    historyFoldToken.current += 1;
    setHistoryFold({ mode, token: historyFoldToken.current });
  }, []);

  const onDiagnosisSelect = useCallback((diagnosisId: string) => {
    setDiagnosisFilter(diagnosisId);
    setCenterView("report");
    window.requestAnimationFrame(() => {
      reportRef.current?.scrollToDiagnosis(diagnosisId);
    });
  }, []);

  const onJumpToWorker = useCallback((workerId: string) => {
    setHighlightWorkerId(workerId);
    setCenterView("progress");
    window.requestAnimationFrame(() => {
      workersPanelRef.current?.scrollToWorker(workerId);
    });
  }, []);

  useEffect(() => {
    if (open && evaluationMode) {
      setCenterView("report");
    }
  }, [open, evaluationMode]);

  useEffect(() => {
    if (!open || evaluationMode) {
      return;
    }
    let cancelled = false;
    void fetchReasoningAgents()
      .then((rows) => {
        if (cancelled) {
          return;
        }
        setAgents(rows);
        if (rows.length && !rows.some((row) => row.name === agentNameRef.current)) {
          const preferred = rows.find((row) => row.name === "V10") || rows[0];
          setAgentName(preferred?.name || "V10");
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAgents([{ name: "V10", description: "V10" }]);
        }
      });
    void fetchReasoningAgentCatalog({
      recordingId: signalId,
      graph: graphPath,
      slotRange: slotRangeFromWindow(windowStartSample, windowEndSample),
    })
      .then((payload) => {
        if (!cancelled) {
          setAgentCatalog(payload.agents ?? []);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [open, evaluationMode, signalId, graphPath, windowStartSample, windowEndSample]);

  useEffect(() => {
    if (!open || evaluationMode || !savedLog) {
      return;
    }
    setLog(savedLog);
    setEvents(savedLog.events ?? []);
    setStatus(savedLog.status || "idle");
    if (isCostStoppedLegacyLog(savedLog)) {
      setError(null);
    }
  }, [open, savedLog, evaluationMode]);

  useEffect(() => {
    if (!open || evaluationMode || historyPath || requestedJobId) {
      return;
    }
    if (!graphPath || !signalId) {
      return;
    }
    let cancelled = false;
    const liveId = liveSessionIdFromSignal(signalId);
    if (liveId) {
      void fetchLiveSession(liveId)
        .then((state) => {
          if (!cancelled && state.last_reasoning_run_id) {
            setLiveRunPath(state.last_reasoning_run_id);
          }
        })
        .catch(() => undefined);
      return () => {
        cancelled = true;
      };
    }
    void fetchLatestReasoningRun({ graphPath, recordingId: signalId })
      .then((latest) => {
        if (!cancelled && latest?.id) {
          setLiveRunPath(latest.id);
          setStatus(latest.status || "idle");
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [open, evaluationMode, historyPath, requestedJobId, graphPath, signalId]);

  useEffect(() => {
    if (!open || !historyPath || evaluationMode) {
      setRunAgentDocs(null);
      return;
    }
    let cancelled = false;
    const load = () => {
      void fetchReasoningRunAgentDocs(historyPath)
        .then((payload) => {
          if (cancelled || !payload) {
            return;
          }
          if (reasoningRunAgentDocsUsable(payload)) {
            setRunAgentDocs({ ...payload, preview: false });
          } else {
            setRunAgentDocs(null);
          }
        })
        .catch(() => undefined);
    };
    load();
    return () => {
      cancelled = true;
    };
  }, [open, historyPath, run?.status, evaluationMode]);

  useEffect(() => {
    if (!open || !historyPath) {
      setRun(null);
      return;
    }
    let cancelled = false;
    const tick = () => {
      void fetchReasoningRun(historyPath)
        .then((payload) => {
          if (!cancelled) {
            setRun(payload);
            setStatus(payload.status);
          }
        })
        .catch(() => undefined);
    };
    tick();
    if (isEndedRunStatus(run?.status)) {
      return () => {
        cancelled = true;
      };
    }
    const timer = window.setInterval(tick, 800);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, historyPath, run?.status]);

  useEffect(() => {
    if (!open || !historyPath) {
      setDecisionChanges([]);
      return;
    }
    let cancelled = false;
    const load = () => {
      void fetchReasoningDecisionChanges(historyPath)
        .then((payload) => {
          if (!cancelled) {
            setDecisionChanges(payload.decision_changes ?? []);
          }
        })
        .catch(() => undefined);
    };
    load();
    const timer = window.setInterval(load, 1200);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, historyPath]);

  useEffect(() => {
    if (!open || !historyPath) {
      setWorkerIndex(null);
      return;
    }
    let cancelled = false;
    const load = () => {
      void fetchReasoningWorkers(historyPath)
        .then((payload) => {
          if (!cancelled) {
            setWorkerIndex(payload);
          }
        })
        .catch(() => {
          if (!cancelled) {
            setWorkerIndex(null);
          }
        });
    };
    load();
    if (isEndedRunStatus(run?.status)) {
      return () => {
        cancelled = true;
      };
    }
    const timer = window.setInterval(load, 800);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, historyPath, run?.status]);

  useEffect(() => {
    if (!requestedJobId || adoptedJobRef.current === requestedJobId) {
      return;
    }
    adoptedJobRef.current = requestedJobId;
    setConfirmReplace(false);
    setError(null);
    setEvents([]);
    setLog(null);
    setStatus("running");
    setLiveRunPath(requestedJobId);
  }, [requestedJobId]);

  useEffect(() => {
    if (runPathProp && !liveRunPath) {
      setLiveRunPath(runPathProp);
    }
  }, [runPathProp, liveRunPath]);

  const ended = isEndedRunStatus(run?.status);
  const interrupted = reasoningRunIsInterrupted(run);
  const v5Running = !ended && !interrupted && (starting || (useV5Run && run?.status === "running"));
  const displayLog = log || savedLog;
  const legacyCostStopped = !useV5Run && isCostStoppedLegacyLog(displayLog);
  const running = v5Running;
  const displayStatus = interrupted ? "interrupted" : status;
  const liveSessionId = liveSessionIdFromSignal(signalId);
  const historyOutline = run?.history ?? null;
  const toolNames = useMemo(() => toolNamesFromOutline(historyOutline), [historyOutline]);
  const hasHistory = Boolean(historyOutline?.checkpoints?.length) || events.length > 0;
  const selectedAgentMeta = agentCatalog.find((row) => row.name === agentName);
  const agentForDocs = useMemo((): BuilderAgent | undefined => {
    if (reasoningRunAgentDocsUsable(runAgentDocs) && historyPath) {
      return { ...runAgentDocs, preview: false };
    }
    if (!selectedAgentMeta) {
      return undefined;
    }
    const slotRange = slotRangeFromWindow(windowStartSample, windowEndSample);
    const prompts = (selectedAgentMeta.prompts ?? []).map((file) => {
      if (file.id !== "human_prompt") {
        return file;
      }
      const raw = file.content.replace(`\n\n_${HUMAN_PROMPT_PENDING_NOTE}_`, "");
      if (!humanPromptReady(signalId, graphPath)) {
        return {
          ...file,
          content: `${raw.trim()}\n\n_${HUMAN_PROMPT_PENDING_NOTE}_`,
        };
      }
      return {
        ...file,
        content: fillHumanTask(raw, {
          ...humanTaskDefaults(signalId, graphPath, slotRange),
          operatorGoal,
        }),
      };
    });
    return { ...selectedAgentMeta, preview: true, prompts };
  }, [
    runAgentDocs,
    historyPath,
    selectedAgentMeta,
    signalId,
    graphPath,
    windowStartSample,
    windowEndSample,
    operatorGoal,
  ]);
  const displayCostRun = run;
  const showTimer = Boolean(displayCostRun?.runtime && (v5Running || ended));

  if (!open) {
    return null;
  }

  async function onStart() {
    if (evaluationMode) {
      return;
    }
    if (!graphPath || !signalId) {
      setError("Select a graph and a signal first.");
      return;
    }
    const hasCached = Boolean(
      (log?.report?.length ?? 0) > 0
      || log?.diagnoses?.length
      || (savedLog?.report?.length ?? 0) > 0
      || savedLog?.diagnoses?.length,
    );
    if (hasCached && !confirmReplace) {
      setConfirmReplace(true);
      return;
    }
    setConfirmReplace(false);
    setError(null);
    setEvents([]);
    setLog(null);
    setStatus("queued");
    setStarting(true);
    try {
      if (liveSessionId) {
        const state = await runLiveSession(liveSessionId);
        if (state.last_reasoning_run_id) {
          setLiveRunPath(state.last_reasoning_run_id);
          setStatus("running");
        }
      } else if (usesReasoningRunState(agentName)) {
        const activePath = (liveRunPath || runPathProp || "").trim();
        if (activePath && isEndedRunStatus(run?.status)) {
          const continued = await continueReasoningRun(activePath, { agent: agentName, operatorGoal });
          setLiveRunPath(continued.id);
          setStatus(continued.status);
        } else {
          const started = await startReasoningRun({
            agent: agentName,
            graphRunKey: graphRunKey(graphPath),
            ...signalRunParts(signalId),
            recordingId: signalId,
            graphPath,
            slotRange: slotRangeFromWindow(windowStartSample, windowEndSample),
            operatorGoal,
            costLimitUsd: costLimitFromField(runCost, DEFAULT_COST_LIMIT_USD),
          });
          setLiveRunPath(started.id);
          setStatus(started.status);
        }
      }
    } catch (err: unknown) {
      setStatus("error");
      setError(formatApiError(err));
    } finally {
      setStarting(false);
    }
  }

  async function onStop(mode: "end_of_turn" | "immediate") {
    if (!historyPath) {
      return;
    }
    setStopError(false);
    try {
      await stopReasoningRun(historyPath, mode);
    } catch {
      setStopError(true);
    }
  }

  const centerToolbar = (
    <AgentWindowCenterToolbar>
      <button
        type="button"
        className={centerView === "report" ? "is-active" : ""}
        onClick={() => setCenterView("report")}
        data-testid="reasoning-center-report"
      >
        Report
      </button>
      <button
        type="button"
        className={centerView === "progress" ? "is-active" : ""}
        onClick={() => setCenterView("progress")}
        data-testid="reasoning-center-progress"
      >
        Progress
      </button>
      <button
        type="button"
        className={centerView === "decisions" ? "is-active" : ""}
        onClick={() => setCenterView("decisions")}
        data-testid="reasoning-center-decisions"
      >
        Decisions
      </button>
      {!readOnly ? (
      <button
        type="button"
        className={centerView === "agent" ? "is-active" : ""}
        onClick={() => setCenterView("agent")}
        data-testid="reasoning-center-agent"
      >
        Agent
      </button>
      ) : null}
      {!readOnly ? (
      <label className="kb-builder-field is-inline" htmlFor="diagnosis-reasoning-agent">
        Agent
        <select
          id="diagnosis-reasoning-agent"
          value={agentName}
          onChange={(event) => setAgentName(event.target.value)}
          disabled={running || Boolean(liveSessionId)}
          data-testid="diagnosis-reasoning-agent-select"
        >
          {(agents.length ? agents : [{ name: "V10", description: "V10" }]).map((agent) => (
            <option key={agent.name} value={agent.name}>
              {agent.name}
            </option>
          ))}
        </select>
      </label>
      ) : null}
    </AgentWindowCenterToolbar>
  );

  const rightToolbar = (
    <AgentWindowRightToolbar>
      <button
        type="button"
        className={rightView === "coverage" ? "is-active" : ""}
        onClick={() => setRightView("coverage")}
        data-testid="reasoning-right-coverage"
      >
        Evidence Coverage
      </button>
      <button
        type="button"
        className={rightView === "costs" ? "is-active" : ""}
        onClick={() => setRightView("costs")}
        data-testid="reasoning-right-costs"
      >
        Run Costs
      </button>
      <button
        type="button"
        className={rightView === "context" ? "is-active" : ""}
        onClick={() => setRightView("context")}
        data-testid="reasoning-right-context"
      >
        Turn Context
      </button>
      <button
        type="button"
        className={rightView === "memory" ? "is-active" : ""}
        onClick={() => setRightView("memory")}
        data-testid="reasoning-right-memory"
      >
        Memory & Tasks
      </button>
    </AgentWindowRightToolbar>
  );

  return (
    <div
      className={`kb-builder diagnosis-reasoning${drag ? " is-dragging" : ""}`}
      data-testid="diagnosis-reasoning-window"
    >
      <header className="kb-builder-header">
        <h2 id="diagnosis-reasoning-title" data-testid="diagnosis-reasoning-title">
          {evaluationMode ? "Evaluation reasoning report" : "Diagnosis Reasoning"}
        </h2>
        {evaluationMode ? (
          <span
            className={`kb-builder-origin-badge${run?.origin && run.origin !== "evaluation" ? " is-warning" : ""}`}
            data-testid="evaluation-origin-badge"
          >
            {run?.origin && run.origin !== "evaluation"
              ? `Not an evaluation run (${run.origin})`
              : "Evaluation run · read-only"}
          </span>
        ) : null}
        <div className="kb-builder-header-actions">
          {running ? <span>{status}{historyPath ? ` · ${historyPath}` : ""}</span> : null}
          <OpenInInspectorLink runId={run?.inspector_run_id ?? null} />
          <button
            type="button"
            data-testid={evaluationMode ? "back-to-evaluation" : "diagnosis-reasoning-close"}
            onClick={onClose}
          >
            {evaluationMode ? "Back to Evaluation" : "Close"}
          </button>
        </div>
      </header>
      <AgentWindowShell
        drag={drag}
        bodyRef={bodyRef}
        layout={layout}
        showSidePanes
        leftSplitTestId="reasoning-left-split"
        rightSplitTestId="reasoning-right-split"
        leftSplitLabel="Resize reasoning case pane"
        rightSplitLabel="Resize reasoning right pane"
        beginDrag={beginDrag}
        applyDrag={applyDrag}
        endDrag={endDrag}
        left={
          evaluationMode && evaluationSource ? (
            <DatasetMetadataPane
              metadata={evaluationSource.metadata}
              dataset={evaluationSource.dataset}
              recordId={evaluationSource.recordId}
              contextText={evaluationSource.contextText}
            />
          ) : (
            <ReasoningCasePanel
              runPath={historyPath}
              graphPath={graphPath}
              signalId={signalId}
              windowStartSample={windowStartSample}
              windowEndSample={windowEndSample}
            />
          )
        }
        centerToolbar={centerToolbar}
        center={
          evaluationMode && !historyPath ? (
            <p className="kb-builder-progress-note" data-testid="evaluation-no-report">
              No reasoning report was stored for this test (rules-only run, or the run folder is gone)
            </p>
          ) : centerView === "report" ? (
            <>
            {isOutOfDate(displayLog) ? (
              <p className="source-viewer-state" data-testid="reasoning-window-out-of-date">
                Out of date: {displayLog?.corrections_unavailable_reason || "the values changed after this report."}
              </p>
            ) : null}
            <ReasoningReportPanel
              ref={reportRef}
              path={historyPath}
              live={v5Running}
              legacyMarkdown={legacyReportMarkdown(displayLog)}
              incomplete={legacyCostStopped}
              stopReason={legacyCostStopped ? "cost limit" : ""}
            />
            </>
          ) : centerView === "agent" ? (
            <div className="kb-builder-docs-pane">
              <AgentDocsTree
                agent={agentForDocs}
                userPrompt={operatorGoal}
                onUserPromptChange={setOperatorGoal}
              />
            </div>
          ) : centerView === "decisions" ? (
            <ReasoningDecisionChangesPanel changes={decisionChanges} />
          ) : (
            <>
              <div className="kb-builder-run-control">
                {!readOnly ? (
                <ContextTokensField
                  value={contextTokens}
                  modelContextLength={modelContextLength}
                  onChange={onContextTokensChange}
                  title="Maximum context for Diagnosis Reasoning. The last step is the model's full window. A change applies on the next turn. Independent of the knowledge-base builder slider."
                  testId="reasoning-context-limit"
                  labelTestId="reasoning-context-eighths"
                />
                ) : null}
                {!evaluationMode ? (
                <div className="signal-open-actions">
                  <label className="home-llm-field">
                    Cost limit ($)
                    <input
                      data-testid="reasoning-cost-limit"
                      inputMode="decimal"
                      value={runCost}
                      disabled={Boolean(liveSessionId)}
                      onChange={(event) => setRunCost(event.target.value)}
                    />
                  </label>
                  <button
                    type="button"
                    className="kb-run-btn is-start"
                    data-testid="run-reasoning"
                    onClick={() => void onStart()}
                    disabled={running}
                  >
                    {running ? "Running…" : "Start"}
                  </button>
                  {historyPath && v5Running ? (
                    <>
                      <button
                        type="button"
                        className="kb-run-btn is-checkpoint"
                        data-testid="reasoning-stop-end-of-turn"
                        onClick={() => void onStop("end_of_turn")}
                      >
                        Stop End of Turn
                      </button>
                      <button
                        type="button"
                        className="kb-run-btn is-immediate"
                        data-testid="reasoning-stop-immediate"
                        onClick={() => void onStop("immediate")}
                      >
                        Stop Immediately
                      </button>
                    </>
                  ) : null}
                </div>
                ) : null}
                {!evaluationMode && showTimer ? (
                  <RunTimer
                    elapsedS={displayCostRun?.runtime?.elapsed_s ?? 0}
                    running={v5Running && (displayCostRun?.runtime?.running ?? true)}
                    testId="reasoning-run-timer"
                  />
                ) : null}
              </div>
                <p className="signal-meta-hz" data-testid="diagnosis-reasoning-status">
                Status: {displayStatus}
                {liveSessionId ? " — Live runs use the session's runner and default agent." : ""}
                {error ? ` — ${error}` : ""}
                {stopError ? " — Stop request failed" : ""}
              </p>
              {running || hasHistory ? (
                <div className="kb-builder-progress-row">
                  <p className="kb-builder-progress-note">
                    {running ? "Run in progress" : "History"}
                    {diagnosisFilter ? ` · filtered to ${diagnosisFilter}` : ""}
                  </p>
                  {hasHistory ? (
                    <div className="builder-history-tools">
                      <ToolHistoryFilter
                        names={toolNames}
                        value={toolFilter}
                        onChange={setToolFilter}
                        testId="reasoning-history-tool-filter"
                      />
                      <FoldAllButtons
                        onFoldAll={() => requestHistoryFold("closed")}
                        onUnfoldAll={() => requestHistoryFold("open")}
                        foldTestId="reasoning-history-fold-all"
                        unfoldTestId="reasoning-history-unfold-all"
                      />
                    </div>
                  ) : null}
                </div>
              ) : (
                <p className="kb-builder-progress-note" data-testid="reasoning-progress-idle">
                  {evaluationMode
                    ? "This stored run has no progress yet"
                    : "Start a run to see its progress here"}
                </p>
              )}
              {reasoningWorkersPanelVisible(workerIndex) ? (
                <ReasoningWorkersPanel
                  index={workerIndex}
                  highlightWorkerId={highlightWorkerId}
                  panelRef={workersPanelRef}
                />
              ) : null}
              <div className="kb-builder-history" data-testid="diagnosis-reasoning-events">
                {useV5Run && historyPath ? (
                  <BuilderHistory
                    path={historyPath}
                    outline={historyOutline}
                    live={v5Running}
                    follow={v5Running}
                    costPoints={displayCostRun?.cost.points}
                    contextTokens={contextTokens}
                    selectedTurn={selectedTurn}
                    foldRequest={historyFold}
                    toolFilter={toolFilter}
                    diagnosisFilter={diagnosisFilter}
                    onSelectTurn={setSelectedTurn}
                    historyFetcher={fetchReasoningHistory}
                    workerIndex={workerIndex}
                    onJumpToWorker={onJumpToWorker}
                    emptyLabel="Start a run to see thoughts and tool calls here."
                    testId="reasoning-event-list"
                  />
                ) : (
                  <AgentHistory
                    items={historyFromReasoningEvents(events.length ? events : log?.events)}
                    emptyLabel="Start a run to see thoughts and tool calls here."
                  />
                )}
              </div>
            </>
          )
        }
        rightToolbar={rightToolbar}
        right={
          rightView === "coverage" ? (
            <ReasoningEvidenceCoveragePanel
              path={historyPath}
              live={v5Running}
              selectedDiagnosis={diagnosisFilter}
              onDiagnosisSelect={onDiagnosisSelect}
            />
          ) : rightView === "costs" ? (
            <RunCostPanel run={displayCostRun} />
          ) : rightView === "context" ? (
            <TurnContextPanel
              path={historyPath}
              selection={selectedTurn}
              outline={historyOutline}
              live={v5Running}
              contextTokens={contextTokens}
              fetcher={fetchReasoningTurnContext}
            />
          ) : (
            <ReasoningMemoryTasksPanel path={historyPath} live={v5Running} fetcher={fetchReasoningMemory} />
          )
        }
      />
      {confirmReplace && !evaluationMode ? (
        <div
          className="extractor-modal"
          role="presentation"
          data-testid="reasoning-replace-confirm"
          onClick={() => setConfirmReplace(false)}
        >
          <div
            className="extractor-modal-card"
            role="dialog"
            aria-labelledby="reasoning-replace-title"
            onClick={(event) => event.stopPropagation()}
          >
            <h3 id="reasoning-replace-title">Replace cached reasoning?</h3>
            <p>Starting a new run deletes the previously saved Diagnosis Reasoning history for this signal and graph.</p>
            <div className="extractor-modal-actions">
              <button type="button" onClick={() => setConfirmReplace(false)}>
                Cancel
              </button>
              <button type="button" className="run-btn is-stop" onClick={() => void onStart()}>
                Delete and start
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
