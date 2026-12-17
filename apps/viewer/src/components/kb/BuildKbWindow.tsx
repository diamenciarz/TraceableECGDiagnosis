import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import {
  fetchBuilderAgents,
  fetchBuilderGraphStats,
  fetchBuilderRun,
  fetchBuilderRuns,
  continueBuilderRun,
  forkBuilderRun,
  startBuilderRun,
  stopBuilderRun,
  type BuilderAgent,
  type BuilderGraphStats,
  type BuilderRunStatus,
  type BuilderRunSummary,
} from "../../services/api";
import { FoldAllButtons } from "../FoldAllButtons";
import { GraphBrowserDialog } from "../GraphBrowserDialog";
import {
  DEFAULT_BUILDER_SOURCE_NOTES_RATIO,
  type BuilderSourceNotes,
} from "../../utils/uiPreferences";
import { ContextTokensField, useLlmUseCaseContextLength } from "../ContextTokensField";
import { BuilderHistory, ToolHistoryFilter, toolNamesFromOutline, type FoldRequest, type SelectedTurn } from "../AgentHistory";
import { SourceCoveragePanel, type VisitFile } from "./VisitHeatmap";
import { RunCostPanel } from "./RunCostPanel";
import { RunMemoryPanel } from "./RunMemoryPanel";
import { SubagentsPanel } from "./SubagentsPanel";
import { TurnContextPanel } from "./TurnContextPanel";
import { AgentDocsTree } from "./AgentDocsTree";
import { SourceSelectionPanel, type BuilderSourceSelectionState } from "./SourceSelectionPanel";
import { BuilderSourceViewer } from "./BuilderSourceViewer";
import { SectionLinkContext } from "../../context/SectionLinkContext";
import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { MAXIMIZED_WINDOW_SPLIT_GAP_PX } from "../../utils/windowGeometry";
import {
  AgentWindowCenterToolbar,
  AgentWindowRightToolbar,
  AgentWindowShell,
  useAgentWindowPaneDrag,
} from "./AgentWindowShell";
import { RunTimer, isEndedRunStatus } from "./agentRunDisplay";
import { OpenInInspectorLink } from "../inspector/OpenInInspectorLink";

/** LLM use case whose context window the Max context slider steps through. */
const KB_MODEL_USE_CASE = "kb_building";

type Mode = "sources" | "build";
type CenterView = "description" | "progress";
type RightView = "coverage" | "costs" | "subagents" | "context" | "memory";
type BuildKbWindowProps = {
  open: boolean;
  liveRunId: string;
  leftRatio: number;
  rightRatio: number;
  sourceListRatio: number;
  notesRatio?: number;
  selectedSource: string;
  selectedVersions: Record<string, string>;
  enabledSources: string[] | undefined;
  userPrompt?: string;
  /** Stored token cap. Null is the model's full window. */
  contextTokens?: number | null;
  sourceNotes?: BuilderSourceNotes;
  onLiveRunIdChange: (id: string) => void;
  onLayoutChange: (next: { left: number; right: number }) => void;
  onLayoutCommit?: (next: { left: number; right: number }) => void;
  onSourceListRatioChange: (ratio: number) => void;
  onSourceListRatioCommit?: (ratio: number) => void;
  onNotesRatioChange?: (ratio: number) => void;
  onNotesRatioCommit?: (ratio: number) => void;
  onSourceSelectionChange: (next: BuilderSourceSelectionState) => void;
  onUserPromptChange?: (value: string) => void;
  onContextTokensChange?: (value: number | null) => void;
  onSourceNotesChange?: (notes: BuilderSourceNotes) => void;
  onGraphsReload?: () => void;
  onOpenCompare?: () => void;
  onClose: () => void;
};

function runRootId(graphPath: string): string {
  const path = String(graphPath || "").replace(/\\/g, "/");
  if (!path || path === "empty" || path === "new") {
    return "";
  }
  const parts = path.split("/");
  if (parts.length === 2 && parts[1] === "Graph.graphml") {
    return parts[0];
  }
  return "";
}

function isPreparedStatus(status: string | undefined): boolean {
  return status === "forked" || status === "continuing" || status === "ready";
}

export function BuildKbWindow({
  open,
  liveRunId,
  leftRatio,
  rightRatio,
  sourceListRatio,
  notesRatio = DEFAULT_BUILDER_SOURCE_NOTES_RATIO,
  selectedSource,
  selectedVersions,
  enabledSources,
  userPrompt = "",
  contextTokens = null,
  sourceNotes = {},
  onLiveRunIdChange,
  onLayoutChange,
  onLayoutCommit,
  onSourceListRatioChange,
  onSourceListRatioCommit,
  onNotesRatioChange,
  onNotesRatioCommit,
  onSourceSelectionChange,
  onUserPromptChange,
  onContextTokensChange,
  onSourceNotesChange,
  onGraphsReload,
  onOpenCompare,
  onClose,
}: BuildKbWindowProps) {
  useEscapeToClose(open, onClose);
  const modelContextLength = useLlmUseCaseContextLength(KB_MODEL_USE_CASE, open);
  const [mode, setMode] = useState<Mode>("build");
  const [centerView, setCenterView] = useState<CenterView>("progress");
  const [agents, setAgents] = useState<BuilderAgent[]>([]);
  const [, setDescription] = useState("");
  const [selectedAgent, setSelectedAgent] = useState("V5");
  const [runs, setRuns] = useState<BuilderRunSummary[]>([]);
  const [loadedGraph, setLoadedGraph] = useState("empty");
  const [loadGraphOpen, setLoadGraphOpen] = useState(false);
  const [graphStats, setGraphStats] = useState<BuilderGraphStats | null>(null);
  const [confirmImmediate, setConfirmImmediate] = useState(false);
  useEscapeToClose(open && confirmImmediate, () => setConfirmImmediate(false));
  const [halt, setHalt] = useState<"none" | "checkpoint" | "immediate">("none");
  const [stopError, setStopError] = useState(false);
  const [run, setRun] = useState<BuilderRunStatus | null>(null);
  const [starting, setStarting] = useState(false);
  const [forking, setForking] = useState(false);
  const [rightView, setRightView] = useState<RightView>("coverage");
  const [selectedTurn, setSelectedTurn] = useState<SelectedTurn | null>(null);
  const [historyFold, setHistoryFold] = useState<FoldRequest | null>(null);
  const [toolFilter, setToolFilter] = useState("");
  const historyFoldToken = useRef(0);
  const [sourceViewerOpen, setSourceViewerOpen] = useState(false);
  const [sourceViewerSectionId, setSourceViewerSectionId] = useState<string | null>(null);
  const [sourceViewerFocusToken, setSourceViewerFocusToken] = useState(0);
  const [sourceViewerInsets, setSourceViewerInsets] = useState({ top: 48, right: 0 });
  const headerRef = useRef<HTMLElement | null>(null);
  const rightPaneRef = useRef<HTMLElement | null>(null);
  const showSidePanes = mode === "build" && centerView === "progress";
  const { drag, bodyRef, beginDrag, applyDrag, endDrag } = useAgentWindowPaneDrag({
    layout: { left: leftRatio, right: rightRatio },
    showSidePanes,
    onLayoutChange,
    onLayoutCommit,
  });

  const reloadCatalog = useCallback(async () => {
    const payload = await fetchBuilderAgents();
    setDescription(payload.description);
    setAgents(payload.agents);
    if (!payload.agents.some((item) => item.name === selectedAgent) && payload.agents[0]) {
      setSelectedAgent(payload.agents[0].name);
    }
    const listed = await fetchBuilderRuns();
    setRuns(listed);
  }, [selectedAgent]);

  useEffect(() => {
    if (!open) {
      return;
    }
    void reloadCatalog();
  }, [open, reloadCatalog]);

  const runPollInFlight = useRef(false);
  useEffect(() => {
    if (!liveRunId) {
      return;
    }
    let cancelled = false;
    const tick = () => {
      if (runPollInFlight.current) {
        return;
      }
      runPollInFlight.current = true;
      void fetchBuilderRun(liveRunId)
        .then((payload) => {
          if (!cancelled) {
            setRun(payload);
          }
        })
        .catch(() => undefined)
        .finally(() => {
          runPollInFlight.current = false;
        });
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
  }, [liveRunId, run?.status]);

  const ended = isEndedRunStatus(run?.status);
  const running = !ended && (run?.status === "running" || run?.status === "stopping" || halt !== "none");
  const live = !ended && (starting || running || (Boolean(liveRunId) && run == null));
  const liveGraphPath = liveRunId ? `${liveRunId}/Graph.graphml` : "";
  const followSessionGraph = Boolean(liveGraphPath) && (
    live || loadedGraph === liveGraphPath || loadedGraph === ""
  );
  const historyOutline = followSessionGraph ? run?.history : graphStats?.history;
  const historyPath = followSessionGraph ? liveGraphPath : loadedGraph;
  const historyTurns = (historyOutline?.checkpoints ?? []).reduce(
    (total, row) => total + row.turn_count,
    0,
  );
  const hasHistory = (historyOutline?.checkpoints.length ?? 0) > 0;
  const toolNames = useMemo(
    () => toolNamesFromOutline(historyOutline),
    [historyOutline],
  );
  useEffect(() => {
    setToolFilter("");
  }, [historyPath]);
  const displayCostRun = followSessionGraph && run
    ? run
    : (graphStats?.cost
      ? {
          id: loadedGraph,
          status: "loaded",
          progress: graphStats.progress ?? {},
          history: graphStats.history,
          cost: graphStats.cost,
          documents: [],
        } as BuilderRunStatus
      : null);
  const visitFiles: VisitFile[] = followSessionGraph
    ? (run?.section_visits ?? [])
    : (graphStats?.section_visits ?? []);
  const subagents = followSessionGraph ? run?.subagents : graphStats?.subagents;
  const sectionLedger = followSessionGraph ? run?.section_ledger : graphStats?.section_ledger;
  const runtime = followSessionGraph ? run?.runtime : graphStats?.runtime;
  const showTimer = live || (runtime?.elapsed_s ?? 0) > 0 || Boolean(runtime?.running);

  const openSourceSection = useCallback((sectionId: string) => {
    const id = String(sectionId || "").trim();
    if (id) {
      setSourceViewerSectionId(id);
      setSourceViewerFocusToken((current) => current + 1);
    }
    setSourceViewerOpen(true);
  }, []);

  useLayoutEffect(() => {
    if (!open) {
      return;
    }
    function measure() {
      const header = headerRef.current;
      const right = rightPaneRef.current;
      const top = header ? Math.round(header.getBoundingClientRect().bottom) : 48;
      const rightBox = right?.getBoundingClientRect();
      const rightInset = rightBox && rightBox.width > 0
        ? Math.max(0, Math.round(window.innerWidth - rightBox.left + MAXIMIZED_WINDOW_SPLIT_GAP_PX))
        : 0;
      setSourceViewerInsets((current) => (
        current.top === top && current.right === rightInset ? current : { top, right: rightInset }
      ));
    }
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [open, leftRatio, rightRatio, centerView, mode, sourceViewerOpen]);

  function requestHistoryFold(mode: FoldRequest["mode"]) {
    historyFoldToken.current += 1;
    setHistoryFold({ mode, token: historyFoldToken.current });
  }

  const onGraphsReloadRef = useRef(onGraphsReload);
  onGraphsReloadRef.current = onGraphsReload;

  const endedRunId = run && ended ? run.id : "";
  useEffect(() => {
    if (!endedRunId) {
      return;
    }
    setHalt("none");
    setLoadedGraph(`${endedRunId}/Graph.graphml`);
    onLiveRunIdChange("");
    void fetchBuilderRuns().then(setRuns).catch(() => undefined);
    onGraphsReloadRef.current?.();
  }, [endedRunId, onLiveRunIdChange]);

  useEffect(() => {
    setSelectedTurn(null);
  }, [historyPath]);

  useEffect(() => {
    if (live) {
      setLoadGraphOpen(false);
    }
  }, [live]);

  const checkpointCount = (historyOutline?.checkpoints ?? []).filter(
    (row) => row.name !== "Current",
  ).length;
  const lastCheckpoint = graphStats?.last_checkpoint || "";
  useEffect(() => {
    if (!running) {
      return;
    }
    if (checkpointCount <= 0 && !lastCheckpoint) {
      return;
    }
    void fetchBuilderRuns().then(setRuns).catch(() => undefined);
    onGraphsReloadRef.current?.();
  }, [checkpointCount, lastCheckpoint, running]);

  const statsPath = followSessionGraph ? liveGraphPath : loadedGraph;
  const pollStats = open && (live || running || starting);
  useEffect(() => {
    if (live && liveGraphPath) {
      setLoadedGraph(liveGraphPath);
    }
  }, [live, liveGraphPath]);
  useEffect(() => {
    if (!open) {
      return;
    }
    if (!statsPath) {
      setGraphStats(null);
      return;
    }
    let cancelled = false;
    let statsInFlight = false;
    const load = () => {
      if (statsInFlight) {
        return;
      }
      statsInFlight = true;
      void fetchBuilderGraphStats(statsPath)
        .then((payload) => {
          if (!cancelled) {
            setGraphStats(payload);
          }
        })
        .catch(() => {
          if (!cancelled && !pollStats) {
            setGraphStats(null);
          }
        })
        .finally(() => {
          statsInFlight = false;
        });
    };
    load();
    if (!pollStats) {
      return () => {
        cancelled = true;
      };
    }
    const timer = window.setInterval(load, 800);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, statsPath, pollStats]);

  const runControl = !running && !starting
    ? "start"
    : halt === "none"
      ? "checkpoint"
      : "immediate";

  const selectedMeta = agents.find((item) => item.name === selectedAgent);
  const graphChoices = useMemo(() => runs.flatMap((item) => item.graphs), [runs]);

  const runSources = enabledSources === undefined
    ? undefined
    : enabledSources
      .map((name) => ({ name, version: selectedVersions[name] || "" }))
      .filter((item) => item.name && item.version);
  const hasSources = runSources === undefined || runSources.length > 0;
  const loadedRunId = runRootId(loadedGraph);
  const loadedRun = runs.find((item) => item.id === loadedRunId);
  const emptyGraph = loadedGraph === "empty" || loadedGraph === "new" || loadedGraph === "";
  const canStartOnLoaded = emptyGraph || isPreparedStatus(loadedRun?.status);
  const canContinue = Boolean(loadedRun?.resumable) && !live && !starting && !forking;
  const canFork = !emptyGraph && Boolean(loadedGraph) && !live && !starting && !forking;
  const trimmedSourceNotes: BuilderSourceNotes = {};
  for (const [name, versions] of Object.entries(sourceNotes)) {
    const kept: Record<string, string> = {};
    for (const [version, note] of Object.entries(versions)) {
      if (note.trim()) {
        kept[version] = note;
      }
    }
    if (Object.keys(kept).length > 0) {
      trimmedSourceNotes[name] = kept;
    }
  }

  function startPayload() {
    return {
      agent: selectedAgent,
      sources: runSources,
      ...(userPrompt.trim() ? { user_prompt: userPrompt.trim() } : {}),
      ...(Object.keys(trimmedSourceNotes).length > 0 ? { source_notes: trimmedSourceNotes } : {}),
    };
  }

  async function onStart() {
    if (!loadedGraph || !hasSources || !canStartOnLoaded) {
      return;
    }
    setStarting(true);
    try {
      const started = await startBuilderRun({
        ...startPayload(),
        graph_path: loadedGraph,
      });
      onLiveRunIdChange(started.id);
      setHalt("none");
      setMode("build");
      setCenterView("progress");
    } catch {
      // The start request failed. The button stays available for another try.
    } finally {
      setStarting(false);
    }
  }

  async function onContinue() {
    if (!canContinue || !loadedRunId) {
      return;
    }
    setStarting(true);
    try {
      const started = await continueBuilderRun(loadedRunId, startPayload());
      onLiveRunIdChange(started.id);
      setHalt("none");
      setMode("build");
      setCenterView("progress");
    } catch {
      // Continue failed. The button stays available for another try.
    } finally {
      setStarting(false);
    }
  }

  async function onFork() {
    if (!canFork || !loadedGraph) {
      return;
    }
    setForking(true);
    try {
      const forked = await forkBuilderRun({
        ...startPayload(),
        graph_path: loadedGraph,
      });
      setLoadedGraph(`${forked.id}/Graph.graphml`);
      const listed = await fetchBuilderRuns();
      setRuns(listed);
      onGraphsReloadRef.current?.();
    } catch {
      // Fork failed. The button stays available for another try.
    } finally {
      setForking(false);
    }
  }

  async function onStopAtCheckpoint() {
    if (!liveRunId) {
      return;
    }
    setStopError(false);
    try {
      await stopBuilderRun(liveRunId, "checkpoint");
      setHalt("checkpoint");
    } catch {
      setStopError(true);
    }
  }

  async function onStopImmediate() {
    if (!liveRunId) {
      return;
    }
    setConfirmImmediate(false);
    setStopError(false);
    try {
      await stopBuilderRun(liveRunId, "immediate");
      setHalt("immediate");
    } catch {
      setStopError(true);
    }
  }

  if (!open) {
    return null;
  }

  const layout = { left: leftRatio, right: rightRatio };
  const centerToolbar = (
    <AgentWindowCenterToolbar>
      <button
        type="button"
        className={centerView === "description" ? "is-active" : ""}
        onClick={() => setCenterView("description")}
        data-testid="builder-center-description"
      >
        Agent Instructions
      </button>
      <button
        type="button"
        className={centerView === "progress" ? "is-active" : ""}
        onClick={() => setCenterView("progress")}
        data-testid="builder-center-progress"
      >
        Run Progress
      </button>
      <label className="kb-builder-field is-inline">
        Agent Version
        <select
          value={selectedAgent}
          onChange={(event) => setSelectedAgent(event.target.value)}
          data-testid="builder-agent-list"
          disabled={running || starting}
        >
          {agents.map((agent) => (
            <option key={agent.name} value={agent.name}>{agent.name}</option>
          ))}
        </select>
      </label>
      <button
        type="button"
        data-testid="builder-source-viewer-button"
        onClick={() => {
          setSourceViewerOpen(true);
        }}
        title="Open a movable source viewer for the selected section"
      >
        Source Viewer
      </button>
    </AgentWindowCenterToolbar>
  );
  const rightToolbar = (
    <AgentWindowRightToolbar>
      <button
        type="button"
        className={rightView === "coverage" ? "is-active" : ""}
        onClick={() => setRightView("coverage")}
        data-testid="builder-right-coverage"
      >
        Source Coverage
      </button>
      <button
        type="button"
        className={rightView === "costs" ? "is-active" : ""}
        onClick={() => setRightView("costs")}
        data-testid="builder-right-costs"
      >
        Run Costs
      </button>
      <button
        type="button"
        className={rightView === "subagents" ? "is-active" : ""}
        onClick={() => setRightView("subagents")}
        data-testid="builder-right-subagents"
      >
        Subagents
      </button>
      <button
        type="button"
        className={rightView === "context" ? "is-active" : ""}
        onClick={() => setRightView("context")}
        data-testid="builder-right-context"
      >
        Turn Context
      </button>
      <button
        type="button"
        className={rightView === "memory" ? "is-active" : ""}
        onClick={() => setRightView("memory")}
        data-testid="builder-right-memory"
      >
        Memory & Rules
      </button>
    </AgentWindowRightToolbar>
  );
  return (
    <SectionLinkContext.Provider value={openSourceSection}>
    <div className={`kb-builder${drag ? " is-dragging" : ""}`} data-testid="kb-builder">
      <header className="kb-builder-header" ref={headerRef}>
        <h2>Build Knowledge Base</h2>
        <div className="kb-builder-header-tabs">
          <button
            type="button"
            className={mode === "sources" ? "is-active" : ""}
            onClick={() => setMode("sources")}
            data-testid="builder-sources-tab"
          >
            Select Sources
          </button>
          <button
            type="button"
            className={mode === "build" ? "is-active" : ""}
            onClick={() => setMode("build")}
            data-testid="builder-build-tab"
          >
            Build Knowledge Base
          </button>
          <button
            type="button"
            data-testid="builder-compare-tab"
            onClick={() => onOpenCompare?.()}
          >
            Compare Knowledge Bases
          </button>
        </div>
        <div className="kb-builder-header-actions">
          {running ? <span>{run?.status} · {liveRunId}</span> : null}
          <OpenInInspectorLink runId={run?.inspector_run_id ?? null} />
          <button type="button" onClick={onClose}>Close</button>
        </div>
      </header>
      {mode === "sources" ? (
        <div className="kb-builder-body" style={{ gridTemplateColumns: "1fr" }}>
          <SourceSelectionPanel
            selected={selectedSource}
            versions={selectedVersions}
            enabled={enabledSources}
            listRatio={sourceListRatio}
            notesRatio={notesRatio}
            sourceNotes={sourceNotes}
            onListRatioChange={onSourceListRatioChange}
            onListRatioCommit={onSourceListRatioCommit}
            onNotesRatioChange={onNotesRatioChange}
            onNotesRatioCommit={onNotesRatioCommit}
            onSelectionChange={onSourceSelectionChange}
            onSourceNotesChange={onSourceNotesChange}
          />
        </div>
      ) : (
        <AgentWindowShell
          drag={drag}
          bodyRef={bodyRef}
          layout={layout}
          showSidePanes={showSidePanes}
          beginDrag={beginDrag}
          applyDrag={applyDrag}
          endDrag={endDrag}
          rightPaneRef={rightPaneRef}
          left={
            <>
              <button
                type="button"
                data-testid="builder-load-graph"
                disabled={live}
                onClick={() => {
                  if (live) {
                    return;
                  }
                  setLoadGraphOpen(true);
                }}
              >
                Load graph
              </button>
              <button
                type="button"
                data-testid="builder-continue"
                disabled={!canContinue}
                title={
                  live
                    ? "A run is already in progress."
                    : !loadedRunId
                      ? "Load an unfinished run to continue its conversation."
                      : loadedRun?.resumable
                        ? "Resume this run in the same folder from the last saved turn."
                        : "Only a stopped run with a saved conversation can be continued. Fork it to start a new conversation."
                }
                onClick={() => void onContinue()}
              >
                Continue
              </button>
              <button
                type="button"
                data-testid="builder-fork"
                disabled={!canFork}
                title={
                  live
                    ? "A run is already in progress."
                    : emptyGraph
                      ? "Load a saved run or checkpoint to fork it into a new folder."
                      : "Copy this graph into a new folder. Start Run after that to begin a new conversation."
                }
                onClick={() => void onFork()}
              >
                {forking ? "Forking…" : "Fork"}
              </button>
              <p className="kb-builder-progress-note" data-testid="builder-loaded-graph">
                {statsPath === "empty"
                  ? "Empty graph (builtin ECG features)"
                  : statsPath || "No graph loaded"}
              </p>
              <GraphStatsPanel stats={graphStats} loaded={statsPath} />
            </>
          }
          centerToolbar={centerToolbar}
          center={
            centerView === "description" ? (
              <div className="kb-builder-docs-pane">
                <AgentDocsTree
                  agent={selectedMeta}
                  userPrompt={userPrompt}
                  onUserPromptChange={onUserPromptChange}
                />
              </div>
            ) : (
              <>
                <div className="kb-builder-run-control">
                  <ContextTokensField
                    value={contextTokens}
                    modelContextLength={modelContextLength}
                    onChange={onContextTokensChange}
                    title="Maximum context for the knowledge-base builder. The last step is the model's full window. A change applies on the next turn."
                    testId="builder-context-limit"
                    labelTestId="builder-context-eighths"
                  />
                  {runControl === "start" ? (
                    <span
                      className="kb-run-btn-wrap"
                      title={
                        !loadedGraph
                          ? "Load a graph first. Click Load graph in the left pane, then choose Empty graph or a saved run."
                          : !hasSources
                            ? "Enable at least one source in Select Sources."
                            : !canStartOnLoaded
                              ? "Fork this graph first, or Continue if it is an unfinished run."
                              : starting
                                ? "The run is starting."
                                : undefined
                      }
                    >
                      <button
                        type="button"
                        className="kb-run-btn is-start"
                        data-testid="builder-start"
                        disabled={starting || forking || !loadedGraph || !hasSources || !canStartOnLoaded}
                        onClick={() => void onStart()}
                      >
                        Start Run
                      </button>
                    </span>
                  ) : (
                    <div className="kb-builder-stop-group">
                      {runControl === "checkpoint" ? (
                        <button
                          type="button"
                          className="kb-run-btn is-checkpoint"
                          data-testid="builder-stop-checkpoint"
                          onClick={() => void onStopAtCheckpoint()}
                        >
                          Stop at Checkpoint
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="kb-run-btn is-immediate"
                          data-testid="builder-stop-immediate"
                          onClick={() => setConfirmImmediate(true)}
                        >
                          Stop Immediately
                        </button>
                      )}
                      {stopError ? (
                        <p className="kb-builder-stop-error" data-testid="builder-stop-error">
                          Stop request failed, try again
                        </p>
                      ) : null}
                    </div>
                  )}
                  {showTimer ? (
                    <RunTimer
                      elapsedS={runtime?.elapsed_s ?? 0}
                      running={live && (runtime?.running ?? true)}
                      testId="builder-run-timer"
                    />
                  ) : null}
                </div>
                {live || hasHistory ? (
                  <div className="kb-builder-progress-row">
                    <p className="kb-builder-progress-note">
                      {live ? "Run in progress" : `${historyTurns} turns`}
                    </p>
                    {hasHistory ? (
                      <div className="builder-history-tools">
                        <ToolHistoryFilter
                          names={toolNames}
                          value={toolFilter}
                          onChange={setToolFilter}
                          testId="builder-history-tool-filter"
                        />
                        <FoldAllButtons
                          onFoldAll={() => requestHistoryFold("closed")}
                          onUnfoldAll={() => requestHistoryFold("open")}
                          foldTestId="builder-history-fold-all"
                          unfoldTestId="builder-history-unfold-all"
                        />
                      </div>
                    ) : null}
                  </div>
                ) : (
                  <p className="kb-builder-progress-note" data-testid="kb-progress-idle">
                    Start a run to see its progress here
                  </p>
                )}
                <div
                  className="kb-builder-history"
                  data-testid="builder-history"
                >
                  <BuilderHistory
                    path={historyPath}
                    outline={historyOutline}
                    live={live}
                    follow={live}
                    costPoints={displayCostRun?.cost.points}
                    contextTokens={contextTokens}
                    selectedTurn={selectedTurn}
                    foldRequest={historyFold}
                    toolFilter={toolFilter}
                    onSelectTurn={setSelectedTurn}
                    emptyLabel="Start a run to see thoughts and tool calls here."
                    testId="builder-event-list"
                  />
                </div>
              </>
            )
          }
          rightToolbar={rightToolbar}
          right={
            rightView === "coverage" ? (
              <SourceCoveragePanel files={visitFiles} subagents={subagents} sectionLedger={sectionLedger} />
            ) : rightView === "costs" ? (
              <RunCostPanel run={displayCostRun} />
            ) : rightView === "subagents" ? (
              <SubagentsPanel
                subagents={subagents}
                costPoints={displayCostRun?.cost.points}
                costKnown={Boolean(displayCostRun?.cost.cost_known)}
              />
            ) : rightView === "context" ? (
              <TurnContextPanel
                path={historyPath}
                selection={selectedTurn}
                outline={historyOutline}
                live={live}
                contextTokens={contextTokens}
              />
            ) : (
              <RunMemoryPanel path={historyPath} live={live} />
            )
          }
        />
      )}
      {runs.some((item) => (item.open_flags ?? 0) > 0) ? (
        <ul data-testid="builder-run-list">
          {runs
            .filter((item) => (item.open_flags ?? 0) > 0)
            .map((item) => (
              <li key={item.id} data-testid={`builder-run-row-${item.id}`}>
                {item.id}{" "}
                <span data-testid={`builder-open-flags-${item.id}`}>open flags: {item.open_flags}</span>
              </li>
            ))}
        </ul>
      ) : null}
      <GraphBrowserDialog
        open={loadGraphOpen && !live}
        graphs={graphChoices}
        selectedGraphPath={loadedGraph}
        title="Load graph"
        allowEmpty
        onSelect={setLoadedGraph}
        onClose={() => setLoadGraphOpen(false)}
      />
      {confirmImmediate ? (
        <div
          className="extractor-modal"
          role="presentation"
          data-testid="builder-stop-confirm"
          onClick={() => setConfirmImmediate(false)}
        >
          <div
            className="extractor-modal-card"
            role="dialog"
            aria-labelledby="builder-stop-title"
            onClick={(event) => event.stopPropagation()}
          >
            <h3 id="builder-stop-title">Stop immediately?</h3>
            <p>
              The current graph and conversation are saved after the current model or tool step
              finishes. Prefer Stop at Checkpoint when you can wait for a named snapshot.
            </p>
            <div className="extractor-modal-actions">
              <button type="button" onClick={() => setConfirmImmediate(false)}>Cancel</button>
              <button
                type="button"
                className="kb-run-btn is-immediate"
                data-testid="builder-stop-confirm-yes"
                onClick={() => void onStopImmediate()}
              >
                Stop Immediately
              </button>
            </div>
          </div>
        </div>
      ) : null}
      <BuilderSourceViewer
        open={sourceViewerOpen}
        runPath={historyPath}
        sectionId={sourceViewerSectionId}
        focusToken={sourceViewerFocusToken}
        topInset={sourceViewerInsets.top}
        maximizedLeftInset={0}
        maximizedRightInset={sourceViewerInsets.right}
        onClose={() => setSourceViewerOpen(false)}
      />
    </div>
    </SectionLinkContext.Provider>
  );
}

function GraphStatsPanel({ stats, loaded }: { stats: BuilderGraphStats | null; loaded: string }) {
  if (!loaded) {
    return <p className="kb-builder-progress-note">Load a graph to see its statistics.</p>;
  }
  if (!stats) {
    return <p className="kb-builder-progress-note">Loading statistics…</p>;
  }
  const types = stats.node_types || {};
  return (
    <div className="kb-builder-stats" data-testid="builder-graph-stats">
      <strong>Graph statistics</strong>
      <table className="kb-builder-table">
        <tbody>
          <tr><th>Nodes</th><td data-testid="builder-stat-nodes">{stats.node_count}</td></tr>
          <tr><th>Edges</th><td>{stats.edge_count}</td></tr>
          <tr><th>ECG builtin / derived</th><td>{stats.ecg_builtin} / {stats.ecg_derived}</td></tr>
          <tr><th>Patient</th><td>{types.Patient ?? 0}</td></tr>
          <tr><th>Diagnosis</th><td>{types.Diagnosis ?? 0}</td></tr>
          <tr><th>Rule</th><td>{types.Rule ?? 0}</td></tr>
          <tr><th>Qualifier</th><td>{types.Qualifier ?? 0}</td></tr>
          <tr><th>Diagnoses with rules</th><td>{stats.diagnoses_with_rules}</td></tr>
          <tr><th>Diagnoses without rules</th><td>{stats.diagnoses_without_rules}</td></tr>
          <tr><th>Disconnected literature</th><td>{stats.disconnected_literature_nodes}</td></tr>
          <tr><th>Triggered qualifiers missing trigger</th><td>{stats.triggered_qualifiers_missing_trigger}</td></tr>
          <tr><th>Cited documents</th><td>{stats.cited_document_count}</td></tr>
          <tr><th>Density</th><td>{stats.density}</td></tr>
          {stats.last_checkpoint ? <tr><th>Last checkpoint</th><td>{stats.last_checkpoint}</td></tr> : null}
        </tbody>
      </table>
      {stats.selected_sources?.length ? (
        <div className="kb-builder-selected-sources" data-testid="builder-selected-sources">
          <strong>Sources</strong>
          <ul>
            {stats.selected_sources.map((row) => {
              const name = row.name.trim();
              const version = (row.version || "").trim();
              const label = version ? `${name} (${version})` : name;
              return <li key={`${name}/${version}`}>{label}</li>;
            })}
          </ul>
        </div>
      ) : stats.cited_documents?.length ? (
        <p className="kb-builder-progress-note">{stats.cited_documents.join(", ")}</p>
      ) : null}
    </div>
  );
}
