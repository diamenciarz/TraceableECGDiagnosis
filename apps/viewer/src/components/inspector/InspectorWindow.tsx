import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import axios from "axios";

import {
  fetchInspectorAgentCalls,
  fetchInspectorRunTree,
  fetchInspectorRuns,
} from "../../services/api";
import { formatApiError } from "../../utils/apiError";
import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { DockHostView } from "../dock/DockHostView";
import type { DockHostOptions, DockTabState } from "../dock/dockHost";
import { CallDetailPanel } from "./CallDetailPanel";
import { InspectorCostPanel } from "./InspectorCostPanel";
import { InspectorErrorsPanel } from "./InspectorErrorsPanel";
import { builderSubagentsFromTree, inspectorWorkersFromTree } from "./inspectorModel";
import {
  INSPECTOR_PANEL_IDS,
  INSPECTOR_PANEL_TITLES,
  INSPECTOR_POLL_MS,
  type InspectorCall,
  type InspectorPanelId,
  type InspectorRunListItem,
  type InspectorRunTree,
} from "./inspectorTypes";
import { RunListPanel } from "./RunListPanel";
import { RunTreePanel } from "./RunTreePanel";
import { WorkersPanel } from "./WorkersPanel";

const CALL_PAGE_SIZE = 50;

const DOCK_OPTIONS: DockHostOptions = {
  className: "wiki-dockview inspector-dockview",
  panelRootClassName: "wiki-dock-panel-root",
  panelShellClassName: "wiki-dock-panel-shell",
  tabChipClassName: "wiki-tab-chip wiki-dock-tab-chip",
  tabLabelClassName: "wiki-tab-chip-label",
  tabCloseClassName: "wiki-tab-chip-close",
  panelComponent: "inspectorPanel",
  tabComponent: "inspectorTab",
  tabTestIdPrefix: "inspector-tab-",
  panelIdDatasetKey: "inspectorTabId",
  isClosable: () => false,
};

function initialDockState(): DockTabState {
  return {
    tabs: INSPECTOR_PANEL_IDS.map((id) => ({ id, title: INSPECTOR_PANEL_TITLES[id] })),
    activeTabId: "runs",
  };
}

function isMissingRun(err: unknown): boolean {
  return axios.isAxiosError(err) && err.response?.status === 404;
}

export function InspectorWindow({
  open,
  onClose,
  initialRunId = null,
}: {
  open: boolean;
  onClose: () => void;
  initialRunId?: string | null;
}) {
  useEscapeToClose(open, onClose);
  const [runs, setRuns] = useState<InspectorRunListItem[]>([]);
  const [tree, setTree] = useState<InspectorRunTree | null>(null);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [selectedAgentId, setSelectedAgentId] = useState("");
  const [selectedCallId, setSelectedCallId] = useState("");
  const [calls, setCalls] = useState<InspectorCall[]>([]);
  const [callsTotal, setCallsTotal] = useState(0);
  const [callsOffset, setCallsOffset] = useState(0);
  const [callsLoading, setCallsLoading] = useState(false);
  const [error, setError] = useState("");
  const [absentRunId, setAbsentRunId] = useState("");
  const [dockState, setDockState] = useState<DockTabState>(initialDockState);
  const selectedRunIdRef = useRef(selectedRunId);
  selectedRunIdRef.current = selectedRunId;
  const selectedAgentIdRef = useRef(selectedAgentId);
  selectedAgentIdRef.current = selectedAgentId;
  const callsOffsetRef = useRef(callsOffset);
  callsOffsetRef.current = callsOffset;

  const loadRuns = useCallback(async () => {
    const payload = await fetchInspectorRuns();
    setRuns(payload.runs);
    return payload.runs;
  }, []);

  const loadTree = useCallback(async (runId: string) => {
    if (!runId) {
      setTree(null);
      return null;
    }
    const next = await fetchInspectorRunTree(runId);
    setTree(next);
    return next;
  }, []);

  const loadCalls = useCallback(async (runId: string, agentId: string, offset: number) => {
    if (!runId || !agentId) {
      setCalls([]);
      setCallsTotal(0);
      return;
    }
    setCallsLoading(true);
    try {
      const page = await fetchInspectorAgentCalls(runId, agentId, offset, CALL_PAGE_SIZE);
      setCalls(page.calls);
      setCallsTotal(page.total);
      setCallsOffset(page.offset);
    } finally {
      setCallsLoading(false);
    }
  }, []);

  useLayoutEffect(() => {
    if (!open) {
      return;
    }
    const next = String(initialRunId || "");
    selectedRunIdRef.current = next;
    setSelectedRunId(next);
    setAbsentRunId("");
    setTree(null);
  }, [initialRunId, open]);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    let cancelled = false;
    async function tick() {
      try {
        const listed = await loadRuns();
        if (cancelled) {
          return;
        }
        const runId = selectedRunIdRef.current || listed[0]?.run_id || "";
        if (runId && !selectedRunIdRef.current) {
          setSelectedRunId(runId);
        }
        if (runId) {
          try {
            const nextTree = await loadTree(runId);
            if (cancelled) {
              return;
            }
            setAbsentRunId("");
            const agentId = selectedAgentIdRef.current
              || nextTree?.phases[0]?.agents[0]?.agent_id
              || "";
            if (agentId && !selectedAgentIdRef.current) {
              setSelectedAgentId(agentId);
            }
            if (agentId) {
              await loadCalls(runId, agentId, callsOffsetRef.current);
            }
          } catch (err: unknown) {
            if (cancelled) {
              return;
            }
            if (isMissingRun(err)) {
              setTree(null);
              setAbsentRunId(runId);
              setError("");
              return;
            }
            throw err;
          }
        }
        if (!cancelled) {
          setError("");
        }
      } catch (err: unknown) {
        if (!cancelled) {
          setError(formatApiError(err));
        }
      }
    }
    void tick();
    const timer = window.setInterval(() => {
      void tick();
    }, INSPECTOR_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [loadCalls, loadRuns, loadTree, open]);

  const onSelectRun = useCallback((runId: string) => {
    setSelectedRunId(runId);
    setSelectedAgentId("");
    setSelectedCallId("");
    setCalls([]);
    setCallsTotal(0);
    setCallsOffset(0);
    void loadTree(runId).then((next) => {
      setAbsentRunId("");
      const agentId = next?.phases[0]?.agents[0]?.agent_id || "";
      setSelectedAgentId(agentId);
      if (agentId) {
        void loadCalls(runId, agentId, 0);
      }
    }).catch((err: unknown) => {
      if (isMissingRun(err)) {
        setTree(null);
        setAbsentRunId(runId);
        setError("");
        return;
      }
      setError(formatApiError(err));
    });
  }, [loadCalls, loadTree]);

  const onSelectAgent = useCallback((agentId: string) => {
    setSelectedAgentId(agentId);
    setSelectedCallId("");
    setCallsOffset(0);
    if (selectedRunId) {
      void loadCalls(selectedRunId, agentId, 0);
    }
  }, [loadCalls, selectedRunId]);

  const workers = useMemo(() => inspectorWorkersFromTree(tree), [tree]);
  const builderSubagents = useMemo(() => builderSubagentsFromTree(tree), [tree]);

  const renderTabBody = useCallback((tabId: string) => {
    const panel = tabId as InspectorPanelId;
    if (panel === "runs") {
      return (
        <RunListPanel
          runs={runs}
          selectedRunId={selectedRunId}
          onSelect={onSelectRun}
        />
      );
    }
    if (panel === "tree") {
      return (
        <RunTreePanel
          tree={tree}
          selectedAgentId={selectedAgentId}
          onSelectAgent={onSelectAgent}
        />
      );
    }
    if (panel === "call") {
      return (
        <CallDetailPanel
          runId={selectedRunId}
          agentId={selectedAgentId}
          calls={calls}
          total={callsTotal}
          offset={callsOffset}
          limit={CALL_PAGE_SIZE}
          selectedCallId={selectedCallId}
          loading={callsLoading}
          onSelectCall={setSelectedCallId}
          onPage={(nextOffset) => {
            setCallsOffset(nextOffset);
            void loadCalls(selectedRunId, selectedAgentId, nextOffset);
          }}
        />
      );
    }
    if (panel === "cost") {
      return <InspectorCostPanel tree={tree} calls={calls} />;
    }
    if (panel === "workers") {
      if (tree?.kind === "kb_build") {
        return (
          <WorkersPanel
            variant="builder"
            subagents={builderSubagents}
            costKnown={tree.cost_usd != null}
          />
        );
      }
      return (
        <WorkersPanel
          workers={workers}
          highlightWorkerId={selectedAgentId}
          onSelectWorker={onSelectAgent}
        />
      );
    }
    return <InspectorErrorsPanel tree={tree} />;
  }, [
    calls,
    callsLoading,
    callsOffset,
    callsTotal,
    loadCalls,
    onSelectAgent,
    onSelectRun,
    runs,
    selectedAgentId,
    selectedCallId,
    selectedRunId,
    builderSubagents,
    tree,
    workers,
  ]);

  if (!open) {
    return null;
  }

  return (
    <div className="kb-builder inspector-window" data-testid="run-inspector">
      <header className="kb-builder-header">
        <h2>Run Inspector</h2>
        <div className="kb-builder-header-actions">
          {absentRunId ? (
            <p className="kb-builder-progress-note" data-testid="inspector-run-missing">
              Run no longer exists
            </p>
          ) : null}
          {error ? <p className="kb-builder-progress-note" data-testid="inspector-error">{error}</p> : null}
          <button type="button" data-testid="inspector-close" onClick={onClose}>
            Close
          </button>
        </div>
      </header>
      <div className="inspector-dock-wrap">
        <DockHostView
          state={dockState}
          options={DOCK_OPTIONS}
          className="wiki-dock-host inspector-dock-host"
          testId="inspector-dock"
          onActivateTab={(tabId) => {
            setDockState((current) => ({ ...current, activeTabId: tabId }));
          }}
          renderTabBody={renderTabBody}
        />
      </div>
    </div>
  );
}
