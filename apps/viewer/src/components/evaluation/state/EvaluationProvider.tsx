import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  type ReactNode,
} from "react";

import { useFoldState, type FoldToggleOptions } from "../../../hooks/useFoldState";
import {
  fetchDelineationStrategies,
  fetchEvaluation,
  fetchEvaluationAgents,
  fetchEvaluationCells,
  fetchEvaluationCost,
  fetchEvaluationCoverage,
  fetchEvaluationDatasets,
  fetchEvaluationJudge,
  fetchEvaluationPlan,
  fetchEvaluationSetup,
  fetchEvaluationTests,
  fetchEvaluations,
  fetchUiPreferences,
  putEvaluationSetup,
  resolveEvaluationSplits,
  startEvaluation,
  uploadEvaluationDataset,
} from "../../../services/evaluationApi";
import type {
  EvaluationAcceptedSetup,
  EvaluationAgentsResponse,
  EvaluationCell,
  EvaluationJobAccepted,
  EvaluationRunRequest,
  EvaluationStepId,
  EvaluationSummary,
  DatasetImportResult,
} from "../../../types";
import { formatApiError, httpStatus } from "../../../utils/apiError";
import { datasetGroupId, groupDatasetRecords, groupMemberIds } from "../../../utils/evaluationMatrix";
import {
  applyTickTarget,
  cellsForRun,
  checkingPollDelay,
  clearFinishedTicks,
  defaultSteps,
  type CellTarget,
} from "../../../utils/evaluationTicks";
import { missingSplitWarnings, splitResolveRequest } from "./splitResolveRequest";
import { useEvaluationPersistence } from "./useEvaluationPersistence";
import {
  EMPTY_AGENT_DRAFT,
  EMPTY_EVALUATION_STATE,
  evaluationReducer,
  type AgentDraft,
  type AgentName,
  type EvaluationDataState,
} from "./evaluationReducer";

export type { EvaluationDataState } from "./evaluationReducer";
export type { CellTarget };

export const EVALUATION_JOB_POLL_MS = 400;

export type EvaluationFoldApi = {
  isOpen: (id: string) => boolean;
  toggle: (id: string, options?: FoldToggleOptions) => void;
  foldAll: () => void;
  unfoldAll: (ids: Iterable<string>) => void;
  openIds: ReadonlySet<string>;
};

export type EvaluationScrollApi = {
  record: (id: string, top: number) => void;
  restore: (id: string) => number;
};

export type EvaluationActions = {
  ensureLoaded: () => Promise<void>;
  setDelineator: (delineator: string) => void;
  setPrecloseEnabled: (enabled: boolean) => void;
  setReasoningEnabled: (enabled: boolean) => void;
  setCostLimit: (costLimit: string) => void;
  toggleTarget: (target: CellTarget) => void;
  clearTicks: () => void;
  sortRecordsByName: () => void;
  setDraftAgent: (agent: AgentName, field: "version" | "model", value: string) => void;
  acceptSetup: () => Promise<void>;
  newSetup: () => void;
  run: (column?: EvaluationStepId) => Promise<void>;
  rerunStopped: (costLimitUsd: number | null) => Promise<void>;
  openRun: (folder: string) => Promise<void>;
  setSetFilter: (value: string) => void;
  setVerdictFilter: (value: string) => void;
  setDatasetFilter: (value: string) => void;
  selectSplit: (dataset: string, version: string | null) => void;
  uploadDataset: (file: File) => Promise<DatasetImportResult>;
  refreshCells: () => Promise<void>;
};

export type EvaluationContextValue = {
  state: EvaluationDataState;
  actions: EvaluationActions;
  fold: EvaluationFoldApi;
  scroll: EvaluationScrollApi;
  setupReady: boolean;
};

const EvaluationContext = createContext<EvaluationContextValue | null>(null);

type EvaluationProviderProps = {
  children: ReactNode;
  activeKb?: string;
};

const AGENT_NAMES: AgentName[] = ["patient_values", "reasoning", "judge"];

export function draftFromAgents(agents: EvaluationAgentsResponse["agents"] | null): AgentDraft {
  if (!agents) {
    return EMPTY_AGENT_DRAFT;
  }
  const draft = { ...EMPTY_AGENT_DRAFT };
  for (const name of AGENT_NAMES) {
    const catalog = agents[name];
    const latest = catalog?.versions.find((row) => row.default) ?? catalog?.versions[catalog.versions.length - 1];
    draft[name] = {
      version: latest?.version ?? "",
      model: catalog?.default_model ?? catalog?.models[0] ?? "",
    };
  }
  return draft;
}

export function parseSetupPayload(
  data: EvaluationAcceptedSetup | { setup: null; kb?: string; kb_hash?: string } | null | undefined,
): { accepted: EvaluationAcceptedSetup | null; kb: string; kbHash: string } {
  if (!data || ("setup" in data && data.setup === null)) {
    const empty = data as { kb?: string; kb_hash?: string } | null;
    return { accepted: null, kb: empty?.kb ?? "", kbHash: empty?.kb_hash ?? "" };
  }
  const accepted = data as EvaluationAcceptedSetup;
  if (accepted.setup_id && accepted.agents) {
    return { accepted, kb: accepted.kb ?? "", kbHash: accepted.kb_hash ?? "" };
  }
  return { accepted: null, kb: "", kbHash: "" };
}

function isJobAccepted(payload: EvaluationSummary | EvaluationJobAccepted): payload is EvaluationJobAccepted {
  return payload.status === "running" && !("tests" in payload && payload.tests);
}

function buildRunRequest(
  state: EvaluationDataState,
  cells: EvaluationCell[],
  splits: Record<string, string>,
): EvaluationRunRequest | null {
  if (!state.accepted?.setup_id || !cells.length) {
    return null;
  }
  let limit: number | null = null;
  if (state.costLimit.trim()) {
    const parsed = Number(state.costLimit);
    if (!Number.isFinite(parsed) || parsed < 0) {
      return null;
    }
    limit = parsed;
  }
  return {
    cells,
    setup_id: state.accepted.setup_id,
    delineator: state.delineator || null,
    cost_limit_usd: limit,
    splits,
  };
}

function selectedSplitVersions(
  splits: Record<string, string | null>,
): Record<string, string> {
  const next: Record<string, string> = {};
  for (const [dataset, version] of Object.entries(splits)) {
    if (version) {
      next[dataset] = version;
    }
  }
  return next;
}

function persistSplitMap(
  hydrated: Record<string, string>,
  current: Record<string, string | null>,
  cleared: ReadonlySet<string>,
): Record<string, string> {
  const next: Record<string, string> = { ...hydrated };
  for (const [dataset, version] of Object.entries(current)) {
    if (version) {
      next[dataset] = version;
    }
  }
  for (const dataset of cleared) {
    delete next[dataset];
  }
  return next;
}

export function EvaluationProvider({ children, activeKb = "" }: EvaluationProviderProps) {
  const [state, dispatch] = useReducer(evaluationReducer, EMPTY_EVALUATION_STATE);
  const foldState = useFoldState();
  const scrollRef = useRef<Record<string, number>>({});
  const scroll = useMemo<EvaluationScrollApi>(() => ({
    record(id: string, top: number) {
      scrollRef.current[id] = top;
    },
    restore(id: string) {
      const stored = scrollRef.current[id];
      return typeof stored === "number" ? stored : 0;
    },
  }), []);
  const stateRef = useRef(state);
  stateRef.current = state;
  const catalogLoadedRef = useRef(state.catalogLoaded);
  catalogLoadedRef.current = state.catalogLoaded;
  const loadBusyRef = useRef(false);
  const foldRef = useRef(foldState);
  foldRef.current = foldState;
  const pollRef = useRef<number | null>(null);
  const seenRunningRef = useRef(false);
  const activeKbRef = useRef(activeKb);
  activeKbRef.current = activeKb;

  const hydratedSplitsRef = useRef<Record<string, string>>({});
  const clearedSplitDatasetsRef = useRef<Set<string>>(new Set());
  const persistSplits = useMemo(
    () => persistSplitMap(
      hydratedSplitsRef.current,
      state.evaluationSplits,
      clearedSplitDatasetsRef.current,
    ),
    [state.evaluationSplits, state.catalogLoaded],
  );

  const persistPayload = useMemo(
    () => ({
      evaluation_splits: persistSplits,
    }),
    [persistSplits],
  );

  useEvaluationPersistence({
    ready: state.catalogLoaded,
    payload: persistPayload,
    onSaved: () => undefined,
    onError: (error) => dispatch({ type: "setError", error }),
  });

  useEffect(() => {
    if (!state.catalogLoaded) {
      return;
    }
    let cancelled = false;
    const { request, malformed } = splitResolveRequest(state.evaluationSplits);
    const warnings = missingSplitWarnings(malformed);
    void resolveEvaluationSplits(request)
      .then((payload) => {
        if (!cancelled) {
          dispatch({
            type: "splitSetsLoaded",
            payload: {
              ...payload,
              warnings: [...(payload.warnings ?? []), ...warnings],
            },
          });
        }
      })
      .catch(() => {
        if (!cancelled) {
          dispatch({
            type: "splitSetsLoaded",
            payload: { sets: {}, counts: {}, warnings },
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [state.catalogLoaded, state.evaluationSplits]);

  const stopPolling = useCallback(() => {
    if (pollRef.current != null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const refreshCells = useCallback(async () => {
    const current = stateRef.current;
    if (!current.accepted) {
      return;
    }
    const payload = await fetchEvaluationCells(current.delineator);
    const ticks = clearFinishedTicks(stateRef.current.ticks, payload.status ?? {});
    dispatch({
      type: "cellsLoaded",
      payload: {
        steps: defaultSteps(payload.steps),
        status: payload.status ?? {},
        notes: payload.notes ?? {},
        kb: payload.kb,
        kbHash: payload.kb_hash,
        ticks,
      },
    });
  }, []);

  const refreshCostAndRuns = useCallback(async () => {
    const [cost, history] = await Promise.all([
      fetchEvaluationCost().catch(() => null),
      fetchEvaluations(),
    ]);
    if (cost) {
      dispatch({ type: "setKbCost", kbCost: cost });
    }
    const runs = history.evaluations ?? [];
    dispatch({ type: "setRuns", runs });
    const latest = runs[0];
    if (latest?.folder) {
      try {
        const active = await fetchEvaluation(latest.folder);
        dispatch({ type: "setActive", active });
        if (stateRef.current.job?.status === "running") {
          dispatch({
            type: "setJob",
            job: { status: "running", folder: active.folder, cost: active.cost ?? null },
          });
        }
      } catch {
        /* keep the list even if show fails */
      }
    }
  }, []);

  const pollJob = useCallback(async () => {
    try {
      await refreshCells();
      await refreshCostAndRuns();
      const current = stateRef.current;
      if (current.job?.status !== "running") {
        return;
      }
      const running = Object.values(current.cellStatus).some((row) => (
        Object.values(row).some((item) => item === "running")
      ));
      if (running) {
        seenRunningRef.current = true;
        return;
      }
      const pending = cellsForRun(current.ticks, current.cellStatus).filter((cell) => {
        const shown = current.cellStatus[cell.signal_id]?.[cell.step];
        return shown !== "failed" && shown !== "stopped";
      });
      // A previous run's folder must not stop a new job before any cell is marked running.
      if (seenRunningRef.current || pending.length === 0) {
        stopPolling();
        dispatch({ type: "setJob", job: null });
      }
    } catch {
      /* keep polling through transient errors */
    }
  }, [refreshCells, refreshCostAndRuns, stopPolling]);

  const startPolling = useCallback(() => {
    stopPolling();
    seenRunningRef.current = false;
    void pollJob();
    pollRef.current = window.setInterval(() => {
      void pollJob();
    }, EVALUATION_JOB_POLL_MS);
  }, [pollJob, stopPolling]);

  useEffect(() => () => stopPolling(), [stopPolling]);

  // An expert-fiducial check runs in the background. Refresh every 2 s while a
  // cell shows `checking`, and give up after 5 min.
  const checkingSinceRef = useRef<number | null>(null);
  useEffect(() => {
    const now = Date.now();
    const anyChecking = Object.values(state.cellStatus).some((row) => (
      Object.values(row).some((item) => item === "checking")
    ));
    if (!anyChecking) {
      checkingSinceRef.current = null;
      return undefined;
    }
    if (checkingSinceRef.current == null) {
      checkingSinceRef.current = now;
    }
    const delay = checkingPollDelay(state.cellStatus, checkingSinceRef.current, now);
    if (delay == null) {
      return undefined;
    }
    const timer = window.setTimeout(() => {
      void refreshCells().catch(() => {
        /* the next status change schedules another look */
      });
    }, delay);
    return () => window.clearTimeout(timer);
  }, [state.cellStatus, refreshCells]);

  const handleSetupConflict = useCallback(async (error: unknown) => {
    const message = formatApiError(error);
    const status = httpStatus(error);
    if (status === 409 && /setup changed/i.test(message)) {
      const payload = parseSetupPayload(await fetchEvaluationSetup());
      dispatch({
        type: "setupReloaded",
        accepted: payload.accepted,
        notice: message,
        kb: payload.kb,
        kbHash: payload.kbHash,
      });
      return true;
    }
    return false;
  }, []);

  const ensureLoaded = useCallback(async () => {
    if (catalogLoadedRef.current || loadBusyRef.current) {
      return;
    }
    loadBusyRef.current = true;
    dispatch({ type: "setError", error: null });
    try {
      const [catalog, datasets, history, delineation, prefs, agents, setupPayload, cost] = await Promise.all([
        fetchEvaluationTests(),
        fetchEvaluationDatasets(),
        fetchEvaluations(),
        fetchDelineationStrategies(),
        fetchUiPreferences(),
        fetchEvaluationAgents(),
        fetchEvaluationSetup(),
        fetchEvaluationCost().catch(() => null),
      ]);
      const rows = (catalog.tests ?? []).filter((row) => row.signal_id?.startsWith("dataset:"));
      const parsed = parseSetupPayload(setupPayload);
      const draft = draftFromAgents(agents.agents);
      const loadedOrder = rows.map((row) => row.signal_id);
      let steps = defaultSteps();
      let cellStatus: EvaluationDataState["cellStatus"] = {};
      let cellNotes: EvaluationDataState["cellNotes"] = {};
      let cellsLoaded = false;
      let kb = parsed.kb || activeKbRef.current;
      let kbHash = parsed.kbHash;
      if (parsed.accepted) {
        try {
          const cells = await fetchEvaluationCells(delineation.default_strategy || "");
          steps = defaultSteps(cells.steps);
          cellStatus = cells.status ?? {};
          cellNotes = cells.notes ?? {};
          cellsLoaded = true;
          kb = cells.kb || kb;
          kbHash = cells.kb_hash || kbHash;
        } catch (err: unknown) {
          if (httpStatus(err) !== 409) {
            throw err;
          }
        }
      }
      let active = null;
      const latest = history.evaluations?.[0];
      if (latest?.folder) {
        active = await fetchEvaluation(latest.folder);
      }
      catalogLoadedRef.current = true;
      hydratedSplitsRef.current = selectedSplitVersions(prefs.evaluation_splits ?? {});
      clearedSplitDatasetsRef.current = new Set();
      const grouped = groupDatasetRecords(rows, datasets.datasets ?? []);
      const groupIds = Object.keys(groupMemberIds(grouped));
      const resultGroupIds = grouped.map((group) => `results-${group.id}`);
      const extraResultIds = (datasets.datasets ?? []).map((row) => `results-${datasetGroupId(row.name)}`);
      foldRef.current.unfoldAll([...new Set([...groupIds, ...loadedOrder, ...resultGroupIds, ...extraResultIds])]);
      dispatch({
        type: "catalogLoaded",
        payload: {
          datasets: datasets.datasets ?? [],
          tests: rows,
          order: loadedOrder,
          ticks: {},
          delineator: delineation.default_strategy || "",
          strategies: delineation.strategies ?? [],
          statuses: delineation.statuses ?? [],
          runs: history.evaluations ?? [],
          active,
          agents: agents.agents,
          draft,
          accepted: parsed.accepted,
          setupMode: parsed.accepted ? "fixed" : "steps",
          activeKb: kb,
          kbHash,
          steps,
          cellStatus,
          cellNotes,
          cellsLoaded,
          kbCost: cost,
          evaluationSplits: prefs.evaluation_splits ?? {},
          formatHelp: datasets.format_help ?? "",
        },
      });
    } catch (err: unknown) {
      dispatch({ type: "loadFailed", error: formatApiError(err) });
    } finally {
      loadBusyRef.current = false;
    }
  }, []);

  useEffect(() => {
    if (!state.catalogLoaded) {
      return;
    }
    const folder = state.active?.folder;
    if (!folder) {
      dispatch({ type: "judgeLoaded", judge: null });
      return;
    }
    let cancelled = false;
    void fetchEvaluationJudge(folder)
      .then((payload) => {
        if (!cancelled) {
          dispatch({ type: "judgeLoaded", judge: payload });
        }
      })
      .catch(() => {
        if (!cancelled) {
          dispatch({ type: "judgeLoaded", judge: null });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [state.active?.folder, state.catalogLoaded]);

  const datasetNames = useMemo(
    () => state.datasets.map((row) => row.name).filter((name) => name.trim()),
    [state.datasets],
  );
  const coverageKb = (state.accepted?.kb || activeKb || state.activeKb).trim();

  useEffect(() => {
    if (!state.catalogLoaded || !coverageKb || datasetNames.length === 0) {
      dispatch({ type: "coverageLoaded", coverage: null });
      return;
    }
    let cancelled = false;
    void fetchEvaluationCoverage(coverageKb, datasetNames)
      .then((coverage) => {
        if (!cancelled) {
          dispatch({ type: "coverageLoaded", coverage });
        }
      })
      .catch(() => {
        if (!cancelled) {
          dispatch({ type: "coverageLoaded", coverage: null });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [coverageKb, datasetNames, state.catalogLoaded]);

  const previousKbRef = useRef(activeKb);
  useEffect(() => {
    if (!state.catalogLoaded) {
      previousKbRef.current = activeKb;
      return;
    }
    if (previousKbRef.current === activeKb) {
      return;
    }
    previousKbRef.current = activeKb;
    let cancelled = false;
    void (async () => {
      try {
        const [setupPayload, history, cost] = await Promise.all([
          fetchEvaluationSetup(),
          fetchEvaluations(),
          fetchEvaluationCost().catch(() => null),
        ]);
        if (cancelled) {
          return;
        }
        const parsed = parseSetupPayload(setupPayload);
        dispatch({
          type: "setupReloaded",
          accepted: parsed.accepted,
          notice: null,
          kb: parsed.kb || activeKb,
          kbHash: parsed.kbHash,
        });
        dispatch({ type: "setRuns", runs: history.evaluations ?? [] });
        if (cost) {
          dispatch({ type: "setKbCost", kbCost: cost });
        }
        const latest = history.evaluations?.[0];
        if (latest?.folder) {
          dispatch({ type: "setActive", active: await fetchEvaluation(latest.folder) });
        } else {
          dispatch({ type: "setActive", active: null });
        }
        if (parsed.accepted) {
          const cells = await fetchEvaluationCells(stateRef.current.delineator);
          if (cancelled) {
            return;
          }
          dispatch({
            type: "cellsLoaded",
            payload: {
              steps: defaultSteps(cells.steps),
              status: cells.status ?? {},
              notes: cells.notes ?? {},
              kb: cells.kb,
              kbHash: cells.kb_hash,
              ticks: clearFinishedTicks(stateRef.current.ticks, cells.status ?? {}),
            },
          });
        }
      } catch (err: unknown) {
        if (!cancelled) {
          dispatch({ type: "setError", error: formatApiError(err) });
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeKb, state.catalogLoaded]);

  useEffect(() => {
    if (!state.catalogLoaded || !state.accepted || state.setupMode !== "fixed") {
      if (state.plan !== null) {
        dispatch({ type: "setPlan", plan: null });
      }
      return;
    }
    const cells = cellsForRun(state.ticks, state.cellStatus);
    const body = buildRunRequest(state, cells, persistSplits);
    if (!body) {
      dispatch({ type: "setPlan", plan: null });
      return;
    }
    let cancelled = false;
    void fetchEvaluationPlan(body)
      .then((plan) => {
        if (!cancelled) {
          dispatch({ type: "setPlan", plan });
        }
      })
      .catch(async (err: unknown) => {
        if (cancelled) {
          return;
        }
        if (await handleSetupConflict(err)) {
          return;
        }
        dispatch({ type: "setPlan", plan: null });
      });
    return () => {
      cancelled = true;
    };
  }, [
    state.catalogLoaded,
    state.accepted,
    state.setupMode,
    state.ticks,
    state.cellStatus,
    state.delineator,
    state.costLimit,
    persistSplits,
    handleSetupConflict,
  ]);

  const setDelineator = useCallback((delineator: string) => {
    dispatch({ type: "setDelineator", delineator });
  }, []);

  const setPrecloseEnabled = useCallback((enabled: boolean) => {
    dispatch({ type: "setPrecloseEnabled", enabled });
  }, []);

  const setReasoningEnabled = useCallback((enabled: boolean) => {
    dispatch({ type: "setReasoningEnabled", enabled });
  }, []);

  const setCostLimit = useCallback((costLimit: string) => {
    dispatch({ type: "setCostLimit", costLimit });
  }, []);

  const toggleTarget = useCallback((target: CellTarget) => {
    const current = stateRef.current;
    const groups = groupMemberIds(groupDatasetRecords(current.tests, current.datasets));
    const next = applyTickTarget(current.ticks, target, current.cellStatus, current.steps, groups);
    dispatch({ type: "setTicks", ticks: next });
  }, []);

  const clearTicks = useCallback(() => {
    dispatch({ type: "setTicks", ticks: {} });
  }, []);

  const sortRecordsByName = useCallback(() => {
    const next = [...stateRef.current.order].sort((left, right) => left.localeCompare(right));
    dispatch({ type: "setOrder", order: next });
  }, []);

  const setDraftAgent = useCallback((agent: AgentName, field: "version" | "model", value: string) => {
    dispatch({ type: "setDraftAgent", agent, field, value });
  }, []);

  const acceptSetup = useCallback(async () => {
    dispatch({ type: "beginRequest" });
    try {
      const order = stateRef.current.order;
      const dataset = stateRef.current.datasetNamespace
        || (order[0]?.includes(":") ? order[0].split(":")[1]?.split("/")[0] || "" : "");
      const splitId = stateRef.current.evaluationSplits[dataset] || "";
      if (!splitId) {
        dispatch({ type: "setSetupNotice", notice: "Select a saved split before confirming." });
        dispatch({ type: "endRequest" });
        return;
      }
      const accepted = await putEvaluationSetup({
        agents: stateRef.current.draft,
        delineator: stateRef.current.delineator,
        reasoning: stateRef.current.reasoningEnabled,
        preclose_enabled: stateRef.current.precloseEnabled,
        dataset_namespace: dataset,
        cohort_record_ids: order,
        execution_profile: "standard",
        split_id: splitId,
        split_fingerprint: null,
      });
      dispatch({ type: "setupAccepted", accepted });
      const cells = await fetchEvaluationCells(stateRef.current.delineator);
      dispatch({
        type: "cellsLoaded",
        payload: {
          steps: defaultSteps(cells.steps),
          status: cells.status ?? {},
          notes: cells.notes ?? {},
          kb: cells.kb,
          kbHash: cells.kb_hash,
          ticks: clearFinishedTicks(stateRef.current.ticks, cells.status ?? {}),
        },
      });
      await refreshCostAndRuns();
    } catch (err: unknown) {
      if (await handleSetupConflict(err)) {
        return;
      }
      dispatch({ type: "setSetupNotice", notice: formatApiError(err) });
    } finally {
      dispatch({ type: "endRequest" });
    }
  }, [handleSetupConflict, refreshCostAndRuns]);

  const newSetup = useCallback(() => {
    dispatch({ type: "newSetup" });
  }, []);

  const run = useCallback(async (column?: EvaluationStepId) => {
    const current = stateRef.current;
    if (!current.accepted?.setup_id) {
      dispatch({ type: "setError", error: "Accept a setup first." });
      return;
    }
    if (current.job?.status === "running") {
      return;
    }
    const cells = cellsForRun(current.ticks, current.cellStatus, column);
    const body = buildRunRequest(
      current,
      cells,
      persistSplitMap(
        hydratedSplitsRef.current,
        current.evaluationSplits,
        clearedSplitDatasetsRef.current,
      ),
    );
    if (!body) {
      dispatch({ type: "setError", error: "Tick cells to run, and enter a valid cost limit if set." });
      return;
    }
    dispatch({ type: "beginRequest" });
    try {
      const result = await startEvaluation(body);
      if (isJobAccepted(result)) {
        dispatch({
          type: "setJob",
          job: { status: "running", folder: result.folder ?? null, cost: null },
        });
        startPolling();
        return;
      }
      const history = await fetchEvaluations();
      dispatch({ type: "runFinished", active: result, runs: history.evaluations ?? [] });
      await refreshCells();
      await refreshCostAndRuns();
    } catch (err: unknown) {
      if (await handleSetupConflict(err)) {
        return;
      }
      dispatch({ type: "setError", error: formatApiError(err) });
    } finally {
      dispatch({ type: "endRequest" });
    }
  }, [handleSetupConflict, refreshCells, refreshCostAndRuns, startPolling]);

  const rerunStopped = useCallback(async (costLimitUsd: number | null) => {
    const current = stateRef.current;
    const folder = current.active?.folder;
    if (!folder || current.job?.status === "running") {
      return;
    }
    dispatch({ type: "beginRequest" });
    dispatch({ type: "setError", error: null });
    try {
      const result = await startEvaluation({
        rerun_of: folder,
        cost_limit_usd: costLimitUsd,
      });
      if (isJobAccepted(result)) {
        dispatch({
          type: "setJob",
          job: { status: "running", folder: result.folder ?? null, cost: null },
        });
        startPolling();
        return;
      }
      const history = await fetchEvaluations();
      dispatch({ type: "runFinished", active: result, runs: history.evaluations ?? [] });
      await refreshCells();
      await refreshCostAndRuns();
    } catch (err: unknown) {
      if (await handleSetupConflict(err)) {
        return;
      }
      dispatch({ type: "setError", error: formatApiError(err) });
    } finally {
      dispatch({ type: "endRequest" });
    }
  }, [handleSetupConflict, refreshCells, refreshCostAndRuns, startPolling]);

  const openRun = useCallback(async (folder: string) => {
    dispatch({ type: "beginRequest" });
    try {
      dispatch({ type: "setActive", active: await fetchEvaluation(folder) });
    } catch (err: unknown) {
      dispatch({ type: "setError", error: formatApiError(err) });
    } finally {
      dispatch({ type: "endRequest" });
    }
  }, []);

  const setSetFilter = useCallback((setFilter: string) => {
    dispatch({ type: "setSetFilter", setFilter });
  }, []);

  const setVerdictFilter = useCallback((verdictFilter: string) => {
    dispatch({ type: "setVerdictFilter", verdictFilter });
  }, []);

  const setDatasetFilter = useCallback((datasetFilter: string) => {
    dispatch({ type: "setDatasetFilter", datasetFilter });
  }, []);

  const uploadDataset = useCallback(async (file: File): Promise<DatasetImportResult> => {
    dispatch({ type: "uploadStarted" });
    try {
      const result = await uploadEvaluationDataset(file);
      dispatch({ type: "uploadFinished", result });
      if (result.ok) {
        try {
          const [listed, catalog] = await Promise.all([
            fetchEvaluationDatasets(),
            fetchEvaluationTests(),
          ]);
          const rows = (catalog.tests ?? []).filter((row) => row.signal_id?.startsWith("dataset:"));
          const known = new Set(stateRef.current.order);
          const extra = rows.map((row) => row.signal_id).filter((id) => !known.has(id));
          dispatch({
            type: "datasetsRefreshed",
            datasets: listed.datasets ?? [],
            formatHelp: listed.format_help ?? stateRef.current.formatHelp,
            tests: rows,
            order: [...stateRef.current.order, ...extra],
          });
        } catch {
          /* keep the import result even if the list refresh fails */
        }
      }
      return result;
    } catch (err: unknown) {
      const result: DatasetImportResult = {
        ok: false,
        status: 0,
        errors: [{ path: "", message: formatApiError(err) }],
        warnings: [],
      };
      dispatch({ type: "uploadFinished", result });
      return result;
    }
  }, []);

  const selectSplit = useCallback((dataset: string, version: string | null) => {
    const current = stateRef.current.evaluationSplits;
    const next: Record<string, string | null> = { ...current };
    const cleared = new Set(clearedSplitDatasetsRef.current);
    if (version) {
      next[dataset] = version;
      cleared.delete(dataset);
    } else {
      delete next[dataset];
      cleared.add(dataset);
    }
    clearedSplitDatasetsRef.current = cleared;
    dispatch({ type: "setEvaluationSplits", evaluationSplits: next });
  }, []);

  const fold = useMemo<EvaluationFoldApi>(() => ({
    isOpen: foldState.isOpen,
    toggle: foldState.toggle,
    foldAll: foldState.foldAll,
    unfoldAll: foldState.unfoldAll,
    openIds: foldState.openIds,
  }), [foldState.isOpen, foldState.toggle, foldState.foldAll, foldState.unfoldAll, foldState.openIds]);

  const actions = useMemo<EvaluationActions>(() => ({
    ensureLoaded,
    setDelineator,
    setPrecloseEnabled,
    setReasoningEnabled,
    setCostLimit,
    toggleTarget,
    clearTicks,
    sortRecordsByName,
    setDraftAgent,
    acceptSetup,
    newSetup,
    run,
    rerunStopped,
    openRun,
    setSetFilter,
    setVerdictFilter,
    setDatasetFilter,
    selectSplit,
    uploadDataset,
    refreshCells,
  }), [
    ensureLoaded,
    setDelineator,
    setPrecloseEnabled,
    setReasoningEnabled,
    setCostLimit,
    toggleTarget,
    clearTicks,
    sortRecordsByName,
    setDraftAgent,
    acceptSetup,
    newSetup,
    run,
    rerunStopped,
    openRun,
    setSetFilter,
    setVerdictFilter,
    setDatasetFilter,
    selectSplit,
    uploadDataset,
    refreshCells,
  ]);

  const setupReady = state.setupMode === "fixed" && Boolean(state.accepted);
  const value = useMemo<EvaluationContextValue>(() => ({
    state,
    actions,
    fold,
    scroll,
    setupReady,
  }), [state, actions, fold, scroll, setupReady]);

  return (
    <EvaluationContext.Provider value={value}>
      {children}
    </EvaluationContext.Provider>
  );
}

export function useEvaluation(): EvaluationContextValue {
  const value = useContext(EvaluationContext);
  if (!value) {
    throw new Error("useEvaluation must be used within EvaluationProvider");
  }
  return value;
}
