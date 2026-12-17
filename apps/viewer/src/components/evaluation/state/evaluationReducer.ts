import type {
  DatasetImportResult,
  DatasetSummary,
  EvaluationAcceptedSetup,
  EvaluationCoverage,
  EvaluationAgentsResponse,
  EvaluationCellStatus,
  EvaluationPhaseCost,
  EvaluationRunPlanPreview,
  EvaluationStepId,
  EvaluationStepInfo,
  EvaluationSummary,
  EvaluationTest,
  ReasoningJudgeListing,
  SplitResolveResponse,
  SplitSetName,
  SplitWarning,
} from "../../../types";
import type { TickMap } from "../../../utils/evaluationTicks";

export type AgentName = "patient_values" | "reasoning" | "judge";

export type AgentDraft = Record<AgentName, { version: string; model: string }>;

export const EMPTY_AGENT_DRAFT: AgentDraft = {
  patient_values: { version: "", model: "" },
  reasoning: { version: "", model: "" },
  judge: { version: "", model: "" },
};

export type EvaluationJobState = {
  status: "running" | "done" | "failed" | "stopped_cost_cap";
  folder: string | null;
  cost: EvaluationPhaseCost | null;
};

export type EvaluationDataState = {
  catalogLoaded: boolean;
  datasets: DatasetSummary[];
  tests: EvaluationTest[];
  activeKb: string;
  kbHash: string;
  ticks: TickMap;
  order: string[];
  steps: EvaluationStepInfo[];
  cellStatus: Record<string, Partial<Record<EvaluationStepId, EvaluationCellStatus>>>;
  cellNotes: Record<string, Partial<Record<string, string>>>;
  cellsLoaded: boolean;
  agents: EvaluationAgentsResponse["agents"] | null;
  draft: AgentDraft;
  accepted: EvaluationAcceptedSetup | null;
  setupNotice: string | null;
  setupMode: "steps" | "fixed";
  delineator: string;
  precloseEnabled: boolean;
  datasetNamespace: string;
  splitId: string;
  splitFingerprint: string;
  reasoningEnabled: boolean;
  strategies: string[];
  statuses: { strategy: string; status: string; reason: string }[];
  costLimit: string;
  plan: EvaluationRunPlanPreview | null;
  runs: EvaluationSummary[];
  active: EvaluationSummary | null;
  setFilter: string;
  verdictFilter: string;
  datasetFilter: string;
  job: EvaluationJobState | null;
  kbCost: EvaluationPhaseCost | null;
  evaluationSplits: Record<string, string | null>;
  splitSets: {
    sets: Record<string, SplitSetName | string>;
    warnings: SplitWarning[];
    loaded: boolean;
  };
  busy: boolean;
  error: string | null;
  judge: ReasoningJudgeListing | null;
  formatHelp: string;
  upload: { busy: boolean; result: DatasetImportResult | null };
  coverage: EvaluationCoverage | null;
};

export type CatalogLoadedPayload = {
  datasets: DatasetSummary[];
  tests: EvaluationTest[];
  order: string[];
  ticks: TickMap;
  delineator: string;
  strategies: string[];
  statuses: { strategy: string; status: string; reason: string }[];
  runs: EvaluationSummary[];
  active: EvaluationSummary | null;
  agents: EvaluationAgentsResponse["agents"] | null;
  draft: AgentDraft;
  accepted: EvaluationAcceptedSetup | null;
  setupMode: "steps" | "fixed";
  activeKb: string;
  kbHash: string;
  steps: EvaluationStepInfo[];
  cellStatus: EvaluationDataState["cellStatus"];
  cellNotes?: EvaluationDataState["cellNotes"];
  cellsLoaded: boolean;
  kbCost: EvaluationPhaseCost | null;
  evaluationSplits: Record<string, string | null>;
  formatHelp?: string;
};

export type EvaluationAction =
  | { type: "catalogLoaded"; payload: CatalogLoadedPayload }
  | { type: "loadFailed"; error: string }
  | { type: "judgeLoaded"; judge: ReasoningJudgeListing | null }
  | { type: "setDelineator"; delineator: string }
  | { type: "setPrecloseEnabled"; enabled: boolean }
  | { type: "setReasoningEnabled"; enabled: boolean }
  | { type: "setCostLimit"; costLimit: string }
  | { type: "setTicks"; ticks: TickMap }
  | { type: "setOrder"; order: string[] }
  | { type: "setDraftAgent"; agent: AgentName; field: "version" | "model"; value: string }
  | { type: "setDraft"; draft: AgentDraft }
  | { type: "setupAccepted"; accepted: EvaluationAcceptedSetup }
  | { type: "newSetup" }
  | { type: "setupReloaded"; accepted: EvaluationAcceptedSetup | null; notice: string | null; kb?: string; kbHash?: string }
  | { type: "setSetupNotice"; notice: string | null }
  | { type: "cellsLoaded"; payload: {
      steps: EvaluationStepInfo[];
      status: EvaluationDataState["cellStatus"];
      notes?: EvaluationDataState["cellNotes"];
      kb: string;
      kbHash: string;
      ticks: TickMap;
    } }
  | { type: "setPlan"; plan: EvaluationRunPlanPreview | null }
  | { type: "setSetFilter"; setFilter: string }
  | { type: "setVerdictFilter"; verdictFilter: string }
  | { type: "setDatasetFilter"; datasetFilter: string }
  | { type: "beginRequest" }
  | { type: "endRequest" }
  | { type: "setError"; error: string | null }
  | { type: "runFinished"; active: EvaluationSummary; runs: EvaluationSummary[] }
  | { type: "setActive"; active: EvaluationSummary | null }
  | { type: "setRuns"; runs: EvaluationSummary[] }
  | { type: "setJob"; job: EvaluationJobState | null }
  | { type: "setKbCost"; kbCost: EvaluationPhaseCost | null }
  | { type: "setEvaluationSplits"; evaluationSplits: Record<string, string | null> }
  | { type: "splitSetsLoaded"; payload: SplitResolveResponse }
  | { type: "uploadStarted" }
  | { type: "uploadFinished"; result: DatasetImportResult }
  | {
      type: "datasetsRefreshed";
      datasets: DatasetSummary[];
      formatHelp: string;
      tests?: EvaluationTest[];
      order?: string[];
    }
  | { type: "coverageLoaded"; coverage: EvaluationCoverage | null };

export const EMPTY_EVALUATION_STATE: EvaluationDataState = {
  catalogLoaded: false,
  datasets: [],
  tests: [],
  activeKb: "",
  kbHash: "",
  ticks: {},
  order: [],
  steps: [],
  cellStatus: {},
  cellNotes: {},
  cellsLoaded: false,
  agents: null,
  draft: EMPTY_AGENT_DRAFT,
  accepted: null,
  setupNotice: null,
  setupMode: "steps",
  delineator: "",
  precloseEnabled: true,
  datasetNamespace: "",
  splitId: "",
  splitFingerprint: "",
  reasoningEnabled: false,
  strategies: [],
  statuses: [],
  costLimit: "2",
  plan: null,
  runs: [],
  active: null,
  setFilter: "all",
  verdictFilter: "all",
  datasetFilter: "all",
  job: null,
  kbCost: null,
  evaluationSplits: {},
  splitSets: { sets: {}, warnings: [], loaded: false },
  busy: false,
  error: null,
  judge: null,
  formatHelp: "",
  upload: { busy: false, result: null },
  coverage: null,
};

export function evaluationReducer(
  state: EvaluationDataState,
  action: EvaluationAction,
): EvaluationDataState {
  switch (action.type) {
    case "catalogLoaded":
      return {
        ...state,
        ...action.payload,
        formatHelp: action.payload.formatHelp ?? "",
        catalogLoaded: true,
        error: null,
      };
    case "loadFailed":
      return { ...state, error: action.error };
    case "judgeLoaded":
      return { ...state, judge: action.judge };
    case "setDelineator":
      return { ...state, delineator: action.delineator };
    case "setPrecloseEnabled":
      return { ...state, precloseEnabled: action.enabled };
    case "setReasoningEnabled":
      return { ...state, reasoningEnabled: action.enabled };
    case "setCostLimit":
      return { ...state, costLimit: action.costLimit };
    case "setTicks":
      return { ...state, ticks: action.ticks };
    case "setOrder":
      return { ...state, order: action.order };
    case "setDraftAgent":
      return {
        ...state,
        draft: {
          ...state.draft,
          [action.agent]: { ...state.draft[action.agent], [action.field]: action.value },
        },
      };
    case "setDraft":
      return { ...state, draft: action.draft };
    case "setupAccepted":
      return {
        ...state,
        accepted: action.accepted,
        setupMode: "fixed",
        setupNotice: null,
        activeKb: action.accepted.kb || state.activeKb,
        kbHash: action.accepted.kb_hash || state.kbHash,
      };
    case "newSetup":
      return { ...state, setupMode: "steps", setupNotice: null };
    case "setupReloaded":
      return {
        ...state,
        accepted: action.accepted,
        setupMode: action.accepted ? "fixed" : "steps",
        setupNotice: action.notice,
        activeKb: action.kb ?? state.activeKb,
        kbHash: action.kbHash ?? state.kbHash,
      };
    case "setSetupNotice":
      return { ...state, setupNotice: action.notice };
    case "cellsLoaded":
      return {
        ...state,
        steps: action.payload.steps,
        cellStatus: action.payload.status,
        cellNotes: action.payload.notes ?? {},
        cellsLoaded: true,
        ticks: action.payload.ticks,
        activeKb: action.payload.kb || state.activeKb,
        kbHash: action.payload.kbHash || state.kbHash,
      };
    case "setPlan":
      return { ...state, plan: action.plan };
    case "setSetFilter":
      return { ...state, setFilter: action.setFilter };
    case "setVerdictFilter":
      return { ...state, verdictFilter: action.verdictFilter };
    case "setDatasetFilter":
      return { ...state, datasetFilter: action.datasetFilter };
    case "beginRequest":
      return { ...state, busy: true, error: null };
    case "endRequest":
      return { ...state, busy: false };
    case "setError":
      return { ...state, error: action.error };
    case "runFinished":
      return {
        ...state,
        active: action.active,
        runs: action.runs,
        job: null,
      };
    case "setActive":
      return { ...state, active: action.active };
    case "setRuns":
      return { ...state, runs: action.runs };
    case "setJob":
      return { ...state, job: action.job };
    case "setKbCost":
      return { ...state, kbCost: action.kbCost };
    case "setEvaluationSplits":
      return { ...state, evaluationSplits: action.evaluationSplits };
    case "splitSetsLoaded":
      return {
        ...state,
        splitSets: {
          sets: action.payload.sets ?? {},
          warnings: action.payload.warnings ?? [],
          loaded: true,
        },
      };
    case "uploadStarted":
      return { ...state, upload: { busy: true, result: null } };
    case "uploadFinished":
      return { ...state, upload: { busy: false, result: action.result } };
    case "datasetsRefreshed":
      return {
        ...state,
        datasets: action.datasets,
        formatHelp: action.formatHelp,
        tests: action.tests ?? state.tests,
        order: action.order ?? state.order,
      };
    case "coverageLoaded":
      return { ...state, coverage: action.coverage };
    default:
      return state;
  }
}
