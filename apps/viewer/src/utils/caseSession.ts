import { ANALYSIS_WINDOW_SECONDS, samplesForSeconds } from "../analysisWindow";

export const CASE_SESSION_STAGES = [
  "signal",
  "delineation",
  "mapping",
  "context",
  "math",
  "reasoning",
  "report",
] as const;

export type CaseSessionStageName = (typeof CASE_SESSION_STAGES)[number];

export type CaseStageState = "queued" | "running" | "done" | "error" | "action_required";

export type CaseStageRow = {
  state: CaseStageState;
  seq?: number;
  progress?: number;
  covered_ranges?: Array<{ start_sample: number; end_sample: number }>;
  detail?: unknown;
};

export type CaseSessionChange = {
  node: string;
  before: unknown;
  after: unknown;
};

export type CaseSessionReportState = {
  out_of_date: boolean;
  changes: CaseSessionChange[];
};

export type CaseSessionEvent = {
  seq: number;
  stage: string;
  state: CaseStageState;
  progress?: number;
  covered_ranges?: Array<{ start_sample: number; end_sample: number }>;
  detail?: unknown;
};

export type ModelUnreachableNoticeState = {
  cause: string;
  message: string;
  user_fixable: boolean;
  wait: boolean;
  status_code?: number;
};

export type CaseSessionPatientField = {
  id: string;
  value: string | number | boolean | null;
};

export type MathVerdict = {
  id: string;
  math_status?: string;
  confidence_value?: string | number | null;
  missing_patient?: unknown;
};

export type CaseSessionPublicState = {
  id: string;
  patient_id: string;
  signal_id: string;
  graph_path: string;
  status: string;
  stages: Record<string, CaseStageRow>;
  report: CaseSessionReportState;
  reasoning_run_id: string | null;
  covered_ranges: Array<{ start_sample: number; end_sample: number }>;
  signal: Record<string, unknown>;
  last_run_end_sample?: number | null;
  run_ready?: boolean;
  live?: boolean;
  patient_context?: CaseSessionPatientField[];
  linked_metrics?: string[];
  model_unreachable?: boolean;
  model_unreachable_notice?: ModelUnreachableNoticeState | null;
  patient_context_missing?: boolean;
  inspector_run_id?: string | null;
};

export type CaseSessionRequestBody = {
  patient_id: string;
  signal_id: string;
  graph_path: string;
  delineation_strategy?: string | null;
  window_start_sample?: number | null;
  window_end_sample?: number | null;
  patient_values?: Record<string, string | number | boolean> | null;
};

export type CaseSessionHookState = {
  connected: boolean;
  status: string;
  seq: number;
  sessionId: string;
  patientId: string;
  signalId: string;
  graphPath: string;
  stages: Record<string, CaseStageRow>;
  signalMeta: Record<string, unknown>;
  coveredRanges: Array<{ start_sample: number; end_sample: number }>;
  report: CaseSessionReportState;
  lastEvent: CaseSessionEvent | null;
  lastRunEndSample: number | null;
  live: boolean;
  reasoningRunId: string | null;
  patientContext: CaseSessionPatientField[];
  linkedMetrics: string[];
  modelUnreachable: boolean;
  modelUnreachableNotice: ModelUnreachableNoticeState | null;
  patientContextMissing: boolean;
  inspectorRunId: string | null;
};

export const REASONING_SUB_STEP_IDS = ["R0", "R1", "R2", "R3", "R4"] as const;

export type ReasoningSubStep = {
  id: (typeof REASONING_SUB_STEP_IDS)[number];
  state: CaseStageState;
  label: string;
};

export const CASE_PANEL_WAIT_STAGE: Record<"signal" | "graph" | "report" | "patient_context", CaseSessionStageName> = {
  signal: "signal",
  graph: "mapping",
  report: "report",
  patient_context: "context",
};

export const CASE_STAGE_LABEL: Record<CaseSessionStageName, string> = {
  signal: "Signal",
  delineation: "Delineation",
  mapping: "Mapping",
  context: "Context",
  math: "Math",
  reasoning: "Reasoning",
  report: "Report",
};

export const STAGE_LABEL_DELAY_MS = ANALYSIS_WINDOW_SECONDS * 1000;

export function emptyCaseSessionState(sessionId = ""): CaseSessionHookState {
  const stages = Object.fromEntries(
    CASE_SESSION_STAGES.map((name) => [name, { state: "queued" as const }]),
  ) as Record<string, CaseStageRow>;
  return {
    connected: false,
    status: "",
    seq: 0,
    sessionId,
    patientId: "",
    signalId: "",
    graphPath: "",
    stages,
    signalMeta: {},
    coveredRanges: [],
    report: { out_of_date: false, changes: [] },
    lastEvent: null,
    lastRunEndSample: null,
    live: false,
    reasoningRunId: null,
    patientContext: [],
    linkedMetrics: [],
    modelUnreachable: false,
    modelUnreachableNotice: null,
    patientContextMissing: false,
    inspectorRunId: null,
  };
}

export function applyCaseSessionSnapshot(
  current: CaseSessionHookState,
  snapshot: CaseSessionPublicState,
): CaseSessionHookState {
  const stages = { ...current.stages };
  for (const name of CASE_SESSION_STAGES) {
    const row = snapshot.stages?.[name];
    if (row) {
      stages[name] = { ...row };
    }
  }
  return {
    ...current,
    sessionId: snapshot.id,
    patientId: snapshot.patient_id,
    signalId: snapshot.signal_id,
    graphPath: snapshot.graph_path,
    status: snapshot.status,
    stages,
    signalMeta: { ...snapshot.signal },
    coveredRanges: [...(snapshot.covered_ranges ?? [])],
    report: {
      out_of_date: Boolean(snapshot.report?.out_of_date),
      changes: [...(snapshot.report?.changes ?? [])],
    },
    lastRunEndSample: snapshot.last_run_end_sample ?? current.lastRunEndSample,
    live: Boolean(snapshot.live),
    reasoningRunId: snapshot.reasoning_run_id ?? current.reasoningRunId,
    patientContext: snapshot.patient_context === undefined
      ? current.patientContext
      : parsePatientContext(snapshot.patient_context),
    linkedMetrics: Array.isArray(snapshot.linked_metrics)
      ? snapshot.linked_metrics.map((item) => String(item))
      : current.linkedMetrics,
    modelUnreachable: snapshot.model_unreachable === undefined
      ? current.modelUnreachable
      : Boolean(snapshot.model_unreachable),
    modelUnreachableNotice: snapshot.model_unreachable_notice === undefined
      ? current.modelUnreachableNotice
      : parseModelUnreachableNotice(snapshot.model_unreachable_notice),
    patientContextMissing: snapshot.patient_context_missing === undefined
      ? current.patientContextMissing
      : Boolean(snapshot.patient_context_missing),
    inspectorRunId: snapshot.inspector_run_id === undefined
      ? current.inspectorRunId
      : (snapshot.inspector_run_id || null),
  };
}

export function applyCaseSessionEvent(
  current: CaseSessionHookState,
  event: CaseSessionEvent,
): CaseSessionHookState {
  if (event.seq <= current.seq) {
    return current;
  }
  const stages = { ...current.stages };
  const previous = stages[event.stage] ?? { state: "queued" as const };
  stages[event.stage] = {
    ...previous,
    state: event.state,
    progress: event.progress ?? previous.progress,
    covered_ranges: event.covered_ranges ?? previous.covered_ranges,
    detail: event.detail !== undefined ? event.detail : previous.detail,
  };
  let signalMeta = current.signalMeta;
  if (event.stage === "signal" && event.state === "done" && event.detail && typeof event.detail === "object") {
    signalMeta = { ...signalMeta, ...(event.detail as Record<string, unknown>) };
  }
  let coveredRanges = current.coveredRanges;
  if (event.covered_ranges?.length) {
    coveredRanges = event.covered_ranges;
  } else if (event.stage === "delineation" && stages.delineation.covered_ranges?.length) {
    coveredRanges = stages.delineation.covered_ranges;
  }
  let report = current.report;
  if (event.stage === "report" && event.detail && typeof event.detail === "object") {
    const detail = event.detail as Record<string, unknown>;
    if (detail.out_of_date !== undefined || detail.changes !== undefined) {
      report = {
        out_of_date: Boolean(detail.out_of_date ?? report.out_of_date),
        changes: Array.isArray(detail.changes) ? (detail.changes as CaseSessionChange[]) : report.changes,
      };
    }
  }
  let lastRunEndSample = current.lastRunEndSample;
  let patientContext = current.patientContext;
  let linkedMetrics = current.linkedMetrics;
  let modelUnreachable = current.modelUnreachable;
  let modelUnreachableNotice = current.modelUnreachableNotice;
  let patientContextMissing = current.patientContextMissing;
  if (event.detail && typeof event.detail === "object" && !Array.isArray(event.detail)) {
    const detail = event.detail as Record<string, unknown>;
    const metrics = detail.linked_metrics;
    if (Array.isArray(metrics)) {
      linkedMetrics = metrics.map((item) => String(item));
    }
    if (detail.model_unreachable === true) {
      modelUnreachable = true;
    }
    if (detail.model_unreachable_notice !== undefined) {
      modelUnreachableNotice = parseModelUnreachableNotice(detail.model_unreachable_notice);
    }
    if (typeof detail.missing_context === "boolean") {
      patientContextMissing = detail.missing_context;
    }
  }
  if (event.stage === "mapping" && event.detail && typeof event.detail === "object") {
    const fields = (event.detail as Record<string, unknown>).fields;
    if (Array.isArray(fields)) {
      patientContext = parsePatientContext(fields);
    }
  }
  if (event.stage === "reasoning" && event.detail && typeof event.detail === "object") {
    const detail = event.detail as Record<string, unknown>;
    const scope = detail.scope && typeof detail.scope === "object"
      ? (detail.scope as Record<string, unknown>)
      : null;
    const ranges = Array.isArray(scope?.covered_ranges)
      ? (scope.covered_ranges as Array<{ start_sample: number; end_sample: number }>)
      : null;
    if (ranges?.length) {
      lastRunEndSample = Math.max(...ranges.map((row) => row.end_sample));
    }
  }
  return {
    ...current,
    connected: true,
    stages,
    signalMeta,
    coveredRanges,
    report,
    lastEvent: event,
    seq: event.seq,
    lastRunEndSample,
    patientContext,
    linkedMetrics,
    modelUnreachable,
    modelUnreachableNotice,
    patientContextMissing,
  };
}

export function parseReasoningSubSteps(detail: unknown): ReasoningSubStep[] {
  if (!detail || typeof detail !== "object") {
    return [];
  }
  const raw = (detail as Record<string, unknown>).sub_steps;
  if (!Array.isArray(raw)) {
    return [];
  }
  const steps: ReasoningSubStep[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") {
      continue;
    }
    const row = item as Record<string, unknown>;
    const id = String(row.id ?? "").trim();
    if (!REASONING_SUB_STEP_IDS.includes(id as (typeof REASONING_SUB_STEP_IDS)[number])) {
      continue;
    }
      const state = String(row.state ?? "queued") as CaseStageState;
      steps.push({
        id: id as (typeof REASONING_SUB_STEP_IDS)[number],
        state: state === "running" || state === "done" || state === "error" || state === "action_required"
          ? state
          : "queued",
      label: String(row.label ?? id),
    });
  }
  return steps;
}

export function contextTabsDone(detail: unknown): number | null {
  if (!detail || typeof detail !== "object" || Array.isArray(detail)) {
    return null;
  }
  const raw = (detail as Record<string, unknown>).tabs_done;
  if (typeof raw !== "number" || !Number.isFinite(raw)) {
    return null;
  }
  return raw;
}

export function parsePatientContext(raw: unknown): CaseSessionPatientField[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const fields: CaseSessionPatientField[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      continue;
    }
    const row = item as Record<string, unknown>;
    const id = typeof row.id === "string" ? row.id.trim() : "";
    if (!id) {
      continue;
    }
    const value = row.value;
    fields.push({
      id,
      value: typeof value === "string" || typeof value === "number" || typeof value === "boolean"
        ? value
        : value == null
          ? null
          : String(value),
    });
  }
  return fields;
}

export function mathVerdictsFromDetail(detail: unknown): MathVerdict[] {
  if (!detail || typeof detail !== "object") {
    return [];
  }
  const raw = (detail as Record<string, unknown>).candidates;
  if (!Array.isArray(raw)) {
    return [];
  }
  const rows: MathVerdict[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      continue;
    }
    const row = item as Record<string, unknown>;
    const id = String(row.id ?? row.diagnosis ?? "").trim();
    if (!id) {
      continue;
    }
    const confidence = row.confidence_value;
    rows.push({
      id,
      math_status: typeof row.math_status === "string" ? row.math_status : undefined,
      confidence_value:
        typeof confidence === "string" || typeof confidence === "number" || confidence == null
          ? confidence
          : String(confidence),
      missing_patient: row.missing_patient,
    });
  }
  return rows;
}

export function stageIsReady(stages: Record<string, CaseStageRow>, stage: CaseSessionStageName): boolean {
  const state = stages[stage]?.state;
  return state === "done" || state === "error";
}

export function stageHasContent(stages: Record<string, CaseStageRow> | undefined, stage: CaseSessionStageName): boolean {
  return stages?.[stage]?.state === "done";
}

export function mappingReviewOpen(stages: Record<string, CaseStageRow> | undefined): boolean {
  const state = stages?.mapping?.state;
  return state === "action_required" || state === "done" || state === "error";
}

/** Wiki tabs blocked on mapping while the clinician must finish mapping review. */
export function mappingClinicianWait(
  stages: Record<string, CaseStageRow> | undefined,
  requiredStage: CaseSessionStageName,
  panelKind?: string,
): boolean {
  if (requiredStage !== "mapping" || panelKind === "mapping_review") {
    return false;
  }
  return stages?.mapping?.state === "action_required";
}

export function mappingReviewCounts(detail: unknown): { escalated: number; decided: number } | null {
  if (!detail || typeof detail !== "object" || Array.isArray(detail)) {
    return null;
  }
  const record = detail as Record<string, unknown>;
  const escalated = record.escalated;
  const decided = record.decided;
  if (typeof escalated !== "number" && typeof decided !== "number") {
    return null;
  }
  return {
    escalated: typeof escalated === "number" && Number.isFinite(escalated) ? escalated : 0,
    decided: typeof decided === "number" && Number.isFinite(decided) ? decided : 0,
  };
}

export type CaseStagePlaceholderStatus = "loading" | "not_started" | "unavailable";

export function caseStagePlaceholderStatus(
  stages: Record<string, CaseStageRow> | undefined,
  stage: CaseSessionStageName,
): CaseStagePlaceholderStatus | null {
  const state = stages?.[stage]?.state;
  if (state === "done" || state === "action_required") {
    return null;
  }
  if (state === "running") {
    return "loading";
  }
  if (state === "error") {
    return "unavailable";
  }
  return "not_started";
}

export const CASE_STAGE_NOT_STARTED_HINT: Record<CaseSessionStageName, string> = {
  signal: "Appears after the case signal is loaded",
  delineation: "Appears after delineation",
  mapping: "Appears after mapping",
  context: "Appears after mapping",
  math: "Appears after mapping",
  reasoning: "Appears after you run reasoning",
  report: "Appears after you run reasoning",
};

export const CASE_STAGE_UNAVAILABLE_HINT = "Not available for this case";
export const MISSING_PATIENT_CONTEXT_LINE = "No patient context: the documents gave no values";
export const NO_EXTRA_CONTEXT_TABS_LINE = "No extra tabs were generated.";
export const CONTEXT_PAGE_LOAD_FAILED_PREFIX = "The page could not be loaded";
export const MODEL_UNREACHABLE_NOTICE = "Model unreachable";
export const MODEL_UNREACHABLE_FIX_HINT = "You can fix this";
export const MODEL_UNREACHABLE_WAIT_HINT = "Just wait";

export function parseModelUnreachableNotice(value: unknown): ModelUnreachableNoticeState | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  const record = value as Record<string, unknown>;
  const message = typeof record.message === "string" ? record.message.trim() : "";
  const cause = typeof record.cause === "string" ? record.cause.trim() : "";
  if (!message && !cause) {
    return null;
  }
  const status = record.status_code;
  return {
    cause: cause || "unknown",
    message: message || MODEL_UNREACHABLE_NOTICE,
    user_fixable: record.user_fixable === true,
    wait: record.wait === true,
    ...(typeof status === "number" ? { status_code: status } : {}),
  };
}

export function mappingMissingContext(stages: Record<string, CaseStageRow> | undefined): boolean {
  const detail = stages?.mapping?.detail;
  if (!detail || typeof detail !== "object" || Array.isArray(detail)) {
    return false;
  }
  return Boolean((detail as Record<string, unknown>).missing_context);
}

export function stageErrorReason(detail: unknown): string {
  if (!detail || typeof detail !== "object" || Array.isArray(detail)) {
    return "";
  }
  const record = detail as Record<string, unknown>;
  if (typeof record.error === "string" && record.error.trim()) {
    return record.error.trim();
  }
  const notice = parseModelUnreachableNotice(record.model_unreachable_notice);
  if (!notice?.message) {
    return "";
  }
  if (notice.user_fixable) {
    return notice.message.includes(MODEL_UNREACHABLE_FIX_HINT)
      ? notice.message
      : `${notice.message} ${MODEL_UNREACHABLE_FIX_HINT}`;
  }
  if (notice.wait) {
    return notice.message.includes(MODEL_UNREACHABLE_WAIT_HINT)
      ? notice.message
      : `${notice.message} ${MODEL_UNREACHABLE_WAIT_HINT}`;
  }
  return notice.message;
}

export function contextPageLoadFailedLine(detail: string): string {
  const reason = detail.trim();
  if (!reason) {
    return `${CONTEXT_PAGE_LOAD_FAILED_PREFIX}.`;
  }
  return `${CONTEXT_PAGE_LOAD_FAILED_PREFIX}: ${reason}`;
}
export const CASE_STAGE_LOADING_LABEL: Record<CaseSessionStageName, string> = {
  signal: "Loading the signal",
  delineation: "Running delineation",
  mapping: "Mapping patient values",
  context: "Making context tabs",
  math: "Running math",
  reasoning: "Running reasoning",
  report: "Making the report",
};

export function panelPlaceholderLabel(stage: CaseSessionStageName): string {
  return `Waiting for ${CASE_STAGE_LABEL[stage].toLowerCase()}…`;
}

export type CoveredRange = { start_sample: number; end_sample: number };

export function analysedEndSample(ranges: CoveredRange[]): number {
  if (!ranges.length) {
    return 0;
  }
  return Math.max(...ranges.map((row) => row.end_sample));
}

export function analysedHasGaps(ranges: CoveredRange[]): boolean {
  const ordered = [...ranges]
    .filter((row) => row.end_sample > row.start_sample)
    .sort((a, b) => a.start_sample - b.start_sample);
  if (!ordered.length) {
    return true;
  }
  const last = analysedEndSample(ordered);
  let cursor = 0;
  for (const row of ordered) {
    if (row.start_sample > cursor) {
      return true;
    }
    cursor = Math.max(cursor, row.end_sample);
  }
  return cursor < last;
}

export function runButtonEnabled(input: {
  live: boolean;
  stages: Record<string, CaseStageRow>;
  coveredRanges: CoveredRange[];
  samplingRate: number;
  lastRunEndSample: number | null;
}): boolean {
  const reasoningState = input.stages.reasoning?.state;
  if (reasoningState === "running") {
    return false;
  }
  if (input.live) {
    if (input.stages.mapping?.state !== "done") {
      return false;
    }
    if (analysedHasGaps(input.coveredRanges)) {
      return false;
    }
    const currentEnd = analysedEndSample(input.coveredRanges);
    if (currentEnd <= 0) {
      return false;
    }
    if (input.lastRunEndSample == null) {
      return true;
    }
    const needed = samplesForSeconds(ANALYSIS_WINDOW_SECONDS, input.samplingRate || 1);
    return currentEnd - input.lastRunEndSample >= needed;
  }
  return input.stages.delineation?.state === "done"
    && input.stages.mapping?.state === "done"
    && input.stages.math?.state === "done";
}
