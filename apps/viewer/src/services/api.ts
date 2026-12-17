import axios from "axios";

import { notifyCacheInputsChanged } from "../cacheInputEvents";
import { AXIOS_EVALUATE_TIMEOUT_MS } from "../analysisWindow";
import type {
  MappingReviewPayload,
  MappingReviewPick,
} from "../components/mapping/mappingReviewModel";
import type { CaseSessionReasoningAgent } from "../utils/uiPreferences";
import type {
  CaseSessionPublicState,
  CaseSessionRequestBody,
} from "../utils/caseSession";
import type {
  BookDiffPayload,
  BookFile,
  BookResponse,
  BuilderMemory,
  DelineationStrategiesResponse,
  DiagnosisTimelinePayload,
  DiagnosisRankingEntry,
  GraphResponse,
  RuleVisualization,
  SignalDataPayload,
  SignalEventLabel,
  SignalDelineateResponse,
  SignalEvaluationResponse,
  AnnotationsPutRequest,
  AnnotationsResponse,
  PatientListResponse,
  PatientRecord,
  SignalListResponse,
  SourcesResponse,
  DatasetImportResult,
  DatasetProblem,
  DatasetSummary,
  EvaluationAcceptedSetup,
  EvaluationCoverage,
  EvaluationRunTestPayload,
  SplitListResponse,
  SplitProposeResponse,
  SplitResolveResponse,
  EvaluationAgentsResponse,
  EvaluationCellsResponse,
  EvaluationJobAccepted,
  EvaluationPhaseCost,
  EvaluationRunPlanPreview,
  EvaluationRunRequest,
  EvaluationSummary,
  EvaluationTest,
  ReasoningJudgeListing,
  ReportBlock,
  PatientDraftBody,
  PatientValuesState,
  UpdateReportResult,
} from "../types";
import {
  migrateLlmUseCaseId,
  migrateLlmUseCaseModels,
} from "../utils/legacyKbKeys";
import { formatApiError } from "../utils/apiError";
import { normalizeUiPreferences, type UiPreferences } from "../utils/uiPreferences";

const baseURL =
  import.meta.env.VITE_API_BASE_URL?.trim() || "http://localhost:8000";

const client = axios.create({
  baseURL,
  timeout: 20000,
});

export async function fetchGraphStamp(graphPath: string): Promise<{ kb_hash: string; scripts_hash: string }> {
  const response = await client.get<{ kb_hash: string; scripts_hash: string }>("/api/graphs/stamp", {
    params: { path: graphPath },
  });
  return response.data;
}

export async function fetchGraphs(): Promise<string[]> {
  const response = await client.get<{ graphs: string[] }>("/api/graphs");
  return response.data.graphs;
}

export type ActiveKbResponse = {
  path: string;
  source: "stored" | "fallback";
  kb_id?: string;
};

export async function fetchActiveKb(): Promise<ActiveKbResponse> {
  const response = await client.get<ActiveKbResponse>("/api/active-kb");
  return response.data;
}

export async function saveActiveKb(path: string): Promise<ActiveKbResponse> {
  const response = await client.post<ActiveKbResponse>("/api/active-kb", { path });
  notifyCacheInputsChanged();
  return response.data;
}

export type DeleteKnowledgeBaseResponse = {
  path: string;
  graphs: string[];
};

export async function deleteKnowledgeBase(path: string): Promise<DeleteKnowledgeBaseResponse> {
  const response = await client.delete<DeleteKnowledgeBaseResponse>("/api/graphs", {
    params: { path },
  });
  notifyCacheInputsChanged();
  return response.data;
}

export async function fetchGraph(path: string): Promise<GraphResponse> {
  const response = await client.get<GraphResponse>("/api/graph", {
    params: { path },
  });
  return response.data;
}

export async function fetchSources(ids: string[]): Promise<SourcesResponse> {
  const response = await client.get<SourcesResponse>("/api/sources", {
    params: { ids: ids.join(",") },
  });
  return response.data;
}

export async function fetchBook(graphPath?: string): Promise<BookResponse> {
  const response = await client.get<BookResponse>("/api/book", {
    params: graphPath ? { path: graphPath } : undefined,
  });
  return response.data;
}

export async function fetchBookDiff(params: {
  fileName: string;
  leftVersion: string;
  rightVersion: string;
  sectionKeys?: string[];
}): Promise<BookDiffPayload> {
  const response = await client.post<BookDiffPayload>("/api/book/diff", {
    file_name: params.fileName,
    left_version: params.leftVersion,
    right_version: params.rightVersion,
    section_keys: params.sectionKeys ?? [],
  });
  return response.data;
}

export async function fetchSignals(): Promise<SignalListResponse> {
  const response = await client.get<SignalListResponse>("/api/signals");
  return response.data;
}

export async function fetchSignal(
  signalId: string,
  options?: { graphPath?: string; delineationStrategy?: string },
): Promise<SignalDataPayload> {
  const response = await client.get<SignalDataPayload>("/api/signal", {
    params: {
      signal_id: signalId,
      graph_path: options?.graphPath || undefined,
      delineation_strategy: options?.delineationStrategy || undefined,
    },
  });
  return response.data;
}

export type LivePlotModeName = "scroll" | "sweep";

export type LiveReplayBody = {
  record: string;
  speed?: number;
  chunk_seconds?: number;
  window_seconds?: number;
  reasoning_interval_seconds?: number;
  token_cap?: number | null;
  plot_mode?: LivePlotModeName;
  graph_path?: string | null;
  delineation_strategy?: string | null;
  patient_id?: string;
  reasoning_auto?: boolean;
  plot_interval_seconds?: number | null;
};

export type LivePublicState = {
  id: string;
  signal_id: string;
  status: string;
  samples_written: number;
  sampling_rate: number;
  tokens_used: number;
  token_cap: number | null;
  reasoning_auto: boolean;
  reasoning_paused?: "off" | "token_cap" | null;
  n_flushed?: number;
  flushed_seq?: number;
  plot_mode: LivePlotModeName;
  event_markers: SignalEventLabel[];
  timeline?: DiagnosisTimelinePayload | null;
  seq: number;
  append_only?: boolean;
  window?: { start_sample: number; end_sample: number } | null;
  ranking?: Array<Record<string, unknown>>;
  covered_ranges?: Array<{ start_sample: number; end_sample: number }>;
  last_run_end_sample?: number | null;
  last_reasoning_run_id?: string | null;
  run_ready?: boolean;
};

export type LiveSessionEvent = {
  id: string;
  signal_id: string;
  samples_written: number;
  new_beats: Array<{ start_sample: number; end_sample: number; r_peak: number | null }>;
  window: { start_sample: number; end_sample: number } | null;
  kind?: string;
  start_sample?: number;
  end_sample?: number;
  samples?: Record<string, number[]>;
  n_flushed?: number;
  ranking?: Array<Record<string, unknown>>;
  timeline?: DiagnosisTimelinePayload | null;
  timeline_delta?: {
    kind?: string;
    n_samples?: number;
    keep?: number;
    heartbeats_added?: DiagnosisTimelinePayload["heartbeats"];
    diagnoses?: DiagnosisTimelinePayload["diagnoses"];
    values_added?: DiagnosisTimelinePayload["values"];
    cached_ranges?: DiagnosisTimelinePayload["cached_ranges"];
  } | null;
  event_markers: SignalEventLabel[];
  tokens_used: number;
  token_cap: number | null;
  reasoning_auto: boolean;
  sampling_rate: number;
  plot_mode: LivePlotModeName;
  status: string;
  seq: number;
  covered_ranges?: Array<{ start_sample: number; end_sample: number }>;
  last_run_end_sample?: number | null;
  run_ready?: boolean;
};

export function liveEventsUrl(sessionId: string, since = 0): string {
  const base = baseURL.replace(/\/$/, "");
  return `${base}/api/live/${encodeURIComponent(sessionId)}/events?since=${since}`;
}

export async function startLiveReplay(body: LiveReplayBody): Promise<LivePublicState> {
  const response = await client.post<LivePublicState>("/api/live/replay", body);
  return response.data;
}

export async function fetchLiveSession(sessionId: string): Promise<LivePublicState> {
  const response = await client.get<LivePublicState>(`/api/live/${encodeURIComponent(sessionId)}`);
  return response.data;
}

export async function stopLiveSession(sessionId: string): Promise<LivePublicState> {
  const response = await client.post<LivePublicState>(`/api/live/${encodeURIComponent(sessionId)}/stop`);
  return response.data;
}

export async function setLiveReasoningAuto(sessionId: string, enabled: boolean): Promise<LivePublicState> {
  const response = await client.post<LivePublicState>(
    `/api/live/${encodeURIComponent(sessionId)}/reasoning-auto`,
    { enabled },
  );
  return response.data;
}

export async function startCaseSession(body: CaseSessionRequestBody): Promise<CaseSessionPublicState> {
  const response = await client.post<CaseSessionPublicState>("/api/case-sessions", body);
  return response.data;
}

export async function fetchCaseSession(sessionId: string): Promise<CaseSessionPublicState> {
  const response = await client.get<CaseSessionPublicState>(`/api/case-sessions/${encodeURIComponent(sessionId)}`);
  return response.data;
}

export async function fetchCaseSessionEvaluation(sessionId: string): Promise<{
  seq: number;
  signal: SignalDataPayload;
  rules: { visualization: RuleVisualization[] };
  ranking: DiagnosisRankingEntry[];
}> {
  const response = await client.get(`/api/case-sessions/${encodeURIComponent(sessionId)}/evaluation`);
  return response.data;
}

export async function runCaseSession(
  sessionId: string,
  options: { agent?: CaseSessionReasoningAgent; costLimitUsd?: number | null } = {},
): Promise<CaseSessionPublicState> {
  const body: { agent?: CaseSessionReasoningAgent; cost_limit_usd?: number | null } = {};
  if (options.agent) {
    body.agent = options.agent;
  }
  if (options.costLimitUsd !== undefined) {
    body.cost_limit_usd = options.costLimitUsd;
  }
  const response = await client.post<CaseSessionPublicState>(
    `/api/case-sessions/${encodeURIComponent(sessionId)}/run`,
    Object.keys(body).length ? body : undefined,
  );
  return response.data;
}

export async function fetchMappingReview(sessionId: string): Promise<MappingReviewPayload> {
  const response = await client.get<MappingReviewPayload>(
    `/api/case-sessions/${encodeURIComponent(sessionId)}/mapping-review`,
  );
  return response.data;
}

export async function saveMappingReviewDraft(
  sessionId: string,
  picks: MappingReviewPick[],
): Promise<MappingReviewPayload> {
  const response = await client.put<MappingReviewPayload>(
    `/api/case-sessions/${encodeURIComponent(sessionId)}/mapping-review/draft`,
    { picks },
  );
  return response.data;
}

export async function acceptMappingReview(
  sessionId: string,
  picks: MappingReviewPick[],
): Promise<CaseSessionPublicState> {
  const response = await client.post<CaseSessionPublicState>(
    `/api/case-sessions/${encodeURIComponent(sessionId)}/mapping-review/accept`,
    { picks },
  );
  return response.data;
}

export type EvaluationReviewState = "none" | "needs_review" | "stale" | "accepted" | "unavailable";

export type EvaluationReviewPayload = MappingReviewPayload & {
  review_state: EvaluationReviewState;
  type_changed?: boolean;
  review_digest?: string;
  blind?: boolean;
  record_id?: string;
};

export type EvaluationReviewList = {
  setup_id?: string | null;
  reviews: Record<string, { state: EvaluationReviewState; review_digest: string }>;
};

export async function fetchEvaluationReviews(setupId: string): Promise<EvaluationReviewList> {
  const response = await client.get<EvaluationReviewList>("/api/evaluation/reviews", {
    params: { setup_id: setupId },
  });
  return response.data;
}

export async function fetchEvaluationReview(
  setupId: string,
  signalId: string,
): Promise<EvaluationReviewPayload> {
  const response = await client.get<EvaluationReviewPayload>("/api/evaluation/review", {
    params: { setup_id: setupId, signal_id: signalId },
  });
  return response.data;
}

export async function saveEvaluationReviewDraft(
  setupId: string,
  signalId: string,
  picks: MappingReviewPick[],
): Promise<EvaluationReviewPayload> {
  const response = await client.put<EvaluationReviewPayload>(
    "/api/evaluation/review/draft",
    { picks },
    { params: { setup_id: setupId, signal_id: signalId } },
  );
  return response.data;
}

export async function acceptEvaluationReview(
  setupId: string,
  signalId: string,
  picks: MappingReviewPick[],
): Promise<EvaluationReviewPayload> {
  const response = await client.post<EvaluationReviewPayload>(
    "/api/evaluation/review/accept",
    { picks },
    { params: { setup_id: setupId, signal_id: signalId } },
  );
  return response.data;
}

export async function runLiveSession(sessionId: string): Promise<LivePublicState> {
  const response = await client.post<LivePublicState>(`/api/live/${encodeURIComponent(sessionId)}/run`);
  return response.data;
}

export function caseEventsUrl(sessionId: string, since = 0): string {
  const base = baseURL.replace(/\/$/, "");
  return `${base}/api/case-sessions/${encodeURIComponent(sessionId)}/events?since=${since}`;
}

export async function fetchDelineationStrategies(): Promise<DelineationStrategiesResponse> {
  const response = await client.get<DelineationStrategiesResponse>("/api/delineation/strategies");
  return response.data;
}

export async function uploadSignal(
  file: File,
  metadata: File,
  patientId: string,
  context?: File,
): Promise<{ signal_id: string; label: string; sampling_rate?: number; lead_order?: string[] }> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("metadata", metadata);
  if (context) {
    formData.append("context", context);
  }
  const response = await client.post<{
    signal_id: string;
    label: string;
    sampling_rate?: number;
    lead_order?: string[];
  }>("/api/signals/upload", formData, {
    params: { patient_id: patientId },
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });
  return response.data;
}

export async function fetchPatients(): Promise<PatientListResponse> {
  const response = await client.get<PatientListResponse>("/api/patients");
  return response.data;
}

export async function createPatient(name: string): Promise<Pick<PatientRecord, "id" | "name" | "kind">> {
  const response = await client.post<Pick<PatientRecord, "id" | "name" | "kind">>("/api/patients", { name });
  return response.data;
}

export async function renamePatient(patientId: string, name: string): Promise<Pick<PatientRecord, "id" | "name" | "kind">> {
  const response = await client.patch<Pick<PatientRecord, "id" | "name" | "kind">>(`/api/patients/${encodeURIComponent(patientId)}`, { name });
  return response.data;
}

export async function deletePatient(patientId: string): Promise<{ deleted: string }> {
  const response = await client.delete<{ deleted: string }>(`/api/patients/${encodeURIComponent(patientId)}`);
  return response.data;
}

export async function uploadPatientDocuments(
  patientId: string,
  files: File[],
): Promise<{ patient_id: string; documents: PatientRecord["documents"]; warnings: string[] }> {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const response = await client.post<{
    patient_id: string;
    documents: PatientRecord["documents"];
    warnings: string[];
  }>(`/api/patients/${encodeURIComponent(patientId)}/documents`, formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return response.data;
}

export async function savePatientDocumentText(
  patientId: string,
  link: string,
  text: string,
): Promise<{ patient_id: string; link: string; text: string }> {
  const response = await client.put<{ patient_id: string; link: string; text: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/documents/text`,
    { link, text },
  );
  return response.data;
}

export async function resetPatientDocumentText(
  patientId: string,
  link: string,
): Promise<{ patient_id: string; link: string; text: string }> {
  const response = await client.post<{ patient_id: string; link: string; text: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/documents/text/reset`,
    { link },
  );
  return response.data;
}

export async function deletePatientDocument(patientId: string, link: string): Promise<{ patient_id: string }> {
  const response = await client.delete<{ patient_id: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/documents`,
    { params: { link } },
  );
  return response.data;
}

export async function renamePatientDocument(
  patientId: string,
  link: string,
  name: string,
): Promise<{ patient_id: string; link: string; name: string }> {
  const response = await client.patch<{ patient_id: string; link: string; name: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/documents`,
    { link, name },
  );
  return response.data;
}

export async function renamePatientSignal(
  patientId: string,
  signalId: string,
  name: string,
): Promise<{ patient_id: string; signal_id: string; name: string }> {
  const response = await client.patch<{ patient_id: string; signal_id: string; name: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/signals`,
    { name },
    { params: { signal_id: signalId } },
  );
  return response.data;
}

export async function deletePatientSignal(
  patientId: string,
  signalId: string,
): Promise<{ deleted: string; patient_id: string }> {
  const response = await client.delete<{ deleted: string; patient_id: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/signals`,
    { params: { signal_id: signalId } },
  );
  return response.data;
}

export async function fetchSignalContext(
  patientId: string,
  signalId: string,
): Promise<{
  patient_id: string;
  signal_id: string;
  text: string;
  has_original: boolean;
  original_format?: string;
}> {
  const response = await client.get<{
    patient_id: string;
    signal_id: string;
    text: string;
    has_original: boolean;
    original_format?: string;
  }>(`/api/patients/${encodeURIComponent(patientId)}/signals/context`, {
    params: { signal_id: signalId },
  });
  return response.data;
}

export async function uploadSignalContext(
  patientId: string,
  signalId: string,
  file: File,
): Promise<{ patient_id: string; signal_id: string; has_context: boolean; text: string; warning: string }> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await client.post<{
    patient_id: string;
    signal_id: string;
    has_context: boolean;
    text: string;
    warning: string;
  }>(`/api/patients/${encodeURIComponent(patientId)}/signals/context`, formData, {
    params: { signal_id: signalId },
    headers: { "Content-Type": "multipart/form-data" },
  });
  notifyCacheInputsChanged();
  return response.data;
}

export async function saveSignalContextText(
  patientId: string,
  signalId: string,
  text: string,
): Promise<{ patient_id: string; signal_id: string; text: string }> {
  const response = await client.put<{ patient_id: string; signal_id: string; text: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/signals/context/text`,
    { text },
    { params: { signal_id: signalId } },
  );
  notifyCacheInputsChanged();
  return response.data;
}

export async function resetSignalContextText(
  patientId: string,
  signalId: string,
): Promise<{ patient_id: string; signal_id: string; text: string }> {
  const response = await client.post<{ patient_id: string; signal_id: string; text: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/signals/context/text/reset`,
    undefined,
    { params: { signal_id: signalId } },
  );
  notifyCacheInputsChanged();
  return response.data;
}

export async function deleteSignalContext(
  patientId: string,
  signalId: string,
): Promise<{ deleted: string; patient_id: string }> {
  const response = await client.delete<{ deleted: string; patient_id: string }>(
    `/api/patients/${encodeURIComponent(patientId)}/signals/context`,
    { params: { signal_id: signalId } },
  );
  notifyCacheInputsChanged();
  return response.data;
}

export async function fetchSignalAnnotations(
  patientId: string,
  signalId: string,
): Promise<AnnotationsResponse> {
  const response = await client.get<AnnotationsResponse>(
    `/api/patients/${encodeURIComponent(patientId)}/signals/annotations`,
    { params: { signal_id: signalId } },
  );
  return response.data;
}

export async function saveSignalAnnotations(
  patientId: string,
  signalId: string,
  body: AnnotationsPutRequest,
): Promise<AnnotationsResponse> {
  const response = await client.put<AnnotationsResponse>(
    `/api/patients/${encodeURIComponent(patientId)}/signals/annotations`,
    body,
    { params: { signal_id: signalId } },
  );
  return response.data;
}

export function uploadedDocumentUrl(link: string): string {
  const name = link.split(/[/\\]/).pop() || link;
  return `${baseURL}/api/uploaded/documents/${encodeURIComponent(name)}`;
}

export async function fetchUploadedDocumentText(link: string): Promise<string> {
  const name = link.split(/[/\\]/).pop() || link;
  const response = await client.get<string>(`/api/uploaded/documents/${encodeURIComponent(name)}`, {
    responseType: "text",
    transformResponse: [(data: string) => data],
  });
  return typeof response.data === "string" ? response.data : String(response.data ?? "");
}

export async function fetchReasoningAgents(): Promise<Array<{ name: string; description: string }>> {
  const response = await client.get<{ agents: Array<{ name: string; description: string }> }>(
    "/api/reasoning/agents",
    { params: { preview: false } },
  );
  return response.data.agents ?? [];
}

export async function fetchLatestReasoningRun(params: {
  graphPath: string;
  recordingId: string;
}): Promise<{ id: string; status: string; agent: string } | null> {
  const response = await client.get<{ id: string; status: string; agent: string } | null>(
    "/api/reasoning/runs/latest",
    { params: { graph_path: params.graphPath, recording_id: params.recordingId } },
  );
  return response.data ?? null;
}

export async function fetchReasoningAgentCatalog(params?: {
  recordingId?: string | null;
  graph?: string | null;
  slotRange?: string;
  operatorGoal?: string;
}): Promise<{
  description: string;
  preview?: boolean;
  agents: BuilderAgent[];
}> {
  const response = await client.get<{ description: string; preview?: boolean; agents: BuilderAgent[] }>(
    "/api/reasoning/agents",
    {
      params: {
        recording_id: params?.recordingId ?? "",
        graph: params?.graph ?? "",
        slot_range: params?.slotRange ?? "",
        operator_goal: params?.operatorGoal ?? "",
      },
    },
  );
  return response.data;
}

export async function fetchReasoningRunAgentDocs(runId: string): Promise<BuilderAgent> {
  const response = await client.get<BuilderAgent>(
    `/api/reasoning/runs/${encodeURIComponent(runId)}/agent`,
  );
  return response.data;
}

export type ReasoningRunStatus = BuilderRunStatus;

export async function fetchReasoningRun(runId: string): Promise<ReasoningRunStatus> {
  const response = await client.get<ReasoningRunStatus>(`/api/reasoning/runs/${encodeURIComponent(runId)}`);
  return response.data;
}

export async function startReasoningRun(params: {
  agent?: string;
  graphRunKey: string;
  kind: string;
  dataset: string;
  name: string;
  recordingId?: string;
  graphPath?: string;
  slotRange?: string;
  operatorGoal?: string;
  costLimitUsd?: number | null;
}): Promise<{ id: string; status: string; agent?: string }> {
  const body: Record<string, unknown> = {
    graph_run_key: params.graphRunKey,
    kind: params.kind,
    dataset: params.dataset,
    name: params.name,
    recording_id: params.recordingId ?? "",
    graph_path: params.graphPath ?? "",
    slot_range: params.slotRange ?? "",
    operator_goal: params.operatorGoal ?? "",
    cost_limit_usd: params.costLimitUsd,
  };
  if (params.agent) {
    body.agent = params.agent;
  }
  const response = await client.post("/api/reasoning/runs", body);
  return response.data;
}

export async function continueReasoningRun(
  runId: string,
  params: { agent?: string; operatorGoal?: string } = {},
): Promise<{ id: string; status: string }> {
  const response = await client.post(`/api/reasoning/runs/${encodeURIComponent(runId)}/continue`, {
    agent: params.agent ?? "",
    operator_goal: params.operatorGoal ?? "",
  });
  return response.data;
}

export async function stopReasoningRun(
  runId: string,
  mode: "checkpoint" | "end_of_turn" | "immediate" = "end_of_turn",
): Promise<{ id: string; status: string }> {
  const response = await client.post(`/api/reasoning/runs/${encodeURIComponent(runId)}/stop`, { mode });
  return response.data;
}

export async function fetchReasoningHistory(
  path: string,
  checkpoint: number,
  fromTurn: number,
  toTurn: number,
): Promise<{ turns: BuilderHistoryTurn[]; checkpoint: number; from_turn: number; to_turn: number }> {
  const response = await client.get("/api/reasoning/history", {
    params: { path, checkpoint, from_turn: fromTurn, to_turn: toTurn },
  });
  return response.data;
}

export async function fetchReasoningTurnContext(
  path: string,
  checkpoint: number,
  turn: number,
): Promise<BuilderTurnContext> {
  const response = await client.get("/api/reasoning/turn-context", {
    params: { path, checkpoint, turn },
  });
  return response.data;
}

export type ReasoningMemoryPayload = {
  memory: Array<{ category?: string; note: string }>;
  tasks: Array<{ id: string; text?: string; title?: string; status: string }>;
};

export async function fetchReasoningMemory(path: string): Promise<ReasoningMemoryPayload> {
  const response = await client.get<ReasoningMemoryPayload>("/api/reasoning/memory", { params: { path } });
  return {
    memory: response.data.memory ?? [],
    tasks: response.data.tasks ?? [],
  };
}

export type ReasoningCoverageLedgerRow = {
  diagnosis?: string;
  id?: string;
  status?: string;
  decided_by?: string;
  math_status?: string;
};

export type ReasoningCoverageSectionVisit = {
  file_name: string;
  version: string;
  sections: Array<{
    index: number;
    title: string;
    source_id: string;
    write_count: number;
    writes?: unknown[];
  }>;
};

export async function fetchReasoningCoverage(path: string): Promise<{
  ledger_rows: ReasoningCoverageLedgerRow[];
  section_visits: ReasoningCoverageSectionVisit[];
}> {
  const response = await client.get("/api/reasoning/coverage", { params: { path } });
  return {
    ledger_rows: response.data.ledger_rows ?? [],
    section_visits: response.data.section_visits ?? [],
  };
}

export type ReasoningCasePayload = {
  signal_id: string;
  graph_path: string;
  slot_range: string;
  evaluability: Record<string, unknown>;
  case_facts: string[];
  candidates: Array<{ id?: string; name?: string; math_status?: string }>;
  patient_fields: { available?: string[]; missing?: string[] };
  documents: Array<{ id?: string; name?: string } | string>;
};

export async function fetchReasoningCase(path: string): Promise<ReasoningCasePayload> {
  const response = await client.get<ReasoningCasePayload>("/api/reasoning/case", { params: { path } });
  return response.data;
}

export type ReasoningWikiTarget = {
  type: string;
  id: string;
};

export type ReasoningReportWidget = {
  raw: string;
  not_measured?: boolean;
  block: ReportBlock;
  wiki?: ReasoningWikiTarget;
  wiki_targets?: ReasoningWikiTarget[];
};

export type ReasoningReportFold = {
  id: string;
  title?: string;
  body?: string;
  open?: boolean;
  folds?: ReasoningReportFold[];
  widgets?: ReasoningReportWidget[];
  markdown?: string;
  wiki?: ReasoningWikiTarget;
  wiki_targets?: ReasoningWikiTarget[];
  items?: ReasoningReportChangeItem[];
};

export type ReasoningReportChangeItemKind = "feature" | "fiducial" | "rule" | "qualifier";

export type ReasoningReportChangeItem = {
  kind: ReasoningReportChangeItemKind;
  changed_result?: boolean;
  wiki?: ReasoningWikiTarget;
  wiki_targets?: ReasoningWikiTarget[];
  [key: string]: unknown;
};

export type ReasoningReportNotAssessedItem = {
  kind: "not_assessed";
  diagnosis?: string;
  label?: string;
  reason?: string;
  serious?: boolean;
  missing_fields?: string[];
};

export type ReasoningMeasurementStatus =
  | "normal"
  | "abnormal"
  | "not_measured"
  | "not_computed"
  | "not_assessed"
  | "needs_source"
  | "implausible";

export type ReasoningReportMeasurementLeadItem = {
  id?: string;
  lead?: string;
  value?: number;
  n?: number;
  unit?: string;
};

export type ReasoningReportMeasurementItem = {
  id: string;
  label?: string;
  status: ReasoningMeasurementStatus;
  display?: string;
  unit?: string;
  value?: number | null;
  n?: number;
  leads?: ReasoningReportMeasurementLeadItem[];
  cutoff?: number | null;
  cutoff_source?: string;
  cutoff_note?: string;
};

export type ReasoningReportSection = {
  id: string;
  owner?: string;
  title?: string;
  body?: string;
  markdown?: string;
  folds?: ReasoningReportFold[];
  items?: (ReasoningReportNotAssessedItem | ReasoningReportChangeItem | ReasoningReportMeasurementItem)[];
  fold_target?: string;
  open?: boolean;
  unresolved_refs?: string[];
  word_count?: number;
  widgets?: ReasoningReportWidget[];
  wiki?: ReasoningWikiTarget;
  wiki_targets?: ReasoningWikiTarget[];
};

export type ReasoningReportDocument = {
  schema_version?: number;
  sections?: ReasoningReportSection[];
  decision_changes?: ReasoningDecisionChange[];
};

export type ReasoningCodeChecks = {
  schema_version?: number;
  by_evidence_id?: Record<string, Record<string, unknown>>;
  by_embed?: Record<string, Record<string, unknown>>;
};

export type ReasoningReportPayload = {
  origin?: string;
  submitted: boolean;
  draft: boolean;
  sections: Record<string, unknown>;
  status?: string;
  document?: ReasoningReportDocument | null;
  code_checks?: ReasoningCodeChecks | null;
  incomplete?: boolean;
  fallback_reason?: string;
  stop_reason?: string;
};

export async function fetchReasoningReport(path: string): Promise<ReasoningReportPayload> {
  const response = await client.get<ReasoningReportPayload>("/api/reasoning/report", { params: { path } });
  return response.data;
}

export type WikiBlockKind =
  | "facts"
  | "links"
  | "value"
  | "rule_result"
  | "document_span"
  | "widget"
  | "text"
  | "generated_text"
  | "table"
  | "trend"
  | "med_timeline"
  | "quotes"
  | "changes"
  | "patient_evidence";

export type WikiChangeKind = ReasoningReportChangeItemKind;

export type WikiChangeSignalTarget = ReasoningWikiTarget & {
  lead?: string;
  beat?: number;
  beats?: string | number;
};

export type WikiChangeItem = {
  id: string;
  kind: WikiChangeKind | string;
  target: string;
  old?: unknown;
  new?: unknown;
  reason?: string;
  wiki?: ReasoningWikiTarget;
  wiki_targets?: ReasoningWikiTarget[];
  affected?: string[];
  signal?: WikiChangeSignalTarget;
};

export type WikiFactItem = {
  key: string;
  value: unknown;
};

export type WikiLinkItem = {
  type: string;
  id: string;
  label?: string;
  relation?: string;
  direction?: string;
  highlights?: Array<{ start?: number; end?: number }>;
};

export type WikiContextRow = {
  record_id?: string;
  date?: string | null;
  value?: string | number | null;
  unit?: string;
  metric?: string;
  drug?: string;
  dose?: string;
  start?: string | null;
  stop?: string | null;
  quote?: string;
  span?: { doc_id?: string; start?: number; end?: number } | null;
  at?: string;
  label?: string;
  ordinal?: number;
  window?: number | null;
  [key: string]: unknown;
};

export type WikiBlock = {
  id: string;
  kind: WikiBlockKind;
  items?: WikiFactItem[] | WikiLinkItem[] | WikiContextRow[] | WikiChangeItem[];
  correction_entry_ids?: string[];
  relation?: string;
  value?: unknown;
  unit?: string;
  text?: string;
  widget?: string;
  highlights?: Array<{ start?: number; end?: number }>;
  status?: string;
  scope?: string;
  output_runs?: string;
  formula?: string;
  name?: string;
  present?: boolean;
  points?: unknown;
  columns?: string[];
  rows?: WikiContextRow[];
  metric?: string;
  feature?: string;
  range?: string;
  events?: Array<{ at?: string; label?: string }>;
  withheld?: boolean;
  note?: string;
  check_errors?: string[];
  valid?: boolean;
  from_case?: boolean;
  [key: string]: unknown;
};

export type WikiPagePayload = {
  type: string;
  id: string;
  title: string;
  blocks: WikiBlock[];
};

function wikiPagePath(pageType: string, nodeId: string): string {
  const typeSeg = encodeURIComponent(pageType);
  const idSeg = String(nodeId)
    .split("/")
    .map((part) => encodeURIComponent(part))
    .join("/");
  return `/api/wiki/${typeSeg}/${idSeg}`;
}

export async function fetchWikiPage(
  pageType: string,
  nodeId: string,
  params?: { graph?: string; run?: string; session?: string; audience?: "clinician" | "developer" },
): Promise<WikiPagePayload> {
  const response = await client.get<WikiPagePayload>(wikiPagePath(pageType, nodeId), {
    params: {
      graph: params?.graph || undefined,
      run: params?.run || undefined,
      session: params?.session || undefined,
      audience: params?.audience || "clinician",
    },
  });
  return response.data;
}

export type WikiIndexRow = {
  type: string;
  id: string;
  title: string;
  aliases: string[];
  status: "ready" | "pending";
  stage?: string;
};

export async function fetchWikiIndex(params: {
  graph: string;
  session?: string;
}): Promise<WikiIndexRow[]> {
  const response = await client.get<WikiIndexRow[]>("/api/wiki/index", {
    params: {
      graph: params.graph,
      session: params.session || undefined,
    },
  });
  return response.data;
}

export type ReasoningDecisionChange = {
  diagnosis: string;
  from?: string;
  to?: string;
  by?: string;
};

export async function fetchReasoningDecisionChanges(path: string): Promise<{
  decision_changes: ReasoningDecisionChange[];
}> {
  const response = await client.get("/api/reasoning/decision-changes", { params: { path } });
  return response.data;
}

export type ReasoningWorkerEvent = import("../utils/reasoningWorkers").ReasoningWorkerEvent;
export type ReasoningWorkerRow = import("../utils/reasoningWorkers").ReasoningWorkerRow;
export type ReasoningWaitEdge = import("../utils/reasoningWorkers").ReasoningWaitEdge;
export type ReasoningWorkerIndex = import("../utils/reasoningWorkers").ReasoningWorkerIndex;

export async function fetchReasoningWorkers(path: string): Promise<ReasoningWorkerIndex> {
  const response = await client.get<ReasoningWorkerIndex>("/api/reasoning/workers", { params: { path } });
  return response.data;
}

export async function setReasoningApplied(params: {
  graphPath: string;
  signalId: string;
  applied: "math" | "reasoning";
  delineationStrategy?: string;
}): Promise<{ applied: string; log?: import("../types").ReasoningLog | null }> {
  const response = await client.post("/api/signals/reason/applied", {
    graph_path: params.graphPath,
    signal_id: params.signalId,
    applied: params.applied,
    delineation_strategy: params.delineationStrategy,
  });
  return response.data;
}

export async function fetchDiagnosisRuleCache(params: {
  graphPath: string;
  patientId: string;
}): Promise<string[]> {
  const response = await client.get<{ signal_ids: string[] }>("/api/diagnosis/rule-cache", {
    params: { graph_path: params.graphPath, patient_id: params.patientId },
  });
  return response.data.signal_ids ?? [];
}

export async function clearDiagnosisRuleCache(params: {
  graphPath: string;
  patientId: string;
  signalId: string;
}): Promise<{ deleted_rules: number }> {
  const response = await client.post<{ deleted_rules: number }>(
    "/api/diagnosis/rule-cache/clear",
    null,
    {
      params: {
        graph_path: params.graphPath,
        patient_id: params.patientId,
        signal_id: params.signalId,
      },
    },
  );
  notifyCacheInputsChanged();
  return response.data;
}

export async function resetSignalCache(signalId: string): Promise<{ deleted_delineation: number; deleted_rules: number }> {
  const response = await client.post<{ deleted_delineation: number; deleted_rules: number }>(
    "/api/signals/reset-cache",
    null,
    { params: { signal_id: signalId } },
  );
  return response.data;
}

export async function delineateSignal(params: {
  signalId: string;
  delineationStrategy?: string;
  windowStartSample?: number;
  windowEndSample?: number;
}): Promise<SignalDelineateResponse> {
  const response = await client.post<SignalDelineateResponse>(
    "/api/signals/delineate",
    {
      signal_id: params.signalId,
      delineation_strategy: params.delineationStrategy,
      window_start_sample: params.windowStartSample,
      window_end_sample: params.windowEndSample,
    },
    { timeout: AXIOS_EVALUATE_TIMEOUT_MS },
  );
  return response.data;
}

export async function evaluateSignal(params: {
  graphPath: string;
  signalId: string;
  delineationStrategy?: string;
  windowStartSample?: number;
  windowEndSample?: number;
  reasoningAgent?: boolean;
  patientValues?: Record<string, string | number | boolean>;
  acceptSession?: boolean;
}): Promise<SignalEvaluationResponse> {
  const response = await client.post<SignalEvaluationResponse>(
    "/api/signals/evaluate",
    {
      graph_path: params.graphPath,
      signal_id: params.signalId,
      delineation_strategy: params.delineationStrategy,
      window_start_sample: params.windowStartSample,
      window_end_sample: params.windowEndSample,
      reasoning_agent: params.reasoningAgent ?? false,
      accept_session: params.acceptSession ?? false,
      ...(params.patientValues !== undefined ? { patient_values: params.patientValues } : {}),
    },
    { timeout: AXIOS_EVALUATE_TIMEOUT_MS },
  );
  return response.data;
}

export type PatientQuoteSpan = {
  doc_id: string;
  start: number;
  end: number;
};

export type PatientAssignment = {
  node_name: string;
  label: string;
  datatype: string;
  subject_key: string;
  description: string;
  value: string | number | boolean | null;
  quotes: string[];
  spans?: PatientQuoteSpan[];
  status?: "found" | "not_found" | "dropped";
  reason?: string;
};

export const PATIENT_RECORDS_MISSING_MESSAGE = "re-run extraction to build records";

export type PatientLabRecord = {
  metric: string;
  value: string | number | null;
  unit: string;
  date: string | null;
  quote: string;
  span?: PatientQuoteSpan | null;
};

export type PatientMedRecord = {
  drug: string;
  dose: string;
  start: string | null;
  stop: string | null;
  quote: string;
  span?: PatientQuoteSpan | null;
};

export type PatientVisitRecord = {
  date: string | null;
  observation: string;
  quote: string;
  span?: PatientQuoteSpan | null;
};

export type PatientFlaggedConcept = {
  concept: string;
  quote: string;
  span?: PatientQuoteSpan | null;
};

export type PatientTypedRecords = {
  labs: PatientLabRecord[];
  meds: PatientMedRecord[];
  visits: PatientVisitRecord[];
};

export type PatientRecordsResponse = {
  records: PatientTypedRecords | null;
  flagged: PatientFlaggedConcept[];
};

export async function fetchPatientRecords(params: {
  patientId: string;
  signalId: string;
  graphPath?: string;
}): Promise<PatientRecordsResponse> {
  const response = await client.get<PatientRecordsResponse>(
    `/api/patients/${encodeURIComponent(params.patientId)}/records`,
    {
      params: {
        signal: params.signalId,
        ...(params.graphPath ? { graph_path: params.graphPath } : {}),
      },
    },
  );
  return response.data;
}

export async function assignPatientValues(params: {
  graphPath: string;
  patientId: string;
  signalId: string;
  costLimitUsd?: number | null;
}): Promise<{ assignments: PatientAssignment[] }> {
  const response = await client.post<{ assignments: PatientAssignment[] }>(
    "/api/diagnosis/assign-patient",
    {
      graph_path: params.graphPath,
      patient_id: params.patientId,
      signal_id: params.signalId,
      cost_limit_usd: params.costLimitUsd,
    },
    { timeout: AXIOS_EVALUATE_TIMEOUT_MS },
  );
  return response.data;
}

export async function fetchPatientAssignmentCache(params: {
  graphPath: string;
  patientId: string;
  signalId: string;
}): Promise<{ assignments: PatientAssignment[] } | null> {
  const response = await client.get<{ assignments: PatientAssignment[] | null }>(
    "/api/diagnosis/assign-patient",
    {
      params: {
        graph_path: params.graphPath,
        patient_id: params.patientId,
        signal_id: params.signalId,
      },
    },
  );
  const payload = response.data;
  if (payload == null || payload.assignments == null) {
    return null;
  }
  return { assignments: payload.assignments };
}

export async function savePatientAssignmentCache(params: {
  graphPath: string;
  patientId: string;
  signalId: string;
  assignments: PatientAssignment[];
}): Promise<{ assignments: PatientAssignment[] }> {
  const response = await client.put<{ assignments: PatientAssignment[] }>(
    "/api/diagnosis/assign-patient",
    {
      graph_path: params.graphPath,
      patient_id: params.patientId,
      signal_id: params.signalId,
      assignments: params.assignments,
    },
  );
  return response.data;
}

export async function fetchUiPreferences(): Promise<UiPreferences> {
  const response = await client.get<Partial<UiPreferences>>("/api/ui-preferences");
  return normalizeUiPreferences(response.data);
}

export async function saveUiPreferences(
  updates: Partial<UiPreferences>,
): Promise<UiPreferences> {
  const response = await client.put<Partial<UiPreferences>>("/api/ui-preferences", updates);
  return normalizeUiPreferences(response.data);
}

export async function fetchEvaluationTests(): Promise<{ tests: EvaluationTest[] }> {
  const response = await client.get<{ tests: EvaluationTest[] }>("/api/evaluation/tests");
  return response.data;
}

export async function fetchEvaluationDatasets(): Promise<{ datasets: DatasetSummary[]; format_help?: string }> {
  const response = await client.get<{ datasets: DatasetSummary[]; format_help?: string }>("/api/evaluation/datasets");
  return response.data;
}

export async function fetchEvaluationCoverage(
  kb: string,
  datasets: string[],
): Promise<EvaluationCoverage> {
  const response = await client.get<EvaluationCoverage>("/api/evaluation/coverage", {
    params: { kb, datasets: datasets.join(",") },
  });
  return response.data;
}

export async function uploadEvaluationDataset(file: File): Promise<DatasetImportResult> {
  const formData = new FormData();
  formData.append("file", file);
  try {
    const response = await client.post<{ dataset: DatasetSummary; warnings?: DatasetProblem[] }>(
      "/api/evaluation/datasets",
      formData,
      {
        headers: {
          "Content-Type": "multipart/form-data",
        },
      },
    );
    return {
      ok: true,
      status: response.status,
      dataset: response.data.dataset,
      errors: [],
      warnings: response.data.warnings ?? [],
    };
  } catch (error) {
    if (axios.isAxiosError(error) && error.response) {
      const payload = error.response.data as {
        errors?: DatasetProblem[];
        warnings?: DatasetProblem[];
      } | undefined;
      const errors = Array.isArray(payload?.errors) ? payload.errors : [];
      const warnings = Array.isArray(payload?.warnings) ? payload.warnings : [];
      return {
        ok: false,
        status: error.response.status,
        errors: errors.length ? errors : [{ path: "", message: formatApiError(error) }],
        warnings,
      };
    }
    throw error;
  }
}

export async function fetchDatasetSplits(dataset: string): Promise<SplitListResponse> {
  const response = await client.get<SplitListResponse>(
    `/api/evaluation/datasets/${encodeURIComponent(dataset)}/splits`,
  );
  return response.data;
}

export async function proposeDatasetSplit(
  dataset: string,
  column: string,
  heldOutValues: string[],
): Promise<SplitProposeResponse> {
  const response = await client.post<SplitProposeResponse>(
    `/api/evaluation/datasets/${encodeURIComponent(dataset)}/splits/propose`,
    { column, held_out_values: heldOutValues },
  );
  return response.data;
}

export async function saveDatasetSplit(
  dataset: string,
  body: { tune: string[]; held_out: string[]; made_from?: { column: string; held_out_values: string[] } | null; note?: string },
): Promise<{ version: string }> {
  const response = await client.post<{ version: string }>(
    `/api/evaluation/datasets/${encodeURIComponent(dataset)}/splits`,
    body,
  );
  return response.data;
}

export async function resolveEvaluationSplits(
  splits: Record<string, string | null>,
): Promise<SplitResolveResponse> {
  const response = await client.post<SplitResolveResponse>("/api/evaluation/splits/resolve", { splits });
  return response.data;
}

export async function fetchEvaluationCells(delineator?: string): Promise<EvaluationCellsResponse> {
  const response = await client.get<EvaluationCellsResponse>("/api/evaluation/cells", {
    params: { delineator: delineator || undefined },
  });
  return response.data;
}

export async function fetchEvaluationPlan(body: EvaluationRunRequest): Promise<EvaluationRunPlanPreview> {
  const response = await client.post<EvaluationRunPlanPreview>("/api/evaluation/plan", body);
  return response.data;
}

export async function fetchEvaluationAgents(): Promise<EvaluationAgentsResponse> {
  const response = await client.get<EvaluationAgentsResponse>("/api/evaluation/agents");
  return response.data;
}

export async function fetchEvaluationSetup(): Promise<
  EvaluationAcceptedSetup | { setup: null; kb?: string; kb_hash?: string }
> {
  const response = await client.get<EvaluationAcceptedSetup | { setup: null; kb?: string; kb_hash?: string }>(
    "/api/evaluation/setup",
  );
  return response.data;
}

export async function putEvaluationSetup(
  body: {
    agents: Record<string, { version: string; model: string }>;
    delineator?: string | null;
    reasoning?: boolean;
    preclose_enabled?: boolean;
    dataset_namespace?: string;
    cohort_record_ids?: string[];
    execution_profile?: string;
    split_id?: string | null;
    split_fingerprint?: string | null;
  },
): Promise<EvaluationAcceptedSetup> {
  const response = await client.put<EvaluationAcceptedSetup>("/api/evaluation/setup", body);
  return response.data;
}

export async function fetchEvaluationCost(): Promise<EvaluationPhaseCost> {
  const response = await client.get<EvaluationPhaseCost>("/api/evaluation/cost");
  return response.data;
}

export async function fetchEvaluations(kb?: string): Promise<{ evaluations: EvaluationSummary[] }> {
  const response = await client.get<{ evaluations: EvaluationSummary[] }>("/api/evaluation/runs", {
    params: { kb: kb || undefined },
  });
  return response.data;
}

export async function fetchEvaluation(folder: string): Promise<EvaluationSummary> {
  const response = await client.get<EvaluationSummary>("/api/evaluation/runs/show", {
    params: { folder },
  });
  return response.data;
}

export async function fetchEvaluationRunTest(
  folder: string,
  signalId: string,
): Promise<EvaluationRunTestPayload> {
  const response = await client.get<EvaluationRunTestPayload>("/api/evaluation/runs/test", {
    params: { folder, signal_id: signalId },
  });
  return response.data;
}

export async function fetchEvaluationJudge(folder: string): Promise<ReasoningJudgeListing> {
  const response = await client.get<ReasoningJudgeListing>("/api/evaluation/judge", {
    params: { folder },
  });
  return response.data;
}

export async function startEvaluation(
  body: EvaluationRunRequest,
): Promise<EvaluationSummary | EvaluationJobAccepted> {
  const response = await client.post<EvaluationSummary | EvaluationJobAccepted>(
    "/api/evaluation/runs",
    body,
    { timeout: AXIOS_EVALUATE_TIMEOUT_MS },
  );
  return response.data;
}

export type ExtractorSource = {
  name: string;
  original: string | null;
  original_kind: string | null;
  original_format?: string | null;
  versions: string[];
  latest_version: string | null;
  has_documents: boolean;
};

export type ExtractorCostPoint = {
  at?: string;
  usd: number | null;
  usd_cumulative: number | null;
  prompt_tokens?: number;
  completion_tokens?: number;
  phase?: string;
};

export type ExtractorRunStatus = {
  id: string;
  package: string;
  version: string;
  status: string;
  mode?: "toc" | "extract" | string;
  progress: { phase?: string; pages_done?: number; pages_total?: number };
  error?: string | null;
  cost: {
    points: ExtractorCostPoint[];
    cost_known: boolean;
    total_usd: number | null;
    prompt_tokens: number;
    completion_tokens: number;
  };
};

export type LlmUseCase = {
  id: string;
  label: string;
  description: string;
  catalog?: "chat" | "vision";
  empty_means_default?: boolean;
};

export type LlmSettings = {
  provider: "openrouter" | "local";
  local_base: string;
  local_api_key: string;
  default_model: string;
  models: Record<string, string>;
  favorites: string[];
  embedding_model?: string;
  openrouter_base: string;
  openrouter_key_set: boolean;
  use_cases: LlmUseCase[];
};

export type LlmCatalogModel = {
  id: string;
  name: string;
  description: string;
  context_length: number | null;
  max_completion_tokens: number | null;
  pricing_prompt_per_million: number | null;
  pricing_completion_per_million: number | null;
  /** USD per input image, when OpenRouter lists one. */
  pricing_image_per_image?: number | null;
  input_modalities: string[];
  output_modalities: string[];
  tokenizer: string | null;
  instruct_type: string | null;
  reasoning: boolean;
  owned_by: string | null;
  /** "yes" when image input is known; "unknown" when a local server did not say. */
  image_support?: "yes" | "unknown";
};

function normalizeLlmSettings(data: LlmSettings): LlmSettings {
  return {
    ...data,
    models: migrateLlmUseCaseModels(data.models),
    use_cases: (data.use_cases ?? []).map((item) => ({
      ...item,
      id: migrateLlmUseCaseId(item.id),
    })),
  };
}

export async function fetchLlmSettings(): Promise<LlmSettings> {
  const response = await client.get("/api/llm-settings");
  return normalizeLlmSettings(response.data);
}

export async function saveLlmSettings(payload: {
  provider: "openrouter" | "local";
  local_base: string;
  local_api_key: string;
  default_model: string;
  models: Record<string, string>;
  favorites: string[];
  embedding_model?: string;
}): Promise<LlmSettings> {
  const response = await client.put("/api/llm-settings", {
    ...payload,
    models: migrateLlmUseCaseModels(payload.models),
  });
  return normalizeLlmSettings(response.data);
}

export async function fetchLlmModels(payload?: {
  provider?: "openrouter" | "local";
  base_url?: string;
  api_key?: string;
}): Promise<{ provider: string; base_url: string; models: LlmCatalogModel[] }> {
  const response = await client.post("/api/llm-models", payload ?? {});
  return response.data;
}

export type LlmVisionCatalog = {
  models: LlmCatalogModel[];
  fetched_at: number | null;
  cached: boolean;
  stale: boolean;
  offline: boolean;
  error: { code?: string; title?: string; message?: string; steps?: string[] } | null;
  current: { saved: string; effective: string; default_model: string };
  ttl_seconds: number;
  provider?: "openrouter" | "local";
  base_url?: string;
};

/** Image models for source vision. Local uses the saved server; OpenRouter is cached. */
export async function fetchLlmVisionModels(refresh = false): Promise<LlmVisionCatalog> {
  const response = await client.get<LlmVisionCatalog>("/api/llm-vision-models", {
    params: refresh ? { refresh: true } : undefined,
  });
  return response.data;
}

export async function fetchExtractorSources(): Promise<ExtractorSource[]> {
  const response = await client.get<{ sources: ExtractorSource[] }>("/api/extractor/sources");
  return response.data.sources;
}

export async function uploadExtractorSource(file: File): Promise<ExtractorSource> {
  const body = new FormData();
  body.append("file", file);
  const response = await client.post<ExtractorSource>("/api/extractor/upload", body);
  return response.data;
}

export function extractorFileUrl(name: string, page?: number): string {
  const url = `${baseURL}/api/extractor/sources/${encodeURIComponent(name)}/file`;
  return page && page > 0 ? `${url}#page=${page}` : url;
}

export type ExtractorPromptFile = {
  path: string;
  title: string;
  group: "readme" | "prompts" | "skills" | "other" | string;
};

export type ExtractorPrompt = {
  filename: string;
  path: string;
  files: string[];
  tree: ExtractorPromptFile[];
  text: string;
  exists: boolean;
  version: string;
};

export async function fetchExtractorPrompt(
  name: string,
  version?: string,
  filename?: string,
): Promise<ExtractorPrompt> {
  const response = await client.get(`/api/extractor/sources/${encodeURIComponent(name)}/prompt`, {
    params: {
      ...(version ? { version } : {}),
      ...(filename ? { path: filename } : {}),
    },
  });
  return response.data;
}

export async function saveExtractorPrompt(
  name: string,
  text: string,
  version?: string,
  filename?: string,
): Promise<ExtractorPrompt> {
  const response = await client.put(`/api/extractor/sources/${encodeURIComponent(name)}/prompt`, {
    text,
    version,
    path: filename,
  });
  return response.data;
}

export async function resetExtractorPrompt(
  name: string,
  version?: string,
  filename?: string,
): Promise<ExtractorPrompt> {
  const response = await client.post(
    `/api/extractor/sources/${encodeURIComponent(name)}/prompt/reset`,
    { version, path: filename },
  );
  return response.data;
}

export async function editExtractorPrompt(
  name: string,
  message: string,
  version?: string,
  filename?: string,
): Promise<ExtractorPrompt> {
  const response = await client.post(
    `/api/extractor/sources/${encodeURIComponent(name)}/prompt/edit`,
    { message, version, path: filename },
    { timeout: 0 },
  );
  return response.data;
}

export async function startExtractorRun(
  name: string,
  version?: string,
  mode: "toc" | "extract" = "extract",
): Promise<{ id: string; version: string; status: string; mode?: string }> {
  const response = await client.post(
    `/api/extractor/sources/${encodeURIComponent(name)}/runs`,
    { version, mode },
  );
  return response.data;
}

export async function stopExtractorRun(runId: string): Promise<{ id: string; status: string }> {
  const response = await client.post(`/api/extractor/runs/${encodeURIComponent(runId)}/stop`);
  return response.data;
}

export async function fetchExtractorRaw(
  name: string,
  version?: string,
): Promise<{ text: string; version: string; exists: boolean }> {
  const response = await client.get(`/api/extractor/sources/${encodeURIComponent(name)}/raw`, {
    params: { ...(version ? { version } : {}), _: Date.now() },
    headers: { "Cache-Control": "no-store" },
  });
  return response.data;
}

export async function saveExtractorRaw(
  name: string,
  text: string,
  version?: string,
): Promise<void> {
  await client.put(`/api/extractor/sources/${encodeURIComponent(name)}/raw`, { text, version });
}

export type RawRegenJob = {
  id: string;
  status: "running" | "cancelling" | "completed" | "cancelled" | "failed" | string;
  version: string;
  text?: string | null;
  error?: string | null;
  exists?: boolean;
};

export async function fetchExtractorDocuments(
  name: string,
  version?: string,
): Promise<{ documents: BookFile[] }> {
  const response = await client.get(`/api/extractor/sources/${encodeURIComponent(name)}/documents`, {
    params: version ? { version } : undefined,
  });
  return response.data;
}

export async function fetchExtractorSourceDocx(
  name: string,
  version?: string,
): Promise<{ text: string; version: string; exists: boolean }> {
  const response = await client.get(`/api/extractor/sources/${encodeURIComponent(name)}/source`, {
    params: version ? { version } : undefined,
  });
  return response.data;
}

export async function saveExtractorSourceDocx(
  name: string,
  text: string,
  version?: string,
): Promise<void> {
  await client.put(`/api/extractor/sources/${encodeURIComponent(name)}/source`, { text, version });
}

export async function rebuildExtractorDocuments(
  name: string,
  version?: string,
): Promise<{ version: string; n_documents: number }> {
  const response = await client.post(
    `/api/extractor/sources/${encodeURIComponent(name)}/rebuild`,
    version ? { version } : {},
  );
  return response.data;
}

export async function startExtractorRawRegenerate(
  name: string,
  version?: string,
): Promise<RawRegenJob> {
  const response = await client.post(
    `/api/extractor/sources/${encodeURIComponent(name)}/raw/regenerate`,
    version ? { version } : {},
  );
  return response.data;
}

export async function fetchExtractorRawJob(jobId: string): Promise<RawRegenJob> {
  const response = await client.get(`/api/extractor/raw-jobs/${encodeURIComponent(jobId)}`);
  return response.data;
}

export async function cancelExtractorRawRegenerate(jobId: string): Promise<RawRegenJob> {
  const response = await client.post(`/api/extractor/raw-jobs/${encodeURIComponent(jobId)}/cancel`);
  return response.data;
}

export async function fetchExtractorRun(runId: string): Promise<ExtractorRunStatus> {
  const response = await client.get(`/api/extractor/runs/${encodeURIComponent(runId)}`);
  return response.data;
}

export async function fetchExtractorVersionCost(
  name: string,
  version: string,
): Promise<ExtractorRunStatus["cost"]> {
  const response = await client.get(
    `/api/extractor/sources/${encodeURIComponent(name)}/versions/${encodeURIComponent(version)}/cost`,
  );
  const data = response.data as ExtractorRunStatus["cost"];
  return {
    points: data.points ?? [],
    cost_known: Boolean(data.cost_known),
    total_usd: data.total_usd ?? null,
    prompt_tokens: data.prompt_tokens ?? 0,
    completion_tokens: data.completion_tokens ?? 0,
  };
}

export type ExtractorVersionGraph = {
  run_id: string;
  agent_name?: string;
  graph_path?: string | null;
};

export type ExtractorVersionUsage = {
  used: boolean;
  graphs: ExtractorVersionGraph[];
  message?: string | null;
};

function sourceFromPayload(payload: ExtractorSource): ExtractorSource {
  return {
    name: payload.name,
    original: payload.original,
    original_kind: payload.original_kind,
    original_format: payload.original_format,
    versions: payload.versions,
    latest_version: payload.latest_version,
    has_documents: payload.has_documents,
  };
}

export async function fetchExtractorVersionUsage(
  name: string,
  version: string,
): Promise<ExtractorVersionUsage> {
  const response = await client.get(
    `/api/extractor/sources/${encodeURIComponent(name)}/versions/${encodeURIComponent(version)}/usage`,
  );
  return response.data;
}

export async function renameExtractorVersion(
  name: string,
  version: string,
  label: string,
): Promise<ExtractorSource & { version: string }> {
  const response = await client.post(
    `/api/extractor/sources/${encodeURIComponent(name)}/versions/${encodeURIComponent(version)}/rename`,
    { label },
  );
  return { ...sourceFromPayload(response.data), version: response.data.version };
}

export async function deleteExtractorVersion(
  name: string,
  version: string,
): Promise<ExtractorSource> {
  const response = await client.delete(
    `/api/extractor/sources/${encodeURIComponent(name)}/versions/${encodeURIComponent(version)}`,
  );
  return sourceFromPayload(response.data);
}

export async function createExtractorVersion(
  name: string,
  mode: "empty" | "copy",
  copyFrom?: string,
  destName?: string,
): Promise<ExtractorSource & { created_version: string }> {
  const response = await client.post(
    `/api/extractor/sources/${encodeURIComponent(name)}/versions`,
    { mode, copy_from: copyFrom, name: destName },
  );
  return {
    ...sourceFromPayload(response.data),
    created_version: response.data.created_version,
  };
}

export type BuilderDocFile = {
  id: string;
  title: string;
  filename: string;
  content: string;
};

export type BuilderToolDoc = {
  id: string;
  title: string;
  content: string;
  skill?: string;
  unlocked?: boolean;
};

export type BuilderToolGroup = {
  id: string;
  title: string;
  tools: BuilderToolDoc[];
};

export type BuilderToolAgent = {
  id: string;
  title: string;
  groups: BuilderToolGroup[];
};

export type BuilderAgent = {
  name: string;
  readme: string;
  preview?: boolean;
  prompts?: BuilderDocFile[];
  skills?: BuilderDocFile[];
  tools?: BuilderToolAgent[];
};

export type BuilderRunSummary = {
  id: string;
  agent_name?: string | null;
  builder?: string | null;
  parent?: string | null;
  status: string;
  has_graph: boolean;
  progress?: { percent?: number; note?: string };
  graphs: string[];
  continuable?: boolean;
  resumable?: boolean;
  forkable?: boolean;
  open_flags?: number;
};

export type BuilderHistoryItem = {
  timestamp?: string;
  elapsed_ms?: number;
  kind?: string;
  checkpoint_index?: number;
  turn?: number;
  name?: string;
  title?: string;
  body?: unknown;
  duration_s?: number;
  call_id?: string;
  parent_call_id?: string;
};

export type BuilderHistoryTurn = {
  turn: number;
  items: BuilderHistoryItem[];
};

export type BuilderHistoryOutline = {
  checkpoints: Array<{
    index: number;
    name: string;
    turn_count: number;
    tools?: Record<string, number[]>;
  }>;
};

export type BuilderCostPoint = {
  at?: string;
  category?: string;
  cost_usd?: number | null;
  usd?: number | null;
  usd_cumulative?: number | null;
  prompt_tokens?: number;
  completion_tokens?: number;
  cached_tokens?: number;
  cache_write_tokens?: number;
  prompt_cumulative?: number;
  reasoning_cumulative?: number;
  tools_cumulative?: number;
  completion_cumulative?: number;
  tool_names?: string[];
  file_name?: string;
  checkpoint_index?: number;
  turn?: number;
  context_length?: number | null;
  agent_id?: string;
  parent_id?: string | null;
  role?: string;
};

export type BuilderWorkerToolCall = {
  tool: string;
  arguments?: unknown;
  result_summary?: string;
  status: "running" | "done";
  call_id?: string;
  parent_call_id?: string;
};

export type BuilderWorkerQuestionInput = {
  question: string;
  context: string;
  node_ids: string[];
  node_names?: Record<string, string>;
};

export type BuilderWorkerInputs = {
  section_id: string;
  section_title: string;
  visit_kind: string;
  revisit_reason: string;
  questions: BuilderWorkerQuestionInput[];
};

export type BuilderWorker = {
  id: string;
  turn: number;
  checkpoint_index: number;
  status: "queued" | "running" | "finished" | "failed" | "stopped";
  queue_position: number | null;
  section_id?: string;
  label?: string;
  role?: string;
  parent_id?: string | null;
  parent_call_id?: string | null;
  inputs?: BuilderWorkerInputs;
  tool_calls: BuilderWorkerToolCall[];
  prompt_tokens: number;
  completion_tokens: number;
  usd: number | null;
  error?: string;
};

export type BuilderCacheHit = {
  section_id: string;
  question: string;
  checkpoint_index: number;
  turn: number;
  inputs?: BuilderWorkerInputs;
  parent_call_id?: string;
};

export type SectionVisit = {
  id: string;
  kind: string;
  questions?: string[];
  worker_ids?: string[];
  call_id?: string;
  started_at?: string;
  ended_at?: string;
  turn?: number;
};

export type SectionLedgerPayload = {
  sections?: Record<string, {
    status?: string;
    revisit_count?: number;
    ask_count?: number;
    visits?: SectionVisit[];
  }>;
};

export type BuilderSubagents = {
  queue_count: number;
  workers: BuilderWorker[];
  cache_hits?: BuilderCacheHit[];
};

export type BuilderTurnSubagentCost = {
  checkpoint_index: number;
  turn: number;
  prompt_tokens: number;
  completion_tokens: number;
  usd: number | null;
};

export type BuilderTurnContextItem = {
  id: number;
  kind: string;
  tool_name: string;
  source_id: string;
  chars: number;
  offloaded: boolean;
  text: string;
};

export type BuilderContextMembership = {
  checkpoint: number;
  turn: number;
  index: number;
  in_context: boolean;
};

export type BuilderTaskSnapshot = {
  id: string;
  title: string;
  status: string;
  notes: string;
  assignee?: string;
};

export type BuilderTurnContext = {
  checkpoint: number;
  turn: number;
  prompt_tokens: number;
  cached_tokens?: number;
  cache_write_tokens?: number;
  context_length: number | null;
  fill: number | null;
  other_tokens: number;
  items: BuilderTurnContextItem[];
  membership?: BuilderContextMembership[];
  tasks?: BuilderTaskSnapshot[];
  request_recorded?: boolean;
};

export type BuilderRunRuntime = {
  elapsed_s: number;
  running: boolean;
};

export type BuilderRunStatus = {
  id: string;
  origin?: string;
  status: string;
  inspector_run_id?: string | null;
  agent?: string | null;
  has_graph?: boolean;
  progress: { percent?: number; note?: string; at?: string };
  history?: BuilderHistoryOutline;
  cost: {
    points: BuilderCostPoint[];
    cost_known: boolean;
    total_usd: number | null;
    prompt_tokens: number;
    completion_tokens: number;
    cached_tokens?: number;
    cache_write_tokens?: number;
    by_category: Record<string, number>;
    tools: Array<{ name: string; usd: number; percent: number }>;
    files: Array<{ file_name: string; usd: number; percent: number }>;
    lead_usd?: number | null;
    subagents_usd?: number | null;
    lead_prompt_tokens?: number;
    lead_completion_tokens?: number;
    subagents_prompt_tokens?: number;
    subagents_completion_tokens?: number;
    by_turn_subagents?: BuilderTurnSubagentCost[];
  };
  subagents?: BuilderSubagents;
  runtime?: BuilderRunRuntime | null;
  documents: Array<{
    file_name: string;
    types: Record<string, { count: number; percent: number }>;
  }>;
  section_ledger?: SectionLedgerPayload;
  section_visits?: Array<{
    file_name: string;
    version: string;
    sections: Array<{
      index: number;
      title: string;
      source_id: string;
      write_count: number;
      writes: Array<{
        event_id?: string;
        op?: string;
        at?: string;
        node_name: string;
        formula?: string;
        text?: string;
        thoughts?: string;
        description?: string;
      }>;
    }>;
  }>;
  continuation?: Record<string, unknown> | null;
  metrics?: Record<string, unknown> | null;
  stop_mode?: string | null;
  stop_reason?: string | null;
};

export async function fetchBuilderAgents(): Promise<{ description: string; agents: BuilderAgent[] }> {
  const response = await client.get("/api/builder/agents");
  return response.data;
}

export async function fetchBuilderRuns(): Promise<BuilderRunSummary[]> {
  const response = await client.get<{ runs: BuilderRunSummary[] }>("/api/builder/runs");
  return response.data.runs;
}

export async function startBuilderRun(body: {
  agent: string;
  fork_from?: string;
  continue_from?: string;
  graph_path?: string;
  sources?: Array<{ name: string; version: string; note?: string }>;
  user_prompt?: string;
  source_notes?: Record<string, Record<string, string>>;
}): Promise<{ id: string; agent: string; status: string }> {
  const response = await client.post("/api/builder/runs", body);
  return response.data;
}

export async function forkBuilderRun(body: {
  agent?: string;
  graph_path: string;
  sources?: Array<{ name: string; version: string; note?: string }>;
  user_prompt?: string;
  source_notes?: Record<string, Record<string, string>>;
}): Promise<{ id: string; agent: string; status: string }> {
  const response = await client.post("/api/builder/runs/fork", body);
  return response.data;
}

export async function continueBuilderRun(
  runId: string,
  body?: {
    agent?: string;
    sources?: Array<{ name: string; version: string; note?: string }>;
    user_prompt?: string;
    source_notes?: Record<string, Record<string, string>>;
  },
): Promise<{ id: string; agent: string; status: string }> {
  const response = await client.post(
    `/api/builder/runs/${encodeURIComponent(runId)}/continue`,
    body ?? {},
  );
  return response.data;
}

export async function fetchBuilderRun(runId: string): Promise<BuilderRunStatus> {
  const response = await client.get(`/api/builder/runs/${encodeURIComponent(runId)}`);
  return response.data;
}

export async function stopBuilderRun(
  runId: string,
  mode: "checkpoint" | "end_of_turn" | "immediate" = "end_of_turn",
): Promise<{ id: string; status: string; stop_mode?: string }> {
  const response = await client.post(`/api/builder/runs/${encodeURIComponent(runId)}/stop`, { mode });
  return response.data;
}

export async function abandonBuilderRun(runId: string): Promise<void> {
  const path = `/api/builder/runs/${encodeURIComponent(runId)}/abandon`;
  try {
    await fetch(`${baseURL}${path}`, { method: "POST", keepalive: true });
  } catch {
    // Page unload may abort the request; the API still receives keepalive POSTs.
  }
}

export type BuilderGraphStats = {
  loaded: string;
  node_count: number;
  edge_count: number;
  node_types: Record<string, number>;
  edge_relationships: Record<string, number>;
  avg_in_degree: number;
  avg_out_degree: number;
  density: number;
  ecg_builtin: number;
  ecg_derived: number;
  diagnoses_with_rules: number;
  diagnoses_without_rules: number;
  triggered_qualifiers_missing_trigger: number;
  disconnected_literature_nodes: number;
  cited_documents: string[];
  cited_document_count: number;
  selected_sources?: Array<{ name: string; version?: string }>;
  last_checkpoint?: string | null;
  progress?: { percent?: number; note?: string };
  agent_name?: string;
  history?: BuilderHistoryOutline;
  cost?: BuilderRunStatus["cost"];
  runtime?: BuilderRunRuntime | null;
  section_visits?: BuilderRunStatus["section_visits"];
  section_ledger?: SectionLedgerPayload;
  subagents?: BuilderSubagents;
};

export async function fetchBuilderGraphStats(path: string): Promise<BuilderGraphStats> {
  const response = await client.get("/api/builder/graph-stats", { params: { path } });
  return response.data;
}

export async function fetchBuilderHistory(
  path: string,
  checkpoint: number,
  fromTurn: number,
  toTurn: number,
): Promise<{ turns: BuilderHistoryTurn[]; checkpoint: number; from_turn: number; to_turn: number }> {
  const response = await client.get("/api/builder/history", {
    params: { path, checkpoint, from_turn: fromTurn, to_turn: toTurn },
  });
  return response.data;
}

export async function fetchBuilderTurnContext(
  path: string,
  checkpoint: number,
  turn: number,
): Promise<BuilderTurnContext> {
  const response = await client.get("/api/builder/turn-context", {
    params: { path, checkpoint, turn },
  });
  return response.data;
}

export async function fetchBuilderMemory(path: string): Promise<BuilderMemory> {
  const response = await client.get<BuilderMemory>("/api/builder/memory", {
    params: { path },
  });
  return response.data;
}

export async function fetchBuilderBook(path: string): Promise<BookResponse> {
  const response = await client.get<BookResponse>("/api/builder/book", {
    params: { path },
  });
  return response.data;
}

export type CompareScore = {
  value: number | null;
  explanation: string;
  matched?: number;
  union?: number;
  paired_rules?: number;
  equal?: number;
  shared?: number;
  shared_passages?: number;
  passages?: number;
};

export type CompareDifference = {
  kind: string;
  feature?: string;
  operator?: string;
  value_a?: number | null;
  value_b?: number | null;
  expression?: string;
  side?: string;
  section_id?: string;
  start?: number;
  end?: number;
  source_id?: string;
  rule_a?: string;
  rule_b?: string;
};

export type CompareDiagnosisRow = {
  a: string;
  b: string;
  a_name?: string;
  b_name?: string;
  kind: string;
  score: number | null;
  reason?: string;
};

export type CompareSourceSection = {
  source_id: string;
  section_id: string;
  section?: string;
  a: boolean;
  b: boolean;
  spans_a: number;
  spans_b: number;
};

export type CompareRuleNode = {
  id: string;
  name: string;
  type: string;
  formula: string;
  text: string;
  children: CompareRuleNode[];
};

export type CompareReport = {
  summary: {
    diagnosis_overlap: CompareScore;
    rule_agreement: CompareScore;
    threshold_agreement: CompareScore;
    citation_overlap: CompareScore;
    patient_agreement: CompareScore;
  };
  source_coverage: {
    passage_rule: string;
    sources: Array<{ source_id: string; sections: CompareSourceSection[] }>;
  };
  diagnoses: {
    rows?: CompareDiagnosisRow[];
    decisions_applied?: boolean;
    counts?: {
      n_exact: number;
      n_llm: number;
      n_candidate: number;
      n_only_a: number;
      n_only_b: number;
      n_union: number;
    };
  };
  rules: {
    boards?: Array<{
      diagnosis_a: string;
      diagnosis_b: string;
      diagnosis_a_name: string;
      diagnosis_b_name: string;
      rows: Array<{
        rule_a: CompareRuleNode | null;
        rule_b: CompareRuleNode | null;
        differences?: CompareDifference[];
        tree_similarity?: number | null;
        leaf_jaccard?: number | null;
      }>;
    }>;
  };
};

export async function compareBuilderGraphs(pathA: string, pathB: string): Promise<CompareReport> {
  const response = await client.post("/api/builder/compare", { path_a: pathA, path_b: pathB });
  return response.data;
}

export async function matchBuilderDiagnoses(
  pathA: string,
  pathB: string,
  options: { matcher?: string; costLimitUsd?: number } = {},
): Promise<CompareReport> {
  const response = await client.post("/api/builder/compare/match", {
    path_a: pathA,
    path_b: pathB,
    matcher: options.matcher || "earlier",
    cost_limit_usd: options.costLimitUsd,
  });
  return response.data;
}

export type InspectorTokens = {
  prompt: number;
  completion: number;
  cached: number;
  total: number;
};

export type InspectorDocumentRef = {
  kind: string;
  path: string;
  role: string;
};

export type InspectorStop = {
  reason: string;
  status: string;
};

export type InspectorCall = {
  call_id: string;
  turn: number | null;
  tool: string;
  arg_keys: string[];
  result_bytes: number | null;
  tokens: InspectorTokens;
  cost_usd: number | null;
  status: string;
  agent_id: string;
};

export type InspectorAgent = {
  agent_id: string;
  parent_id: string | null;
  kind: string;
  turns: number;
  status: string;
  cost_usd: number | null;
  tokens: InspectorTokens;
  call_count: number;
  diagnosis_id?: string | null;
  section_id?: string | null;
};

export type InspectorPhase = {
  phase_id: string;
  status: string;
  cost_usd: number | null;
  tokens: InspectorTokens;
  inputs: InspectorDocumentRef[];
  outputs: InspectorDocumentRef[];
  error: string | null;
  stop: InspectorStop | null;
  agent_count: number;
  agents: InspectorAgent[];
  counts?: Record<string, number>;
  child_runs?: { run_id: string; kind: string; role: string }[];
};

export type InspectorRunListItem = {
  run_id: string;
  kind: string;
  kb_hash: string | null;
  signal_id: string | null;
  setup_id: string | null;
  agent_version: string | null;
  dataset: string | null;
  path_kind: string | null;
  status: string;
  cost_usd: number | null;
  tokens: InspectorTokens;
  stop: InspectorStop | null;
  error: string | null;
  phase_count: number;
  agent_count: number;
  call_count: number;
  documents: InspectorDocumentRef[];
  source?: string;
  git?: { commit: string | null; dirty: boolean } | null;
  started_at?: string | null;
  ended_at?: string | null;
};

export type InspectorRunTree = InspectorRunListItem & {
  phases: InspectorPhase[];
};

export type InspectorCallsPage = {
  run_id: string;
  agent_id: string;
  offset: number;
  limit: number;
  total: number;
  calls: InspectorCall[];
};

export async function fetchInspectorRuns(): Promise<{ runs: InspectorRunListItem[] }> {
  const response = await client.get("/api/runs");
  return response.data;
}

export async function fetchInspectorRunTree(runId: string): Promise<InspectorRunTree> {
  const response = await client.get(`/api/runs/${runId}/tree`);
  return response.data;
}

export async function fetchInspectorAgentCalls(
  runId: string,
  agentId: string,
  offset = 0,
  limit = 50,
): Promise<InspectorCallsPage> {
  const response = await client.get(`/api/runs/${runId}/agents/${agentId}/calls`, {
    params: { offset, limit },
  });
  return response.data;
}

export async function fetchPatientValues(sessionId: string): Promise<PatientValuesState> {
  const response = await client.get<PatientValuesState>(
    `/api/case-sessions/${encodeURIComponent(sessionId)}/patient-values`,
  );
  return response.data;
}

export async function savePatientDraft(sessionId: string, body: PatientDraftBody): Promise<PatientValuesState> {
  const response = await client.put<PatientValuesState>(
    `/api/case-sessions/${encodeURIComponent(sessionId)}/patient-values/draft`,
    body,
  );
  return response.data;
}

export async function postUpdateReport(sessionId: string, expectRev: number): Promise<UpdateReportResult> {
  const response = await client.post<UpdateReportResult>(
    `/api/case-sessions/${encodeURIComponent(sessionId)}/update-report`,
    { expect_rev: expectRev },
  );
  return response.data;
}
