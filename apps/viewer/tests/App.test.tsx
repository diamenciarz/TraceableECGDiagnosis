import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { BookResponse, GraphResponse, PatientListResponse, SignalEvaluationResponse, SignalListResponse } from "../src/types";
import type { CaseSessionPublicState, CaseSessionRequestBody } from "../src/utils/caseSession";

const mocks = vi.hoisted(() => ({
  fetchGraphs: vi.fn(),
  fetchDelineationStrategies: vi.fn(),
  fetchSignals: vi.fn(),
  fetchPatients: vi.fn(),
  fetchSignal: vi.fn(),
  fetchSignalAnnotations: vi.fn(async () => ({
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    schema: 1 as const,
    diagnoses: [],
    events: [],
    ranges: [],
    updated_at: null,
    base_hash: "an1:empty",
    n_samples: 8,
    channels: ["II"],
    fs: 500,
  })),
  delineateSignal: vi.fn(),
  evaluateSignal: vi.fn(),
  assignPatientValues: vi.fn(),
  fetchPatientAssignmentCache: vi.fn(),
  savePatientAssignmentCache: vi.fn(),
  uploadSignal: vi.fn(),
  resetSignalCache: vi.fn(),
  fetchBook: vi.fn(),
  fetchBuilderBook: vi.fn(async () => ({
    documents_path: "",
    index_path: "",
    sections: [],
    section_index: [],
    documents: [],
    scope: "selection",
  })),
  fetchSources: vi.fn(),
  fetchWikiPage: vi.fn(),
  fetchWikiIndex: vi.fn(),
  startCaseSession: vi.fn(),
  runCaseSession: vi.fn(),
  fetchCaseSession: vi.fn(),
  fetchCaseSessionEvaluation: vi.fn(),
  fetchUiPreferences: vi.fn(),
  saveUiPreferences: vi.fn(),
  fetchReasoningAgents: vi.fn(async () => [{ name: "V1", description: "V1" }]),
  fetchActiveKb: vi.fn(),
  saveActiveKb: vi.fn(),
  deleteKnowledgeBase: vi.fn(),
  useGraphData: vi.fn(),
  abandonBuilderRun: vi.fn(),
}));

vi.mock("../src/services/api", () => ({
  fetchGraphStamp: vi.fn(async () => ({ kb_hash: "kb1:test", scripts_hash: "same" })),
  fetchGraphs: mocks.fetchGraphs,
  fetchDelineationStrategies: mocks.fetchDelineationStrategies,
  fetchSignals: mocks.fetchSignals,
  fetchPatients: mocks.fetchPatients,
  fetchSignal: mocks.fetchSignal,
  fetchSignalAnnotations: mocks.fetchSignalAnnotations,
  saveSignalAnnotations: vi.fn(),
  createPatient: vi.fn(),
  renamePatient: vi.fn(),
  deletePatient: vi.fn(),
  uploadPatientDocuments: vi.fn(),
  deletePatientDocument: vi.fn(),
  renamePatientDocument: vi.fn(),
  renamePatientSignal: vi.fn(),
  deletePatientSignal: vi.fn(),
  deleteSignalContext: vi.fn(),
  fetchSignalContext: vi.fn(async () => ({
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    text: "",
    has_original: false,
  })),
  savePatientDocumentText: vi.fn(),
  saveSignalContextText: vi.fn(),
  resetPatientDocumentText: vi.fn(),
  resetSignalContextText: vi.fn(),
  uploadSignalContext: vi.fn(),
  fetchUploadedDocumentText: vi.fn(async () => ""),
  uploadedDocumentUrl: (name: string) => `/api/uploaded/documents/${name}`,
  delineateSignal: mocks.delineateSignal,
  evaluateSignal: mocks.evaluateSignal,
  assignPatientValues: mocks.assignPatientValues,
  fetchPatientAssignmentCache: mocks.fetchPatientAssignmentCache,
  savePatientAssignmentCache: mocks.savePatientAssignmentCache,
  fetchDiagnosisRuleCache: vi.fn(async () => []),
  clearDiagnosisRuleCache: vi.fn(async () => ({ deleted_rules: 0 })),
  uploadSignal: mocks.uploadSignal,
  resetSignalCache: mocks.resetSignalCache,
  fetchBook: mocks.fetchBook,
  fetchBuilderBook: mocks.fetchBuilderBook,
  fetchSources: mocks.fetchSources,
  fetchWikiPage: mocks.fetchWikiPage,
  fetchWikiIndex: mocks.fetchWikiIndex,
  fetchUiPreferences: mocks.fetchUiPreferences,
  saveUiPreferences: mocks.saveUiPreferences,
  fetchEvaluationTests: vi.fn(async () => ({ tests: [] })),
  fetchEvaluationDatasets: vi.fn(async () => ({ datasets: [] })),
  uploadEvaluationDataset: vi.fn(),
  fetchEvaluationCells: vi.fn(async () => ({ kb: "", kb_hash: "", steps: [], status: {} })),
  fetchEvaluationPlan: vi.fn(async () => ({ cells: [], counts: { done: 0, compute: 0, rejected: 0, paid: {} } })),
  fetchEvaluationAgents: vi.fn(async () => ({ agents: {} })),
  fetchEvaluationSetup: vi.fn(async () => ({ setup: null })),
  putEvaluationSetup: vi.fn(),
  fetchEvaluationCost: vi.fn(async () => ({ by_phase: {}, usd_known: true })),
  fetchEvaluations: vi.fn(async () => ({ evaluations: [] })),
  fetchEvaluation: vi.fn(),
  fetchEvaluationRunTest: vi.fn(async () => ({ reasoning_run_id: null, metadata: {}, context_text: null, log: null })),
  fetchEvaluationJudge: vi.fn(async () => ({ folder: "", latest: null })),
  fetchDatasetSplits: vi.fn(async () => ({ splits: [], default_column: "record_id", columns: [] })),
  proposeDatasetSplit: vi.fn(async () => ({ tune: [], held_out: [], version: "", counts: { tune: 0, held_out: 0 }, warnings: [] })),
  saveDatasetSplit: vi.fn(async () => ({ version: "" })),
  resolveEvaluationSplits: vi.fn(async () => ({ sets: {}, counts: {}, warnings: [] })),
  startEvaluation: vi.fn(),
  fetchActiveKb: mocks.fetchActiveKb,
  saveActiveKb: mocks.saveActiveKb,
  deleteKnowledgeBase: mocks.deleteKnowledgeBase,
  fetchExtractorSources: vi.fn(async () => []),
  fetchLlmSettings: vi.fn(async () => ({
    provider: "openrouter",
    local_base: "http://127.0.0.1:11434/v1",
    local_api_key: "ollama",
    default_model: "openai/gpt-5.6-luna",
    models: {
      source_extraction: "openai/gpt-5.6-luna",
      kb_building: "openai/gpt-5.6-luna",
      diagnosis_reasoning: "openai/gpt-5.6-luna",
      patient_assignment: "openai/gpt-5.6-luna",
    },
    favorites: [],
    openrouter_base: "https://openrouter.ai/api/v1",
    openrouter_key_set: true,
    use_cases: [
      { id: "source_extraction", label: "Extract Sources", description: "Reads pages." },
      { id: "kb_building", label: "Build Knowledge Base", description: "Writes the graph." },
      { id: "diagnosis_reasoning", label: "Diagnosis Reasoning", description: "Writes a report." },
      { id: "patient_assignment", label: "Diagnose Patient", description: "Fills Patient nodes." },
    ],
  })),
  saveLlmSettings: vi.fn(async (payload: Record<string, unknown>) => payload),
  fetchLlmModels: vi.fn(async () => ({ provider: "openrouter", base_url: "https://openrouter.ai/api/v1", models: [] })),

  fetchExtractorDocuments: vi.fn(async () => ({ documents: [] })),
  fetchExtractorRaw: vi.fn(async () => ({ text: "", version: "V1", exists: false })),
  saveExtractorRaw: vi.fn(async () => undefined),
  startExtractorRawRegenerate: vi.fn(async () => ({ id: "job1", status: "running", version: "V1" })),
  fetchExtractorRawJob: vi.fn(async () => ({ id: "job1", status: "completed", version: "V1", text: "", exists: true })),
  cancelExtractorRawRegenerate: vi.fn(async () => ({ id: "job1", status: "cancelled", version: "V1" })),
  fetchExtractorSourceDocx: vi.fn(async () => ({ text: "", version: "V1", exists: false })),
  saveExtractorSourceDocx: vi.fn(async () => undefined),
  rebuildExtractorDocuments: vi.fn(async () => ({ version: "V1", n_documents: 0 })),
  fetchExtractorPrompt: vi.fn(async () => ({
    filename: "prompts/transcribe.md",
    path: "prompts/transcribe.md",
    files: ["prompts/transcribe.md"],
    tree: [{ path: "prompts/transcribe.md", title: "transcribe", group: "prompts" }],
    text: "",
    exists: true,
    version: "V1",
  })),
  saveExtractorPrompt: vi.fn(),
  resetExtractorPrompt: vi.fn(),
  editExtractorPrompt: vi.fn(),
  stopExtractorRun: vi.fn(),
  fetchExtractorVersionUsage: vi.fn(async () => ({ used: false, graphs: [], message: null })),
  renameExtractorVersion: vi.fn(),
  deleteExtractorVersion: vi.fn(),
  createExtractorVersion: vi.fn(),
  fetchBuilderAgents: vi.fn(async () => ({
    description: "## V9 — current\nPatient nodes.",
    agents: [{ name: "V9", readme: "V9 team" }],
  })),
  fetchBuilderRuns: vi.fn(async () => []),
  fetchBuilderGraphStats: vi.fn(async () => ({
    loaded: "empty",
    node_count: 0,
    edge_count: 0,
    node_types: {},
    edge_relationships: {},
    avg_in_degree: 0,
    avg_out_degree: 0,
    density: 0,
    ecg_builtin: 0,
    ecg_derived: 0,
    diagnoses_with_rules: 0,
    diagnoses_without_rules: 0,
    triggered_qualifiers_missing_trigger: 0,
    disconnected_literature_nodes: 0,
    cited_documents: [],
    cited_document_count: 0,
  })),
  fetchBuilderRun: vi.fn(async () => ({
    id: "",
    status: "unknown",
    progress: {},
    events: [],
    cost: { points: [], total_usd: 0, by_category: {}, tools: [], files: [] },
    documents: [],
  })),
  startBuilderRun: vi.fn(),
  stopBuilderRun: vi.fn(),
  abandonBuilderRun: mocks.abandonBuilderRun,
  compareBuilderGraphs: vi.fn(async () => ({})),
  fetchBookDiff: vi.fn(async () => {
    throw new Error("offline");
  }),
  fetchReasoningAgents: mocks.fetchReasoningAgents,
  startReasoningRun: vi.fn(),
  continueReasoningRun: vi.fn(),
  fetchReasoningRun: vi.fn(async () => ({
    id: "",
    status: "completed",
    history: { checkpoints: [] },
    cost: { points: [], cost_known: false, prompt_tokens: 0, completion_tokens: 0 },
    progress: {},
    subagents: { workers: [] },
  })),
  fetchReasoningWorkers: vi.fn(async () => ({ workers: [], wait_edges: [] })),
  fetchReasoningReport: vi.fn(async () => ({ submitted: false, draft: false, sections: {} })),
  fetchReasoningHistory: vi.fn(async () => ({ turns: [], checkpoint: 0, from_turn: 0, to_turn: 0 })),
  setReasoningApplied: vi.fn(),
  startLiveReplay: vi.fn(async () => ({ id: "live1", signal_id: "uploaded:live/live1" })),
  startCaseSession: mocks.startCaseSession,
  runCaseSession: mocks.runCaseSession,
  fetchCaseSession: mocks.fetchCaseSession,
  fetchCaseSessionEvaluation: mocks.fetchCaseSessionEvaluation,
  caseEventsUrl: (id: string, since = 0) => `http://localhost:8000/api/case-sessions/${id}/events?since=${since}`,
  fetchLiveSession: vi.fn(async () => ({
    id: "live1",
    signal_id: "uploaded:live/live1",
    status: "running",
    samples_written: 0,
    sampling_rate: 1000,
    tokens_used: 0,
    token_cap: null,
    reasoning_auto: false,
    plot_mode: "scroll",
    event_markers: [],
    seq: 0,
  })),
  liveEventsUrl: (id: string, since = 0) => `http://localhost:8000/api/live/${id}/events?since=${since}`,
  stopLiveSession: vi.fn(),
  setLiveReasoningAuto: vi.fn(async () => ({
    id: "live1",
    signal_id: "uploaded:live/live1",
    status: "running",
    samples_written: 0,
    sampling_rate: 1000,
    tokens_used: 0,
    token_cap: null,
    reasoning_auto: false,
    plot_mode: "scroll",
    event_markers: [],
    seq: 0,
  })),
}));

vi.mock("../src/hooks/useGraphData", () => ({
  useGraphData: mocks.useGraphData,
}));

vi.mock("../src/components/GraphMainPane", () => ({
  GraphMainPane: ({
    selectedGraphPath,
    graph,
    foldRootId,
    selectedNodeId,
    externalHighlightedNodeIds,
    externalFitRequest,
    externalNodeFocusRequest,
    searchResultsHeightRatio,
    onNodeClick,
  }: {
    selectedGraphPath: string;
    graph: { nodes: Array<{ id: string; label: string }> } | null;
    foldRootId?: string | null;
    selectedNodeId: string | null;
    externalHighlightedNodeIds: Set<string>;
    externalFitRequest: { ids: string[]; token: number };
    externalNodeFocusRequest?: { id: string | null; token: number };
    searchResultsHeightRatio?: number;
    onNodeClick: (nodeId: string) => void;
  }) => (
    <div
      data-testid="graph-pane"
      data-path={selectedGraphPath}
      data-fold-root-id={foldRootId ?? ""}
      data-node-ids={(graph?.nodes ?? []).map((node) => node.id).sort().join(",")}
      data-selected-node-id={selectedNodeId ?? ""}
      data-highlighted-nodes={Array.from(externalHighlightedNodeIds).sort().join(",")}
      data-fit-ids={externalFitRequest.ids.slice().sort().join(",")}
      data-fit-token={String(externalFitRequest.token)}
      data-focused-node-id={externalNodeFocusRequest?.id ?? ""}
      data-focused-node-token={String(externalNodeFocusRequest?.token ?? 0)}
      data-search-results-height-ratio={String(searchResultsHeightRatio ?? "")}
    >
      {(graph?.nodes ?? []).map((node) => (
        <button
          key={node.id}
          type="button"
          onClick={() => onNodeClick(node.id)}
        >
          {`graph-node-${node.id}`}
        </button>
      ))}
    </div>
  ),
}));

vi.mock("../src/components/SignalMainPane", async () => {
  const { DelineationStrategyBox } = await import("../src/components/signal/DelineationStrategyBox");
  return {
    SignalMainPane: ({
      signalPayload,
      selectedRule,
      hoverTraceOverlays,
      hoverIndexGuideOverlays,
      pinnedTraceOverlays,
      focusRequest,
      scrollLeadRequest,
      visibleLeads,
      onHideLead,
      onShowLead,
      loading,
      onAnalysisWindowCommit,
      comparingDelineation,
      delineationStrategies,
      primaryDelineationStrategy,
      compareDelineationStrategy,
      onDelineationStrategyChange,
      onCompareDelineationStrategyChange,
      onDelineationCompareClear,
      onSwapDelineationStrategies,
      hideGroundTruth,
      hideDiagnosisTimeline,
    }: {
      signalPayload: { signal_id: string } | null;
      selectedRule: { rule_name: string } | null;
      hoverTraceOverlays?: Array<{ lead: string; delineation_features?: string[] }>;
      hoverIndexGuideOverlays?: Array<{
        lead: string;
        heartbeat_fills?: unknown[];
        index_guides?: Array<{ sample: number }>;
      }>;
      pinnedTraceOverlays?: Array<{ lead: string; delineation_features?: string[] }>;
      focusRequest?: { start: number; end: number } | null;
      scrollLeadRequest?: { lead: string; token: number } | null;
      visibleLeads?: string[] | null;
      onHideLead?: (lead: string) => void;
      onShowLead?: (lead: string) => void;
      loading?: boolean;
      onAnalysisWindowCommit?: (startSample: number, endSample: number) => void;
      comparingDelineation?: boolean;
      delineationStrategies?: string[];
      primaryDelineationStrategy?: string;
      compareDelineationStrategy?: string;
      onDelineationStrategyChange?: (strategy: string) => void;
      onCompareDelineationStrategyChange?: (strategy: string) => void;
      onDelineationCompareClear?: () => void;
      onSwapDelineationStrategies?: () => void;
      hideGroundTruth?: boolean;
      hideDiagnosisTimeline?: boolean;
    }) => (
      <div
        data-testid="signal-pane"
        data-hide-ground-truth={hideGroundTruth ? "true" : "false"}
        data-hide-diagnosis-timeline={hideDiagnosisTimeline ? "true" : "false"}
        data-signal-id={signalPayload?.signal_id ?? ""}
        data-rule-name={selectedRule?.rule_name ?? ""}
        data-visible-leads={(visibleLeads ?? []).join(",")}
        data-hover-count={String(hoverTraceOverlays?.length ?? 0)}
        data-pinned-count={String(pinnedTraceOverlays?.length ?? 0)}
        data-focus={focusRequest ? `${focusRequest.start}:${focusRequest.end}` : ""}
        data-scroll-lead={scrollLeadRequest?.lead ?? ""}
        data-loading={loading ? "true" : "false"}
        data-comparing={comparingDelineation ? "true" : "false"}
        data-primary-strategy={primaryDelineationStrategy ?? ""}
        data-compare-strategy={compareDelineationStrategy ?? ""}
        data-hover-overlays={(hoverTraceOverlays ?? [])
          .map((overlay) => `${overlay.lead}:${(overlay.delineation_features ?? []).join(",")}`)
          .join("|")}
        data-pinned-overlays={(pinnedTraceOverlays ?? [])
          .map((overlay) => `${overlay.lead}:${(overlay.delineation_features ?? []).join(",")}`)
          .join("|")}
        data-index-guides={(hoverIndexGuideOverlays ?? [])
          .map((overlay) => {
            const fills = overlay.heartbeat_fills?.length ?? 0;
            const guides = (overlay.index_guides ?? []).map((guide) => guide.sample).join(",");
            return `${overlay.lead}:f${fills}:g${guides}`;
          })
          .join("|")}
      >
        {(delineationStrategies ?? []).length > 0 ? (
          <DelineationStrategyBox
            strategies={delineationStrategies ?? []}
            primary={primaryDelineationStrategy ?? ""}
            onPrimaryChange={onDelineationStrategyChange ?? (() => undefined)}
            compare={compareDelineationStrategy ?? ""}
            onCompareChange={onCompareDelineationStrategyChange ?? (() => undefined)}
            onClear={onDelineationCompareClear ?? (() => undefined)}
            onSwap={onSwapDelineationStrategies ?? (() => undefined)}
          />
        ) : null}
        {(visibleLeads ?? []).map((lead) => (
          <button
            key={lead}
            type="button"
            onClick={() => onHideLead?.(lead)}
          >
            {`hide-${lead}`}
          </button>
        ))}
        <button type="button" onClick={() => onShowLead?.("I")}>show-I</button>
        <button
          type="button"
          data-testid="commit-analysis-window"
          onClick={() => onAnalysisWindowCommit?.(1, 3)}
        >
          commit-window
        </button>
      </div>
    ),
  };
});

import { notifyCacheInputsChanged } from "../src/cacheInputEvents";
import App from "../src/App";

function setViewportSize(width: number, height: number) {
  Object.defineProperty(window, "innerWidth", {
    configurable: true,
    writable: true,
    value: width,
  });
  Object.defineProperty(window, "innerHeight", {
    configurable: true,
    writable: true,
    value: height,
  });
}

const bookResponse: BookResponse = {
  documents_path: "book.json",
  index_path: "index.json",
  section_index: [],
  sections: [
    {
      metadata: {
        index: 5,
        heading_level: 1,
        title: "Searchable chapter",
        heading_path: "Chapter 1",
        chunk_type: "section",
      },
      page_content: "some searchable text",
    },
  ],
};

const graphFixture: GraphResponse = {
  meta: { path: "b.graphml", node_count: 6, edge_count: 4 },
  nodes: [
    { id: "metric_v2", label: "metric_v2", type: "ECG", sources: [], attrs: {} },
    { id: "ST_deviation_J_point_lead_V2_above_0", label: "ST_deviation_J_point_lead_V2_above_0", type: "ECG", sources: [], attrs: {} },
    { id: "STEMI_rule", label: "STEMI rule", type: "Rule", sources: [], attrs: {} },
    { id: "diagnosis_stemi", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
    { id: "unrelated_rule", label: "Unrelated rule", type: "Rule", sources: [], attrs: {} },
    { id: "unrelated_dx", label: "Unrelated", type: "Diagnosis", sources: [], attrs: {} },
  ],
  edges: [
    { id: "e1", from: "metric_v2", to: "ST_deviation_J_point_lead_V2_above_0", sources: [], attrs: {} },
    { id: "e2", from: "ST_deviation_J_point_lead_V2_above_0", to: "STEMI_rule", sources: [], attrs: {} },
    { id: "e3", from: "STEMI_rule", to: "diagnosis_stemi", sources: [], attrs: {} },
    { id: "e4", from: "unrelated_rule", to: "unrelated_dx", sources: [], attrs: {} },
  ],
  source_to_nodes: {},
  source_to_edges: {},
};

const signalListFixture: SignalListResponse = {
  signals: [
    {
      signal_id: "uploaded:ptb_xl/00001_hr",
      source_kind: "uploaded",
      label: "uploaded/ptb_xl/00001_hr",
      relative_path: "uploaded/ptb_xl/00001_hr",
    },
    {
      signal_id: "uploaded:demo/rec",
      source_kind: "uploaded",
      label: "uploaded/demo/rec",
      relative_path: "uploaded/demo/rec",
    },
  ],
  roots: [
    {
      kind: "uploaded",
      datasets: [
        {
          name: "demo",
          records: [
            {
              name: "rec",
              dataset: "demo",
              source_kind: "uploaded",
              signal_id: "uploaded:demo/rec",
              selectable: true,
              label: "rec",
              relative_path: "uploaded/demo/rec",
            },
          ],
        },
        {
          name: "ptb_xl",
          records: [
            {
              name: "00001_hr",
              dataset: "ptb_xl",
              source_kind: "uploaded",
              signal_id: "uploaded:ptb_xl/00001_hr",
              selectable: true,
              label: "00001_hr",
              relative_path: "uploaded/ptb_xl/00001_hr",
              has_cache: true,
            },
          ],
        },
      ],
    },
  ],
  default_signal_id: "uploaded:ptb_xl/00001_hr",
};

const patientsFixture: PatientListResponse = {
  patients: [
    {
      id: "demo",
      name: "demo",
      kind: "user",
      signal_ids: ["uploaded:demo/rec"],
      documents: [],
      datasets: [
        signalListFixture.roots?.[0].datasets.find((dataset) => dataset.name === "demo") ?? {
          name: "demo",
          records: [],
        },
      ],
    },
    {
      id: "ptb_xl",
      name: "PTB-XL",
      kind: "user",
      signal_ids: ["uploaded:ptb_xl/00001_hr"],
      documents: [],
      datasets: [
        signalListFixture.roots?.[0].datasets.find((dataset) => dataset.name === "ptb_xl") ?? {
          name: "ptb_xl",
          records: [],
        },
      ],
    },
  ],
};

const signalPayloadFixture = {
  signal_id: "uploaded:ptb_xl/00001_hr",
  source_kind: "uploaded" as const,
  label: "uploaded/ptb_xl/00001_hr",
  sampling_rate: 500,
  lead_order: ["V2"],
  data: { V2: [0, 0.2, 0.1] },
};

const evaluationFixture: SignalEvaluationResponse = {
  graph_path: "b.graphml",
  signal: signalPayloadFixture,
  rules: {
    satisfied_rules: ["STEMI_rule"],
    triggered_symptoms: ["ST_deviation_J_point_lead_V2_above_0"],
    resulting_diagnoses: ["STEMI"],
    visualization: [
      {
        rule_name: "STEMI_rule",
        resulting_diagnoses: ["STEMI"],
        aggregated: [],
        per_hit: [],
        triggered_symptoms: [
          {
            node_name: "ST_deviation_J_point_lead_V2_above_0",
            source: "formula",
            formula: null,
            lead: "derived",
            metric_name: null,
            value: [true],
            beat_ids: [0],
            indexes: { kind: "points", points: [10], ranges: [] },
            components: [
              {
                node_name: "metric_v2",
                source: "metric",
                formula: null,
                lead: "V2",
                metric_name: "ST_deviation_J_point",
                delineation_features: ["P_offsets", "R_onsets", "R_offsets"],
                value: [0.12],
                indexes: { kind: "points", points: [10], ranges: [] },
                components: [],
              },
              {
                node_name: "metric_ii",
                source: "metric",
                formula: null,
                lead: "II",
                metric_name: "ST_deviation_J_point",
                delineation_features: ["P_offsets", "R_onsets", "R_offsets"],
                value: [0.08],
                indexes: { kind: "points", points: [12], ranges: [] },
                components: [],
              },
            ],
          },
        ],
      },
    ],
  },
};

const caseSessionFixture: CaseSessionPublicState = {
  id: "case1",
  patient_id: "ptb_xl",
  signal_id: "uploaded:ptb_xl/00001_hr",
  graph_path: "a.graphml",
  status: "waiting",
  stages: {
    signal: { state: "done" as const },
    delineation: { state: "done" as const },
    mapping: { state: "done" as const },
    context: { state: "done" as const },
    math: {
      state: "done" as const,
      seq: 4,
      detail: {
        candidates: [
          { id: "STEMI", math_status: "present", confidence_value: "Class IIa" },
        ],
      },
    },
    reasoning: { state: "queued" as const },
    report: { state: "queued" as const },
  },
  report: { out_of_date: false, changes: [] },
  reasoning_run_id: null,
  covered_ranges: [],
  signal: {},
  patient_context: [{ id: "age", value: 64 }],
};

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  close() {
    this.closed = true;
  }
}

function homeOverlayOpen() {
  return Boolean(
    screen.queryByTestId("home-screen")
    || screen.queryByTestId("clinician-mode-panel")
    || screen.queryByTestId("developer-mode-panel"),
  );
}

async function openHome() {
  if (!homeOverlayOpen()) {
    fireEvent.click(await screen.findByTestId("open-home"));
  }
}

async function openClinicianMode() {
  await openHome();
  if (screen.queryByTestId("developer-mode-panel")) {
    fireEvent.click(screen.getByTestId("mode-back"));
  }
  if (screen.queryByTestId("home-screen")) {
    fireEvent.click(screen.getByTestId("clinician-mode"));
  }
  expect(await screen.findByTestId("clinician-mode-panel")).toBeInTheDocument();
}

async function openDeveloperMode() {
  await openHome();
  if (screen.queryByTestId("clinician-mode-panel")) {
    fireEvent.click(screen.getByTestId("mode-back"));
  }
  if (screen.queryByTestId("home-screen")) {
    fireEvent.click(screen.getByTestId("developer-mode"));
  }
  expect(await screen.findByTestId("developer-mode-panel")).toBeInTheDocument();
}

async function enterWorkspace(mode: "clinician" | "developer" = "clinician") {
  if (mode === "developer") {
    await openDeveloperMode();
  } else {
    await openClinicianMode();
  }
  await waitFor(() => {
    expect(screen.getByTestId("diagnose-patient")).toBeEnabled();
  });
  fireEvent.click(screen.getByTestId("diagnose-patient"));
  await waitFor(() => {
    expect(mocks.fetchActiveKb).toHaveBeenCalled();
  });
  expect(screen.queryByTestId("diagnose-kb-split")).not.toBeInTheDocument();
  expect(screen.queryByTestId("diagnose-kb-file-a.graphml")).not.toBeInTheDocument();
  expect(screen.queryByTestId("diagnose-kb-file-b.graphml")).not.toBeInTheDocument();
  fireEvent.click(await screen.findByTestId("diagnose-open-picker"));
  fireEvent.click(await screen.findByTestId("patient-row-ptb_xl"));
  fireEvent.click(await screen.findByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr"));
  await waitFor(() => {
    expect(screen.getByTestId("diagnose-assign")).toBeEnabled();
  });
  const accept = screen.getByTestId("diagnose-accept") as HTMLButtonElement;
  if (accept.disabled) {
    fireEvent.click(screen.getByTestId("diagnose-assign"));
    await waitFor(() => {
      expect(screen.getByTestId("diagnose-accept")).toBeEnabled();
    });
  }
  fireEvent.click(screen.getByTestId("diagnose-accept"));
  await waitFor(() => {
    expect(screen.queryByTestId("home-screen")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-patient-window")).not.toBeInTheDocument();
  });
  if (mode === "clinician") {
    await openWikiSignalTab();
  }
}

async function waitForClinicianSignalShellReady(workspace: HTMLElement) {
  await waitFor(() => {
    expect(mocks.fetchDelineationStrategies).toHaveBeenCalled();
    expect(within(workspace).getByTestId("delineation-compare-controls")).toBeInTheDocument();
    expect(within(workspace).getByLabelText("Primary delineation strategy")).toHaveValue("IndependentDelineators");
    expect(within(workspace).getByTestId("signal-pane")).toHaveAttribute("data-loading", "false");
  });
  await waitFor(() => {
    expect(mocks.startCaseSession).toHaveBeenCalled();
    expect(mocks.fetchCaseSession).toHaveBeenCalled();
  });
  await waitFor(() => {
    expect(within(workspace).getByTestId("signal-pane")).toBeInTheDocument();
    expect(within(workspace).getByRole("button", { name: "Swap delineation strategies" })).toBeInTheDocument();
  });
  await waitFor(() => {
    expect(within(workspace).getByTestId("delineation-compare-controls")).toBeInTheDocument();
    expect(within(workspace).getByLabelText("Primary delineation strategy")).toHaveValue("IndependentDelineators");
  });
}

async function openWikiSignalTab() {
  const workspace = await screen.findByTestId("wiki-workspace");
  fireEvent.click(await within(workspace).findByTestId("wiki-tab-signal"));
  await within(workspace).findByTestId("signal-pane");
  await waitForClinicianSignalShellReady(workspace);
  return workspace;
}

async function openWikiPanel(kind: "rule_cards" | "graph" | "details" | "sources" | "report" | "signal" | "agent_changes") {
  const workspace = await screen.findByTestId("wiki-workspace");
  fireEvent.change(within(workspace).getByTestId("wiki-open-panel"), { target: { value: kind } });
  await waitFor(() => {
    expect(within(workspace).getByTestId(`wiki-tab-${kind}`)).toBeInTheDocument();
  });
}

function submitSignalUpload(signalFiles: File[], labelFiles: File[]) {
  fireEvent.click(screen.getByTestId("patient-signal-upload-demo"));
  const signal = screen.getByTestId("patient-signal-file") as HTMLInputElement;
  const label = screen.getByTestId("patient-label-file") as HTMLInputElement;
  Object.defineProperty(signal, "files", { configurable: true, value: signalFiles });
  fireEvent.change(signal);
  Object.defineProperty(label, "files", { configurable: true, value: labelFiles });
  fireEvent.change(label);
  fireEvent.click(screen.getByTestId("patient-signal-upload-confirm"));
}

describe("App unified shell", () => {
  afterEach(() => {
    cleanup();
    window.localStorage.clear();
  });

  beforeEach(() => {
    vi.useRealTimers();
    window.localStorage.clear();
    setViewportSize(1600, 900);
    HTMLElement.prototype.scrollIntoView = vi.fn();
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
    let activeCaseSessionState: CaseSessionPublicState = { ...caseSessionFixture };
    mocks.startCaseSession.mockImplementation(async (body: CaseSessionRequestBody) => {
      const values = body.patient_values ?? {};
      const patientContext = Object.entries(values).map(([id, value]) => ({ id, value }));
      activeCaseSessionState = {
        ...caseSessionFixture,
        patient_id: body.patient_id,
        signal_id: body.signal_id,
        graph_path: body.graph_path,
        patient_context: patientContext.length ? patientContext : caseSessionFixture.patient_context,
      };
      mocks.fetchCaseSession.mockResolvedValue(activeCaseSessionState);
      mocks.runCaseSession.mockResolvedValue(activeCaseSessionState);
      return activeCaseSessionState;
    });
    mocks.fetchCaseSession.mockResolvedValue(activeCaseSessionState);
    mocks.runCaseSession.mockResolvedValue(activeCaseSessionState);
    mocks.fetchGraphs.mockResolvedValue(["a.graphml", "b.graphml"]);
    mocks.fetchActiveKb.mockResolvedValue({ path: "a.graphml", source: "fallback" });
    mocks.saveActiveKb.mockResolvedValue({ path: "a.graphml", source: "stored" });
    mocks.deleteKnowledgeBase.mockResolvedValue({ path: "b.graphml", graphs: ["a.graphml"] });
    mocks.fetchDelineationStrategies.mockResolvedValue({
      strategies: ["IndependentDelineators", "SharedRPeaks"],
      default_strategy: "IndependentDelineators",
    });
    mocks.fetchSignals.mockResolvedValue(signalListFixture);
    mocks.fetchPatients.mockResolvedValue(patientsFixture);
    mocks.fetchSignal.mockImplementation(async (signalId: string) => ({
      ...signalPayloadFixture,
      signal_id: signalId,
      label: signalId,
    }));
    mocks.assignPatientValues.mockReset();
    mocks.assignPatientValues.mockResolvedValue({ assignments: [] });
    mocks.fetchPatientAssignmentCache.mockReset();
    mocks.fetchPatientAssignmentCache.mockResolvedValue(null);
    mocks.savePatientAssignmentCache.mockReset();
    mocks.savePatientAssignmentCache.mockImplementation(async ({ assignments }) => ({ assignments }));
    mocks.evaluateSignal.mockImplementation(async ({ signalId }: { signalId: string }) => ({
      ...evaluationFixture,
      rules_cached: true,
      signal: {
        ...signalPayloadFixture,
        signal_id: signalId,
        label: signalId,
      },
    }));
    mocks.fetchCaseSessionEvaluation.mockImplementation(async () => {
      const payload = await mocks.evaluateSignal({
        signalId: activeCaseSessionState.signal_id,
        graphPath: activeCaseSessionState.graph_path,
      });
      return {
        seq: activeCaseSessionState.stages.math?.seq ?? 4,
        signal: payload.signal,
        rules: { visualization: payload.rules.visualization },
        ranking: payload.diagnosis_ranking ?? [],
      };
    });
    mocks.delineateSignal.mockImplementation(async ({
      delineationStrategy,
    }: {
      delineationStrategy?: string;
    }) => ({
      delineation_strategy: delineationStrategy ?? "SharedRPeaks",
      delineation: { V2: { T_peaks: [2] } },
      heartbeat_boundaries: [1],
    }));
    mocks.uploadSignal.mockResolvedValue({ signal_id: "uploaded:new", label: "new.npy" });
    mocks.resetSignalCache.mockResolvedValue({ deleted_delineation: 1, deleted_rules: 1 });
    mocks.fetchBook.mockResolvedValue(bookResponse);
    mocks.fetchSources.mockResolvedValue({ sources: {} });
    mocks.fetchWikiPage.mockReset();
    mocks.fetchWikiPage.mockResolvedValue({
      type: "diagnosis",
      id: "stub",
      title: "Stub",
      blocks: [],
    });
    mocks.fetchWikiIndex.mockReset();
    mocks.fetchWikiIndex.mockResolvedValue([]);
    mocks.fetchUiPreferences.mockReset();
    mocks.fetchUiPreferences.mockResolvedValue({ graph_pane_height_ratio: 1 / 3 });
    mocks.saveUiPreferences.mockReset();
    mocks.saveUiPreferences.mockResolvedValue({ graph_pane_height_ratio: 1 / 3 });
    mocks.fetchReasoningAgents.mockReset();
    mocks.fetchReasoningAgents.mockResolvedValue([{ name: "V1", description: "V1" }]);
    mocks.useGraphData.mockImplementation((graphPath: string | null) => ({
      graph: graphPath ? { ...graphFixture, meta: { ...graphFixture.meta, path: graphPath } } : null,
      loading: false,
      error: null,
    }));
  });

  it("does not open the Sources wiki tab on Ctrl+Shift+F in clinician mode", async () => {
    render(<App />);
    await enterWorkspace();

    fireEvent.keyDown(window, { key: "F", ctrlKey: true, shiftKey: true });

    const workspace = await screen.findByTestId("wiki-workspace");
    expect(within(workspace).queryByTestId("wiki-tab-sources")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Search source")).not.toBeInTheDocument();
    expect(mocks.fetchBook).not.toHaveBeenCalled();
  });

  it("opens the source viewer and focuses its search field on Ctrl+Shift+F in developer mode", async () => {
    render(<App />);
    await enterWorkspace("developer");

    fireEvent.keyDown(window, { key: "F", ctrlKey: true, shiftKey: true });

    await waitFor(() => {
      const input = within(screen.getByTestId("source-viewer-search")).getByLabelText("Search source");
      expect(input).toHaveFocus();
    });
    expect(screen.getByText("Source Viewer")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Restore" })).toBeInTheDocument();
    expect(mocks.fetchBook).toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Minimize" }));
    expect(screen.queryByTestId("source-viewer-search")).not.toBeInTheDocument();

    fireEvent.keyDown(window, { key: "F", ctrlKey: true, shiftKey: true });
    await waitFor(() => {
      const input = within(screen.getByTestId("source-viewer-search")).getByLabelText("Search source");
      expect(input).toHaveFocus();
    });
    expect(screen.getByRole("button", { name: "Restore" })).toBeInTheDocument();
  });

  it("shows pane loading bars until the first evaluation finishes", async () => {
    let resolveEval = (_value: SignalEvaluationResponse) => {};
    mocks.evaluateSignal.mockImplementation(
      () => new Promise<SignalEvaluationResponse>((resolve) => {
        resolveEval = resolve;
      }),
    );

    render(<App />);
    await enterWorkspace("developer");

    const signalPane = await screen.findByTestId("signal-pane");
    expect(await screen.findByTestId("rule-nodes-loading")).toBeInTheDocument();
    await waitFor(() => {
      expect(signalPane.getAttribute("data-loading")).toBe("true");
    });
    expect(screen.getByTestId("graph-pane").getAttribute("data-node-ids")).toBe("");
    expect(screen.queryByTestId("window-recalc-cursor")).not.toBeInTheDocument();

    resolveEval(evaluationFixture);

    await waitFor(() => {
      expect(screen.queryByTestId("rule-nodes-loading")).not.toBeInTheDocument();
      expect(screen.getByTestId("signal-pane").getAttribute("data-loading")).toBe("false");
    });
    expect(await screen.findByTestId("signal-diagnosis-card-STEMI")).toBeInTheDocument();
  });

  it("shows the full graph when evaluation finds no diagnoses", async () => {
    mocks.evaluateSignal.mockResolvedValue({
      ...evaluationFixture,
      rules: {
        satisfied_rules: [],
        triggered_symptoms: [],
        resulting_diagnoses: [],
        visualization: [],
      },
    });
    render(<App />);
    await enterWorkspace("developer");

    const graphPane = await screen.findByTestId("graph-pane");
    await waitFor(() => {
      const ids = graphPane.getAttribute("data-node-ids") ?? "";
      expect(ids).toContain("diagnosis_stemi");
      expect(ids).toContain("unrelated_dx");
      expect(ids).toContain("unrelated_rule");
    });
    expect(screen.getByText("No diagnoses with rules for this signal.")).toBeInTheDocument();
  });

  it("shows a pointer spinner while a cut-window recalc is in flight", async () => {
    render(<App />);
    await enterWorkspace("developer");
    await screen.findByTestId("signal-diagnosis-card-STEMI");

    let resolveEval = (_value: SignalEvaluationResponse) => {};
    mocks.evaluateSignal.mockImplementation(
      () => new Promise<SignalEvaluationResponse>((resolve) => {
        resolveEval = resolve;
      }),
    );

    fireEvent.click(screen.getByTestId("commit-analysis-window"));

    expect(await screen.findByTestId("window-recalc-cursor")).toBeInTheDocument();
    expect(document.documentElement).toHaveClass("is-window-recalc");
    expect(screen.queryByTestId("rule-nodes-loading")).not.toBeInTheDocument();

    resolveEval(evaluationFixture);

    await waitFor(() => {
      expect(screen.queryByTestId("window-recalc-cursor")).not.toBeInTheDocument();
      expect(document.documentElement).not.toHaveClass("is-window-recalc");
    });
  });

  it("auto-evaluates and drives hover/pin overlays without auto-focus", async () => {
    render(<App />);
    await enterWorkspace("developer");

    const signalPane = await screen.findByTestId("signal-pane");
    await screen.findByTestId("signal-diagnosis-card-STEMI");
    fireEvent.click(await screen.findByTestId("signal-diagnosis-unfold-all"));
    const traceNodeButton = await screen.findByText("ST_deviation_J_point_lead_V2_above_0");

    fireEvent.mouseEnter(traceNodeButton);
    await waitFor(() => {
      expect(signalPane.getAttribute("data-hover-count")).toBe("2");
    });

    fireEvent.click(traceNodeButton);

    await waitFor(() => {
      expect(signalPane.getAttribute("data-pinned-count")).toBe("2");
      expect(signalPane.getAttribute("data-focus")).toBe("");
    });

    fireEvent.click(screen.getByRole("button", { name: /Clear pinned trace highlight/i }));

    await waitFor(() => {
      expect(signalPane.getAttribute("data-pinned-count")).toBe("0");
    });
  });

  it("clears a pinned left-panel card when it is clicked again", async () => {
    render(<App />);
    await enterWorkspace("developer");

    const signalPane = await screen.findByTestId("signal-pane");
    fireEvent.click(await screen.findByTestId("signal-diagnosis-unfold-all"));
    const traceNodeButton = await screen.findByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0");

    fireEvent.click(traceNodeButton);
    await waitFor(() => {
      expect(signalPane.getAttribute("data-pinned-count")).toBe("2");
    });
    await waitFor(() => {
      expect(screen.getByTestId("graph-pane").getAttribute("data-focused-node-id")).toBe("ST_deviation_J_point_lead_V2_above_0");
    });
    expect(traceNodeButton).toHaveClass("is-pinned");
    expect(screen.getByRole("button", { name: /Clear pinned trace highlight/i })).toBeInTheDocument();

    fireEvent.click(traceNodeButton);
    await waitFor(() => {
      expect(screen.getByTestId("signal-pane").getAttribute("data-pinned-count")).toBe("0");
    });
    expect(traceNodeButton).not.toHaveClass("is-pinned");
    expect(screen.queryByRole("button", { name: /Clear pinned trace highlight/i })).not.toBeInTheDocument();
    expect(screen.getByTestId("graph-pane").getAttribute("data-focused-node-id")).toBe("");
  });

  it("restores Diagnose Patient picks from preferences without loading the shell", async () => {
    mocks.fetchUiPreferences.mockResolvedValue({
      graph_pane_height_ratio: 1 / 3,
      diagnose_graph_path: "b.graphml",
      diagnose_patient_id: "demo",
      diagnose_signal_id: "uploaded:demo/rec",
    });
    render(<App />);

    expect(await screen.findByTestId("home-screen")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId("graph-current-label")).toHaveTextContent("None");
      expect(screen.getByTestId("signal-current-label")).toHaveTextContent("None");
    });
    await openClinicianMode();
    await waitFor(() => {
      expect(screen.getByTestId("diagnose-patient")).toBeEnabled();
    });
    fireEvent.click(screen.getByTestId("diagnose-patient"));
    await waitFor(() => {
      expect(screen.queryByTestId("diagnose-kb-file-b.graphml")).not.toBeInTheDocument();
      expect(mocks.fetchActiveKb).toHaveBeenCalled();
    });
    expect(screen.getByTestId("diagnose-open-picker")).toHaveTextContent("demo · rec");
    fireEvent.click(screen.getByTestId("diagnose-open-picker"));
    expect(screen.getByTestId("patient-row-demo")).toHaveClass("is-selected");
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toHaveClass("is-selected");
    expect(screen.queryByTestId("graph-current-label")).not.toBeInTheDocument();
  });

  it("uses active KB in clinician Diagnose Patient without a knowledge base picker", async () => {
    render(<App />);
    await openClinicianMode();
    mocks.fetchActiveKb.mockClear();
    await waitFor(() => {
      expect(screen.getByTestId("diagnose-patient")).toBeEnabled();
    });
    fireEvent.click(screen.getByTestId("diagnose-patient"));
    await waitFor(() => {
      expect(mocks.fetchActiveKb).toHaveBeenCalled();
    });
    expect(screen.queryByTestId("diagnose-kb-split")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-kb-file-a.graphml")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-kb-file-b.graphml")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-open-picker")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-active-kb")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-context-split")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-results-split")).toBeInTheDocument();
  });

  it("opens Home on startup and does not load a graph until Diagnose Patient accepts", async () => {
    mocks.fetchUiPreferences.mockResolvedValue({
      graph_pane_height_ratio: 1 / 3,
      last_graph_path: "b.graphml",
      last_signal_id: "uploaded:demo/rec",
      last_delineation_strategy: "SharedRPeaks",
    });
    render(<App />);

    expect(await screen.findByTestId("home-screen")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId("graph-current-label")).toHaveTextContent("None");
      expect(screen.getByTestId("signal-current-label")).toHaveTextContent("None");
    });
    await waitFor(() => {
      expect(screen.getByLabelText("Primary delineation strategy")).toHaveValue("SharedRPeaks");
    });
    expect(screen.getByTestId("clinician-mode")).toBeInTheDocument();
    expect(screen.getByTestId("developer-mode")).toBeInTheDocument();
    expect(screen.queryByTestId("continue-diagnosis")).not.toBeInTheDocument();
    await openClinicianMode();
    expect(screen.queryByTestId("continue-diagnosis")).not.toBeInTheDocument();
  });

  it("restores search results height from preferences without persisting the default first", async () => {
    mocks.fetchUiPreferences.mockResolvedValue({
      graph_pane_height_ratio: 1 / 3,
      search_results_height_ratio: 0.7,
      last_graph_path: "a.graphml",
    });
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId("graph-pane")).toHaveAttribute(
        "data-search-results-height-ratio",
        "0.7",
      );
    });
    expect(mocks.saveUiPreferences).not.toHaveBeenCalled();
  });

  it("shows graph, signals, and details together without a mode dropdown", async () => {
    render(<App />);

    expect(await screen.findByTestId("home-screen")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId("graph-current-label")).toHaveTextContent("None");
      expect(screen.getByTestId("signal-current-label")).toHaveTextContent("None");
    });
    expect(screen.getByTestId("clinician-mode")).toHaveTextContent("Clinician Mode");
    expect(screen.getByTestId("developer-mode")).toHaveTextContent("Developer Mode");
    expect(screen.queryByTestId("select-llm-provider")).not.toBeInTheDocument();

    await enterWorkspace();

    await waitFor(() => {
      expect(mocks.evaluateSignal).toHaveBeenCalledWith(expect.objectContaining({ graphPath: "a.graphml" }));
    });
    expect(screen.getByTestId("wiki-workspace")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-current-label")).not.toBeInTheDocument();
    expect(screen.queryByTestId("graph-current-label")).not.toBeInTheDocument();
    expect(screen.queryByTestId("manage-patient-context")).not.toBeInTheDocument();
    expect(screen.queryByTestId("select-llm-provider")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-open-browser")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-open-upload")).not.toBeInTheDocument();

    expect(screen.queryByLabelText("Switch viewer mode")).not.toBeInTheDocument();
    expect(screen.queryByTestId("graph-open-browser")).not.toBeInTheDocument();
    expect(screen.queryByTestId("extract-sources")).not.toBeInTheDocument();
    expect(screen.queryByTestId("build-kb")).not.toBeInTheDocument();
    await openDeveloperMode();
    expect(screen.getByTestId("select-llm-provider")).toHaveTextContent("Select LLM Provider");
    expect(screen.getByTestId("extract-sources")).toHaveTextContent("Extract Sources");
    expect(screen.getByTestId("build-kb")).toHaveTextContent("Build Knowledge Base");
    expect(screen.getByTestId("manage-patient-context")).toHaveTextContent("Manage Patient Context");
    expect(screen.getByTestId("select-knowledge-base")).toHaveTextContent("Select Knowledge Base");
    fireEvent.click(screen.getByTestId("select-llm-provider"));
    expect(screen.getByTestId("select-llm-provider-window")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Select LLM Provider" })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("select-llm-provider-window")).not.toBeInTheDocument();
    expect(screen.getByTestId("developer-mode-panel")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("extract-sources"));
    expect(screen.getByTestId("source-extractor")).toBeInTheDocument();
    expect(screen.getByTestId("graph-pane")).toBeInTheDocument();
    expect(screen.getByTestId("signal-pane")).toBeInTheDocument();
    expect(screen.getByTestId("details-panel")).toBeInTheDocument();
    expect(screen.getByTestId("left-center-split")).toBeInTheDocument();
    expect(screen.getByTestId("graph-signal-split")).toBeInTheDocument();
    expect(screen.getByTestId("center-graph-split")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByTestId("source-extractor")).not.toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    await waitFor(() => {
      expect(screen.getByTestId("graph-open-browser")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("graph-open-browser"));
    fireEvent.click(screen.getByRole("button", { name: "b.graphml" }));
    expect(await screen.findByTestId("diagnose-patient-window")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-active-kb")).toHaveTextContent("b.graphml");
    expect(screen.getByTestId("graph-current-label")).toHaveTextContent("a.graphml");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("diagnose-patient-window")).not.toBeInTheDocument();

    await openHome();
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    fireEvent.click(screen.getByRole("button", { name: "rec" }));
    const signalPane = await screen.findByTestId("signal-pane");
    expect(signalPane.getAttribute("data-signal-id")).toBe("uploaded:ptb_xl/00001_hr");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getByTestId("developer-mode-panel")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("continue-diagnosis"));

    fireEvent.click(await screen.findByTestId("signal-diagnosis-unfold-all"));
    const traceNodeButton = await screen.findByText("ST_deviation_J_point_lead_V2_above_0");
    fireEvent.click(traceNodeButton);

    const graphPane = await screen.findByTestId("graph-pane");
    await waitFor(() => {
      expect(graphPane.getAttribute("data-path")).toBe("a.graphml");
      expect(graphPane.getAttribute("data-highlighted-nodes")).toBe("");
      expect(graphPane.getAttribute("data-focused-node-id")).toBe("ST_deviation_J_point_lead_V2_above_0");
      expect(Number(graphPane.getAttribute("data-focused-node-token"))).toBeGreaterThan(0);
    });
  });

  it("picks, browses, and publishes the active KB from Select Knowledge Base", async () => {
    mocks.saveActiveKb.mockImplementation(async (path: string) => ({ path, source: "stored" as const }));
    render(<App />);
    await openDeveloperMode();
    fireEvent.click(screen.getByTestId("select-knowledge-base"));
    const panel = await screen.findByTestId("select-knowledge-base-window");
    fireEvent.click(within(panel).getByTestId("select-kb-open-picker"));
    expect(screen.getByTestId("graph-browser-file-a.graphml")).toBeInTheDocument();
    expect(screen.getByTestId("graph-browser-file-b.graphml")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("graph-browser-file-b.graphml"));
    expect(within(panel).getByTestId("graph-pane")).toHaveAttribute("data-path", "b.graphml");
    expect(within(panel).getByTestId("details-panel")).toBeInTheDocument();
    expect(within(panel).getByTestId("select-kb-split")).toBeInTheDocument();
    fireEvent.click(within(panel).getByText("graph-node-STEMI_rule"));
    expect(within(panel).getByTestId("details-panel")).toHaveTextContent("Node Details");
    fireEvent.click(within(panel).getByTestId("publish-active-kb"));
    await waitFor(() => {
      expect(mocks.saveActiveKb).toHaveBeenCalledWith("b.graphml");
    });
    expect(within(panel).getByTestId("publish-active-kb-note")).toHaveTextContent("Active KB set to b.graphml.");
  });

  it("resets history when publishing B and when deleting A", async () => {
    mocks.saveActiveKb.mockImplementation(async (path: string) => {
      notifyCacheInputsChanged();
      return { path, source: "stored" as const };
    });
    mocks.deleteKnowledgeBase.mockImplementation(async (path: string) => {
      notifyCacheInputsChanged();
      return { path, graphs: path === "a.graphml" ? ["b.graphml"] : ["a.graphml"] };
    });
    render(<App />);
    await openDeveloperMode();
    fireEvent.click(screen.getByTestId("select-knowledge-base"));
    const panel = await screen.findByTestId("select-knowledge-base-window");
    fireEvent.click(within(panel).getByTestId("select-kb-open-picker"));
    fireEvent.click(screen.getByTestId("graph-browser-file-b.graphml"));
    fireEvent.click(within(panel).getByTestId("publish-active-kb"));
    await waitFor(() => {
      expect(mocks.saveActiveKb).toHaveBeenCalledWith("b.graphml");
    });
    await waitFor(() => {
      expect(screen.queryByTestId("select-knowledge-base-window")).not.toBeInTheDocument();
    });
    expect(screen.getByTestId("developer-mode-panel")).toBeInTheDocument();
    window.history.back();
    window.history.back();
    window.history.back();
    expect(screen.getByTestId("developer-mode-panel")).toBeInTheDocument();
    expect(screen.queryByTestId("select-knowledge-base-window")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("select-knowledge-base"));
    const reopened = await screen.findByTestId("select-knowledge-base-window");
    fireEvent.click(within(reopened).getByTestId("select-kb-open-picker"));
    fireEvent.click(screen.getByTestId("graph-browser-file-a.graphml"));
    fireEvent.click(within(reopened).getByTestId("delete-kb"));
    fireEvent.click(screen.getByTestId("delete-kb-confirm"));
    await waitFor(() => {
      expect(mocks.deleteKnowledgeBase).toHaveBeenCalledWith("a.graphml");
    });
    await waitFor(() => {
      expect(screen.queryByTestId("select-knowledge-base-window")).not.toBeInTheDocument();
    });
    expect(screen.getByTestId("developer-mode-panel")).toBeInTheDocument();
    window.history.back();
    window.history.back();
    window.history.back();
    expect(screen.getByTestId("developer-mode-panel")).toBeInTheDocument();
    expect(screen.queryByTestId("select-knowledge-base-window")).not.toBeInTheDocument();
  });

  it("uses wiki workspace tabs in clinician mode and triple panel in developer mode", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    expect(screen.getByTestId("wiki-workspace")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-tab-signal")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-tab-report")).not.toBeInTheDocument();
    expect(screen.queryByTestId("wiki-tab-graph")).not.toBeInTheDocument();
    expect(screen.queryByTestId("left-center-split")).not.toBeInTheDocument();
    expect(screen.queryByTestId("center-graph-split")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-diagnosis-card-STEMI")).not.toBeInTheDocument();

    await openHome();
    await openDeveloperMode();
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    expect(screen.queryByTestId("wiki-workspace")).not.toBeInTheDocument();
    expect(screen.getByTestId("center-graph-split")).toBeInTheDocument();
    expect(screen.getByTestId("graph-signal-split")).toBeInTheDocument();
    expect(screen.getByTestId("details-panel")).toBeInTheDocument();
  });

  it("reopens the report tab after it is closed", async () => {
    mocks.startCaseSession.mockImplementation(async (body: CaseSessionRequestBody) => {
      const session: CaseSessionPublicState = {
        ...caseSessionFixture,
        patient_id: body.patient_id,
        signal_id: body.signal_id,
        graph_path: body.graph_path,
        stages: {
          ...caseSessionFixture.stages,
          reasoning: { state: "done" },
          report: { state: "done" },
        },
      };
      mocks.fetchCaseSession.mockResolvedValue(session);
      mocks.runCaseSession.mockResolvedValue(session);
      return session;
    });
    render(<App />);
    await enterWorkspace("clinician");
    expect(screen.queryByTestId("wiki-tab-report")).not.toBeInTheDocument();
    fireEvent.click(await screen.findByTestId("stage-progress-report-button"));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-tab-report")).toBeInTheDocument();
    });
  });

  it("does not abandon a builder run on pagehide when none is live", async () => {
    render(<App />);
    expect(await screen.findByTestId("home-screen")).toBeInTheDocument();
    window.dispatchEvent(new Event("pagehide"));
    expect(mocks.abandonBuilderRun).not.toHaveBeenCalled();
  });

  it("keeps the graph and plots when an inactive diagnosis is selected", async () => {
    mocks.evaluateSignal.mockImplementation(async ({ signalId }: { signalId: string }) => ({
      ...evaluationFixture,
      signal: {
        ...signalPayloadFixture,
        signal_id: signalId,
        label: signalId,
      },
      diagnosis_ranking: [
        { name: "STEMI", rank: 1, active: true },
        { name: "MINOCA", rank: 2, active: false },
      ],
    }));
    render(<App />);
    await enterWorkspace("developer");

    const graphPane = await screen.findByTestId("graph-pane");
    const signalPane = await screen.findByTestId("signal-pane");
    await waitFor(() => {
      expect(graphPane.getAttribute("data-node-ids")).toContain("diagnosis_stemi");
      expect(signalPane.getAttribute("data-visible-leads")).toBe("V2,II");
    });

    fireEvent.click(within(await screen.findByTestId("signal-diagnosis-card-MINOCA")).getByRole("button", { name: /MINOCA/ }));

    await waitFor(() => {
      expect(screen.getByTestId("signal-diagnosis-card-MINOCA")).toHaveClass("is-scope");
    });
    expect(graphPane.getAttribute("data-node-ids")).toContain("diagnosis_stemi");
    expect(graphPane.getAttribute("data-node-ids")).not.toBe("");
    expect(graphPane.getAttribute("data-fold-root-id")).toBe("diagnosis_stemi");
    expect(signalPane.getAttribute("data-visible-leads")).toBe("V2,II");
    expect(screen.getByTestId("details-panel")).toBeInTheDocument();
  });

  it("keeps the fold root when a left-panel node with empty indexes is clicked", async () => {
    const graphWithEmptyIndexSiblings: GraphResponse = {
      ...graphFixture,
      nodes: [
        ...graphFixture.nodes,
        { id: "heart_rate", label: "heart_rate", type: "ECG", sources: [], attrs: {} },
        { id: "age", label: "age", type: "Patient", sources: [], attrs: { datatype: "number" } },
      ],
      edges: [
        ...graphFixture.edges,
        { id: "e5", from: "heart_rate", to: "STEMI_rule", sources: [], attrs: {} },
        { id: "e6", from: "age", to: "STEMI_rule", sources: [], attrs: {} },
      ],
    };
    mocks.useGraphData.mockImplementation((graphPath: string | null) => ({
      graph: graphPath
        ? { ...graphWithEmptyIndexSiblings, meta: { ...graphFixture.meta, path: graphPath } }
        : null,
      loading: false,
      error: null,
    }));
    mocks.evaluateSignal.mockImplementation(async ({ signalId }: { signalId: string }) => ({
      ...evaluationFixture,
      signal: {
        ...signalPayloadFixture,
        signal_id: signalId,
        label: signalId,
      },
      rules: {
        ...evaluationFixture.rules,
        visualization: [
          {
            ...evaluationFixture.rules.visualization[0],
            triggered_symptoms: [
              evaluationFixture.rules.visualization[0].triggered_symptoms[0],
              {
                node_name: "heart_rate",
                source: "metric",
                formula: null,
                lead: "II",
                metric_name: "heart_rate",
                value: 64,
                indexes: { kind: "points", points: [], ranges: [] },
                components: [],
              },
              {
                node_name: "age",
                source: "patient",
                formula: null,
                lead: null,
                metric_name: null,
                value: 78,
                indexes: { kind: "points", points: [], ranges: [] },
                components: [],
              },
            ],
          },
        ],
      },
    }));

    render(<App />);
    await enterWorkspace("developer");

    const graphPane = await screen.findByTestId("graph-pane");
    await waitFor(() => {
      expect(graphPane.getAttribute("data-fold-root-id")).toBe("diagnosis_stemi");
      expect(graphPane.getAttribute("data-node-ids")).toContain("diagnosis_stemi");
    });
    const foldRoot = graphPane.getAttribute("data-fold-root-id");
    const nodeIds = graphPane.getAttribute("data-node-ids");

    fireEvent.click(await screen.findByTestId("signal-diagnosis-unfold-all"));
    fireEvent.click(await screen.findByTestId("signal-trace-node-heart_rate"));

    await waitFor(() => {
      expect(screen.getByTestId("details-panel")).toHaveTextContent("heart_rate");
      expect(graphPane.getAttribute("data-focused-node-id")).toBe("heart_rate");
    });
    expect(graphPane.getAttribute("data-fold-root-id")).toBe(foldRoot);
    expect(graphPane.getAttribute("data-node-ids")).toBe(nodeIds);
    expect(graphPane.getAttribute("data-node-ids")).not.toBe("");

    fireEvent.click(screen.getByTestId("signal-trace-node-age"));
    await waitFor(() => {
      expect(screen.getByTestId("details-panel")).toHaveTextContent("age");
      expect(graphPane.getAttribute("data-focused-node-id")).toBe("age");
    });
    expect(graphPane.getAttribute("data-fold-root-id")).toBe(foldRoot);
    expect(graphPane.getAttribute("data-node-ids")).toBe(nodeIds);
  });

  it("filters the graph and formula leads to the selected diagnosis", async () => {
    render(<App />);
    await enterWorkspace("developer");

    const graphPane = await screen.findByTestId("graph-pane");
    const signalPane = await screen.findByTestId("signal-pane");

    await waitFor(() => {
      expect(graphPane.getAttribute("data-node-ids")?.split(",").sort()).toEqual([
        "ST_deviation_J_point_lead_V2_above_0",
        "STEMI_rule",
        "diagnosis_stemi",
        "metric_v2",
      ].sort());
      expect(graphPane.getAttribute("data-fold-root-id")).toBe("diagnosis_stemi");
      expect(signalPane.getAttribute("data-visible-leads")).toBe("V2,II");
    });
    expect(graphPane.getAttribute("data-node-ids")).not.toContain("unrelated");
  });

  it("highlights child delineation overlays on diagnosis/rule hover, pins on click, and clears with Escape", async () => {
    render(<App />);
    await enterWorkspace("developer");

    const signalPane = await screen.findByTestId("signal-pane");
    const graphPane = await screen.findByTestId("graph-pane");
    const diagnosisCard = await screen.findByTestId("signal-diagnosis-card-STEMI");
    fireEvent.click(await screen.findByTestId("signal-diagnosis-unfold-all"));
    const ruleCard = await screen.findByTestId("signal-rule-card-STEMI_rule");
    const leadIIMetric = await screen.findByTestId("signal-trace-node-metric_ii");

    fireEvent.mouseEnter(within(diagnosisCard).getByRole("button", { name: "STEMI" }));
    await waitFor(() => {
      const hover = signalPane.getAttribute("data-hover-overlays") ?? "";
      expect(hover).not.toContain("P_offsets");
      expect(graphPane.getAttribute("data-highlighted-nodes")).toBe("diagnosis_stemi");
    });

    fireEvent.click(within(diagnosisCard).getByRole("button", { name: "STEMI" }));
    await waitFor(() => {
      expect(graphPane.getAttribute("data-selected-node-id")).toBe("diagnosis_stemi");
      expect(graphPane.getAttribute("data-focused-node-id")).toBe("diagnosis_stemi");
      expect(Number(graphPane.getAttribute("data-focused-node-token"))).toBeGreaterThan(0);
    });

    fireEvent.mouseEnter(leadIIMetric);
    await waitFor(() => {
      expect(signalPane.getAttribute("data-hover-overlays")).toBe("II:P_offsets,R_onsets,R_offsets");
    });

    fireEvent.mouseEnter(ruleCard);
    await waitFor(() => {
      const hover = signalPane.getAttribute("data-hover-overlays") ?? "";
      expect(hover).not.toContain("P_offsets");
      expect(graphPane.getAttribute("data-highlighted-nodes")).toBe("STEMI_rule");
    });

    fireEvent.click(ruleCard);
    await waitFor(() => {
      const pinned = signalPane.getAttribute("data-pinned-overlays") ?? "";
      expect(pinned).not.toContain("P_offsets");
      expect(graphPane.getAttribute("data-selected-node-id")).toBe("STEMI_rule");
      expect(graphPane.getAttribute("data-focused-node-id")).toBe("STEMI_rule");
    });
    expect(ruleCard).toHaveClass("is-pinned");
    expect(screen.getByTestId("details-panel")).toHaveTextContent("STEMI rule");

    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(signalPane.getAttribute("data-pinned-overlays")).toBe("");
    });
    expect(ruleCard).not.toHaveClass("is-pinned");
    expect(graphPane).toHaveAttribute("data-selected-node-id", "");
    expect(screen.getByTestId("details-panel")).not.toHaveTextContent("STEMI rule");
  });

  it("keeps clicked guides after hover ends and clears them before deselecting the card", async () => {
    render(<App />);
    await enterWorkspace("developer");

    const signalPane = await screen.findByTestId("signal-pane");
    await screen.findByTestId("signal-diagnosis-card-STEMI");
    fireEvent.click(await screen.findByTestId("signal-diagnosis-unfold-all"));
    const ruleCard = await screen.findByTestId("signal-rule-card-STEMI_rule");
    fireEvent.click(ruleCard);
    await waitFor(() => {
      expect(ruleCard).toHaveClass("is-pinned");
    });

    const parentValues = screen.getByTestId("signal-trace-values-ST_deviation_J_point_lead_V2_above_0");
    const parentBeats = screen.getByTestId("signal-trace-heartbeats-ST_deviation_J_point_lead_V2_above_0");
    fireEvent.click(parentValues);
    expect(ruleCard).toHaveClass("is-pinned");
    expect(parentValues).toHaveClass("is-guide-selected");
    expect(parentBeats).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-metric_ii")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-metric_v2")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-indexes-metric_ii")).not.toHaveClass("is-guide-selected");
    expect(signalPane.getAttribute("data-index-guides")).not.toBe("");

    fireEvent.click(screen.getByTestId("signal-trace-values-metric_ii"));
    expect(parentValues).not.toHaveClass("is-guide-selected");
    expect(parentBeats).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-metric_ii")).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-metric_v2")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-indexes-metric_v2")).not.toHaveClass("is-guide-selected");
    expect(signalPane.getAttribute("data-index-guides") ?? "").not.toContain("II:");
    fireEvent.click(screen.getByTestId("signal-trace-values-metric_v2"));
    fireEvent.click(parentValues);
    expect(parentValues).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-metric_ii")).toHaveClass("is-guide-selected");

    fireEvent.click(parentValues);
    expect(parentValues).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-metric_ii")).not.toHaveClass("is-guide-selected");
    expect(signalPane.getAttribute("data-index-guides")).toBe("");

    fireEvent.click(parentValues);
    fireEvent.click(screen.getByTestId("signal-trace-indexes-metric_ii"));
    expect(screen.getByTestId("signal-trace-indexes-metric_ii")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-metric_v2")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-indexes-metric_v2")).not.toHaveClass("is-guide-selected");
    const guides = signalPane.getAttribute("data-index-guides") ?? "";
    expect(guides).toContain("g12");
    expect(ruleCard).toHaveClass("is-pinned");

    fireEvent.click(screen.getByTestId("graph-open-browser"));
    expect(await screen.findByTestId("graph-browser-dialog")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByTestId("graph-browser-dialog")).not.toBeInTheDocument();
    });
    expect(screen.getByTestId("signal-pane").getAttribute("data-index-guides")).toContain("g12");
    expect(ruleCard).toHaveClass("is-pinned");

    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.getByTestId("signal-pane").getAttribute("data-index-guides")).toBe("");
    });
    expect(parentValues).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-indexes-metric_ii")).not.toHaveClass("is-guide-selected");
    expect(ruleCard).toHaveClass("is-pinned");

    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(ruleCard).not.toHaveClass("is-pinned");
    });
  });

  it("hides a lead from the diagnosis set and inspects a graph node without pinning it", async () => {
    render(<App />);
    await enterWorkspace("developer");

    const signalPane = await screen.findByTestId("signal-pane");
    const graphPane = await screen.findByTestId("graph-pane");
    await waitFor(() => {
      expect(signalPane.getAttribute("data-visible-leads")).toBe("V2,II");
    });

    fireEvent.click(screen.getByRole("button", { name: "hide-II" }));
    await waitFor(() => {
      expect(signalPane.getAttribute("data-visible-leads")).toBe("V2");
    });

    fireEvent.click(screen.getByRole("button", { name: "graph-node-STEMI_rule" }));
    await waitFor(() => {
      expect(graphPane.getAttribute("data-selected-node-id")).toBe("STEMI_rule");
      expect(graphPane.getAttribute("data-fold-root-id")).toBe("diagnosis_stemi");
    });
    expect(screen.getByTestId("details-panel")).toHaveTextContent("STEMI rule");
    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();
  });

  it("inspects a graph node without unloading the current diagnosis", async () => {
    render(<App />);
    await enterWorkspace("developer");

    const graphPane = await screen.findByTestId("graph-pane");
    await screen.findByTestId("signal-diagnosis-card-STEMI");
    await waitFor(() => {
      expect(graphPane.getAttribute("data-selected-node-id")).toBe("diagnosis_stemi");
    });
    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();

    fireEvent.click(await screen.findByRole("button", { name: "graph-node-metric_v2" }));
    await waitFor(() => {
      expect(graphPane.getAttribute("data-selected-node-id")).toBe("metric_v2");
      expect(graphPane.getAttribute("data-fold-root-id")).toBe("diagnosis_stemi");
    });
    expect(screen.getByTestId("details-panel")).toHaveTextContent("metric_v2");
    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-trace-node-metric_v2")).not.toBeInTheDocument();
  });

  it("drags the graph/signal split and persists the height ratio", async () => {
    render(<App />);
    await enterWorkspace("developer");

    const split = await screen.findByTestId("graph-signal-split");
    expect(split).toHaveAttribute("role", "separator");

    fireEvent.pointerDown(split, { pointerId: 1, clientY: 150 });
    fireEvent.pointerUp(split, { pointerId: 1, clientY: 150 });

    await waitFor(() => {
      expect(mocks.saveUiPreferences).toHaveBeenCalled();
    });
    const saved = mocks.saveUiPreferences.mock.calls.at(-1)?.[0] as { graph_pane_height_ratio: number };
    expect(saved.graph_pane_height_ratio).toBeGreaterThanOrEqual(0);
    expect(saved.graph_pane_height_ratio).toBeLessThanOrEqual(1);
  });

  it("saves a picked reasoning agent and leaves it out of a later layout save", async () => {
    mocks.fetchReasoningAgents.mockResolvedValue([
      { name: "V8", description: "V8" },
      { name: "V9", description: "V9" },
      { name: "V10", description: "V10" },
    ]);
    render(<App />);
    await enterWorkspace("clinician");
    const select = await screen.findByTestId("stage-progress-reasoning-agent");
    await waitFor(() => {
      expect(within(select).getByRole("option", { name: "V9" })).toBeInTheDocument();
    });
    expect(select).toHaveValue("V10");
    mocks.saveUiPreferences.mockClear();
    fireEvent.change(select, { target: { value: "V9" } });
    await waitFor(() => {
      expect(mocks.saveUiPreferences).toHaveBeenCalled();
    });
    const picked = mocks.saveUiPreferences.mock.calls.at(-1)?.[0] as {
      case_session_reasoning_agent?: string;
      case_session_reasoning_agent_chosen?: boolean;
    };
    expect(picked.case_session_reasoning_agent).toBe("V9");
    expect(picked.case_session_reasoning_agent_chosen).toBe(true);

    await openHome();
    await openDeveloperMode();
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    mocks.saveUiPreferences.mockClear();
    const split = await screen.findByTestId("graph-signal-split");
    fireEvent.pointerDown(split, { pointerId: 1, clientY: 150 });
    fireEvent.pointerUp(split, { pointerId: 1, clientY: 150 });
    await waitFor(() => {
      expect(mocks.saveUiPreferences).toHaveBeenCalled();
    });
    const layout = mocks.saveUiPreferences.mock.calls.at(-1)?.[0] as Record<string, unknown>;
    expect(layout).not.toHaveProperty("case_session_reasoning_agent");
    expect(layout).not.toHaveProperty("case_session_reasoning_agent_chosen");
  });

  it("always shows an upload report popup and blocks mismatched file names", async () => {
    render(<App />);
    await openClinicianMode();
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    submitSignalUpload(
      [new File([new Uint8Array([1])], "039c.npy")],
      [new File(
        [JSON.stringify({ fs: 500, channels: ["I"], inflations: [] })],
        "other.json",
        { type: "application/json" },
      )],
    );

    expect(await screen.findByTestId("upload-report-dialog")).toBeInTheDocument();
    expect(screen.getByTestId("patient-context")).toBeInTheDocument();
    expect(screen.getByTestId("upload-report-page")).toHaveTextContent("1 / 2");
    expect(screen.getByTestId("upload-report-file-issues")).toHaveTextContent("do not match");
    fireEvent.click(screen.getByTestId("upload-report-next"));
    expect(screen.getByTestId("upload-json-key-fs")).toHaveClass("is-ok");
    expect(screen.getByTestId("upload-json-key-inflations")).toHaveClass("is-bad");
    expect(mocks.uploadSignal).not.toHaveBeenCalled();

    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("upload-report-dialog")).not.toBeInTheDocument();
    expect(screen.getByTestId("patient-context")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("patient-context")).not.toBeInTheDocument();
    expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("manage-patient-context"));
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    submitSignalUpload(
      [new File([new Uint8Array([1])], "039c.npy")],
      [new File(
        [JSON.stringify({ fs: 500, channels: ["I", "II"] })],
        "039c.json",
        { type: "application/json" },
      )],
    );

    expect(await screen.findByTestId("upload-report-dialog")).toBeInTheDocument();
    await waitFor(() => {
      expect(mocks.uploadSignal).toHaveBeenCalledTimes(1);
    });
    expect(mocks.uploadSignal).toHaveBeenCalledWith(expect.any(File), expect.any(File), "demo", undefined);
    expect(screen.getByTestId("upload-report-summary")).toHaveTextContent("Uploaded 039c.npy + 039c.json");
    expect(screen.getByTestId("upload-json-key-channels")).toHaveClass("is-ok");
  });

  it("uploads multiple matching pairs and pages through the report", async () => {
    mocks.uploadSignal.mockClear();
    render(<App />);
    await openClinicianMode();
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    submitSignalUpload(
      [
        new File([new Uint8Array([1])], "a.npy"),
        new File([new Uint8Array([1])], "b.npy"),
      ],
      [
        new File([JSON.stringify({ fs: 500, channels: ["I"] })], "a.json", { type: "application/json" }),
        new File([JSON.stringify({ fs: 250, channels: ["II"] })], "b.json", { type: "application/json" }),
      ],
    );

    expect(await screen.findByTestId("upload-report-dialog")).toBeInTheDocument();
    await waitFor(() => {
      expect(mocks.uploadSignal).toHaveBeenCalledTimes(2);
    });
    expect(screen.getByTestId("upload-report-page")).toHaveTextContent("1 / 2");
    fireEvent.click(screen.getByTestId("upload-report-next"));
    expect(screen.getByTestId("upload-report-page")).toHaveTextContent("2 / 2");
    expect(screen.getByTestId("upload-report-summary").textContent).toMatch(/Uploaded b\.npy \+ b\.json|Uploaded a\.npy \+ a\.json/);
  });

  it("compares delineation strategies with paired lead plots", async () => {
    mocks.evaluateSignal.mockImplementation(async ({ signalId }: { signalId: string }) => ({
      ...evaluationFixture,
      signal: {
        ...signalPayloadFixture,
        signal_id: signalId,
        label: signalId,
        delineation: { V2: { T_peaks: [1] } },
      },
    }));
    render(<App />);
    await enterWorkspace();
    const workspace = await screen.findByTestId("wiki-workspace");
    fireEvent.change(within(workspace).getByLabelText("Compare delineation strategy"), {
      target: { value: "SharedRPeaks" },
    });
    await waitFor(() => {
      expect(mocks.delineateSignal).toHaveBeenCalled();
      const pane = within(workspace).getByTestId("signal-pane");
      expect(pane).toHaveAttribute("data-comparing", "true");
      expect(pane).toHaveAttribute("data-primary-strategy", "IndependentDelineators");
      expect(pane).toHaveAttribute("data-compare-strategy", "SharedRPeaks");
    });
    fireEvent.click(within(workspace).getByRole("button", { name: "Turn off delineation comparison" }));
    await waitFor(() => {
      const pane = within(workspace).getByTestId("signal-pane");
      expect(pane).toHaveAttribute("data-comparing", "false");
      expect(within(workspace).getByLabelText("Compare delineation strategy")).toHaveValue("");
      expect(within(workspace).queryByRole("button", { name: "Turn off delineation comparison" })).not.toBeInTheDocument();
    });
  });

  it("swaps delineation strategies when the arrow is clicked", async () => {
    render(<App />);
    await enterWorkspace();
    const workspace = await screen.findByTestId("wiki-workspace");
    const left = within(workspace).getByLabelText("Primary delineation strategy");
    const right = within(workspace).getByLabelText("Compare delineation strategy");
    expect(left).toHaveValue("IndependentDelineators");
    expect(right).toHaveValue("");
    fireEvent.change(right, { target: { value: "SharedRPeaks" } });
    await waitFor(() => {
      expect(right).toHaveValue("SharedRPeaks");
      expect(within(workspace).getByTestId("signal-pane")).toHaveAttribute("data-compare-strategy", "SharedRPeaks");
      expect(within(workspace).getByRole("button", { name: "Swap delineation strategies" })).toBeEnabled();
    });
    fireEvent.click(within(workspace).getByRole("button", { name: "Swap delineation strategies" }));
    await waitFor(() => {
      expect(within(workspace).getByLabelText("Primary delineation strategy")).toHaveValue("SharedRPeaks");
      expect(within(workspace).getByLabelText("Compare delineation strategy")).toHaveValue("IndependentDelineators");
    });
  });

  it("keeps delineation comparison until Diagnose Patient accepts another signal", async () => {
    render(<App />);
    await enterWorkspace();
    const workspace = await screen.findByTestId("wiki-workspace");
    fireEvent.change(within(workspace).getByLabelText("Compare delineation strategy"), {
      target: { value: "SharedRPeaks" },
    });
    await waitFor(() => {
      expect(within(workspace).getByTestId("signal-pane")).toHaveAttribute("data-comparing", "true");
    });
    await openHome();
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    fireEvent.click(screen.getByRole("button", { name: "rec" }));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    const workspaceAfterContinue = await openWikiSignalTab();
    await waitFor(() => {
      expect(within(workspaceAfterContinue).getByTestId("signal-pane")).toHaveAttribute("data-comparing", "true");
    });
    await openHome();
    await waitFor(() => {
      expect(screen.getByTestId("diagnose-patient")).toBeEnabled();
    });
    fireEvent.click(await screen.findByTestId("diagnose-patient"));
    await screen.findByTestId("diagnose-patient-window");
    fireEvent.click(await screen.findByTestId("diagnose-open-picker"));
    fireEvent.click(await screen.findByTestId("patient-row-demo"));
    fireEvent.click(await screen.findByTestId("patient-signal-file-uploaded:demo/rec"));
    await waitFor(() => {
      expect(screen.getByTestId("diagnose-assign")).toBeEnabled();
    });
    const accept = screen.getByTestId("diagnose-accept") as HTMLButtonElement;
    if (accept.disabled) {
      fireEvent.click(screen.getByTestId("diagnose-assign"));
      await waitFor(() => {
        expect(screen.getByTestId("diagnose-accept")).toBeEnabled();
      });
    }
    fireEvent.click(screen.getByTestId("diagnose-accept"));
    await waitFor(() => {
      expect(screen.queryByTestId("diagnose-patient-window")).not.toBeInTheDocument();
    });
    const workspaceAfterAccept = await openWikiSignalTab();
    await waitFor(() => {
      expect(within(workspaceAfterAccept).getByTestId("signal-pane")).toHaveAttribute("data-comparing", "false");
    });
    expect(within(workspaceAfterAccept).getByLabelText("Compare delineation strategy")).toHaveValue("");
    expect(within(workspaceAfterAccept).queryByRole("button", { name: "Turn off delineation comparison" })).not.toBeInTheDocument();
  });

  it("opens patient context without a cache-deletion button", async () => {
    render(<App />);
    await openClinicianMode();
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    expect(screen.getByTestId("patient-context")).toBeInTheDocument();
    const rows = screen.getAllByTestId(/patient-row-/);
    expect(rows.map((row) => row.textContent)).toEqual(["demo", "PTB-XL"]);
    fireEvent.click(screen.getByTestId("patient-row-ptb_xl"));
    expect(screen.getByTestId("patient-add-document")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-add-document"));
    expect(screen.getByTestId("patient-document-upload")).toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-upload-ptb_xl")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear cache" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear rule cache" })).not.toBeInTheDocument();
    expect(mocks.resetSignalCache).not.toHaveBeenCalled();
    expect(screen.getByTestId("patient-context")).toBeInTheDocument();
  });

  it("ignores Ctrl+Shift+F while patient context is open", async () => {
    render(<App />);
    await openClinicianMode();
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    fireEvent.keyDown(window, { key: "F", ctrlKey: true, shiftKey: true });
    expect(screen.queryByText("Source Viewer")).not.toBeInTheDocument();
    expect(screen.getByTestId("patient-context")).toBeInTheDocument();
  });

  it("returns to the mode panel when a tool is closed, and Back goes to Home", async () => {
    render(<App />);
    expect(await screen.findByTestId("home-screen")).toBeInTheDocument();
    expect(screen.queryByTestId("continue-diagnosis")).not.toBeInTheDocument();
    await openDeveloperMode();
    expect(screen.queryByTestId("continue-diagnosis")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("extract-sources"));
    expect(screen.getByTestId("source-extractor")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("source-extractor")).not.toBeInTheDocument();
    expect(screen.getByTestId("developer-mode-panel")).toBeInTheDocument();
    expect(screen.queryByTestId("home-screen")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("mode-back"));
    expect(screen.getByTestId("home-screen")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "F", ctrlKey: true, shiftKey: true });
    expect(screen.queryByText("Source Viewer")).not.toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getByTestId("home-screen")).toBeInTheDocument();
    await enterWorkspace();
    expect(screen.queryByTestId("home-screen")).not.toBeInTheDocument();
    expect(screen.queryByTestId("clinician-mode-panel")).not.toBeInTheDocument();
    await openHome();
    expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    expect(screen.queryByTestId("clinician-mode-panel")).not.toBeInTheDocument();
    await openWikiSignalTab();
    expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-hide-ground-truth", "true");
  });

  it("hides signal ground truth after Clinician Mode and keeps it in Developer Mode", async () => {
    render(<App />);
    await enterWorkspace();
    expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-hide-ground-truth", "true");
    await openHome();
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    await openWikiSignalTab();
    expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-hide-ground-truth", "true");

    await openHome();
    fireEvent.click(screen.getByTestId("mode-back"));
    fireEvent.click(screen.getByTestId("developer-mode"));
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-hide-ground-truth", "false");

    await openHome();
    fireEvent.click(screen.getByTestId("mode-back"));
    fireEvent.click(screen.getByTestId("clinician-mode"));
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    await openWikiSignalTab();
    expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-hide-ground-truth", "true");
  });

  it("keeps signal ground truth visible after Developer Mode Diagnose Patient", async () => {
    render(<App />);
    await enterWorkspace("developer");
    expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-hide-ground-truth", "false");
  });

  it("accepts assigned patient values into the main window", async () => {
    mocks.assignPatientValues.mockResolvedValue({
      assignments: [{
        node_name: "age",
        label: "Age",
        datatype: "number",
        subject_key: "age",
        description: "Age in years",
        value: 70,
        quotes: ["The patient is 70 years old."],
      }],
    });
    render(<App />);
    await openClinicianMode();
    await waitFor(() => {
      expect(screen.getByTestId("diagnose-patient")).toBeEnabled();
    });
    fireEvent.click(screen.getByTestId("diagnose-patient"));
    expect(screen.queryByTestId("diagnose-kb-file-a.graphml")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(mocks.fetchActiveKb).toHaveBeenCalled();
    });
    fireEvent.click(await screen.findByTestId("diagnose-open-picker"));
    fireEvent.click(await screen.findByTestId("patient-row-demo"));
    fireEvent.click(await screen.findByTestId("patient-signal-file-uploaded:demo/rec"));
    await waitFor(() => {
      expect(screen.getByTestId("diagnose-assign")).toBeEnabled();
    });
    fireEvent.click(screen.getByTestId("diagnose-assign"));
    const age = await screen.findByTestId("diagnose-value-age");
    expect(age).toHaveValue("70");
    expect(screen.getByText("The patient is 70 years old.")).toBeInTheDocument();
    fireEvent.change(age, { target: { value: "71" } });
    mocks.evaluateSignal.mockClear();
    fireEvent.click(screen.getByTestId("diagnose-accept"));
    await waitFor(() => {
      expect(mocks.savePatientAssignmentCache).toHaveBeenCalledWith(expect.objectContaining({
        graphPath: "a.graphml",
        patientId: "demo",
        signalId: "uploaded:demo/rec",
      }));
    });
    expect(screen.queryByTestId("home-screen")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-patient-window")).not.toBeInTheDocument();
    await openWikiSignalTab();
    await waitFor(() => {
      expect(mocks.evaluateSignal).toHaveBeenCalledWith(expect.objectContaining({ graphPath: "a.graphml" }));
      expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-signal-id", "uploaded:demo/rec");
    });
    await waitFor(() => {
      expect(mocks.evaluateSignal).toHaveBeenCalledWith(expect.objectContaining({
        graphPath: "a.graphml",
        signalId: "uploaded:demo/rec",
        patientValues: { age: 71 },
        acceptSession: true,
      }));
    });
  });

  it("enables Apply Diagnosis Reasoning only after the stretch is cached", async () => {
    let resolveEval: (value: SignalEvaluationResponse) => void = () => {};
    mocks.evaluateSignal.mockImplementation(
      () => new Promise<SignalEvaluationResponse>((resolve) => {
        resolveEval = resolve;
      }),
    );
    render(<App />);
    await enterWorkspace("developer");
    const button = screen.getByTestId("open-diagnosis-reasoning");
    expect(button).toBeDisabled();
    await waitFor(() => {
      expect(screen.getByTitle("Rules for this stretch are still loading.")).toContainElement(button);
    });
    resolveEval({
      ...evaluationFixture,
      rules_cached: true,
      graph_path: "a.graphml",
      signal: {
        ...signalPayloadFixture,
        signal_id: "uploaded:ptb_xl/00001_hr",
      },
    });
    await waitFor(() => {
      expect(button).toBeEnabled();
    });
  });

  it("shows math verdicts when math is ready in clinician mode", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    expect(screen.queryByTestId("math-verdict-list")).not.toBeInTheDocument();
    await openWikiPanel("rule_cards");
    fireEvent.click(await screen.findByTestId("signal-diagnosis-unfold-all"));
    expect(await screen.findByTestId("math-verdict-evidence-STEMI")).toBeInTheDocument();
    expect(screen.getByTestId("report-confidence")).toHaveTextContent("Class IIa");
    expect(screen.queryByTestId("show-verdict-button")).not.toBeInTheDocument();
    expect(await screen.findByTestId("signal-diagnosis-card-STEMI")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("math-verdict-evidence-STEMI"));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-tab-diagnosis-STEMI")).toBeInTheDocument();
    });
  });

  it("shows mapped patient context when mapping is ready in clinician mode", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    expect(screen.queryByTestId("patient-context-list")).not.toBeInTheDocument();
    await openWikiPanel("rule_cards");
    expect(await screen.findByTestId("patient-context-list")).toBeInTheDocument();
    expect(await screen.findByTestId("patient-context-age")).toBeInTheDocument();
    expect(screen.queryByTestId("show-patient-context-button")).not.toBeInTheDocument();
  });

  it("hides the diagnosis timeline in the clinician Signal tab", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-hide-diagnosis-timeline", "true");
  });

  it("keeps the diagnosis timeline under the plots in developer mode", async () => {
    render(<App />);
    await enterWorkspace("developer");
    expect(screen.getByTestId("signal-pane")).toHaveAttribute("data-hide-diagnosis-timeline", "false");
  });

  it("shows math verdicts immediately in developer mode", async () => {
    render(<App />);
    await enterWorkspace("developer");
    expect(await screen.findByTestId("signal-diagnosis-card-STEMI")).toBeInTheDocument();
    expect(screen.queryByTestId("show-verdict-button")).not.toBeInTheDocument();
  });

  it("pins a rule card onto the Signal pane and focuses Graph when both tabs are open", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("rule_cards");
    await openWikiPanel("graph");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(await within(workspace).findByTestId("signal-diagnosis-unfold-all"));
    fireEvent.click(await within(workspace).findByTestId("signal-rule-card-STEMI_rule"));
    const signalPane = await within(workspace).findByTestId("signal-pane");
    const graphPane = await within(workspace).findByTestId("graph-pane");
    await waitFor(() => {
      expect(signalPane.getAttribute("data-pinned-count")).not.toBe("0");
      expect(graphPane.getAttribute("data-focused-node-id")).toBe("STEMI_rule");
      expect(Number(graphPane.getAttribute("data-focused-node-token"))).toBeGreaterThan(0);
    });
  });

  it("does not open Graph when a rule card is clicked while Graph is closed", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("rule_cards");
    const workspace = screen.getByTestId("wiki-workspace");
    expect(within(workspace).queryByTestId("wiki-tab-graph")).not.toBeInTheDocument();
    fireEvent.click(await within(workspace).findByTestId("signal-diagnosis-unfold-all"));
    expect(() => {
      fireEvent.click(within(workspace).getByTestId("signal-rule-card-STEMI_rule"));
    }).not.toThrow();
    expect(within(workspace).queryByTestId("wiki-tab-graph")).not.toBeInTheDocument();
  });

  it("shows a pinned overlay when Signal is opened after a rule card was pinned", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    fireEvent.click(screen.getByTestId("wiki-tab-signal-close"));
    await waitFor(() => {
      expect(screen.queryByTestId("wiki-tab-signal")).not.toBeInTheDocument();
    });
    await openWikiPanel("rule_cards");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(await within(workspace).findByTestId("signal-diagnosis-unfold-all"));
    fireEvent.click(await within(workspace).findByTestId("signal-rule-card-STEMI_rule"));
    await openWikiPanel("signal");
    const signalPane = await within(workspace).findByTestId("signal-pane");
    await waitFor(() => {
      expect(signalPane.getAttribute("data-pinned-count")).not.toBe("0");
    });
  });

  it("highlights the signal plot on rule-card hover when Signal is open", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("rule_cards");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(await within(workspace).findByTestId("signal-diagnosis-unfold-all"));
    const ruleCard = await within(workspace).findByTestId("signal-rule-card-STEMI_rule");
    const signalPane = await within(workspace).findByTestId("signal-pane");
    fireEvent.mouseEnter(ruleCard);
    await waitFor(() => {
      expect(signalPane.getAttribute("data-hover-count")).not.toBe("0");
    });
  });

  it("opens the Sources tab from a source chip even when it was closed", async () => {
    mocks.useGraphData.mockImplementation((graphPath: string | null) => ({
      graph: graphPath
        ? {
            ...graphFixture,
            meta: { ...graphFixture.meta, path: graphPath },
            nodes: graphFixture.nodes.map((item) => (
              item.id === "STEMI_rule" ? { ...item, sources: ["12"] } : item
            )),
          }
        : null,
      loading: false,
      error: null,
    }));
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("graph");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(within(workspace).getByText("graph-node-STEMI_rule"));
    fireEvent.click(within(workspace).getByTestId("graph-tab-open-details"));
    fireEvent.click(await within(workspace).findByTestId("source-chip-12"));
    await waitFor(() => {
      expect(within(workspace).getByTestId("wiki-tab-sources")).toBeInTheDocument();
    });
    fireEvent.click(within(workspace).getByTestId("wiki-tab-sources-close"));
    await waitFor(() => {
      expect(within(workspace).queryByTestId("wiki-tab-sources")).not.toBeInTheDocument();
    });
    fireEvent.click(within(workspace).getByText("graph-node-STEMI_rule"));
    fireEvent.click(within(workspace).getByTestId("graph-tab-open-details"));
    fireEvent.click(await within(workspace).findByTestId("source-chip-12"));
    await waitFor(() => {
      expect(within(workspace).getByTestId("wiki-tab-sources")).toBeInTheDocument();
    });
  });

  it("reopens a closed Signal tab from a report link and focuses the target", async () => {
    mocks.startCaseSession.mockImplementation(async (body: CaseSessionRequestBody) => {
      const session: CaseSessionPublicState = {
        ...caseSessionFixture,
        patient_id: body.patient_id,
        signal_id: body.signal_id,
        graph_path: body.graph_path,
        stages: {
          ...caseSessionFixture.stages,
          reasoning: { state: "done" },
          report: { state: "done" },
        },
      };
      mocks.fetchCaseSession.mockResolvedValue(session);
      mocks.runCaseSession.mockResolvedValue(session);
      return session;
    });
    mocks.evaluateSignal.mockImplementation(async ({ signalId }: { signalId: string }) => ({
      ...evaluationFixture,
      signal: {
        ...signalPayloadFixture,
        signal_id: signalId,
        label: signalId,
      },
      reasoning_log: {
        report: [{ type: "text", markdown: "See [lead V2](ecg:V2)." }],
      },
    }));
    render(<App />);
    await enterWorkspace("clinician");
    fireEvent.click(screen.getByTestId("wiki-tab-signal-close"));
    await waitFor(() => {
      expect(screen.queryByTestId("wiki-tab-signal")).not.toBeInTheDocument();
    });
    await openWikiPanel("report");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(await within(workspace).findByRole("link", { name: "lead V2" }));
    await waitFor(() => {
      expect(within(workspace).getByTestId("wiki-tab-signal")).toBeInTheDocument();
    });
    const signalPane = await within(workspace).findByTestId("signal-pane");
    await waitFor(() => {
      expect(signalPane.getAttribute("data-scroll-lead")).toBe("V2");
    });
  });

  it("updates the Details tab when a graph node is clicked while Details is open", async () => {
    mocks.fetchWikiPage.mockResolvedValue({
      type: "rule",
      id: "STEMI_rule",
      title: "STEMI rule",
      blocks: [{ id: "STEMI_rule", kind: "facts", items: [{ key: "type", value: "Rule" }] }],
    });
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("details");
    const workspace = screen.getByTestId("wiki-workspace");
    expect(within(workspace).getByTestId("wiki-details-hint")).toBeInTheDocument();
    await openWikiPanel("graph");
    fireEvent.click(within(workspace).getByText("graph-node-STEMI_rule"));
    expect(await within(workspace).findByTestId("wiki-page")).toHaveAttribute("data-page-id", "STEMI_rule");
    expect(within(workspace).getByTestId("wiki-tab-details")).toBeInTheDocument();
    expect(within(workspace).queryByTestId("wiki-tab-graph")).toBeInTheDocument();
  });

  it("does not open Details when selecting a graph node without opening Details first", async () => {
    mocks.fetchWikiPage.mockResolvedValue({
      type: "rule",
      id: "STEMI_rule",
      title: "STEMI rule",
      blocks: [],
    });
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("graph");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(within(workspace).getByText("graph-node-STEMI_rule"));
    expect(within(workspace).queryByTestId("wiki-tab-details")).not.toBeInTheDocument();
  });

  it("opens Details from the graph tab header button", async () => {
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("graph");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(within(workspace).getByTestId("graph-tab-open-details"));
    expect(await within(workspace).findByTestId("wiki-tab-details")).toBeInTheDocument();
  });

  it("opens Agent changes from a rule-card badge and highlights matching rows", async () => {
    mocks.startCaseSession.mockImplementation(async (body: CaseSessionRequestBody) => {
      const session: CaseSessionPublicState = {
        ...caseSessionFixture,
        patient_id: body.patient_id,
        signal_id: body.signal_id,
        graph_path: body.graph_path,
        reasoning_run_id: "run1",
        stages: {
          ...caseSessionFixture.stages,
          reasoning: { state: "done" },
          report: { state: "done" },
        },
      };
      mocks.fetchCaseSession.mockResolvedValue(session);
      mocks.runCaseSession.mockResolvedValue(session);
      return session;
    });
    mocks.evaluateSignal.mockImplementation(async ({ signalId }: { signalId: string }) => ({
      ...evaluationFixture,
      rules_cached: true,
      signal: {
        ...signalPayloadFixture,
        signal_id: signalId,
        label: signalId,
      },
      rules: {
        ...evaluationFixture.rules,
        visualization: [
          {
            ...evaluationFixture.rules.visualization[0],
            modified: true,
            correction_entry_ids: ["e1"],
          },
        ],
      },
    }));
    mocks.fetchWikiPage.mockImplementation(async (pageType: string, nodeId: string) => {
      if (pageType === "section" && nodeId === "changes_during_review") {
        return {
          type: "section",
          id: "changes_during_review",
          title: "Changes made during review",
          blocks: [
            {
              id: "changes_during_review",
              kind: "changes",
              items: [
                {
                  id: "e1",
                  kind: "rule",
                  target: "STEMI_rule",
                  old: false,
                  new: true,
                  reason: "Rule output rechecked.",
                  wiki: { type: "rule", id: "STEMI_rule" },
                },
                {
                  id: "e2",
                  kind: "fiducial",
                  target: "R_offsets",
                  old: 440,
                  new: 470,
                  reason: "J point is later.",
                  wiki: { type: "feature", id: "metric_v2" },
                },
              ],
            },
          ],
        };
      }
      return { type: pageType, id: nodeId, title: nodeId, blocks: [] };
    });
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("rule_cards");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(await within(workspace).findByTestId("signal-diagnosis-unfold-all"));
    fireEvent.click(await within(workspace).findByTestId("signal-rule-changed-by-agent-STEMI_rule"));
    await waitFor(() => {
      expect(within(workspace).getByTestId("wiki-tab-agent_changes")).toBeInTheDocument();
    });
    expect(await within(workspace).findByTestId("wiki-change-row-e1")).toHaveAttribute("data-highlighted", "true");
    expect(within(workspace).getByTestId("wiki-change-row-e2")).not.toHaveAttribute("data-highlighted");
  });

  it("highlights both Agent changes rows when two corrections changed one rule", async () => {
    mocks.startCaseSession.mockImplementation(async (body: CaseSessionRequestBody) => {
      const session: CaseSessionPublicState = {
        ...caseSessionFixture,
        patient_id: body.patient_id,
        signal_id: body.signal_id,
        graph_path: body.graph_path,
        reasoning_run_id: "run1",
        stages: {
          ...caseSessionFixture.stages,
          reasoning: { state: "done" },
          report: { state: "done" },
        },
      };
      mocks.fetchCaseSession.mockResolvedValue(session);
      mocks.runCaseSession.mockResolvedValue(session);
      return session;
    });
    mocks.evaluateSignal.mockImplementation(async ({ signalId }: { signalId: string }) => ({
      ...evaluationFixture,
      rules_cached: true,
      signal: {
        ...signalPayloadFixture,
        signal_id: signalId,
        label: signalId,
      },
      rules: {
        ...evaluationFixture.rules,
        visualization: [
          {
            ...evaluationFixture.rules.visualization[0],
            modified: true,
            correction_entry_ids: ["e1", "e2"],
          },
        ],
      },
    }));
    mocks.fetchWikiPage.mockImplementation(async (pageType: string, nodeId: string) => {
      if (pageType === "section" && nodeId === "changes_during_review") {
        return {
          type: "section",
          id: "changes_during_review",
          title: "Changes made during review",
          blocks: [
            {
              id: "changes_during_review",
              kind: "changes",
              items: [
                { id: "e1", kind: "rule", target: "STEMI_rule", old: false, new: true },
                { id: "e2", kind: "fiducial", target: "R_offsets", old: 440, new: 470 },
              ],
            },
          ],
        };
      }
      return { type: pageType, id: nodeId, title: nodeId, blocks: [] };
    });
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("rule_cards");
    const workspace = screen.getByTestId("wiki-workspace");
    fireEvent.click(await within(workspace).findByTestId("signal-diagnosis-unfold-all"));
    fireEvent.click(await within(workspace).findByTestId("signal-rule-changed-by-agent-STEMI_rule"));
    await waitFor(() => {
      expect(within(workspace).getByTestId("wiki-change-row-e1")).toHaveAttribute("data-highlighted", "true");
      expect(within(workspace).getByTestId("wiki-change-row-e2")).toHaveAttribute("data-highlighted", "true");
    });
  });

  it("shows nothing changed yet on Agent changes when there is no run", async () => {
    mocks.startCaseSession.mockImplementation(async (body: CaseSessionRequestBody) => {
      const session: CaseSessionPublicState = {
        ...caseSessionFixture,
        patient_id: body.patient_id,
        signal_id: body.signal_id,
        graph_path: body.graph_path,
        reasoning_run_id: null,
        stages: {
          ...caseSessionFixture.stages,
          reasoning: { state: "done" },
          report: { state: "done" },
        },
      };
      mocks.fetchCaseSession.mockResolvedValue(session);
      mocks.runCaseSession.mockResolvedValue(session);
      return session;
    });
    mocks.fetchWikiPage.mockImplementation(async (pageType: string, nodeId: string) => {
      if (pageType === "section" && nodeId === "changes_during_review") {
        return {
          type: "section",
          id: "changes_during_review",
          title: "Changes made during review",
          blocks: [{ id: "changes_during_review", kind: "changes", items: [] }],
        };
      }
      return { type: pageType, id: nodeId, title: nodeId, blocks: [] };
    });
    render(<App />);
    await enterWorkspace("clinician");
    await openWikiPanel("agent_changes");
    const workspace = screen.getByTestId("wiki-workspace");
    expect(await within(workspace).findByTestId("wiki-change-empty")).toHaveTextContent(
      "Nothing has been changed yet.",
    );
  });

  it("opens Manage Patient Context then history.back() returns to the previous screen", async () => {
    render(<App />);
    await openClinicianMode();
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    expect(await screen.findByTestId("patient-context")).toBeInTheDocument();
    window.history.back();
    await waitFor(() => {
      expect(screen.queryByTestId("patient-context")).not.toBeInTheDocument();
    });
    expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();
  });

  it("stays on the first screen after Back three times, including after a cache reset", async () => {
    render(<App />);
    expect(await screen.findByTestId("home-screen")).toBeInTheDocument();
    window.history.back();
    window.history.back();
    window.history.back();
    expect(screen.getByTestId("home-screen")).toBeInTheDocument();
    await openClinicianMode();
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    expect(await screen.findByTestId("patient-context")).toBeInTheDocument();
    notifyCacheInputsChanged();
    await waitFor(() => {
      expect(screen.queryByTestId("patient-context")).not.toBeInTheDocument();
    });
    expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();
    window.history.back();
    window.history.back();
    window.history.back();
    expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-context")).not.toBeInTheDocument();
  });
});