import type { QuoteSpan } from "./utils/quoteDisplay";

export type GraphNode = {
  id: string;
  label: string;
  type: string;
  sources: string[];
  attrs: Record<string, unknown>;
};

export type GraphEdge = {
  id: string;
  from: string;
  to: string;
  relation?: string | null;
  sources: string[];
  operator?: string | null;
  number?: unknown;
  compare_to?: unknown;
  qualifier?: string | null;
  attrs: Record<string, unknown>;
};

/** One quote the builder kept while resolving a source conflict. */
export type SourceConflictKept = {
  criterion: string;
  conditions: string;
  quote_index: number;
};

/**
 * Outcome stored on a `source_conflict_resolved` history entry.
 * `one_kept` is one criterion and the quote that supports it.
 * `several_kept` is one shared criterion with a different condition per quote.
 */
export type SourceConflictOutcome =
  | {
      kind: "one_kept";
      criterion: string;
      quote_index: number;
    }
  | {
      kind: "several_kept";
      kept: SourceConflictKept[];
    };

export type NodeHistoryEvent = {
  event_id: string;
  op: string;
  node: string;
  tool: string;
  at: string;
  agent: string;
  thoughts: string;
  quotes: QuoteSpan[];
  sources: string[];
  details: Record<string, unknown>;
  from_visits?: Array<{ source_id: string; subagent: string; visit_id: string; purpose: string }>;
};

export type GraphResponse = {
  meta: {
    path: string;
    node_count: number;
    edge_count: number;
  };
  nodes: GraphNode[];
  edges: GraphEdge[];
  source_to_nodes: Record<string, string[]>;
  source_to_edges: Record<string, string[]>;
  node_history?: NodeHistoryEvent[];
};

/** Original upload of a literature source or context file. */
export type OriginalFormat = "markdown" | "pdf" | "text" | "docx";

export type SourcePayload = {
  id: string;
  title: string;
  heading_path: string;
  start_page?: number | string | null;
  page_content: string;
  html: string;
  metadata: Record<string, unknown>;
  original_format?: OriginalFormat | string;
};

export type SourcesResponse = {
  sources: Record<string, SourcePayload>;
};

export type BookIndexEntry = {
  title: string;
  index: number;
};

export type BookSectionMetadata = {
  index: number;
  heading_level: number;
  title: string;
  start_page?: number | string | null;
  heading_path: string;
  chunk_type: string;
  source_id?: string;
  file_name?: string;
  version?: string;
  virtual_path?: string;
};

export type AgentReasoningMessage = {
  role: string;
  content: string;
  details: Record<string, unknown>;
};

export type BookSection = {
  metadata: BookSectionMetadata;
  page_content: string;
  agent_reasoning?: AgentReasoningMessage[];
};

export type BookCitationLocation = {
  section_id: string;
  title: string;
  heading_path: string;
  index: number;
  file_name?: string;
  version?: string;
};

export type BookReferenceIndex = {
  articles: Record<string, BookCitationLocation>;
  cited_from: Record<string, BookCitationLocation[]>;
};

export type BookDiffChunk = {
  value: string;
  added?: boolean;
  removed?: boolean;
};

export type BookDiffSection = {
  added: number;
  removed: number;
  left_chunks: BookDiffChunk[];
  right_chunks: BookDiffChunk[];
};

export type BookDiffPayload = {
  file_name: string;
  left_version: string;
  right_version: string;
  sections: Record<string, BookDiffSection>;
};

export type BookFile = {
  file_name: string;
  version: string;
  virtual_path: string;
  versions?: string[];
  sections: BookSection[];
  sections_by_version?: Record<string, BookSection[]>;
  references_by_version?: Record<string, BookReferenceIndex>;
  /** Graph scope: every edition the graph's fork chain selected or cited. */
  version_options?: BookVersionOption[];
  /** Original upload of this literature package. */
  original_format?: OriginalFormat | string;
};

export type BookVersionStatus = "cited" | "cited_in_ancestor" | "read_not_cited" | "selected_not_cited";

export type BookVersionOption = {
  version: string;
  /** Nodes of the loaded graph that cite this edition. */
  node_count: number;
  edge_count: number;
  is_main: boolean;
  available: boolean;
  in_current_run: boolean;
  origin_run: string;
  runs: string[];
  ancestor_counts: { run: string; node_count: number; edge_count: number }[];
  status: BookVersionStatus | string;
  status_label: string;
};

export type GraphSourceEntry = {
  name: string;
  versions: string[];
  primary_version: string;
  version_details?: BookVersionOption[];
};

export type BookResponse = {
  documents_path: string;
  index_path: string;
  sections: BookSection[];
  section_index: BookIndexEntry[];
  documents?: BookFile[];
  /** "graph": only sources/editions the loaded graph was built from. "selection": Select Sources for a builder run. */
  scope?: "graph" | "all" | "selection";
  /** false when no knowledge graph is loaded (graph scope only). */
  graph_loaded?: boolean | null;
  graph_sources?: GraphSourceEntry[];
  graph_sources_basis?: string[];
  missing_sources?: string[];
};

export type DetailEntity =
  | { kind: "node"; node: GraphNode }
  | { kind: "edge"; edge: GraphEdge }
  | null;

export type ViewerMode = "graph" | "signal";

export type SignalSummary = {
  signal_id: string;
  source_kind: "builtin" | "uploaded" | "dataset";
  label: string;
  relative_path: string;
  dataset?: string;
  name?: string;
  n_samples?: number | null;
  duration_seconds?: number | null;
  patient_id?: string | null;
  patient_name?: string | null;
};

export type PatientDocument = {
  name: string;
  link: string;
  text_link: string;
  source: "patient" | "signal";
  media: "text" | "pdf";
  warning?: string;
  original_format?: OriginalFormat | string;
};

export type PatientRecord = {
  id: string;
  name: string;
  kind: "user" | "builtin";
  signal_ids: string[];
  documents: PatientDocument[];
  datasets: SignalCatalogDataset[];
};

export type PatientListResponse = {
  patients: PatientRecord[];
};

export type SignalCatalogRecord = {
  name: string;
  dataset: string;
  source_kind: "builtin" | "uploaded" | "dataset";
  signal_id: string | null;
  selectable: boolean;
  label: string;
  relative_path: string;
  corrupt_reason?: string | null;
  has_cache?: boolean;
  has_context?: boolean;
};

export type SignalCatalogDataset = {
  name: string;
  records: SignalCatalogRecord[];
};

export type SignalCatalogRoot = {
  kind: "uploaded" | "builtin" | "dataset";
  datasets: SignalCatalogDataset[];
};

export type SignalListResponse = {
  signals: SignalSummary[];
  roots?: SignalCatalogRoot[];
  default_signal_id?: string | null;
};

export type DelineationStrategiesResponse = {
  strategies: string[];
  default_strategy: string;
  statuses?: { strategy: string; status: string; reason: string }[];
};

/** Per-lead delineation features → sample indices. */
export type SignalDelineationPayload = Record<string, Record<string, number[]>>;

/** Document link stored on label.json. Reasoning does not read this list. */
export type SignalDocumentLink = {
  name: string;
  link: string;
};

export type SignalDiagnosisLabel = {
  id: string;
  label: string;
  group?: string;
};

export type SignalRegionLabel = {
  id: string;
  label: string;
  start_sample: number;
  end_sample: number;
  color?: string;
  leads?: string[] | null;
  group?: string;
};

export type SignalEventLabel = {
  id: string;
  label: string;
  sample: number;
  color?: string;
};

export type SignalTerritoryLabel = {
  id: string;
  artery: string;
  leads: string[];
  label?: string;
  start_sample?: number;
  end_sample?: number;
};

export type AnnotationDiagnosis = {
  label: string;
};

export type AnnotationEvent = {
  label: string;
  sample: number;
  color?: string;
};

export type AnnotationRange = {
  label: string;
  start_sample: number;
  end_sample: number;
  leads?: string[] | null;
  color?: string;
};

export type AnnotationsPayload = {
  schema: 1;
  diagnoses: AnnotationDiagnosis[];
  events: AnnotationEvent[];
  ranges: AnnotationRange[];
  updated_at?: string | null;
};

export type AnnotationsResponse = AnnotationsPayload & {
  patient_id: string;
  signal_id: string;
  base_hash: string;
  n_samples: number;
  channels: string[];
  fs: number;
};

export type AnnotationsPutRequest = {
  base_hash: string;
  diagnoses: AnnotationDiagnosis[];
  events: AnnotationEvent[];
  ranges: AnnotationRange[];
};

export type SignalLabelsPayload = {
  dataset?: string | null;
  record_id?: string | null;
  /** Optional document links. Not demographics, and not read by reasoning. */
  documents?: SignalDocumentLink[];
  diagnoses: SignalDiagnosisLabel[];
  delineation?: SignalDelineationPayload;
  regions: SignalRegionLabel[];
  events: SignalEventLabel[];
  territories: SignalTerritoryLabel[];
  /** Scoring and display metadata. ``demo_difficulty`` is shown to the user only. */
  ground_truth?: Record<string, unknown>;
};

export type SignalAnalysisWindow = {
  start_sample: number;
  end_sample: number;
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  n_samples: number;
};

export type SignalDelineateResponse = {
  delineation_strategy: string;
  delineation: SignalDelineationPayload;
  heartbeat_boundaries: number[];
  window?: SignalAnalysisWindow;
};

export type SignalDataPayload = {
  signal_id: string;
  source_kind: "builtin" | "uploaded";
  label: string;
  sampling_rate: number;
  lead_order: string[];
  data: Record<string, Array<number | null>>;
  /** Optional delineation from the active delineator (present after evaluate). */
  delineation?: SignalDelineationPayload;
  /** Optional beat boundary cuts (sample indices) computed in backend IR. */
  heartbeat_boundaries?: number[];
  n_samples?: number;
  duration_seconds?: number;
  /** Present on evaluate responses: the analyzed slice in original-file coordinates. */
  window?: SignalAnalysisWindow;
  /** Absolute sample ranges whose rule results are already in the cache file. */
  cached_ranges?: Array<{ start_sample: number; end_sample: number }>;
  /** Companion JSON labels (documents, GT diagnoses, regions, events, territories). */
  labels?: SignalLabelsPayload;
  /** Full-recording diagnosis-per-heartbeat grid from cached rule snapshots. */
  diagnosis_timeline?: DiagnosisTimelinePayload;
};

export type DiagnosisTimelineKind = "boolean" | "fractional";

export type DiagnosisTimelineHeartbeat = {
  start_sample: number;
  end_sample: number;
  r_peak: number | null;
};

export type DiagnosisTimelinePayload = {
  n_samples: number;
  diagnoses: Array<{ name: string; kind: DiagnosisTimelineKind }>;
  heartbeats: DiagnosisTimelineHeartbeat[];
  values: Record<string, Array<boolean | number | null>>;
  cached_ranges: Array<{ start_sample: number; end_sample: number }>;
};

export type SignalRangeMarker = {
  start: number;
  end: number;
  /** 0 = outermost / highest-level range in the prediction trace. */
  depth: number;
};

export type RuleLeadAggregate = {
  lead: string;
  points: number[];
  ranges: [number, number][];
  range_markers?: SignalRangeMarker[];
  symptoms: string[];
};

export type RulePerHit = {
  symptom: string;
  lead: string;
  point: number | null;
  range: [number, number] | null;
  value_index: number | null;
};

export type SignalIndexPayload = {
  kind: "points" | "ranges";
  points: number[];
  ranges: [number, number][];
};

export type SignalTraceNode = {
  node_name: string;
  source: string | null;
  formula: string | null;
  lead: string | null;
  metric_name: string | null;
  delineation_features?: string[];
  value: unknown;
  indexes: SignalIndexPayload;
  beat_ids?: number[];
  components: SignalTraceNode[];
  datatype?: string | null;
  available?: boolean;
  value_quote?: string | null;
};

export type DiagnosisMotivation = {
  text: string;
  citations: Array<{
    kind: string;
    id?: string;
    field?: string;
    value?: string;
    target?: string;
    span?: string;
    beats?: number[];
    values?: unknown[];
  }>;
  r_peaks?: number[];
  ranges?: number[][];
};

export type DiagnosisRankingEntry = {
  name: string;
  active: boolean;
  rank: number;
  concurrent_support?: number;
  index_fraction?: number;
  source?: "auto" | "reasoning";
  modified?: boolean;
  rationale?: string | null;
  citations?: DiagnosisMotivation["citations"];
  motivations?: DiagnosisMotivation[];
  active_r_peaks?: number[];
};

export type TraceTreeNode = {
  id: string;
  node: SignalTraceNode;
  children: TraceTreeNode[];
};

export type SteArrowMarker = {
  sample: number;
  value: number;
};

export type BeatSlotStatus = "used" | "unused" | "missing";

export type HeartbeatFillMarker = {
  start: number;
  end: number;
  present: boolean;
  status?: BeatSlotStatus;
};

export type IndexGuideMarker = {
  sample: number;
  status: Exclude<BeatSlotStatus, "missing">;
};

export type RrWidthBracket = {
  start: number;
  end: number;
  mismatch: number;
  /** (actual RR − average RR) / average RR. Positive means a longer interval. */
  delta: number;
  /** Heart rate implied by this R–R interval, in bpm. */
  bpm: number;
  lane: 0 | 1;
  color: string;
};

export type SignalLeadOverlay = {
  lead: string;
  points: number[];
  ranges: [number, number][];
  delineation_features?: string[];
  /** Depth-aware range markers used for nested bracket rendering. */
  range_markers?: SignalRangeMarker[];
  ste_arrows?: SteArrowMarker[];
  /** Translucent per-beat fills; lead "*" applies to every visible plot. */
  heartbeat_fills?: HeartbeatFillMarker[];
  /** Colored vertical guides for used/unused sample indexes. */
  index_guides?: IndexGuideMarker[];
  /** Equal-width RR comparison brackets for scalar heart_rate. Lead "*" applies to every plot. */
  rr_brackets?: RrWidthBracket[];
};

export type SignalPlotFollowSettings = {
  showHeartbeats: boolean;
  showDelineation: boolean;
  showGroundTruth: boolean;
  plotHeight: number;
  iconScale: number;
};

export const DEFAULT_SIGNAL_PLOT_FOLLOW: SignalPlotFollowSettings = {
  showHeartbeats: true,
  showDelineation: true,
  showGroundTruth: true,
  plotHeight: 243,
  iconScale: 1,
};

export type SignalFocusRequest = {
  token: number;
  start: number;
  end: number;
};

export type SignalScrollLeadRequest = {
  lead: string;
  token: number;
};

export type RuleVisualization = {
  rule_name: string;
  /** False when the rule did not fire. Omitted on older payloads (treat as true). */
  satisfied?: boolean;
  formula?: string | null;
  value?: unknown;
  beat_ids?: number[];
  indexes?: SignalIndexPayload | null;
  resulting_diagnoses: string[];
  aggregated: RuleLeadAggregate[];
  per_hit: RulePerHit[];
  triggered_symptoms: SignalTraceNode[];
  /** WK6 snapshot comparison: values differ between math and corrected. */
  modified?: boolean;
  /** Override entry ids whose STA-193 walk reaches this rule. */
  correction_entry_ids?: string[];
};

export type SignalEvaluationResponse = {
  graph_path: string;
  delineation_strategy?: string;
  signal: SignalDataPayload;
  heartbeat_count?: number;
  rules: {
    satisfied_rules: string[];
    triggered_symptoms: string[];
    resulting_diagnoses: string[];
    visualization: RuleVisualization[];
  };
  diagnosis_ranking?: DiagnosisRankingEntry[];
  diagnosis_math_ranking?: DiagnosisRankingEntry[];
  diagnosis_applied?: "math" | "reasoning";
  reasoning_log?: ReasoningLog | null;
  corrections_available?: boolean;
  corrections_unavailable_reason?: string | null;
  /** False when the report no longer matches the math (STA-427). */
  current?: boolean | null;
  rules_cached?: boolean;
  graph_mtime?: number;
  scripts_hash?: string;
  kb_stale?: boolean;
  ontology_stale?: boolean;
};

export type ReasoningGrounds = {
  qualifiers?: Array<Record<string, unknown>>;
  features?: Array<Record<string, unknown>>;
  patient?: Array<Record<string, unknown>>;
  documents?: Array<Record<string, unknown>>;
  nodes?: Array<Record<string, unknown>>;
};

export type ReasoningDiagnosisEntry = {
  name: string;
  math_active: boolean;
  overlay_active: boolean;
  math_r_peaks: number[];
  overlay_r_peaks: number[];
  change: string;
  impact: number;
  beat_delta: { added: number[]; removed: number[] };
  motivations: Array<DiagnosisMotivation & { grounds?: ReasoningGrounds }>;
};

export type TextBlock = { type: "text"; markdown?: string };

export type FigureBlock = {
  type: "figure";
  lead?: string;
  beats?: number[];
  overlays?: string;
};

export type QuoteBlock = {
  type: "quote";
  source?: string;
  id?: string;
  node?: string;
};

export type TableBlock = {
  type: "table";
  features?: string[];
  beats?: number[];
};

export type EvidenceBlock = {
  type: "evidence";
  diagnosis?: string;
  rule?: string;
  node?: string;
  beats?: number[];
  features?: string[];
  patient?: string[];
};

export type TrendPoint = {
  ordinal: number;
  value: number;
  window?: number | null;
  at?: string | null;
};

export type TrendEvent = {
  at?: string;
  label?: string;
};

export type TrendBlock = {
  type: "trend";
  feature?: string;
  range?: string;
  events?: TrendEvent[];
  comment?: string;
  points?: TrendPoint[];
  unit?: string;
};

export type ImpressionBlock = {
  type: "impression";
  diagnosis?: string;
  text?: string;
};

export type StripBlock = {
  type: "strip";
  lead?: string;
  beats?: number[];
  markers?: string[];
  features?: string[];
  rule?: string;
  feature_values?: Record<string, Record<string, number>>;
  heartbeat_intervals?: Array<[number, number] | number[]>;
  signal?: SignalDataPayload | null;
};

export type LeadGroup = {
  name?: string;
  leads?: string[];
};

export type LeadsBlock = {
  type: "leads";
  groups?: LeadGroup[];
  met?: string[];
  rule?: string;
};

export type GaugeBlock = {
  type: "gauge";
  feature?: string;
  patient?: string[];
  rule?: string;
  unit?: string;
  group?: string;
  value?: number | null;
  threshold?: number | null;
};

export type ChangeItem = {
  scheme?: string;
  id?: string;
  change?: string;
};

export type ChangedBlock = {
  type: "changed";
  items?: ChangeItem[];
  comment?: string;
};

export type StatedFigure = {
  label: string;
  value: string;
};

export type ConfidenceBlock = {
  type: "confidence";
  node?: string;
  source?: string | null;
  value?: string | number | null;
  stated_figures?: StatedFigure[];
};

export type MissingInfoField = {
  id: string;
  label?: string;
  datatype?: string;
  unit?: string;
  subject_key?: string;
  description?: string;
};

export type MissingInfoEntry = {
  diagnosis?: string;
  fields: MissingInfoField[];
};

export type MissingBlock = {
  type: "missing";
  entries?: MissingInfoEntry[];
};

export type FoldBlock = {
  type: "fold";
  id?: string;
  title?: string;
  blocks?: ReportBlock[];
};

export type ChoiceBlock = {
  type: "choice";
  id?: string;
  title?: string;
  blocks?: ReportBlock[];
};

export type ReportBlock =
  | TextBlock
  | FigureBlock
  | QuoteBlock
  | TableBlock
  | EvidenceBlock
  | TrendBlock
  | ImpressionBlock
  | StripBlock
  | LeadsBlock
  | GaugeBlock
  | ChangedBlock
  | ConfidenceBlock
  | MissingBlock
  | FoldBlock
  | ChoiceBlock;

export type ReasoningLog = {
  schema_version?: number;
  signal_id?: string;
  graph_path?: string;
  agent_name?: string;
  started_at?: string | null;
  finished_at?: string | null;
  status?: string;
  stop_reason?: string;
  incomplete?: boolean;
  error?: string;
  applied?: "math" | "reasoning";
  corrections_available?: boolean;
  corrections_unavailable_reason?: string | null;
  /** False when the report no longer matches the math (STA-427). */
  current?: boolean | null;
  cost?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
    usd?: number;
    iterations?: number;
  };
  summary?: {
    enabled?: string[];
    disabled?: string[];
    beats_changed?: string[];
    reordered?: boolean;
  };
  diagnoses?: ReasoningDiagnosisEntry[];
  events?: Array<{ at?: string; kind?: string; content?: unknown }>;
  report?: ReportBlock[];
};

export type PinnedTraceSelection = {
  kind: "trace";
  ruleName: string;
  traceNodeId: string;
  node: SignalTraceNode;
  diagnosisName?: string;
};

export type PinnedRuleSelection = {
  kind: "rule";
  ruleName: string;
  diagnosisName?: string;
};

export type PinnedDiagnosisSelection = {
  kind: "diagnosis";
  diagnosisName: string;
};

export type PinnedSideSelection = {
  kind: "side";
  nodeId: string;
  diagnosisName: string;
};

export type PinnedCardSelection =
  | PinnedTraceSelection
  | PinnedRuleSelection
  | PinnedDiagnosisSelection
  | PinnedSideSelection;

export type GraphFitRequest = {
  ids: string[];
  token: number;
};

/** Single-node camera focus; bump token on every click so repeats re-fire. */
export type GraphNodeFocusRequest = {
  id: string | null;
  token: number;
};

export type EvaluationLabel = {
  id?: string;
  label: string;
  group?: string;
};

export type GroundTruthView = {
  dataset?: string | null;
  record_id?: string | null;
  documents?: Array<Record<string, unknown>>;
  diagnoses?: EvaluationLabel[];
  delineation?: Record<string, Record<string, number[]>>;
  regions?: Array<Record<string, unknown>>;
  events?: Array<Record<string, unknown>>;
  territories?: Array<Record<string, unknown>>;
  ground_truth?: Record<string, unknown>;
};

export type EvaluationTest = {
  signal_id: string;
  dataset: string;
  patient_id: string;
  record_id: string;
  split?: string | null;
  ground_truth?: GroundTruthView | null;
  record_hash?: string;
  /** Legacy catalog fields kept optional so old fixtures still type-check. */
  label?: string;
  source?: "uploaded" | "dataset" | string;
  editable?: boolean;
  diagnoses?: EvaluationLabel[];
  must_not_call?: EvaluationLabel[];
  set?: "tune" | "held-out" | string;
};

export type EvaluationStepId = "delineation" | "rules" | "reasoning" | "judge";

export type EvaluationCellStatus =
  | "none"
  | "done"
  | "outdated"
  | "legacy"
  | "running"
  | "failed"
  | "stopped"
  | "unknown"
  | "unavailable"
  | "checking"
  | "needs_review"
  | "stale"
  | "blocked";

export type EvaluationStepInfo = {
  id: EvaluationStepId;
  label: string;
  paid: boolean;
};

export type EvaluationCell = {
  signal_id: string;
  step: EvaluationStepId;
};

export type PhaseCostBlock = {
  usd?: number | null;
  prompt_tokens?: number;
  completion_tokens?: number;
  calls?: number;
  usd_known?: boolean;
};

export type EvaluationPhaseCost = {
  by_phase?: Partial<
    Record<"delineation" | "mapping" | "rules" | "reasoning" | "judge" | "scores", PhaseCostBlock>
  >;
  total?: number | null;
  usd_known?: boolean;
  kb_hash?: string;
};

export type MetaValue =
  | { known: true; value: string | number | boolean }
  | { known: false };

export type EvaluationSource = {
  folder: string;
  signalId: string;
  runPath: string | null;
  log: string | null;
  metadata: Record<string, MetaValue>;
  contextText: string | null;
  dataset: string;
  recordId: string;
};

export type EvaluationRunTestPayload = {
  expected?: Record<string, unknown>;
  free?: unknown;
  reasoning?: unknown;
  report?: unknown;
  log?: string | null;
  reasoning_run_id?: string | null;
  metadata?: Record<string, MetaValue>;
  context_text?: string | null;
};

export type DatasetSummary = {
  name: string;
  title: string;
  records: number;
  patients: number;
  source_url?: string | null;
  license?: string | null;
  columns: string[];
  status: "ok" | "invalid" | string;
  problems: string[];
  patient_id_column?: string | null;
  split_field?: string | null;
};

export type EvaluationCoverageRow = {
  diagnosis: string;
  dataset: string;
  record_count: number;
};

export type EvaluationCoverage = {
  uncovered: EvaluationCoverageRow[];
};

export type DatasetProblem = {
  path: string;
  message: string;
};

export type DatasetImportResult = {
  ok: boolean;
  status: number;
  dataset?: DatasetSummary;
  errors: DatasetProblem[];
  warnings: DatasetProblem[];
};

export type SplitSetName = "tune" | "held-out" | "unassigned";

export type SplitWarning = {
  dataset?: string;
  code?: string;
  message: string;
};

export type SplitColumnValue = {
  value: string;
  count: number;
};

export type SplitColumnOption = {
  name: string;
  values: SplitColumnValue[];
};

export type SplitSummary = {
  version: string;
  created_at?: string | null;
  note?: string;
  made_from?: { column: string; held_out_values: string[] } | null;
  counts: {
    tune: number;
    held_out: number;
    unassigned?: number;
    tune_patients?: number;
    held_out_patients?: number;
  };
};

export type SplitListResponse = {
  splits: SplitSummary[];
  default_column: string;
  columns: SplitColumnOption[];
};

export type SplitProposeResponse = {
  tune: string[];
  held_out: string[];
  version: string;
  counts: SplitSummary["counts"];
  warnings: SplitWarning[];
  made_from?: { column: string; held_out_values: string[] };
};

export type SplitResolveResponse = {
  sets: Record<string, SplitSetName | string>;
  counts: Record<string, SplitSummary["counts"]>;
  warnings: SplitWarning[];
  recorded?: Record<string, string | null>;
};

export type AgentVersionInfo = {
  version: string;
  default?: boolean;
};

export type EvaluationAgentCatalog = {
  versions: AgentVersionInfo[];
  models: string[];
  default_model: string;
};

export type EvaluationAgentsResponse = {
  agents: Record<"patient_values" | "reasoning" | "judge", EvaluationAgentCatalog>;
};

export type AgentSetupChoice = {
  version: string;
  model: string;
};

export type EvaluationAcceptedSetup = {
  setup_id: string;
  kb: string;
  kb_hash: string;
  agents: Record<"patient_values" | "reasoning" | "judge", AgentSetupChoice>;
  schema_version?: string;
  mode?: string;
  preclose?: { enabled?: boolean };
  delineator?: { strategy?: string };
  adr0004_limitation?: string;
};

export type EvaluationRunRequest = {
  cells?: EvaluationCell[];
  setup_id?: string;
  delineator?: string | null;
  cost_limit_usd?: number | null;
  splits?: Record<string, string | null>;
  rerun_of?: string | null;
};

export type EvaluationRunPlanPreview = {
  kb?: string;
  kb_hash?: string;
  setup_id?: string;
  cells: Array<{
    signal_id: string;
    step: EvaluationStepId;
    action: "done" | "compute" | "compute_prerequisite" | "rejected";
    reason?: string;
    cache_key?: string;
  }>;
  counts: {
    done: number;
    compute: number;
    rejected: number;
    paid?: Partial<Record<EvaluationStepId, number>>;
  };
};

export type EvaluationCellsResponse = {
  kb: string;
  kb_hash: string;
  setup_id?: string;
  steps: EvaluationStepInfo[];
  status: Record<string, Partial<Record<EvaluationStepId, EvaluationCellStatus>>>;
  /** Why a cell shows what it shows, e.g. "re-scored against current labels". */
  notes?: Record<string, Partial<Record<string, string>>>;
};

export type EvaluationJobAccepted = {
  status: "running";
  kb?: string;
  kb_hash?: string;
  setup_id?: string;
  folder?: string;
};

export type EvaluationDiagnosisScore = {
  expected: string;
  status: string;
  via?: string | null;
};

export type EvaluationCheck = {
  pass: boolean;
  missing?: string[];
  present?: string[];
  uncited?: string[];
  errors?: string[];
  diagnoses?: EvaluationDiagnosisScore[];
};

/** One semi-match variant, micro-averaged across the tests. */
export type DiagnosisMetrics = {
  accuracy?: number | null;
  precision?: number | null;
  recall?: number | null;
  expected?: number;
  called?: number;
  true_expected?: number;
  true_called?: number;
};

export type ModeDiagnosisMetrics = {
  semi_as_match?: DiagnosisMetrics;
  semi_as_miss?: DiagnosisMetrics;
};

export type EvaluationVerdict = {
  verdict: string;
  called?: string[];
  checks?: Record<string, EvaluationCheck> | null;
  status?: string;
  error?: string;
  cost_usd?: number;
};

export type EvaluationTestResult = {
  id: string;
  signal_id: string;
  set: string;
  order: number;
  free: EvaluationVerdict;
  reasoning: EvaluationVerdict | null;
  dataset?: string;
  record_hash?: string;
  record_changed?: boolean | null;
  cells?: Record<string, {
    status?: string;
    cost?: PhaseCostBlock;
    prompt_version?: string;
    model?: string;
    error?: string | null;
  }>;
  inspector_run_id?: string | null;
};

export type EvaluationTotals = {
  /** Set instead of every figure when the run cannot be re-scored: the KB it used is gone. */
  unavailable?: string;
  tests?: number;
  free_pass?: number;
  free_fail?: number;
  reasoning_pass?: number;
  reasoning_fail?: number;
  reasoning_skipped?: number;
  cost_usd?: number;
  free_diagnosis?: ModeDiagnosisMetrics;
  reasoning_diagnosis?: ModeDiagnosisMetrics;
};

/** Quote text the builder stored on a global rule, with the source it came from. */
export type BuilderRuleQuote = {
  text: string;
  source_id: string;
};

/**
 * One builder global rule. `status` is `proposed` or `applied` and only records
 * whether a node edit used the rule. It is not a human approval step.
 */
export type BuilderGlobalRule = {
  id: string;
  statement: string;
  scope: string;
  applies_to: string[];
  source_ids: string[];
  status: string;
  quotes: BuilderRuleQuote[];
};

/** One node in the lead's uncommitted draft. Quote text is omitted. */
export type BuilderDraftNode = {
  node_id: string;
  action: string;
  type: string;
  Name: string;
  on_graph: boolean;
  findings: string[];
};

/** Global rules and the lead draft for one run folder. Missing files are empty lists. */
export type BuilderMemory = {
  global_rules: { rules: BuilderGlobalRule[] };
  draft: { nodes: BuilderDraftNode[]; problems: string[]; status: string };
};

/** One display row of a reasoning-check table. Cells are already formatted. */
export type ReasoningJudgeDisplayRow = {
  test_id?: string;
  set?: string;
  steps?: string;
  efficiency?: string;
  factuality?: string;
  completeness?: string;
  unscored_steps?: string;
  expected_present?: string;
  must_not_call_absent?: string;
  every_call_cited?: string;
  report_valid?: string;
  verdict?: string;
};

export type ReasoningJudgeResult = {
  folder?: string;
  created_at?: string;
  judge_model?: string;
  cost?: { usd?: number | null; usd_known?: boolean; limit_usd?: number | null };
  table?: { columns?: string[]; rows?: ReasoningJudgeDisplayRow[] };
};

export type ReasoningJudgeListing = {
  folder: string;
  judges?: Array<{ folder?: string; created_at?: string; judge_model?: string }>;
  latest?: ReasoningJudgeResult | null;
};

export type EvaluationSummary = {
  folder: string;
  status?: string;
  kb: string;
  kb_hash?: string;
  created_at?: string;
  original?: string | null;
  totals?: EvaluationTotals;
  metadata?: {
    delineation_strategy?: string | null;
    cost_limit_usd?: number | null;
    agent?: string | null;
    setup_id?: string;
    agents?: Record<string, AgentSetupChoice>;
  };
  modes?: string[];
  tests?: EvaluationTestResult[];
  inspector_run_id?: string | null;
  delineator?: string | null;
  text?: string;
  cost_limit_usd?: number | null;
  set_default?: string;
  setup_id?: string;
  agents?: Record<string, AgentSetupChoice>;
  splits?: Record<string, string | null>;
  split_current?: Record<string, boolean>;
  cost?: EvaluationPhaseCost;
};

// STA-427: typed patient values drafts and the batched Update report.
export type PatientFieldInput =
  | { kind: "node"; datatype: string }
  | { kind: "lab"; metric: string; fields: string[] };

export type PatientValueField = {
  id: string;
  label: string;
  datatype: string;
  unit?: string | null;
  allowed_values?: Array<string | number> | null;
  input: PatientFieldInput;
  value?: string | number | boolean | null;
  typed?: boolean;
  overrides_pick?: { value: string | number | boolean | null } | null;
  draft?: string | number | boolean | null;
  draft_id?: string | null;
  deferred?: boolean;
};

export type PatientLabDraft = {
  draft_id: string;
  metric: string;
  value: number | string;
  unit: string;
  time: string;
  url?: string;
  assay?: string;
};

export type PatientValuesState = {
  rev: number;
  mapping_settled: boolean;
  run_id: string | null;
  paid_update: boolean;
  fields: PatientValueField[];
  cost_limit_usd: number | null;
  lab_drafts: PatientLabDraft[];
  draft_count: number;
  unsaved: boolean;
};

export type PatientDraftBody = {
  values?: Record<string, string | number | boolean | null>;
  labs?: Array<Omit<PatientLabDraft, "draft_id">>;
  remove_labs?: string[];
};

export type UpdateReportResult = {
  ran: boolean;
  touched: string[];
  run_deleted: boolean;
  model_calls: number;
  rev: number;
  saved: boolean;
};
