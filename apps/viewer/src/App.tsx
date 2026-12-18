import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from "react";

import {
  AppHistory,
  defaultScreenState,
  docksEqual,
  emptyScreenFlags,
  migrateLegacyScreenStores,
  screenWikiFromTabState,
  wikiTabStateFromScreen,
  type AppHistoryApplyReason,
  type ScreenFlags,
  type ScreenState,
} from "./appHistory";
import { handleTabFindShortcut } from "./searchRegistry";
import { subscribeCacheInputsChanged } from "./cacheInputEvents";

import { SourceViewer } from "./components/SourceViewer";
import { BuildKbWindow } from "./components/kb/BuildKbWindow";
import { ExtractSourcesWindow } from "./components/extractor/ExtractSourcesWindow";
import { DetailsPanel } from "./components/DetailsPanel";
import { GraphMainPane } from "./components/GraphMainPane";
import { GraphTab } from "./components/graph/GraphTab";
import { PaneSplit } from "./components/PaneSplit";
import { SharedLeftPanel } from "./components/SharedLeftPanel";
import { RecalcPointerCursor } from "./components/RecalcPointerCursor";
import { DiagnosisReasoningWindow } from "./components/DiagnosisReasoningWindow";
import { DiagnosisViewer } from "./components/DiagnosisViewer";
import { GraphBrowserDialog } from "./components/GraphBrowserDialog";
import { DiagnosePatientWindow } from "./components/home/DiagnosePatientWindow";
import { DetailsTab } from "./components/wiki/DetailsTab";
import { WikiPatientContextPane } from "./components/wiki/WikiPatientContextPane";
import { WikiMappingReviewPane } from "./components/wiki/WikiMappingReviewPane";
import { WikiAgentChangesPane } from "./components/wiki/WikiAgentChangesPane";
import { WikiRuleCardsPane } from "./components/wiki/WikiRuleCardsPane";
import { WikiSignalBusSink } from "./components/wiki/WikiSignalBusSink";
import { WikiSourcesPane } from "./components/wiki/WikiSourcesPane";
import { WikiStagePane } from "./components/wiki/WikiStagePane";
import { WikiTimelinePane } from "./components/wiki/WikiTimelinePane";
import { PatientContextPanel } from "./components/caseSession/PatientContextPanel";
import { MissingPatientContextLine } from "./components/caseSession/MissingPatientContextLine";
import { ModelUnreachableNotice } from "./components/caseSession/ModelUnreachableNotice";
import { ReportOutOfDateBanner } from "./components/caseSession/ReportOutOfDateBanner";
import { StageProgress } from "./components/kit/StageProgress";
import { OpenInInspectorLink } from "./components/inspector/OpenInInspectorLink";
import { setInspectorOpener } from "./components/inspector/inspectorNavigation";
import { HomeScreen, type NavMode } from "./components/home/HomeScreen";
import { InspectorWindow } from "./components/inspector/InspectorWindow";
import { SelectKnowledgeBaseWindow } from "./components/home/SelectKnowledgeBaseWindow";
import { EvaluationPage } from "./components/evaluation/EvaluationPage";
import { EvaluationProvider } from "./components/evaluation/state";
import { ComparePage } from "./components/compare/ComparePage";
import { SelectLlmProviderWindow } from "./components/home/SelectLlmProviderWindow";
import { PatientContextWindow } from "./components/patient/PatientContextWindow";
import { UploadReportDialog } from "./components/UploadReportDialog";
import { ReasoningReportPanel } from "./components/reasoning/ReasoningReportPanel";
import { UpdateReportBar } from "./components/report/UpdateReportBar";
import { PatientDraftsProvider, usePatientDraftStore } from "./hooks/usePatientDrafts";
import { overlayState, reportSource } from "./utils/updateReportLogic";
import { SignalMainPane, type LiveReplayStart } from "./components/SignalMainPane";
import {
  WikiWorkspace,
  type WikiWorkspaceHandle,
} from "./components/wiki/WikiWorkspace";
import {
  extractWikiDefaultDockLayout,
  migrateLegacyWikiDockPanelIds,
  pruneWikiDockLayout,
  restoreWikiTabStateForCase,
  sanitizeWikiDockLayout,
  type WikiDockLayoutSnapshot,
} from "./components/wiki/wikiDockLayout";
import {
  createWikiTabState,
  normalizeWikiTabStateForLoad,
  wikiCaseStoreKey,
  isPersistedWikiStoreKey,
  wikiMappingReviewTarget,
  wikiOpenTab,
  wikiPanelRootTarget,
  wikiRunStoreKey,
  wikiSetTabScroll,
  WIKI_GRAPH_TAB_ID,
  WIKI_SIGNAL_TAB_ID,
  type WikiTabScroll,
  type WikiTabState,
  type WikiTarget,
} from "./components/wiki/wikiTabs";
import {
  resolveGraphTabDisplay,
  wikiActiveGraphTabView,
  wikiOpenGraphView,
} from "./components/wiki/wikiGraphTab";
import { DEFAULT_SIGNAL_PLOT_HEIGHT } from "./components/signal/SignalPlots";
import { useGraphData } from "./hooks/useGraphData";
import { useCaseSession } from "./hooks/useCaseSession";
import {
  mergeCaseSessionSignalPayload,
  useCaseSessionEvaluation,
} from "./hooks/useCaseSessionEvaluation";
import { useCaseSessionSignal } from "./hooks/useCaseSessionSignal";
import { useLiveSession } from "./hooks/useLiveSession";
import {
  delineateSignal,
  evaluateSignal,
  fetchActiveKb,
  fetchBook,
  fetchDelineationStrategies,
  fetchGraphStamp,
  fetchGraphs,
  fetchPatients,
  fetchSignal,
  fetchSignals,
  fetchSources,
  runCaseSession,
  startCaseSession,
  startLiveReplay,
  fetchUiPreferences,
  saveUiPreferences,
  fetchEvaluationRunTest,
  setReasoningApplied,
  uploadSignal,
  abandonBuilderRun,
} from "./services/api";
import { buildEvaluationSource } from "./utils/evaluationFormat";
import { formatApiError } from "./utils/apiError";
import { sourceViewerEmptyMessage } from "./utils/graphSources";
import { canonicalNodeType } from "./constants";
import type {
  BookResponse,
  DetailEntity,
  GraphFitRequest,
  GraphNodeFocusRequest,
  PinnedCardSelection,
  PinnedTraceSelection,
  RuleVisualization,
  SignalEvaluationResponse,
  SignalDataPayload,
  SignalDelineateResponse,
  SignalFocusRequest,
  SignalScrollLeadRequest,
  SignalLeadOverlay,
  SignalPlotFollowSettings,
  SignalTraceNode,
  PatientRecord,
  SignalSummary,
  SourcePayload,
  DiagnosisRankingEntry,
  EvaluationSource,
} from "./types";
import { DEFAULT_SIGNAL_PLOT_FOLLOW } from "./types";
import { evaluationKbStale } from "./utils/legacyKbKeys";
import type { ReportLink } from "./utils/reportLinks";
import {
  findTraceNodeByName,
  parseBeatsSpec,
  reportLinkToWikiTarget,
  resolveReportLinkSignalFocus,
} from "./utils/reportLinks";
import { findArticleLocation } from "./utils/bookCitations";
import { canCompareStrategies } from "./utils/delineationCompare";
import {
  clampAnalysisWindow,
  recordingSampleCount,
  sliceSignalForWindow,
} from "./analysisWindow";
import {
  applyLiveBase,
  applyLiveSampleDelta,
  applyTimelineDelta,
  liveEventRefetchesSignal,
  liveSessionIdFromSignal,
  mergeEventMarkers,
  nextLiveRanking,
} from "./utils/livePlot";
import { mathVerdictsFromDetail, runButtonEnabled, stageIsReady } from "./utils/caseSession";
import {
  EMPTY_NODE_FOCUS_REQUEST,
  nextNodeFocusRequest,
} from "./utils/graphCameraFocus";
import {
  collectFormulaLeads,
  emptyDisplayGraph,
  filterGraphToChildren,
  findGraphNodeByName,
} from "./utils/diagnosisScope";
import { buildSignalGraphSelection, resolveGraphNodeIds } from "./utils/signalGraphSelection";
import {
  buildOrderedDiagnosisGroups,
  collectDiagnosisTraceOverlays,
  collectHeartRateGuideOverlays,
  collectHeartbeatGuideOverlays,
  collectRPeakSamples,
  collectRuleTraceOverlays,
  collectStickyGuideOverlays,
  collectTraceOverlays,
  toggleStickyTraceGuide,
  heartbeatIntervalsFromBoundaries,
  isConcreteLead,
  isScalarHeartRateNode,
  resolveTracePresentation,
  type BeatVerdict,
  type StickyTraceGuide,
  type TraceGuideKind,
} from "./utils/signalTrace";
import { patientHasSignal } from "./utils/patientSignals";
import { validateUploadAttempt, type UploadValidationReport } from "./utils/uploadValidation";
import {
  clampGraphPaneHeightRatio,
  clampLeftWidth,
  clampRightWidth,
  DEFAULT_GRAPH_PANE_HEIGHT_RATIO,
  REVEAL_GRAPH_PANE_HEIGHT_RATIO,
  DEFAULT_BUILDER_COMPARE_LEFT_RATIO,
  DEFAULT_BUILDER_COMPARE_RIGHT_RATIO,
  DEFAULT_BUILDER_LEFT_RATIO,
  DEFAULT_BUILDER_RIGHT_RATIO,
  DEFAULT_BUILDER_SOURCE_LIST_RATIO,
  DEFAULT_BUILDER_SOURCE_NOTES_RATIO,
  DEFAULT_BUILDER_SOURCE_RATIO,
  DEFAULT_EXTRACTOR_CHAT_RATIO,
  DEFAULT_EXTRACTOR_LEFT_RATIO,
  DEFAULT_EXTRACTOR_PDF_RATIO,
  DEFAULT_EXTRACTOR_PROMPT_RATIO,
  DEFAULT_EXTRACTOR_RAW_RATIO,
  DEFAULT_LEFT_PANE_WIDTH_RATIO,
  DEFAULT_DIAGNOSE_KB_RATIO,
  DEFAULT_DIAGNOSE_PICKS_RATIO,
  DEFAULT_DIAGNOSE_SIGNAL_RATIO,
  DEFAULT_PATIENT_DOCS_RATIO,
  DEFAULT_PATIENT_LIST_RATIO,
  DELINEATION_PREF_EPOCH,
  DEFAULT_RIGHT_PANE_WIDTH_RATIO,
  DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
  graphSignalGridTemplate,
  normalizeCaseSessionReasoningAgent,
  normalizeUiPreferences,
  readLocalUiPreferences,
  type CaseSessionReasoningAgent,
  SNAP_GRAPH_PANE_EDGE_RATIO,
  snapColumnLayout,
  snapGraphPaneHeightRatio,
  threePaneColumnTemplate,
  writeLocalUiPreferences,
  type BuilderSourceNotes,
  type UiPreferencesWritePatch,
  type SignalIconScale,
} from "./utils/uiPreferences";
import { maximizedInsetBesidePane, paneTrackWidth } from "./utils/windowGeometry";

type ActiveSplit = "left" | "right" | "center" | null;

const SELECTED_GRAPH_STORAGE_KEY = "graphViewer:selectedGraphPath";
const EMPTY_FIT_REQUEST: GraphFitRequest = { ids: [], token: 0 };

function readPersistedSession(): {
  graphPath: string;
  signalId: string;
  delineationStrategy: string;
  graphPaneRatio: number;
  leftPaneRatio: number;
  rightPaneRatio: number;
  searchResultsHeightRatio: number;
  searchResultsOpenHeightRatio: number;
  reasoningAgent: boolean;
  extractorLeftRatio: number;
  extractorPdfRatio: number;
  extractorRawRatio: number;
  extractorPromptRatio: number;
  extractorChatRatio: number;
  extractorSelectedSource: string;
  extractorSelectedVersions: Record<string, string>;
  builderLeftRatio: number;
  builderRightRatio: number;
  builderCompareLeftRatio: number;
  builderCompareRightRatio: number;
  builderSourceRatio: number;
  builderSourceListRatio: number;
  builderSourceNotesRatio: number;
  builderSelectedSource: string;
  builderSelectedVersions: Record<string, string>;
  builderEnabledSources: string[] | undefined;
  builderUserPrompt: string;
  builderContextTokens: number | null;
  reasoningContextTokens: number | null;
  caseSessionReasoningAgent: CaseSessionReasoningAgent;
  builderSourceNotes: BuilderSourceNotes;
  patientListRatio: number;
  patientDocsRatio: number;
  diagnosePicksRatio: number;
  diagnoseKbRatio: number;
  diagnoseSignalRatio: number;
  diagnoseGraphPath: string;
  diagnosePatientId: string;
  diagnoseSignalId: string;
  signalIconScale: SignalIconScale;
} {
  const local = readLocalUiPreferences();
  const graphFromLegacy =
    typeof window !== "undefined"
      ? window.localStorage.getItem(SELECTED_GRAPH_STORAGE_KEY)?.trim() || ""
      : "";
  return {
    graphPath: local?.last_graph_path || graphFromLegacy,
    signalId: local?.last_signal_id || "",
    delineationStrategy: local?.last_delineation_strategy || "",
    graphPaneRatio: local?.graph_pane_height_ratio ?? DEFAULT_GRAPH_PANE_HEIGHT_RATIO,
    leftPaneRatio: local?.left_pane_width_ratio ?? DEFAULT_LEFT_PANE_WIDTH_RATIO,
    rightPaneRatio: local?.right_pane_width_ratio ?? DEFAULT_RIGHT_PANE_WIDTH_RATIO,
    searchResultsHeightRatio: local?.search_results_height_ratio ?? DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
    searchResultsOpenHeightRatio: local?.search_results_open_height_ratio ?? DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
    reasoningAgent: Boolean(local?.reasoning_agent),
    extractorLeftRatio: local?.extractor_left_ratio ?? DEFAULT_EXTRACTOR_LEFT_RATIO,
    extractorPdfRatio: local?.extractor_pdf_ratio ?? DEFAULT_EXTRACTOR_PDF_RATIO,
    extractorRawRatio: local?.extractor_raw_ratio ?? DEFAULT_EXTRACTOR_RAW_RATIO,
    extractorPromptRatio: local?.extractor_prompt_ratio ?? DEFAULT_EXTRACTOR_PROMPT_RATIO,
    extractorChatRatio: local?.extractor_chat_ratio ?? DEFAULT_EXTRACTOR_CHAT_RATIO,
    extractorSelectedSource: local?.extractor_selected_source || "",
    extractorSelectedVersions: local?.extractor_selected_versions ?? {},
    builderLeftRatio: local?.builder_left_ratio ?? DEFAULT_BUILDER_LEFT_RATIO,
    builderRightRatio: local?.builder_right_ratio ?? DEFAULT_BUILDER_RIGHT_RATIO,
    builderCompareLeftRatio: local?.builder_compare_left_ratio ?? DEFAULT_BUILDER_COMPARE_LEFT_RATIO,
    builderCompareRightRatio: local?.builder_compare_right_ratio ?? DEFAULT_BUILDER_COMPARE_RIGHT_RATIO,
    builderSourceRatio: local?.builder_source_ratio ?? DEFAULT_BUILDER_SOURCE_RATIO,
    builderSourceListRatio: local?.builder_source_list_ratio ?? DEFAULT_BUILDER_SOURCE_LIST_RATIO,
    builderSourceNotesRatio: local?.builder_source_notes_ratio ?? DEFAULT_BUILDER_SOURCE_NOTES_RATIO,
    builderSelectedSource: local?.builder_selected_source || "",
    builderSelectedVersions: local?.builder_selected_versions ?? {},
    builderEnabledSources: local?.builder_enabled_sources,
    builderUserPrompt: local?.builder_user_prompt ?? "",
    builderContextTokens: local?.builder_context_tokens ?? null,
    reasoningContextTokens: local?.reasoning_context_tokens ?? null,
    caseSessionReasoningAgent: local?.case_session_reasoning_agent_chosen === true
      ? normalizeCaseSessionReasoningAgent(local?.case_session_reasoning_agent)
      : "",
    builderSourceNotes: local?.builder_source_notes ?? {},
    patientListRatio: local?.patient_list_ratio ?? DEFAULT_PATIENT_LIST_RATIO,
    patientDocsRatio: local?.patient_docs_ratio ?? DEFAULT_PATIENT_DOCS_RATIO,
    diagnosePicksRatio: local?.diagnose_picks_ratio ?? DEFAULT_DIAGNOSE_PICKS_RATIO,
    diagnoseKbRatio: local?.diagnose_kb_ratio ?? DEFAULT_DIAGNOSE_KB_RATIO,
    diagnoseSignalRatio: local?.diagnose_signal_ratio ?? DEFAULT_DIAGNOSE_SIGNAL_RATIO,
    diagnoseGraphPath: local?.diagnose_graph_path || "",
    diagnosePatientId: local?.diagnose_patient_id || "",
    diagnoseSignalId: local?.diagnose_signal_id || "",
    signalIconScale: normalizeUiPreferences(local ?? undefined).signal_icon_scale,
  };
}
const SOURCE_VIEWER_TOP_INSET = 12;
const BOOK_LOAD_ERROR_MESSAGE = "Failed to load the book contents.";
const EMPTY_HOVER_NODE_IDS = new Set<string>();

function App() {
  const persistedSession = readPersistedSession();

  const [graphOptions, setGraphOptions] = useState<string[]>([]);
  const [selectedGraphPath, setSelectedGraphPath] = useState("");
  const [signals, setSignals] = useState<SignalSummary[]>([]);
  const [patients, setPatients] = useState<PatientRecord[]>([]);
  const [patientContextOpen, setPatientContextOpen] = useState(false);
  const [annotationsRevision, setAnnotationsRevision] = useState(0);
  const [homeOpen, setHomeOpen] = useState(true);
  // Clinician (Wiki) view is disabled; Developer Mode is the only mode.
  const [navMode] = useState<NavMode>("developer");
  const hideGroundTruth = navMode === "clinician";
  const [caseSessionId, setCaseSessionId] = useState<string | null>(null);
  const caseSession = useCaseSession(hideGroundTruth ? caseSessionId : null);
  const activeCaseSession = hideGroundTruth && caseSessionId ? caseSession : null;
  const caseSessionBaseSignal = useCaseSessionSignal(activeCaseSession);
  const caseSessionEvaluation = useCaseSessionEvaluation(activeCaseSession);
  const caseSessionSignalPayload = useMemo(
    () => mergeCaseSessionSignalPayload(caseSessionBaseSignal, caseSessionEvaluation),
    [caseSessionBaseSignal, caseSessionEvaluation],
  );
  const caseSessionRuleViews = caseSessionEvaluation?.rules.visualization ?? [];
  const caseSessionDiagnosisRanking = caseSessionEvaluation?.ranking ?? null;
  const sessionMathVerdicts = useMemo(
    () => mathVerdictsFromDetail(activeCaseSession?.stages.math?.detail),
    [activeCaseSession?.stages.math?.detail],
  );
  const navModeRef = useRef(navMode);
  navModeRef.current = navMode;
  const applyClinicianReportLinkRef = useRef<(link: ReportLink) => void>(() => {});
  const [evaluationOpen, setEvaluationOpen] = useState(false);
  const [compareOpen, setCompareOpen] = useState(false);
  const [selectKbOpen, setSelectKbOpen] = useState(false);
  const [activeKbPath, setActiveKbPath] = useState("");
  const [evaluationReturn, setEvaluationReturn] = useState(false);
  const [evaluationSource, setEvaluationSource] = useState<EvaluationSource | null>(null);
  const [llmProviderOpen, setLlmProviderOpen] = useState(false);
  const [diagnoseOpen, setDiagnoseOpen] = useState(false);
  const [diagnosisPatientValues, setDiagnosisPatientValues] = useState<{
    signalId: string;
    graphPath: string;
    values: Record<string, string | number | boolean>;
  } | null>(null);
  const [sessionAccepted, setSessionAccepted] = useState(false);
  const [kbStale, setKbStale] = useState(false);
  const [rulesCached, setRulesCached] = useState(false);
  const [acceptedStamp, setAcceptedStamp] = useState<{ kbHash: string; scriptsHash: string } | null>(null);
  const [contextSignalId, setContextSignalId] = useState("");
  const [patientListRatio, setPatientListRatio] = useState(persistedSession.patientListRatio);
  const [patientDocsRatio, setPatientDocsRatio] = useState(persistedSession.patientDocsRatio);
  const [diagnosePicksRatio, setDiagnosePicksRatio] = useState(persistedSession.diagnosePicksRatio);
  const [diagnoseKbRatio, setDiagnoseKbRatio] = useState(persistedSession.diagnoseKbRatio);
  const [diagnoseSignalRatio, setDiagnoseSignalRatio] = useState(persistedSession.diagnoseSignalRatio);
  const [diagnoseGraphPath, setDiagnoseGraphPath] = useState(persistedSession.diagnoseGraphPath);
  const [diagnosePatientId, setDiagnosePatientId] = useState(persistedSession.diagnosePatientId);
  const [diagnoseSignalId, setDiagnoseSignalId] = useState(persistedSession.diagnoseSignalId);
  const patientListRatioRef = useRef(patientListRatio);
  const patientDocsRatioRef = useRef(patientDocsRatio);
  const diagnoseGraphPathRef = useRef(diagnoseGraphPath);
  const diagnosePatientIdRef = useRef(diagnosePatientId);
  const diagnoseSignalIdRef = useRef(diagnoseSignalId);
  const diagnosePicksRatioRef = useRef(diagnosePicksRatio);
  const diagnoseKbRatioRef = useRef(diagnoseKbRatio);
  const diagnoseSignalRatioRef = useRef(diagnoseSignalRatio);
  const [graphBrowserOpen, setGraphBrowserOpen] = useState(false);
  const [extractorOpen, setExtractorOpen] = useState(false);
  const [extractorLeftRatio, setExtractorLeftRatio] = useState(persistedSession.extractorLeftRatio);
  const [extractorPdfRatio, setExtractorPdfRatio] = useState(persistedSession.extractorPdfRatio);
  const [extractorRawRatio, setExtractorRawRatio] = useState(persistedSession.extractorRawRatio);
  const [extractorPromptRatio, setExtractorPromptRatio] = useState(persistedSession.extractorPromptRatio);
  const [extractorChatRatio, setExtractorChatRatio] = useState(persistedSession.extractorChatRatio);
  const extractorLeftRatioRef = useRef(extractorLeftRatio);
  const extractorPdfRatioRef = useRef(extractorPdfRatio);
  const extractorRawRatioRef = useRef(extractorRawRatio);
  const extractorPromptRatioRef = useRef(extractorPromptRatio);
  const extractorChatRatioRef = useRef(extractorChatRatio);
  const [extractorSelectedSource, setExtractorSelectedSource] = useState(
    persistedSession.extractorSelectedSource,
  );
  const [extractorSelectedVersions, setExtractorSelectedVersions] = useState<Record<string, string>>(
    persistedSession.extractorSelectedVersions,
  );
  const extractorSelectedSourceRef = useRef(extractorSelectedSource);
  const extractorSelectedVersionsRef = useRef(extractorSelectedVersions);
  const [builderOpen, setBuilderOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorRunId, setInspectorRunId] = useState<string | null>(null);
  const inspectorRunIdRef = useRef<string | null>(null);
  inspectorRunIdRef.current = inspectorRunId;
  const [builderLiveRunId, setBuilderLiveRunId] = useState("");
  const builderLiveRunIdRef = useRef(builderLiveRunId);
  builderLiveRunIdRef.current = builderLiveRunId;
  const [builderLeftRatio, setBuilderLeftRatio] = useState(persistedSession.builderLeftRatio);
  const [builderRightRatio, setBuilderRightRatio] = useState(persistedSession.builderRightRatio);
  const [builderCompareLeftRatio, setBuilderCompareLeftRatio] = useState(persistedSession.builderCompareLeftRatio);
  const [builderCompareRightRatio, setBuilderCompareRightRatio] = useState(persistedSession.builderCompareRightRatio);
  const [builderSourceRatio, setBuilderSourceRatio] = useState(persistedSession.builderSourceRatio);
  const [builderSourceListRatio, setBuilderSourceListRatio] = useState(persistedSession.builderSourceListRatio);
  const [builderSourceNotesRatio, setBuilderSourceNotesRatio] = useState(persistedSession.builderSourceNotesRatio);
  const [builderSelectedSource, setBuilderSelectedSource] = useState(persistedSession.builderSelectedSource);
  const [builderSelectedVersions, setBuilderSelectedVersions] = useState<Record<string, string>>(
    persistedSession.builderSelectedVersions,
  );
  const [builderEnabledSources, setBuilderEnabledSources] = useState<string[] | undefined>(
    persistedSession.builderEnabledSources,
  );
  const [builderUserPrompt, setBuilderUserPrompt] = useState(persistedSession.builderUserPrompt);
  const [builderContextTokens, setBuilderContextTokens] = useState<number | null>(
    persistedSession.builderContextTokens,
  );
  const [reasoningContextTokens, setReasoningContextTokens] = useState<number | null>(
    persistedSession.reasoningContextTokens,
  );
  const [caseSessionReasoningAgent, setCaseSessionReasoningAgent] = useState(
    persistedSession.caseSessionReasoningAgent,
  );
  const [builderSourceNotes, setBuilderSourceNotes] = useState<BuilderSourceNotes>(
    persistedSession.builderSourceNotes,
  );
  const builderLeftRatioRef = useRef(builderLeftRatio);
  const builderRightRatioRef = useRef(builderRightRatio);
  const builderCompareLeftRatioRef = useRef(builderCompareLeftRatio);
  const builderCompareRightRatioRef = useRef(builderCompareRightRatio);
  const builderSourceRatioRef = useRef(builderSourceRatio);
  const builderSourceListRatioRef = useRef(builderSourceListRatio);
  const builderSourceNotesRatioRef = useRef(builderSourceNotesRatio);
  const builderSelectedSourceRef = useRef(builderSelectedSource);
  const builderSelectedVersionsRef = useRef(builderSelectedVersions);
  const builderEnabledSourcesRef = useRef(builderEnabledSources);
  const builderUserPromptRef = useRef(builderUserPrompt);
  const builderContextTokensRef = useRef(builderContextTokens);
  const reasoningContextTokensRef = useRef(reasoningContextTokens);
  const caseSessionReasoningAgentRef = useRef(caseSessionReasoningAgent);
  const builderSourceNotesRef = useRef(builderSourceNotes);
  useEffect(() => {
    const onPageHide = (event: PageTransitionEvent) => {
      if (event.persisted) {
        return;
      }
      const runId = builderLiveRunIdRef.current;
      if (!runId) {
        return;
      }
      void abandonBuilderRun(runId);
    };
    window.addEventListener("pagehide", onPageHide);
    return () => window.removeEventListener("pagehide", onPageHide);
  }, []);
  const [selectedSignalId, setSelectedSignalId] = useState("");
  const [delineationStrategies, setDelineationStrategies] = useState<string[]>([]);
  const [selectedDelineationStrategy, setSelectedDelineationStrategy] = useState<string>(
    persistedSession.delineationStrategy,
  );
  const [signalIconScale, setSignalIconScale] = useState<SignalIconScale>(persistedSession.signalIconScale);
  const [compareDelineationStrategy, setCompareDelineationStrategy] = useState<string>("");
  const delineationComparing = canCompareStrategies(
    selectedDelineationStrategy,
    compareDelineationStrategy,
  );
  const [compareDelineation, setCompareDelineation] = useState<SignalDelineateResponse | null>(null);
  const [delineationCompareLoading, setDelineationCompareLoading] = useState(false);
  const [reasoningAgent, setReasoningAgent] = useState(persistedSession.reasoningAgent);
  const [diagnosisRanking, setDiagnosisRanking] = useState<DiagnosisRankingEntry[]>([]);
  const [motivationDiagnosis, setMotivationDiagnosis] = useState<string | null>(null);
  const [diagnosisReasoningOpen, setDiagnosisReasoningOpen] = useState(false);
  const [diagnosisViewerOpen, setDiagnosisViewerOpen] = useState(false);
  const [diagnosisViewerMaximizeToken, setDiagnosisViewerMaximizeToken] = useState(0);
  const [reasoningLog, setReasoningLog] = useState<import("./types").ReasoningLog | null>(null);
  const [screenStores, setScreenStores] = useState<Record<string, ScreenState>>({});
  const screenStoresRef = useRef(screenStores);
  screenStoresRef.current = screenStores;
  const [wikiDockDefaultLayout, setWikiDockDefaultLayout] = useState<WikiDockLayoutSnapshot | undefined>(undefined);
  const wikiDockDefaultLayoutRef = useRef(wikiDockDefaultLayout);
  wikiDockDefaultLayoutRef.current = wikiDockDefaultLayout;
  const wikiCurrentDockLayoutRef = useRef<WikiDockLayoutSnapshot | undefined>(undefined);
  const wikiWorkspaceRef = useRef<WikiWorkspaceHandle | null>(null);
  const [wikiLayoutEpoch, setWikiLayoutEpoch] = useState(0);
  const navigateFlagsRef = useRef<(patch: Partial<ScreenFlags>) => void>(() => {});
  const focusedWikiTabIdRef = useRef<string | null>(null);
  const useClinicianWikiShellRef = useRef(false);
  const graphSearchEnabledRef = useRef(false);
  const [reasoningRequestedJobId, setReasoningRequestedJobId] = useState<string | null>(null);
  const [diagnosisApplied, setDiagnosisApplied] = useState<"math" | "reasoning">("math");
  const [signalPayload, setSignalPayload] = useState<SignalDataPayload | null>(null);
  const [rawSignalPayload, setRawSignalPayload] = useState<SignalDataPayload | null>(null);
  const [ruleViews, setRuleViews] = useState<RuleVisualization[]>([]);
  const [rulesPayload, setRulesPayload] = useState<SignalEvaluationResponse["rules"] | null>(null);
  const [selectedRuleName, setSelectedRuleName] = useState<string>("");
  const [plotHeight, setPlotHeight] = useState<number>(DEFAULT_SIGNAL_PLOT_HEIGHT);
  const [plotFollow, setPlotFollow] = useState<SignalPlotFollowSettings>({
    ...DEFAULT_SIGNAL_PLOT_FOLLOW,
    plotHeight: DEFAULT_SIGNAL_PLOT_HEIGHT,
  });
  const [loadingSignals, setLoadingSignals] = useState(false);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [uploadReports, setUploadReports] = useState<UploadValidationReport[] | null>(null);
  const [hoverTraceOverlays, setHoverTraceOverlays] = useState<SignalLeadOverlay[]>([]);
  const [hoverIndexGuideOverlays, setHoverIndexGuideOverlays] = useState<SignalLeadOverlay[]>([]);
  const [stickyGuides, setStickyGuides] = useState<StickyTraceGuide[]>([]);
  const stickyGuidesRef = useRef(stickyGuides);
  stickyGuidesRef.current = stickyGuides;
  const [pinnedCardSelection, setPinnedCardSelection] = useState<PinnedCardSelection | null>(null);
  const [pinnedTraceOverlays, setPinnedTraceOverlays] = useState<SignalLeadOverlay[]>([]);
  const [focusRequest, setFocusRequest] = useState<SignalFocusRequest | null>(null);
  const [scrollLeadRequest, setScrollLeadRequest] = useState<SignalScrollLeadRequest | null>(null);
  const [graphSelectionFitToken, setGraphSelectionFitToken] = useState(0);
  const [graphNodeFocusRequest, setGraphNodeFocusRequest] =
    useState<GraphNodeFocusRequest>(EMPTY_NODE_FOCUS_REQUEST);
  const [graphNodePinRequest, setGraphNodePinRequest] =
    useState<GraphNodeFocusRequest>(EMPTY_NODE_FOCUS_REQUEST);
  const [externalSearchRequest, setExternalSearchRequest] =
    useState<{ query: string; token: number } | null>(null);
  const [windowStartSample, setWindowStartSample] = useState(0);
  const [windowEndSample, setWindowEndSample] = useState(0);
  const [followLive, setFollowLive] = useState(true);
  const [liveOfferId, setLiveOfferId] = useState<string | null>(null);
  const liveSessionId = liveSessionIdFromSignal(selectedSignalId);
  const liveSession = useLiveSession(liveSessionId);
  const followLiveRef = useRef(followLive);
  followLiveRef.current = followLive;
  const rawSignalRef = useRef(rawSignalPayload);
  rawSignalRef.current = rawSignalPayload;
  const appliedLiveSeqRef = useRef(0);
  const [cachedRanges, setCachedRanges] = useState<Array<{ start_sample: number; end_sample: number }>>([]);
  const [cacheEpoch, setCacheEpoch] = useState(0);
  const [selectedDiagnosisName, setSelectedDiagnosisName] = useState("");
  const [graphScopeDiagnosisName, setGraphScopeDiagnosisName] = useState("");
  const [visibleLeads, setVisibleLeads] = useState<string[]>([]);
  const [hoveredGraphNodeIds, setHoveredGraphNodeIds] = useState<Set<string>>(EMPTY_HOVER_NODE_IDS);
  const [selectedEntity, setSelectedEntity] = useState<DetailEntity>(null);
  const [sourceMap, setSourceMap] = useState<Record<string, SourcePayload>>({});
  const [bookData, setBookData] = useState<BookResponse | null>(null);
  const [sourceViewerOpen, setSourceViewerOpen] = useState(false);
  const [bookLoading, setBookLoading] = useState(false);
  const [bookError, setBookError] = useState<string | null>(null);
  const [sourceViewerTargetSectionIndex, setSourceViewerTargetSectionIndex] = useState<number | null>(null);
  const [sourceViewerTargetSourceId, setSourceViewerTargetSourceId] = useState<string | null>(null);
  const [sourceViewerTargetArticleId, setSourceViewerTargetArticleId] = useState<string | null>(null);
  const [sourceViewerFocusRequestToken, setSourceViewerFocusRequestToken] = useState(0);
  const [sourceViewerSearchFocusRequestToken, setSourceViewerSearchFocusRequestToken] = useState(0);
  const [sourceViewerMaximizeRequestToken, setSourceViewerMaximizeRequestToken] = useState(0);
  const [wikiHasTaskbar, setWikiHasTaskbar] = useState(false);
  const [viewportWidth, setViewportWidth] = useState(() => (
    typeof window === "undefined" ? 1280 : window.innerWidth
  ));
  const [graphPaneRatio, setGraphPaneRatio] = useState(persistedSession.graphPaneRatio);
  const [leftPaneRatio, setLeftPaneRatio] = useState(persistedSession.leftPaneRatio);
  const [rightPaneRatio, setRightPaneRatio] = useState(persistedSession.rightPaneRatio);
  const [searchResultsHeightRatio, setSearchResultsHeightRatio] = useState(
    persistedSession.searchResultsHeightRatio,
  );
  const [searchResultsOpenHeightRatio, setSearchResultsOpenHeightRatio] = useState(
    persistedSession.searchResultsOpenHeightRatio,
  );
  const [uiPreferencesReady, setUiPreferencesReady] = useState(false);
  const [activeSplit, setActiveSplit] = useState<ActiveSplit>(null);
  const evaluationRunRef = useRef(0);
  const acceptSessionRef = useRef(false);
  const compareRunRef = useRef(0);
  const recalcWhileDisplayedRef = useRef(false);
  const evaluatedSignalIdRef = useRef("");
  const prevSignalIdRef = useRef("");
  const shellRef = useRef<HTMLElement | null>(null);
  const mainPanelRef = useRef<HTMLElement | null>(null);
  const graphPaneRatioRef = useRef(graphPaneRatio);
  const leftPaneRatioRef = useRef(leftPaneRatio);
  const rightPaneRatioRef = useRef(rightPaneRatio);
  const searchResultsHeightRatioRef = useRef(searchResultsHeightRatio);
  const searchResultsOpenHeightRatioRef = useRef(searchResultsOpenHeightRatio);
  const selectedGraphPathRef = useRef(selectedGraphPath);
  const selectedSignalIdRef = useRef(selectedSignalId);
  const selectedDelineationStrategyRef = useRef(selectedDelineationStrategy);
  const signalIconScaleRef = useRef(signalIconScale);
  const reasoningAgentRef = useRef(reasoningAgent);
  const activeSplitRef = useRef<ActiveSplit>(null);
  graphPaneRatioRef.current = graphPaneRatio;
  leftPaneRatioRef.current = leftPaneRatio;
  rightPaneRatioRef.current = rightPaneRatio;
  searchResultsHeightRatioRef.current = searchResultsHeightRatio;
  searchResultsOpenHeightRatioRef.current = searchResultsOpenHeightRatio;
  selectedGraphPathRef.current = selectedGraphPath;
  selectedSignalIdRef.current = selectedSignalId;
  selectedDelineationStrategyRef.current = selectedDelineationStrategy;
  signalIconScaleRef.current = signalIconScale;
  reasoningAgentRef.current = reasoningAgent;
  extractorLeftRatioRef.current = extractorLeftRatio;
  extractorPdfRatioRef.current = extractorPdfRatio;
  extractorRawRatioRef.current = extractorRawRatio;
  extractorPromptRatioRef.current = extractorPromptRatio;
  extractorChatRatioRef.current = extractorChatRatio;
  extractorSelectedSourceRef.current = extractorSelectedSource;
  extractorSelectedVersionsRef.current = extractorSelectedVersions;
  builderLeftRatioRef.current = builderLeftRatio;
  builderRightRatioRef.current = builderRightRatio;
  builderCompareLeftRatioRef.current = builderCompareLeftRatio;
  builderCompareRightRatioRef.current = builderCompareRightRatio;
  builderSourceRatioRef.current = builderSourceRatio;
  builderSourceListRatioRef.current = builderSourceListRatio;
  builderSourceNotesRatioRef.current = builderSourceNotesRatio;
  builderSelectedSourceRef.current = builderSelectedSource;
  builderSelectedVersionsRef.current = builderSelectedVersions;
  builderEnabledSourcesRef.current = builderEnabledSources;
  builderUserPromptRef.current = builderUserPrompt;
  builderContextTokensRef.current = builderContextTokens;
  reasoningContextTokensRef.current = reasoningContextTokens;
  caseSessionReasoningAgentRef.current = caseSessionReasoningAgent;
  builderSourceNotesRef.current = builderSourceNotes;
  patientListRatioRef.current = patientListRatio;
  patientDocsRatioRef.current = patientDocsRatio;
  diagnosePicksRatioRef.current = diagnosePicksRatio;
  diagnoseKbRatioRef.current = diagnoseKbRatio;
  diagnoseSignalRatioRef.current = diagnoseSignalRatio;
  diagnoseGraphPathRef.current = diagnoseGraphPath;
  diagnosePatientIdRef.current = diagnosePatientId;
  diagnoseSignalIdRef.current = diagnoseSignalId;
  activeSplitRef.current = activeSplit;

  const { graph, loading: graphLoading, error: graphError } = useGraphData(selectedGraphPath || null);

  const graphLoaded = Boolean(selectedGraphPath) && Boolean(graph) && !graphError;

  const reloadGraphs = useCallback(() => {
    fetchGraphs()
      .then((items) => {
        setGraphOptions(items);
        setSelectedGraphPath((current) => (
          current && items.includes(current) ? current : ""
        ));
      })
      .catch((error: unknown) => {
        setErrorMessage(`Failed to load graphs: ${formatApiError(error)}`);
      });
  }, []);

  useEffect(() => {
    reloadGraphs();
  }, [reloadGraphs]);

  useEffect(() => {
    let cancelled = false;
    void fetchActiveKb()
      .then(({ path }) => {
        if (cancelled || !path) {
          return;
        }
        setActiveKbPath(path);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (navMode !== "clinician") {
      return;
    }
    let cancelled = false;
    void fetchActiveKb()
      .then(({ path }) => {
        if (cancelled || !path) {
          return;
        }
        setActiveKbPath(path);
        diagnoseGraphPathRef.current = path;
        setDiagnoseGraphPath(path);
        setSelectedGraphPath(path);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [navMode]);

  useEffect(() => {
    let cancelled = false;
    const local = readLocalUiPreferences();
    if (local) {
      graphPaneRatioRef.current = local.graph_pane_height_ratio;
      leftPaneRatioRef.current = local.left_pane_width_ratio;
      rightPaneRatioRef.current = local.right_pane_width_ratio;
      searchResultsHeightRatioRef.current = local.search_results_height_ratio;
      searchResultsOpenHeightRatioRef.current = local.search_results_open_height_ratio;
      setGraphPaneRatio(local.graph_pane_height_ratio);
      setLeftPaneRatio(local.left_pane_width_ratio);
      setRightPaneRatio(local.right_pane_width_ratio);
      setSearchResultsHeightRatio(local.search_results_height_ratio);
      setSearchResultsOpenHeightRatio(local.search_results_open_height_ratio);
      if (local.wiki_dock_default_layout) {
        setWikiDockDefaultLayout(local.wiki_dock_default_layout);
        wikiDockDefaultLayoutRef.current = local.wiki_dock_default_layout;
      }
      if (local.screen_states && Object.keys(local.screen_states).length) {
        setScreenStores(local.screen_states);
        screenStoresRef.current = local.screen_states;
      } else {
        const migrated = migrateLegacyScreenStores(local.wiki_tab_stores, local.wiki_dock_layouts);
        if (Object.keys(migrated).length) {
          setScreenStores(migrated);
          screenStoresRef.current = migrated;
        }
      }
      patientListRatioRef.current = local.patient_list_ratio ?? DEFAULT_PATIENT_LIST_RATIO;
      patientDocsRatioRef.current = local.patient_docs_ratio ?? DEFAULT_PATIENT_DOCS_RATIO;
      diagnosePicksRatioRef.current = local.diagnose_picks_ratio ?? DEFAULT_DIAGNOSE_PICKS_RATIO;
      diagnoseKbRatioRef.current = local.diagnose_kb_ratio ?? DEFAULT_DIAGNOSE_KB_RATIO;
      diagnoseSignalRatioRef.current = local.diagnose_signal_ratio ?? DEFAULT_DIAGNOSE_SIGNAL_RATIO;
      setPatientListRatio(local.patient_list_ratio ?? DEFAULT_PATIENT_LIST_RATIO);
      setPatientDocsRatio(local.patient_docs_ratio ?? DEFAULT_PATIENT_DOCS_RATIO);
      setDiagnosePicksRatio(local.diagnose_picks_ratio ?? DEFAULT_DIAGNOSE_PICKS_RATIO);
      setDiagnoseKbRatio(local.diagnose_kb_ratio ?? DEFAULT_DIAGNOSE_KB_RATIO);
      setDiagnoseSignalRatio(local.diagnose_signal_ratio ?? DEFAULT_DIAGNOSE_SIGNAL_RATIO);
      if (local.diagnose_graph_path) {
        diagnoseGraphPathRef.current = local.diagnose_graph_path;
        setDiagnoseGraphPath(local.diagnose_graph_path);
      }
      if (local.diagnose_patient_id) {
        diagnosePatientIdRef.current = local.diagnose_patient_id;
        setDiagnosePatientId(local.diagnose_patient_id);
      }
      if (local.diagnose_signal_id) {
        diagnoseSignalIdRef.current = local.diagnose_signal_id;
        setDiagnoseSignalId(local.diagnose_signal_id);
      }
      setReasoningAgent(Boolean(local.reasoning_agent));
      if (local.delineation_pref_epoch === DELINEATION_PREF_EPOCH && local.last_delineation_strategy) {
        setSelectedDelineationStrategy(local.last_delineation_strategy);
      }
      setSignalIconScale(normalizeUiPreferences(local).signal_icon_scale);
      if (local.extractor_selected_source) {
        extractorSelectedSourceRef.current = local.extractor_selected_source;
        setExtractorSelectedSource(local.extractor_selected_source);
      }
      if (local.extractor_selected_versions) {
        extractorSelectedVersionsRef.current = local.extractor_selected_versions;
        setExtractorSelectedVersions(local.extractor_selected_versions);
      }
    }
    fetchUiPreferences()
      .then((prefs) => {
        if (cancelled) {
          return;
        }
        const normalized = normalizeUiPreferences(prefs);
        graphPaneRatioRef.current = normalized.graph_pane_height_ratio;
        leftPaneRatioRef.current = normalized.left_pane_width_ratio;
        rightPaneRatioRef.current = normalized.right_pane_width_ratio;
        searchResultsHeightRatioRef.current = normalized.search_results_height_ratio;
        searchResultsOpenHeightRatioRef.current = normalized.search_results_open_height_ratio;
        setGraphPaneRatio(normalized.graph_pane_height_ratio);
        setLeftPaneRatio(normalized.left_pane_width_ratio);
        setRightPaneRatio(normalized.right_pane_width_ratio);
        setSearchResultsHeightRatio(normalized.search_results_height_ratio);
        setSearchResultsOpenHeightRatio(normalized.search_results_open_height_ratio);
        patientListRatioRef.current = normalized.patient_list_ratio ?? DEFAULT_PATIENT_LIST_RATIO;
        patientDocsRatioRef.current = normalized.patient_docs_ratio ?? DEFAULT_PATIENT_DOCS_RATIO;
        diagnosePicksRatioRef.current = normalized.diagnose_picks_ratio ?? DEFAULT_DIAGNOSE_PICKS_RATIO;
        diagnoseKbRatioRef.current = normalized.diagnose_kb_ratio ?? DEFAULT_DIAGNOSE_KB_RATIO;
        diagnoseSignalRatioRef.current = normalized.diagnose_signal_ratio ?? DEFAULT_DIAGNOSE_SIGNAL_RATIO;
        setPatientListRatio(normalized.patient_list_ratio ?? DEFAULT_PATIENT_LIST_RATIO);
        setPatientDocsRatio(normalized.patient_docs_ratio ?? DEFAULT_PATIENT_DOCS_RATIO);
        setDiagnosePicksRatio(normalized.diagnose_picks_ratio ?? DEFAULT_DIAGNOSE_PICKS_RATIO);
        setDiagnoseKbRatio(normalized.diagnose_kb_ratio ?? DEFAULT_DIAGNOSE_KB_RATIO);
        setDiagnoseSignalRatio(normalized.diagnose_signal_ratio ?? DEFAULT_DIAGNOSE_SIGNAL_RATIO);
        if (normalized.diagnose_graph_path) {
          diagnoseGraphPathRef.current = normalized.diagnose_graph_path;
          setDiagnoseGraphPath(normalized.diagnose_graph_path);
        }
        if (normalized.diagnose_patient_id) {
          diagnosePatientIdRef.current = normalized.diagnose_patient_id;
          setDiagnosePatientId(normalized.diagnose_patient_id);
        }
        if (normalized.diagnose_signal_id) {
          diagnoseSignalIdRef.current = normalized.diagnose_signal_id;
          setDiagnoseSignalId(normalized.diagnose_signal_id);
        }
        setReasoningAgent(Boolean(normalized.reasoning_agent));
        if (normalized.delineation_pref_epoch === DELINEATION_PREF_EPOCH && normalized.last_delineation_strategy) {
          setSelectedDelineationStrategy(normalized.last_delineation_strategy);
        }
        setSignalIconScale(normalized.signal_icon_scale);
        if (normalized.extractor_selected_source) {
          extractorSelectedSourceRef.current = normalized.extractor_selected_source;
          setExtractorSelectedSource(normalized.extractor_selected_source);
        }
        if (normalized.extractor_selected_versions) {
          extractorSelectedVersionsRef.current = normalized.extractor_selected_versions;
          setExtractorSelectedVersions(normalized.extractor_selected_versions);
        }
        if (normalized.builder_left_ratio != null) {
          builderLeftRatioRef.current = normalized.builder_left_ratio;
          setBuilderLeftRatio(normalized.builder_left_ratio);
        }
        if (normalized.builder_right_ratio != null) {
          builderRightRatioRef.current = normalized.builder_right_ratio;
          setBuilderRightRatio(normalized.builder_right_ratio);
        }
        if (normalized.builder_compare_left_ratio != null) {
          builderCompareLeftRatioRef.current = normalized.builder_compare_left_ratio;
          setBuilderCompareLeftRatio(normalized.builder_compare_left_ratio);
        }
        if (normalized.builder_compare_right_ratio != null) {
          builderCompareRightRatioRef.current = normalized.builder_compare_right_ratio;
          setBuilderCompareRightRatio(normalized.builder_compare_right_ratio);
        }
        if (normalized.builder_source_ratio != null) {
          builderSourceRatioRef.current = normalized.builder_source_ratio;
          setBuilderSourceRatio(normalized.builder_source_ratio);
        }
        if (normalized.builder_source_list_ratio != null) {
          builderSourceListRatioRef.current = normalized.builder_source_list_ratio;
          setBuilderSourceListRatio(normalized.builder_source_list_ratio);
        }
        if (normalized.builder_source_notes_ratio != null) {
          builderSourceNotesRatioRef.current = normalized.builder_source_notes_ratio;
          setBuilderSourceNotesRatio(normalized.builder_source_notes_ratio);
        }
        if (normalized.builder_user_prompt != null) {
          builderUserPromptRef.current = normalized.builder_user_prompt;
          setBuilderUserPrompt(normalized.builder_user_prompt);
        }
        builderContextTokensRef.current = normalized.builder_context_tokens;
        setBuilderContextTokens(normalized.builder_context_tokens);
        reasoningContextTokensRef.current = normalized.reasoning_context_tokens;
        setReasoningContextTokens(normalized.reasoning_context_tokens);
        const caseAgent = normalized.case_session_reasoning_agent_chosen
          ? normalizeCaseSessionReasoningAgent(normalized.case_session_reasoning_agent)
          : "";
        caseSessionReasoningAgentRef.current = caseAgent;
        setCaseSessionReasoningAgent(caseAgent);
        if (normalized.builder_source_notes) {
          builderSourceNotesRef.current = normalized.builder_source_notes;
          setBuilderSourceNotes(normalized.builder_source_notes);
        }
        if (normalized.builder_selected_source) {
          builderSelectedSourceRef.current = normalized.builder_selected_source;
          setBuilderSelectedSource(normalized.builder_selected_source);
        }
        if (normalized.builder_selected_versions) {
          builderSelectedVersionsRef.current = normalized.builder_selected_versions;
          setBuilderSelectedVersions(normalized.builder_selected_versions);
        }
        if (normalized.builder_enabled_sources) {
          builderEnabledSourcesRef.current = normalized.builder_enabled_sources;
          setBuilderEnabledSources(normalized.builder_enabled_sources);
        }
        if (normalized.wiki_dock_default_layout) {
          setWikiDockDefaultLayout(normalized.wiki_dock_default_layout);
          wikiDockDefaultLayoutRef.current = normalized.wiki_dock_default_layout;
        }
        if (normalized.screen_states && Object.keys(normalized.screen_states).length) {
          setScreenStores(normalized.screen_states);
          screenStoresRef.current = normalized.screen_states;
        } else {
          const migrated = migrateLegacyScreenStores(
            normalized.wiki_tab_stores,
            normalized.wiki_dock_layouts,
          );
          if (Object.keys(migrated).length) {
            setScreenStores(migrated);
            screenStoresRef.current = migrated;
          }
        }
        writeLocalUiPreferences(normalized);
      })
      .catch(() => {
        // Keep localStorage or in-code defaults if the preferences file cannot be read.
      })
      .finally(() => {
        if (!cancelled) {
          setUiPreferencesReady(true);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!selectedGraphPath) return;
    window.localStorage.setItem(SELECTED_GRAPH_STORAGE_KEY, selectedGraphPath);
  }, [selectedGraphPath]);

  useEffect(() => {
    setLoadingSignals(true);
    fetchSignals()
      .then((response) => {
        setSignals(response.signals);
        setSelectedSignalId((current) => {
          if (current && response.signals.some((item) => item.signal_id === current)) {
            return current;
          }
          return "";
        });
      })
      .catch((error: unknown) => {
        setErrorMessage(`Failed to load signal list: ${formatApiError(error)}`);
      })
      .finally(() => {
        setLoadingSignals(false);
      });
    fetchPatients()
      .then((response) => {
        setPatients(response.patients);
      })
      .catch((error: unknown) => {
        setErrorMessage(`Failed to load patients: ${formatApiError(error)}`);
      });
  }, []);

  useEffect(() => {
    fetchDelineationStrategies()
      .then((response) => {
        setDelineationStrategies(response.strategies);
        const preferred =
          response.default_strategy ||
          response.strategies[0] ||
          "";
        setSelectedDelineationStrategy((current) => {
          if (current && response.strategies.includes(current)) {
            return current;
          }
          return preferred;
        });
        setCompareDelineationStrategy((current) => {
          const primary = (
            (selectedDelineationStrategy && response.strategies.includes(selectedDelineationStrategy))
              ? selectedDelineationStrategy
              : preferred
          );
          if (current && response.strategies.includes(current) && current !== primary) {
            return current;
          }
          return "";
        });
      })
      .catch((error: unknown) => {
        setErrorMessage(`Failed to load delineation strategies: ${formatApiError(error)}`);
      });
  }, []);

  useEffect(() => {
    if (!selectedSignalId) return;

    const signalChanged = prevSignalIdRef.current !== selectedSignalId;
    prevSignalIdRef.current = selectedSignalId;

    fetchSignal(selectedSignalId, {
      graphPath: selectedGraphPath || undefined,
      delineationStrategy: selectedDelineationStrategy || undefined,
    })
      .then((payload) => {
        setRawSignalPayload(payload);
        setCachedRanges(payload.cached_ranges ?? []);
        if (!signalChanged) {
          return;
        }
        const nSamples = recordingSampleCount(payload);
        const followTail = Boolean(liveSessionIdFromSignal(payload.signal_id)) && followLiveRef.current;
        const next = followTail
          ? clampAnalysisWindow(nSamples, nSamples, nSamples, payload.sampling_rate)
          : clampAnalysisWindow(0, null, nSamples, payload.sampling_rate);
        setWindowStartSample(next.startSample);
        setWindowEndSample(next.endSample);
        setSignalPayload(sliceSignalForWindow(payload, next.startSample, next.endSample));
      })
      .catch((error: unknown) => {
        setErrorMessage(`Failed to load signal: ${formatApiError(error)}`);
      });
  }, [selectedGraphPath, selectedDelineationStrategy, selectedSignalId]);

  useEffect(() => {
    setFollowLive(true);
    appliedLiveSeqRef.current = 0;
  }, [liveSessionId]);

  useEffect(() => {
    const liveEvent = liveSession.lastEvent;
    if (!liveSessionId || !liveEvent) {
      return;
    }
    if (liveEvent.signal_id !== selectedSignalId) {
      return;
    }
    const seq = Number(liveEvent.seq ?? 0);
    if (seq <= appliedLiveSeqRef.current) {
      return;
    }
    appliedLiveSeqRef.current = seq;
    const currentId = selectedSignalId;
    const keepRanking = () => {
      if (!followLiveRef.current) {
        return;
      }
      setDiagnosisRanking((current) => {
        const next = nextLiveRanking(current, liveEvent);
        if (
          next.length > 0
          && next.every((item) => typeof item.name === "string" && typeof item.active === "boolean")
        ) {
          return next as unknown as DiagnosisRankingEntry[];
        }
        if (liveEvent.kind === "result" && next.length === 0) {
          return [];
        }
        return current;
      });
    };
    if (liveEvent.kind === "delta") {
      const placed = applyLiveSampleDelta(rawSignalRef.current, liveEvent);
      if (placed && placed.signal_id === currentId) {
        setRawSignalPayload(placed);
        if (followLiveRef.current) {
          const nSamples = recordingSampleCount(placed);
          const next = clampAnalysisWindow(nSamples, nSamples, nSamples, placed.sampling_rate);
          setWindowStartSample(next.startSample);
          setWindowEndSample(next.endSample);
          setSignalPayload(sliceSignalForWindow(placed, next.startSample, next.endSample));
        }
      }
      keepRanking();
      return;
    }
    if (!liveEventRefetchesSignal(liveEvent)) {
      keepRanking();
      return;
    }
    fetchSignal(currentId, {
      graphPath: selectedGraphPath || undefined,
      delineationStrategy: selectedDelineationStrategy || undefined,
    })
      .then((payload) => {
        if (selectedSignalIdRef.current !== currentId) {
          return;
        }
        const merged = applyLiveBase(rawSignalRef.current, payload, liveEvent.n_flushed);
        const resolvedTimeline = merged.diagnosis_timeline
          ?? applyTimelineDelta(rawSignalRef.current?.diagnosis_timeline, liveEvent.timeline_delta ?? null);
        const labels = merged.labels
          ? {
              ...merged.labels,
              events: mergeEventMarkers(merged.labels.events ?? [], liveEvent.event_markers ?? []),
            }
          : merged.labels;
        const nextPayload = {
          ...merged,
          diagnosis_timeline: resolvedTimeline ?? undefined,
          labels,
        };
        setRawSignalPayload(nextPayload);
        setCachedRanges(nextPayload.cached_ranges ?? []);
        setSignalPayload((current) => {
          if (!current || current.signal_id !== currentId || !resolvedTimeline) {
            return current;
          }
          return { ...current, diagnosis_timeline: resolvedTimeline };
        });
        if (followLiveRef.current) {
          const nSamples = recordingSampleCount(nextPayload);
          const next = clampAnalysisWindow(nSamples, nSamples, nSamples, nextPayload.sampling_rate);
          setWindowStartSample(next.startSample);
          setWindowEndSample(next.endSample);
          keepRanking();
        }
      })
      .catch((error: unknown) => {
        setErrorMessage(`Failed to load live signal: ${formatApiError(error)}`);
      });
  }, [
    liveSession.lastEvent,
    liveSessionId,
    selectedDelineationStrategy,
    selectedGraphPath,
    selectedSignalId,
  ]);

  useEffect(() => {
    setRuleViews([]);
    setSelectedRuleName("");
    setSelectedDiagnosisName("");
    setGraphScopeDiagnosisName("");
    setVisibleLeads([]);
    setHoverTraceOverlays([]);
    setHoverIndexGuideOverlays([]);
    setStickyGuides([]);
    setHoveredGraphNodeIds(EMPTY_HOVER_NODE_IDS);
    setPinnedCardSelection(null);
    setPinnedTraceOverlays([]);
    setRulesPayload(null);
    setFocusRequest(null);
    setGraphNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
    setSelectedEntity(null);
    setSourceMap({});
    setSignalPayload(null);
    setRawSignalPayload(null);
    setCachedRanges([]);
    evaluatedSignalIdRef.current = "";
    setCompareDelineation(null);
  }, [selectedGraphPath, selectedSignalId, selectedDelineationStrategy]);

  useEffect(() => {
    setCompareDelineation(null);
    setCompareDelineationStrategy("");
  }, [selectedSignalId]);

  useEffect(() => {
    if (!delineationStrategies.length) {
      return;
    }
    setCompareDelineationStrategy((current) => {
      if (
        current
        && delineationStrategies.includes(current)
        && current !== selectedDelineationStrategy
      ) {
        return current;
      }
      return "";
    });
  }, [delineationStrategies, selectedDelineationStrategy]);

  useEffect(() => {
    if (!canCompareStrategies(selectedDelineationStrategy, compareDelineationStrategy)) {
      setCompareDelineation(null);
    }
  }, [compareDelineationStrategy, selectedDelineationStrategy]);

  useEffect(() => {
    if (!delineationComparing || !selectedSignalId) {
      return;
    }
    if (!canCompareStrategies(selectedDelineationStrategy, compareDelineationStrategy)) {
      return;
    }

    const runId = compareRunRef.current + 1;
    compareRunRef.current = runId;
    setDelineationCompareLoading(true);
    delineateSignal({
      signalId: selectedSignalId,
      delineationStrategy: compareDelineationStrategy,
      windowStartSample: windowStartSample,
      windowEndSample: windowEndSample,
    })
      .then((payload) => {
        if (compareRunRef.current !== runId) {
          return;
        }
        setCompareDelineation(payload);
      })
      .catch((error: unknown) => {
        if (compareRunRef.current !== runId) {
          return;
        }
        setCompareDelineation(null);
        setErrorMessage(`Failed to load comparison delineation: ${formatApiError(error)}`);
      })
      .finally(() => {
        if (compareRunRef.current === runId) {
          setDelineationCompareLoading(false);
        }
      });
  }, [
    compareDelineationStrategy,
    delineationComparing,
    selectedDelineationStrategy,
    selectedSignalId,
    windowEndSample,
    windowStartSample,
  ]);

  useEffect(() => {
    setGraphSelectionFitToken((current) => current + 1);
  }, [selectedGraphPath, selectedDiagnosisName, selectedRuleName, pinnedCardSelection]);

  const selectedRule = useMemo(
    () => ruleViews.find((item) => item.rule_name === selectedRuleName) || null,
    [ruleViews, selectedRuleName],
  );

  const diagnosisGroups = useMemo(
    () => buildOrderedDiagnosisGroups(ruleViews, diagnosisRanking),
    [diagnosisRanking, ruleViews],
  );
  const ruleViewsRef = useRef(ruleViews);
  ruleViewsRef.current = ruleViews;
  const diagnosisGroupsRef = useRef(diagnosisGroups);
  diagnosisGroupsRef.current = diagnosisGroups;
  const selectedDiagnosisNameRef = useRef(selectedDiagnosisName);
  selectedDiagnosisNameRef.current = selectedDiagnosisName;
  const previousDiagnosisNameRef = useRef(selectedDiagnosisName);
  const graphRef = useRef(graph);
  graphRef.current = graph;

  const waitingForFirstEvaluation = (
    (loadingSignals || Boolean(selectedSignalId))
    && rulesPayload === null
    && !errorMessage
  );

  const effectiveDiagnosisName = useMemo(() => {
    if (
      graphScopeDiagnosisName
      && diagnosisGroups.some((group) => group.diagnosisName === graphScopeDiagnosisName)
    ) {
      return graphScopeDiagnosisName;
    }
    return diagnosisGroups[0]?.diagnosisName ?? "";
  }, [diagnosisGroups, graphScopeDiagnosisName]);

  const scopedGraph = useMemo(() => {
    if (!graph) {
      return null;
    }
    if (waitingForFirstEvaluation) {
      return emptyDisplayGraph(graph);
    }
    if (!effectiveDiagnosisName) {
      return graph;
    }
    return filterGraphToChildren(graph, effectiveDiagnosisName);
  }, [effectiveDiagnosisName, graph, waitingForFirstEvaluation]);

  const graphFoldRootId = useMemo(() => {
    const ids = resolveGraphNodeIds(graph, [effectiveDiagnosisName]);
    return ids[0] ?? null;
  }, [effectiveDiagnosisName, graph]);

  const formulaLeads = useMemo(() => {
    const group = diagnosisGroups.find((item) => item.diagnosisName === selectedDiagnosisName);
    return collectFormulaLeads(group?.rules ?? []);
  }, [diagnosisGroups, selectedDiagnosisName]);
  const formulaLeadsKey = formulaLeads.slice().sort().join(",");

  useEffect(() => {
    setVisibleLeads((current) => {
      if (formulaLeads.length === 0) {
        return current;
      }
      if (
        current.length === formulaLeads.length
        && current.every((lead, index) => lead === formulaLeads[index])
      ) {
        return current;
      }
      return formulaLeads;
    });
  }, [formulaLeads, formulaLeadsKey, selectedDiagnosisName]);

  useEffect(() => {
    if (diagnosisGroups.length === 0) {
      setSelectedDiagnosisName("");
      setGraphScopeDiagnosisName("");
      return;
    }
    const fallback = diagnosisGroups[0]?.diagnosisName ?? "";
    setSelectedDiagnosisName((current) => (
      current && diagnosisGroups.some((group) => group.diagnosisName === current)
        ? current
        : fallback
    ));
    setGraphScopeDiagnosisName((current) => (
      current && diagnosisGroups.some((group) => group.diagnosisName === current)
        ? current
        : fallback
    ));
  }, [diagnosisGroups]);

  useEffect(() => {
    if (pinnedCardSelection) {
      previousDiagnosisNameRef.current = selectedDiagnosisName;
      return;
    }
    const diagnosisChanged = previousDiagnosisNameRef.current !== selectedDiagnosisName;
    previousDiagnosisNameRef.current = selectedDiagnosisName;
    const node = findGraphNodeByName(graph, selectedDiagnosisName);
    setSelectedEntity((current) => {
      if (!diagnosisChanged) {
        return current;
      }
      if (!node) {
        return null;
      }
      if (current?.kind === "node" && current.node.id === node.id) {
        return current;
      }
      return { kind: "node", node };
    });
  }, [graph, pinnedCardSelection, selectedDiagnosisName]);
  const hoverOverlayTimerRef = useRef<number | null>(null);

  const scheduleHoverOverlays = useCallback((overlays: SignalLeadOverlay[]) => {
    if (hoverOverlayTimerRef.current !== null) {
      window.clearTimeout(hoverOverlayTimerRef.current);
    }
    hoverOverlayTimerRef.current = window.setTimeout(() => {
      setHoverTraceOverlays(overlays);
      hoverOverlayTimerRef.current = null;
    }, 50);
  }, []);

  const clearHoverOverlays = useCallback(() => {
    if (hoverOverlayTimerRef.current !== null) {
      window.clearTimeout(hoverOverlayTimerRef.current);
      hoverOverlayTimerRef.current = null;
    }
    setHoverTraceOverlays([]);
    setHoveredGraphNodeIds(EMPTY_HOVER_NODE_IDS);
  }, []);

  const highlightGraphNames = useCallback((names: string[]) => {
    setHoveredGraphNodeIds(new Set(resolveGraphNodeIds(graphRef.current, names)));
  }, []);

  useEffect(() => () => {
    if (hoverOverlayTimerRef.current !== null) {
      window.clearTimeout(hoverOverlayTimerRef.current);
    }
  }, []);

  const displaySignal = useMemo(() => {
    const evaluatedMatchesWindow = Boolean(
      signalPayload?.window
      && signalPayload.window.start_sample === windowStartSample
      && signalPayload.window.end_sample === windowEndSample,
    );
    if (evaluatedMatchesWindow && signalPayload) {
      return signalPayload;
    }
    if (rawSignalPayload) {
      return sliceSignalForWindow(rawSignalPayload, windowStartSample, windowEndSample);
    }
    return signalPayload;
  }, [rawSignalPayload, signalPayload, windowEndSample, windowStartSample]);

  const plotsLoading = waitingForFirstEvaluation;
  const isWindowRecalc = isEvaluating && recalcWhileDisplayedRef.current;

  const analysisOverview = useMemo(() => {
    if (!rawSignalPayload) {
      return [];
    }
    const lead = rawSignalPayload.lead_order.includes("II")
      ? "II"
      : rawSignalPayload.lead_order[0];
    return rawSignalPayload.data[lead] ?? [];
  }, [rawSignalPayload]);

  const graphSelection = useMemo(
    () => buildSignalGraphSelection(
      scopedGraph,
      selectedRule,
      pinnedCardSelection?.kind === "trace" ? pinnedCardSelection.node : null,
    ),
    [scopedGraph, pinnedCardSelection, selectedRule],
  );

  const diagnosisFitRequest = useMemo<GraphFitRequest>(() => {
    const ids = scopedGraph?.nodes.map((node) => node.id) ?? [];
    if (ids.length === 0) {
      return EMPTY_FIT_REQUEST;
    }
    return {
      ids,
      token: graphSelectionFitToken,
    };
  }, [graphSelectionFitToken, scopedGraph]);

  const externalFitRequest = useMemo<GraphFitRequest>(() => {
    if (graphNodeFocusRequest.token > 0) {
      return EMPTY_FIT_REQUEST;
    }
    if (graphSelection.focusNodeIds.length > 0) {
      return {
        ids: graphSelection.focusNodeIds,
        token: graphSelectionFitToken,
      };
    }
    return diagnosisFitRequest;
  }, [
    diagnosisFitRequest,
    graphNodeFocusRequest.token,
    graphSelection.focusNodeIds,
    graphSelectionFitToken,
  ]);

  async function refreshSignalCatalog(): Promise<void> {
    const [updated, patientList] = await Promise.all([fetchSignals(), fetchPatients()]);
    setSignals(updated.signals);
    setPatients(patientList.patients);
  }

  async function onStartLiveReplay(start: LiveReplayStart) {
    // The new recording is offered in the signal list. It does not replace the open session.
    try {
      const state = await startLiveReplay({
        record: start.record,
        speed: start.speed,
        chunk_seconds: start.chunkSeconds,
        window_seconds: start.windowSeconds,
        reasoning_interval_seconds: start.reasoningIntervalSeconds,
        token_cap: start.tokenCap,
        plot_mode: start.plotMode,
        graph_path: selectedGraphPath || null,
        delineation_strategy: selectedDelineationStrategy || null,
        patient_id: diagnosePatientId,
      });
      setLiveOfferId(state.signal_id);
      await refreshSignalCatalog();
    } catch (error: unknown) {
      setErrorMessage(`Failed to start live replay: ${formatApiError(error)}`);
    }
  }

  async function onUploadSignal(patientId: string, files: File[], contextFile?: File) {
    if (files.length === 0) return;

    const reports = await validateUploadAttempt(files);
    const nextReports: UploadValidationReport[] = [];
    let lastUploadedId: string | null = null;
    let attachedContext = false;

    for (const report of reports) {
      if (!report.canUpload || !report.npyFile || !report.jsonFile) {
        nextReports.push(report);
        continue;
      }
      try {
        const context = !attachedContext ? contextFile : undefined;
        const uploaded = await uploadSignal(report.npyFile, report.jsonFile, patientId, context);
        if (context) {
          attachedContext = true;
        }
        lastUploadedId = uploaded.signal_id;
        nextReports.push({
          ...report,
          uploaded: true,
          title: "Upload complete",
          summary: `Uploaded ${report.npyName} + ${report.jsonName} to ${patientId}.`,
        });
      } catch (error: unknown) {
        nextReports.push({
          ...report,
          uploaded: false,
          title: "Upload failed",
          summary: "The files looked valid, but the server rejected the upload.",
          apiError: `Upload failed: ${formatApiError(error)}`,
        });
      }
    }

    if (lastUploadedId) {
      try {
        await refreshSignalCatalog();
        setContextSignalId(lastUploadedId);
      } catch (error: unknown) {
        setErrorMessage(`Failed to refresh signal list: ${formatApiError(error)}`);
      }
    }

    setUploadReports(nextReports);
  }

  function onRuleCacheCleared(signalId: string) {
    if (signalId === selectedSignalId && diagnoseGraphPath === selectedGraphPath) {
      setCachedRanges([]);
      setCacheEpoch((value) => value + 1);
    }
  }

  const applyEvaluationResult = useCallback((
    response: SignalEvaluationResponse,
    options?: { resetPins?: boolean },
  ) => {
    const analysisWindow = response.signal.window;
    if (analysisWindow) {
      const beatCount = response.heartbeat_count ?? 0;
      console.log(
        `[evaluate] delineated ${analysisWindow.start_seconds.toFixed(3)}–${analysisWindow.end_seconds.toFixed(3)} s; `
        + `ECG rules on ${beatCount} heartbeats`,
      );
    }
    setSignalPayload(response.signal);
    setCachedRanges(response.signal.cached_ranges ?? []);
    setDiagnosisRanking(response.diagnosis_ranking ?? []);
    setReasoningLog(response.reasoning_log ?? null);
    if (response.diagnosis_applied) {
      setDiagnosisApplied(response.diagnosis_applied);
    }
    setRulesPayload(response.rules);
    setRuleViews(response.rules.visualization);
    if (options?.resetPins !== false) {
      setHoverTraceOverlays([]);
      setHoverIndexGuideOverlays([]);
      setStickyGuides([]);
      setPinnedCardSelection(null);
      setPinnedTraceOverlays([]);
      setFocusRequest(null);
    }
    setSelectedRuleName((current) => {
      if (current && response.rules.visualization.some((item) => item.rule_name === current)) {
        return current;
      }
      return response.rules.visualization[0]?.rule_name ?? "";
    });
  }, []);

  const evaluationPatientValues = (
    diagnosisPatientValues
    && diagnosisPatientValues.signalId === selectedSignalId
    && diagnosisPatientValues.graphPath === selectedGraphPath
  ) ? diagnosisPatientValues.values : undefined;
  const evaluationPatientValuesKey = evaluationPatientValues ? JSON.stringify(evaluationPatientValues) : "";

  useEffect(() => {
    if (!selectedGraphPath || !selectedSignalId || !graphLoaded) {
      return;
    }

    const acceptSession = acceptSessionRef.current;
    acceptSessionRef.current = false;
    if (kbStale && !acceptSession) {
      return;
    }
    const runId = evaluationRunRef.current + 1;
    evaluationRunRef.current = runId;

    recalcWhileDisplayedRef.current = (
      Boolean(selectedSignalId)
      && evaluatedSignalIdRef.current === selectedSignalId
    );
    setRulesCached(false);
    setIsEvaluating(true);
    setErrorMessage(null);

    evaluateSignal({
      graphPath: selectedGraphPath,
      signalId: selectedSignalId,
      delineationStrategy: selectedDelineationStrategy || undefined,
      windowStartSample: windowStartSample,
      windowEndSample: windowEndSample,
      reasoningAgent,
      patientValues: evaluationPatientValues,
      acceptSession,
    })
      .then((response) => {
        if (evaluationRunRef.current !== runId) {
          return;
        }
        if (evaluationKbStale(response)) {
          setKbStale(true);
          setRulesCached(false);
          setRuleViews([]);
          setRulesPayload(null);
          setDiagnosisRanking([]);
          return;
        }
        setKbStale(false);
        evaluatedSignalIdRef.current = selectedSignalId;
        applyEvaluationResult(response, { resetPins: true });
        setRulesCached(Boolean(response.rules_cached) && response.rules.visualization.length > 0);
        if (acceptSession && selectedGraphPath) {
          void fetchGraphStamp(selectedGraphPath).then((stamp) => {
            setAcceptedStamp({
              kbHash: stamp.kb_hash,
              scriptsHash: stamp.scripts_hash ?? "",
            });
          }).catch(() => undefined);
        }
      })
      .catch((error: unknown) => {
        if (evaluationRunRef.current !== runId) {
          return;
        }
        setErrorMessage(`Evaluation failed: ${formatApiError(error)}`);
      })
      .finally(() => {
        if (evaluationRunRef.current !== runId) {
          return;
        }
        window.requestAnimationFrame(() => {
          window.requestAnimationFrame(() => {
            if (evaluationRunRef.current === runId) {
              setIsEvaluating(false);
            }
          });
        });
      });
  }, [
    applyEvaluationResult,
    graphLoaded,
    selectedGraphPath,
    selectedSignalId,
    selectedDelineationStrategy,
    windowStartSample,
    windowEndSample,
    cacheEpoch,
    reasoningAgent,
    evaluationPatientValues,
    evaluationPatientValuesKey,
    kbStale,
  ]);

  useEffect(() => {
    if (!sessionAccepted || !selectedGraphPath || !acceptedStamp) {
      return;
    }
    let cancelled = false;
    const check = () => {
      void fetchGraphStamp(selectedGraphPath)
        .then((stamp) => {
          if (cancelled) {
            return;
          }
          const changed = stamp.kb_hash !== acceptedStamp.kbHash
            || stamp.scripts_hash !== acceptedStamp.scriptsHash;
          if (!changed) {
            return;
          }
          setKbStale(true);
          setRulesCached(false);
          setRuleViews([]);
          setRulesPayload(null);
          setDiagnosisRanking([]);
        })
        .catch(() => undefined);
    };
    check();
    const timer = window.setInterval(check, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [acceptedStamp, selectedGraphPath, sessionAccepted]);

  const onTraceNodeHover = useCallback((selection: PinnedTraceSelection) => {
    scheduleHoverOverlays(collectTraceOverlays(selection.node));
    highlightGraphNames([selection.node.node_name]);
  }, [highlightGraphNames, scheduleHoverOverlays]);

  const onTraceNodeHoverEnd = useCallback(() => {
    clearHoverOverlays();
  }, [clearHoverOverlays]);

  const onRuleHover = useCallback((ruleName: string) => {
    const rule = ruleViewsRef.current.find((item) => item.rule_name === ruleName) ?? null;
    scheduleHoverOverlays(collectRuleTraceOverlays(rule));
    highlightGraphNames([ruleName]);
  }, [highlightGraphNames, scheduleHoverOverlays]);

  const onDiagnosisHover = useCallback((diagnosisName: string) => {
    const group = diagnosisGroupsRef.current.find((item) => item.diagnosisName === diagnosisName);
    scheduleHoverOverlays(collectDiagnosisTraceOverlays(group?.rules ?? []));
    highlightGraphNames([diagnosisName]);
  }, [highlightGraphNames, scheduleHoverOverlays]);

  const requestScrollLead = useCallback((lead: string | null | undefined) => {
    if (!isConcreteLead(lead)) {
      return;
    }
    setScrollLeadRequest({ lead, token: Date.now() });
  }, []);

  const heartbeatIntervals = useMemo(() => {
    const leadName = displaySignal?.lead_order[0];
    const sampleCount = leadName
      ? (displaySignal?.data[leadName]?.length ?? 0)
      : recordingSampleCount(displaySignal);
    return heartbeatIntervalsFromBoundaries(displaySignal?.heartbeat_boundaries, sampleCount);
  }, [displaySignal]);

  const overlaysForHeartRate = useCallback((node: SignalTraceNode) => {
    return collectHeartRateGuideOverlays(node, {
      samplingRate: displaySignal?.sampling_rate ?? 0,
      rPeaks: collectRPeakSamples(displaySignal?.delineation, node.lead),
    });
  }, [displaySignal]);

  const onTraceIndexesHover = useCallback((
    node: SignalTraceNode,
    kind: TraceGuideKind = "areas",
    usedBeatIds?: number[],
    verdict?: BeatVerdict | null,
  ) => {
    if (kind === "areas" && isScalarHeartRateNode(node)) {
      setHoverIndexGuideOverlays(overlaysForHeartRate(node));
      return;
    }
    setHoverIndexGuideOverlays(collectHeartbeatGuideOverlays(
      node,
      heartbeatIntervals,
      kind,
      usedBeatIds ? new Set(usedBeatIds) : null,
      verdict,
    ));
  }, [heartbeatIntervals, overlaysForHeartRate]);

  const onTraceIndexesHoverEnd = useCallback(() => {
    setHoverIndexGuideOverlays([]);
  }, []);

  const onToggleTraceGuide = useCallback((
    guide: StickyTraceGuide,
    releaseAreas?: readonly StickyTraceGuide[],
  ) => {
    setStickyGuides((current) => toggleStickyTraceGuide(current, guide, releaseAreas));
  }, []);

  const consumeStickyEscape = useCallback(() => {
    if (stickyGuidesRef.current.length === 0) {
      return false;
    }
    setStickyGuides([]);
    return true;
  }, []);

  const stickyIndexGuideOverlays = useMemo(
    () => collectStickyGuideOverlays(stickyGuides, heartbeatIntervals, overlaysForHeartRate),
    [heartbeatIntervals, overlaysForHeartRate, stickyGuides],
  );
  const indexGuideOverlays = useMemo(
    () => [...stickyIndexGuideOverlays, ...hoverIndexGuideOverlays],
    [hoverIndexGuideOverlays, stickyIndexGuideOverlays],
  );

  function diagnosisNameForRule(ruleName: string, preferredDiagnosisName?: string): string {
    const preferred = preferredDiagnosisName?.trim()
      ?? selectedDiagnosisNameRef.current
      ?? selectedDiagnosisName;
    const groups = diagnosisGroupsRef.current;
    const preferredGroup = groups.find((item) => (
      item.diagnosisName === preferred
      && item.rules.some((rule) => rule.rule_name === ruleName)
    ));
    if (preferredGroup) {
      return preferredGroup.diagnosisName;
    }
    const group = groups.find((item) => (
      item.rules.some((rule) => rule.rule_name === ruleName)
    ));
    return group?.diagnosisName ?? preferred;
  }

  const onTraceNodePin = useCallback((selection: PinnedTraceSelection) => {
    const overlays = isScalarHeartRateNode(selection.node)
      ? [...collectTraceOverlays(selection.node), ...overlaysForHeartRate(selection.node)]
      : collectTraceOverlays(selection.node);
    const diagnosisName = selection.diagnosisName || diagnosisNameForRule(selection.ruleName);
    setSelectedDiagnosisName(diagnosisName);
    setSelectedRuleName(selection.ruleName);
    setPinnedCardSelection({ ...selection, kind: "trace", diagnosisName });
    setPinnedTraceOverlays(overlays);

    const node = findGraphNodeByName(graphRef.current, selection.node.node_name);
    if (node) {
      setSelectedEntity({ kind: "node", node });
    }

    if (navModeRef.current !== "clinician") {
      const nodeIds = resolveGraphNodeIds(graphRef.current, [selection.node.node_name]);
      const nodeId = nodeIds[0] ?? null;
      if (nodeId) {
        setGraphNodeFocusRequest((current) => nextNodeFocusRequest(current, nodeId));
      }
      const lead = resolveTracePresentation(selection.node).lead;
      if (isConcreteLead(lead)) {
        requestScrollLead(lead);
      }
    }
  }, [overlaysForHeartRate, requestScrollLead]);

  const onClearPinnedTrace = useCallback(() => {
    setPinnedCardSelection(null);
    setPinnedTraceOverlays([]);
    setFocusRequest(null);
    setGraphNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
    const node = findGraphNodeByName(graphRef.current, selectedDiagnosisName);
    setSelectedEntity(node ? { kind: "node", node } : null);
  }, [selectedDiagnosisName]);

  const onChildrenSearch = useCallback((nodeName: string) => {
    const name = nodeName.trim();
    if (!name) {
      return;
    }
    setExternalSearchRequest({ query: `children:${name}`, token: Date.now() });
  }, []);

  const onRuleNameClick = useCallback((ruleName: string, diagnosisName?: string) => {
    const rule = ruleViewsRef.current.find((item) => item.rule_name === ruleName) ?? null;
    const resolvedDiagnosis = diagnosisName || diagnosisNameForRule(ruleName);
    setSelectedDiagnosisName(resolvedDiagnosis);
    setSelectedRuleName(ruleName);
    setPinnedCardSelection({ kind: "rule", ruleName, diagnosisName: resolvedDiagnosis });
    setPinnedTraceOverlays(collectRuleTraceOverlays(rule));

    const node = findGraphNodeByName(graphRef.current, ruleName);
    if (node) {
      setSelectedEntity({ kind: "node", node });
    }

    if (navModeRef.current !== "clinician") {
      const ruleLeads = collectFormulaLeads(rule ? [rule] : []);
      if (ruleLeads.length === 1 && isConcreteLead(ruleLeads[0])) {
        requestScrollLead(ruleLeads[0]);
      }

      const nodeIds = resolveGraphNodeIds(graphRef.current, [ruleName]);
      const nodeId = nodeIds[0] ?? null;
      if (nodeId) {
        setGraphNodeFocusRequest((current) => nextNodeFocusRequest(current, nodeId));
      }
    }
  }, [requestScrollLead, selectedDiagnosisName]);



  const onDiagnosisNameClick = useCallback((diagnosisName: string) => {
    const group = diagnosisGroupsRef.current.find((item) => item.diagnosisName === diagnosisName);
    setSelectedDiagnosisName(diagnosisName);
    setSelectedRuleName(group?.rules[0]?.rule_name ?? "");
    setPinnedCardSelection({ kind: "diagnosis", diagnosisName });
    setPinnedTraceOverlays(collectDiagnosisTraceOverlays(group?.rules ?? []));

    const node = findGraphNodeByName(graphRef.current, diagnosisName);
    setSelectedEntity(node ? { kind: "node", node } : null);

    if (navModeRef.current !== "clinician") {
      const nodeIds = resolveGraphNodeIds(graphRef.current, [diagnosisName]);
      const nodeId = nodeIds[0] ?? null;
      if (nodeId) {
        setGraphNodeFocusRequest((current) => nextNodeFocusRequest(current, nodeId));
      }
    }
  }, []);

  const onSideNodeClick = useCallback((nodeName: string, diagnosisName: string) => {
    setSelectedDiagnosisName(diagnosisName);
    setPinnedCardSelection({ kind: "side", nodeId: nodeName, diagnosisName });
    setPinnedTraceOverlays([]);
    const node = findGraphNodeByName(graphRef.current, nodeName);
    if (node) {
      setSelectedEntity({ kind: "node", node });
    }
    if (navModeRef.current !== "clinician") {
      const nodeIds = resolveGraphNodeIds(graphRef.current, [nodeName]);
      const nodeId = nodeIds[0] ?? null;
      if (nodeId) {
        setGraphNodeFocusRequest((current) => nextNodeFocusRequest(current, nodeId));
      }
    }
  }, []);

  const onGraphNodeClick = useCallback((nodeId: string) => {
    const node = graphRef.current?.nodes.find((item) => item.id === nodeId);
    if (!node) {
      return;
    }
    setSelectedEntity({ kind: "node", node });
  }, []);

  const onGraphEdgeClick = useCallback((edgeId: string) => {
    const edge = graphRef.current?.edges.find((item) => item.id === edgeId);
    if (edge) {
      setSelectedEntity({ kind: "edge", edge });
    }
  }, []);

  const onGraphCanvasClick = useCallback(() => {
    setSelectedEntity(null);
  }, []);

  const onGraphDismissSelection = useCallback(() => {
    setPinnedCardSelection(null);
    setPinnedTraceOverlays([]);
    setFocusRequest(null);
    setGraphNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
    setHoveredGraphNodeIds(EMPTY_HOVER_NODE_IDS);
    setSelectedEntity(null);
  }, []);

  const onHideLead = useCallback((lead: string) => {
    setVisibleLeads((current) => current.filter((item) => item.toUpperCase() !== lead.toUpperCase()));
  }, []);

  const onShowLead = useCallback((lead: string) => {
    setVisibleLeads((current) => (
      current.some((item) => item.toUpperCase() === lead.toUpperCase())
        ? current
        : [...current, lead]
    ));
  }, []);

  const onShowAllLeads = useCallback(() => {
    const leads = rawSignalPayload?.lead_order ?? signalPayload?.lead_order ?? [];
    setVisibleLeads([...leads]);
  }, [rawSignalPayload, signalPayload]);

  const selectedNodeId = selectedEntity?.kind === "node" ? selectedEntity.node.id : null;
  const selectedEdgeId = selectedEntity?.kind === "edge" ? selectedEntity.edge.id : null;

  const sourceUsageIds = useMemo(() => {
    const ids = new Set<string>();
    for (const node of graph?.nodes ?? []) {
      for (const sourceId of node.sources ?? []) {
        ids.add(String(sourceId));
      }
    }
    return ids;
  }, [graph]);

  useEffect(() => {
    function handleResize() {
      setViewportWidth(window.innerWidth);
    }
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  useEffect(() => {
    const ids = new Set(sourceUsageIds);
    if (selectedEntity?.kind === "node") {
      for (const sourceId of selectedEntity.node.sources) {
        ids.add(String(sourceId));
      }
      for (const event of graph?.node_history ?? []) {
        if (event.node === selectedEntity.node.id || event.node === selectedEntity.node.label) {
          for (const sourceId of event.sources) {
            ids.add(String(sourceId));
          }
        }
      }
    } else if (selectedEntity?.kind === "edge") {
      for (const sourceId of selectedEntity.edge.sources) {
        ids.add(String(sourceId));
      }
    }
    const missing = Array.from(ids).filter((id) => !sourceMap[id]);
    if (!missing.length) {
      return;
    }
    fetchSources(missing)
      .then((payload) => {
        setSourceMap((previous) => ({ ...previous, ...payload.sources }));
      })
      .catch(() => {
        // Soft-fail; source cards just remain empty.
      });
  }, [graph?.node_history, selectedEntity, sourceMap, sourceUsageIds]);

  const bookGraphPathRef = useRef<string | null>(null);

  const ensureBookLoaded = useCallback(async () => {
    const graphKey = selectedGraphPath || "";
    if (bookData && bookGraphPathRef.current === graphKey) {
      return bookData;
    }
    setBookLoading(true);
    setBookError(null);
    try {
      const payload = await fetchBook(selectedGraphPath || undefined);
      bookGraphPathRef.current = graphKey;
      setBookData(payload);
      return payload;
    } catch {
      setBookError(BOOK_LOAD_ERROR_MESSAGE);
      return null;
    } finally {
      setBookLoading(false);
    }
  }, [bookData, selectedGraphPath]);

  const onOpenSourceViewer = useCallback(async (sourceId: string) => {
    const source = sourceMap[sourceId];
    const metadataIndex = Number(source?.metadata?.index);
    const numericSourceId = Number(sourceId);
    const fallbackIndex = Number.isFinite(metadataIndex)
      ? metadataIndex
      : Number.isFinite(numericSourceId)
        ? numericSourceId
        : null;

    const clinicianWiki = navModeRef.current === "clinician" && !homeOpen;
    if (clinicianWiki) {
      wikiWorkspaceRef.current?.openTab(wikiPanelRootTarget("sources"));
    } else {
      setSourceViewerMaximizeRequestToken((previous) => previous + 1);
      setSourceViewerOpen(true);
    }
    const payload = await ensureBookLoaded();
    const match = payload?.sections.find(
      (section) => section.metadata.source_id === sourceId,
    );
    const index = match?.metadata.index ?? fallbackIndex;
    setSourceViewerTargetArticleId(null);
    setSourceViewerTargetSourceId(match?.metadata.source_id || sourceId);
    setSourceViewerTargetSectionIndex(index);
    window.requestAnimationFrame(() => {
      setSourceViewerFocusRequestToken((previous) => previous + 1);
    });
  }, [ensureBookLoaded, homeOpen, sourceMap]);

  const onOpenSourceArticle = useCallback(async (articleId: string, sourceId: string) => {
    const clinicianWiki = navModeRef.current === "clinician" && !homeOpen;
    if (clinicianWiki) {
      wikiWorkspaceRef.current?.openTab(wikiPanelRootTarget("sources"));
    } else {
      setSourceViewerMaximizeRequestToken((previous) => previous + 1);
      setSourceViewerOpen(true);
    }
    const payload = await ensureBookLoaded();
    if (!payload) {
      return;
    }
    const source = sourceMap[sourceId];
    const location = findArticleLocation(payload, articleId, {
      sourceId,
      fileName: typeof source?.metadata?.file_name === "string" ? source.metadata.file_name : null,
      version: typeof source?.metadata?.version === "string" ? source.metadata.version : null,
    });
    if (!location) {
      await onOpenSourceViewer(sourceId);
      return;
    }
    setSourceViewerTargetSourceId(location.section_id);
    setSourceViewerTargetSectionIndex(location.index);
    setSourceViewerTargetArticleId(articleId);
    window.requestAnimationFrame(() => {
      setSourceViewerFocusRequestToken((previous) => previous + 1);
    });
  }, [ensureBookLoaded, homeOpen, onOpenSourceViewer, sourceMap]);

  useEffect(() => {
    if (!sourceViewerOpen) {
      return;
    }
    if (bookGraphPathRef.current === null) {
      return;
    }
    if (bookGraphPathRef.current === (selectedGraphPath || "")) {
      return;
    }
    void ensureBookLoaded();
  }, [sourceViewerOpen, ensureBookLoaded, selectedGraphPath]);

  const onSourceChip = useCallback((sourceId: string) => {
    setExternalSearchRequest({ query: `sources:${sourceId}`, token: Date.now() });
  }, []);

  const onGraphWriteClick = useCallback((name: string) => {
    const node = findGraphNodeByName(graphRef.current, name);
    if (!node) {
      return;
    }
    setGraphNodeFocusRequest((current) => nextNodeFocusRequest(current, node.id));
  }, []);

  const onGraphWriteDoubleClick = useCallback((name: string) => {
    const node = findGraphNodeByName(graphRef.current, name);
    if (!node) {
      return;
    }
    setGraphNodePinRequest((current) => nextNodeFocusRequest(current, node.id));
  }, []);

  const onGraphWriteMiddleClick = useCallback((name: string) => {
    onChildrenSearch(name);
  }, [onChildrenSearch]);

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.shiftKey && event.key.toLowerCase() === "f") {
        if (
          extractorOpen
          || builderOpen
          || diagnosisReasoningOpen
          || patientContextOpen
          || homeOpen
          || llmProviderOpen
          || diagnoseOpen
          || evaluationOpen
          || compareOpen
          || selectKbOpen
          || inspectorOpen
        ) {
          return;
        }
        event.preventDefault();
        if (navModeRef.current === "clinician" && !homeOpen) {
          return;
        }
        setSourceViewerOpen(true);
        void ensureBookLoaded();
        setSourceViewerMaximizeRequestToken((previous) => previous + 1);
        setSourceViewerSearchFocusRequestToken((previous) => previous + 1);
        return;
      }

      if ((event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === "f") {
        const focusedTabId = useClinicianWikiShellRef.current
          ? focusedWikiTabIdRef.current
          : (graphSearchEnabledRef.current ? WIKI_GRAPH_TAB_ID : null);
        handleTabFindShortcut(event, focusedTabId);
        return;
      }

      if (event.key !== "Escape") {
        return;
      }
      if (uploadReports) {
        event.preventDefault();
        setUploadReports(null);
        return;
      }
      if (patientContextOpen) {
        event.preventDefault();
        navigateFlagsRef.current({ patientContextOpen: false });
        return;
      }
      if (graphBrowserOpen) {
        event.preventDefault();
        navigateFlagsRef.current({ graphBrowserOpen: false });
        return;
      }
      if (motivationDiagnosis) {
        event.preventDefault();
        setMotivationDiagnosis(null);
        return;
      }
      if (sourceViewerOpen) {
        event.preventDefault();
        setSourceViewerOpen(false);
        return;
      }
      if (extractorOpen) {
        event.preventDefault();
        navigateFlagsRef.current({ extractorOpen: false });
        return;
      }
      if (diagnosisReasoningOpen) {
        event.preventDefault();
        navigateFlagsRef.current({ diagnosisReasoningOpen: false });
        return;
      }
      if (builderOpen) {
        event.preventDefault();
        navigateFlagsRef.current({ builderOpen: false });
        return;
      }
      if (inspectorOpen) {
        event.preventDefault();
        navigateFlagsRef.current({ inspectorOpen: false });
        return;
      }
      const graphPaneOpen = rightPaneRatio > 0 && !extractorOpen && !builderOpen;
      const target = event.target;
      if (!graphPaneOpen && target instanceof HTMLElement) {
        const tag = target.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
          return;
        }
      }
      if (stickyGuidesRef.current.length > 0) {
        event.preventDefault();
        setStickyGuides([]);
        return;
      }
      event.preventDefault();
      setPinnedCardSelection(null);
      setPinnedTraceOverlays([]);
      setFocusRequest(null);
      setGraphNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
      setHoveredGraphNodeIds(EMPTY_HOVER_NODE_IDS);
      setSelectedEntity(null);
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    sourceViewerOpen,
    builderOpen,
    inspectorOpen,
    ensureBookLoaded,
    extractorOpen,
    diagnosisReasoningOpen,
    graphBrowserOpen,
    motivationDiagnosis,
    patientContextOpen,
    homeOpen,
    llmProviderOpen,
    diagnoseOpen,
    evaluationOpen,
    compareOpen,
    selectKbOpen,
    uploadReports,
    rightPaneRatio,
  ]);

  const sourceViewerMaximizedLeftInset = maximizedInsetBesidePane(leftPaneRatio, viewportWidth);
  const sourceViewerMaximizedRightInset = maximizedInsetBesidePane(rightPaneRatio, viewportWidth);

  const refreshOverlayEvaluation = useCallback(async () => {
    if (!selectedGraphPath || !selectedSignalId || !graphLoaded) {
      return;
    }
    const runId = evaluationRunRef.current;
    try {
      const response = await evaluateSignal({
        graphPath: selectedGraphPath,
        signalId: selectedSignalId,
        delineationStrategy: selectedDelineationStrategy || undefined,
        windowStartSample,
        windowEndSample,
        patientValues: evaluationPatientValues,
      });
      if (evaluationRunRef.current !== runId) {
        return;
      }
      if (evaluationKbStale(response)) {
        setKbStale(true);
        setRulesCached(false);
        setRuleViews([]);
        setRulesPayload(null);
        setDiagnosisRanking([]);
        return;
      }
      applyEvaluationResult(response, { resetPins: false });
      setRulesCached(Boolean(response.rules_cached) && response.rules.visualization.length > 0);
    } catch (error: unknown) {
      if (evaluationRunRef.current !== runId) {
        return;
      }
      setErrorMessage(`Evaluation failed: ${formatApiError(error)}`);
    }
  }, [
    applyEvaluationResult,
    evaluationPatientValues,
    graphLoaded,
    selectedDelineationStrategy,
    selectedGraphPath,
    selectedSignalId,
    windowEndSample,
    windowStartSample,
  ]);

  const onDiagnosisReasoningFinished = useCallback((ranking?: DiagnosisRankingEntry[]) => {
    if (ranking?.length) {
      setDiagnosisRanking(ranking);
    }
    setDiagnosisApplied("reasoning");
    void refreshOverlayEvaluation();
  }, [refreshOverlayEvaluation]);

  const [reportRefresh, setReportRefresh] = useState(0);
  const patientDrafts = usePatientDraftStore(
    activeCaseSession ? caseSessionId : null,
    useCallback(() => {
      setReportRefresh((value) => value + 1);
      void refreshOverlayEvaluation();
    }, [refreshOverlayEvaluation]),
    activeCaseSession?.reasoningRunId ?? null,
  );
  // The server's own answer wins: after a deleted run it says "no run" although the snapshot still has the id.
  const caseReportSource = reportSource(
    patientDrafts?.state ? patientDrafts.state.run_id : activeCaseSession?.reasoningRunId,
  );
  const overlayView = overlayState(reasoningLog);
  useEffect(() => {
    // After an update the math moved past the report: the old overlay goes off (STA-427 C5).
    if (reasoningLog?.current === false) {
      setDiagnosisApplied("math");
    }
  }, [reasoningLog?.current]);

  const onToggleDiagnosisApplied = useCallback(async () => {
    if (!selectedGraphPath || !selectedSignalId) {
      return;
    }
    const next = diagnosisApplied === "reasoning" ? "math" : "reasoning";
    try {
      await setReasoningApplied({
        graphPath: selectedGraphPath,
        signalId: selectedSignalId,
        applied: next,
        delineationStrategy: selectedDelineationStrategy || undefined,
      });
      await refreshOverlayEvaluation();
    } catch (error: unknown) {
      setErrorMessage(`Failed to switch ranking: ${formatApiError(error)}`);
    }
  }, [
    diagnosisApplied,
    refreshOverlayEvaluation,
    selectedDelineationStrategy,
    selectedGraphPath,
    selectedSignalId,
  ]);

  const onReportLink = useCallback((link: ReportLink) => {
    if (navModeRef.current === "clinician") {
      applyClinicianReportLinkRef.current(link);
      return;
    }
    const scheme = link.scheme;
    const ident = link.id;
    const query = link.query || {};
    const centerOpen = leftPaneRatioRef.current + rightPaneRatioRef.current < 0.999;

    const revealCenterSplit = (target: "details" | "signals") => {
      if (!centerOpen) {
        return false;
      }
      const ratio = graphPaneRatioRef.current;
      const needsReveal = target === "details" ? ratio <= 0 : ratio >= 1;
      if (needsReveal) {
        graphPaneRatioRef.current = REVEAL_GRAPH_PANE_HEIGHT_RATIO;
        setGraphPaneRatio(REVEAL_GRAPH_PANE_HEIGHT_RATIO);
      }
      return true;
    };

    const bumpFocus = (start: number, end: number) => {
      setFocusRequest({ token: Date.now(), start, end });
    };

    const focusLeadAndBeats = (lead: string | undefined, range: { start: number; end: number } | null) => {
      if (!revealCenterSplit("signals")) {
        return;
      }
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          if (lead) {
            requestScrollLead(lead);
          }
          if (range) {
            bumpFocus(range.start, range.end);
          }
        });
      });
    };

    const rangeFromBeats = (spec: string | undefined) => {
      if (!spec) {
        return null;
      }
      const parsed = parseBeatsSpec(spec);
      if (parsed.error || !parsed.ordinals) {
        return null;
      }
      let start = Number.POSITIVE_INFINITY;
      let end = Number.NEGATIVE_INFINITY;
      for (const ordinal of parsed.ordinals) {
        const interval = heartbeatIntervals[ordinal];
        if (!interval) {
          continue;
        }
        start = Math.min(start, interval[0]);
        end = Math.max(end, interval[1]);
      }
      if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
        return null;
      }
      return { start, end };
    };

    const rangeFromT = (spec: string | undefined) => {
      const text = String(spec || "").trim();
      const rate = displaySignal?.sampling_rate ?? 0;
      if (!text || !(rate > 0)) {
        return null;
      }
      let startS: number;
      let endS: number;
      if (text.includes("-")) {
        const splitAt = text.indexOf("-");
        startS = Number(text.slice(0, splitAt).trim());
        endS = Number(text.slice(splitAt + 1).trim());
        if (endS < startS) {
          const swap = startS;
          startS = endS;
          endS = swap;
        }
      } else {
        startS = Number(text);
        endS = startS;
      }
      if (!Number.isFinite(startS) || !Number.isFinite(endS)) {
        return null;
      }
      const start = startS * rate;
      const end = endS * rate;
      return { start, end: end === start ? end + 1 : end };
    };

    const pinTrace = (nodeName: string, beatSpec?: string) => {
      const found = findTraceNodeByName(ruleViewsRef.current, nodeName);
      if (!found) {
        return false;
      }
      const diagnosisName = diagnosisNameForRule(found.ruleName);
      onTraceNodePin({
        kind: "trace",
        ruleName: found.ruleName,
        traceNodeId: found.node.node_name,
        node: found.node,
        diagnosisName,
      });
      const range = rangeFromBeats(beatSpec);
      if (range) {
        bumpFocus(range.start, range.end);
      }
      return true;
    };

    const focusGraphName = (name: string) => {
      const node = findGraphNodeByName(graphRef.current, name);
      if (node) {
        setSelectedEntity({ kind: "node", node });
        setGraphNodeFocusRequest((current) => nextNodeFocusRequest(current, node.id));
        return node;
      }
      const ids = resolveGraphNodeIds(graphRef.current, [name]);
      if (ids[0]) {
        setGraphNodeFocusRequest((current) => nextNodeFocusRequest(current, ids[0]));
      }
      return node;
    };

    if (scheme === "rule") {
      revealCenterSplit("details");
      onRuleNameClick(ident);
      return;
    }
    if (scheme === "feature") {
      revealCenterSplit("details");
      if (!pinTrace(ident, query.beats)) {
        focusGraphName(ident);
      }
      return;
    }
    if (scheme === "ecg") {
      const lead = query.lead || ident;
      const range = rangeFromBeats(query.beats) ?? rangeFromT(query.t);
      focusLeadAndBeats(lead, range);
      return;
    }
    if (scheme === "source" || scheme === "quote") {
      void onOpenSourceViewer(ident);
      return;
    }
    if (scheme === "patient") {
      revealCenterSplit("details");
      const node = findGraphNodeByName(graphRef.current, ident)
        ?? (graphRef.current?.nodes ?? []).find((item) => {
          if (canonicalNodeType(item.type) !== "Patient") {
            return false;
          }
          const attrs = item.attrs ?? {};
          return item.label === ident
            || item.id === ident
            || String(attrs.field ?? "") === ident
            || String(attrs.name ?? "") === ident;
        })
        ?? null;
      if (node) {
        const diagnosisName = selectedDiagnosisNameRef.current;
        if (diagnosisName) {
          onSideNodeClick(node.label || ident, diagnosisName);
        } else {
          setSelectedEntity({ kind: "node", node });
          setGraphNodeFocusRequest((current) => nextNodeFocusRequest(current, node.id));
        }
      }
      return;
    }
    if (scheme === "beat") {
      const ordinal = Number(ident || query.ordinal || query.beat);
      const interval = Number.isInteger(ordinal) ? heartbeatIntervals[ordinal] : null;
      const range = interval
        ? { start: interval[0], end: interval[1] }
        : rangeFromBeats(query.beats);
      focusLeadAndBeats(query.lead, range);
      return;
    }

    const graphNode = findGraphNodeByName(graphRef.current, ident);
    const nodeType = canonicalNodeType(graphNode?.type);
    revealCenterSplit("details");
    if (nodeType === "Diagnosis" || diagnosisGroupsRef.current.some((group) => group.diagnosisName === ident)) {
      onDiagnosisNameClick(ident);
      return;
    }
    if (nodeType === "Rule" || ruleViewsRef.current.some((rule) => rule.rule_name === ident)) {
      onRuleNameClick(ident);
      return;
    }
    if (pinTrace(ident, query.beats)) {
      return;
    }
    if (nodeType === "Patient" || nodeType === "Qualifier") {
      const diagnosisName = selectedDiagnosisNameRef.current;
      if (diagnosisName) {
        onSideNodeClick(ident, diagnosisName);
        return;
      }
    }
    focusGraphName(ident);
  }, [
    displaySignal,
    heartbeatIntervals,
    onDiagnosisNameClick,
    onOpenSourceViewer,
    onRuleNameClick,
    onSideNodeClick,
    onTraceNodePin,
    requestScrollLead,
  ]);

  const centerHidden = leftPaneRatio + rightPaneRatio >= 0.999;
  const detailsHidden = graphPaneRatio <= 0;
  const signalsHidden = graphPaneRatio >= 1;

  const persistUi = useCallback((patch: UiPreferencesWritePatch = {}) => {
    const previous = readLocalUiPreferences();
    const normalized = normalizeUiPreferences({
      graph_pane_height_ratio: graphPaneRatioRef.current,
      left_pane_width_ratio: leftPaneRatioRef.current,
      right_pane_width_ratio: rightPaneRatioRef.current,
      search_results_height_ratio: searchResultsHeightRatioRef.current,
      search_results_open_height_ratio: searchResultsOpenHeightRatioRef.current,
      reasoning_agent: reasoningAgentRef.current,
      last_graph_path: selectedGraphPathRef.current || previous?.last_graph_path || "",
      last_signal_id: selectedSignalIdRef.current || previous?.last_signal_id || "",
      last_delineation_strategy: selectedDelineationStrategyRef.current,
      delineation_pref_epoch: DELINEATION_PREF_EPOCH,
      signal_icon_scale: signalIconScaleRef.current,
      extractor_left_ratio: extractorLeftRatioRef.current,
      extractor_pdf_ratio: extractorPdfRatioRef.current,
      extractor_raw_ratio: extractorRawRatioRef.current,
      extractor_prompt_ratio: extractorPromptRatioRef.current,
      extractor_chat_ratio: extractorChatRatioRef.current,
      extractor_selected_source: extractorSelectedSourceRef.current,
      extractor_selected_versions: extractorSelectedVersionsRef.current,
      builder_left_ratio: builderLeftRatioRef.current,
      builder_right_ratio: builderRightRatioRef.current,
      builder_compare_left_ratio: builderCompareLeftRatioRef.current,
      builder_compare_right_ratio: builderCompareRightRatioRef.current,
      builder_source_ratio: builderSourceRatioRef.current,
      builder_source_list_ratio: builderSourceListRatioRef.current,
      builder_source_notes_ratio: builderSourceNotesRatioRef.current,
      builder_selected_source: builderSelectedSourceRef.current,
      builder_selected_versions: builderSelectedVersionsRef.current,
      builder_enabled_sources: builderEnabledSourcesRef.current,
      builder_user_prompt: builderUserPromptRef.current,
      builder_context_tokens: builderContextTokensRef.current,
      reasoning_context_tokens: reasoningContextTokensRef.current,
      case_session_reasoning_agent: caseSessionReasoningAgentRef.current,
      builder_source_notes: builderSourceNotesRef.current,
      patient_list_ratio: patientListRatioRef.current,
      patient_docs_ratio: patientDocsRatioRef.current,
      diagnose_picks_ratio: diagnosePicksRatioRef.current,
      diagnose_kb_ratio: diagnoseKbRatioRef.current,
      diagnose_signal_ratio: diagnoseSignalRatioRef.current,
      diagnose_graph_path: diagnoseGraphPathRef.current,
      diagnose_patient_id: diagnosePatientIdRef.current,
      diagnose_signal_id: diagnoseSignalIdRef.current,
      wiki_dock_default_layout: wikiDockDefaultLayoutRef.current,
      screen_states: screenStoresRef.current,
      ...patch,
      case_session_reasoning_agent_chosen: Object.prototype.hasOwnProperty.call(
        patch,
        "case_session_reasoning_agent",
      )
        ? true
        : Boolean(caseSessionReasoningAgentRef.current),
    });
    writeLocalUiPreferences(normalized);
    const remote = { ...normalized };
    if (!Object.prototype.hasOwnProperty.call(patch, "case_session_reasoning_agent")) {
      delete remote.case_session_reasoning_agent;
      delete remote.case_session_reasoning_agent_chosen;
    }
    void saveUiPreferences(remote).catch(() => {
      // Local layout still updates if the preferences file cannot be written.
    });
    return normalized;
  }, []);

  const persistLayout = useCallback((
    next: {
      graph_pane_height_ratio: number;
      left_pane_width_ratio: number;
      right_pane_width_ratio: number;
    },
  ) => {
    const normalized = persistUi(next);
    graphPaneRatioRef.current = normalized.graph_pane_height_ratio;
    leftPaneRatioRef.current = normalized.left_pane_width_ratio;
    rightPaneRatioRef.current = normalized.right_pane_width_ratio;
    searchResultsHeightRatioRef.current = normalized.search_results_height_ratio;
    searchResultsOpenHeightRatioRef.current = normalized.search_results_open_height_ratio;
    setGraphPaneRatio(normalized.graph_pane_height_ratio);
    setLeftPaneRatio(normalized.left_pane_width_ratio);
    setRightPaneRatio(normalized.right_pane_width_ratio);
    setSearchResultsHeightRatio(normalized.search_results_height_ratio);
    setSearchResultsOpenHeightRatio(normalized.search_results_open_height_ratio);
  }, [persistUi]);

  useEffect(() => {
    if (!uiPreferencesReady) {
      return;
    }
    if (!selectedGraphPath || !selectedSignalId) {
      return;
    }
    persistUi();
  }, [persistUi, selectedDelineationStrategy, selectedGraphPath, selectedSignalId, uiPreferencesReady]);

  const applyActiveSplit = useCallback((clientX: number, clientY: number) => {
    const split = activeSplitRef.current;
    if (split === "center") {
      const panel = mainPanelRef.current;
      if (!panel) {
        return;
      }
      const rect = panel.getBoundingClientRect();
      if (rect.height <= 0) {
        return;
      }
      const next = clampGraphPaneHeightRatio((clientY - rect.top) / rect.height);
      graphPaneRatioRef.current = next;
      setGraphPaneRatio(next);
      return;
    }

    const shell = shellRef.current;
    if (!shell || (split !== "left" && split !== "right")) {
      return;
    }
    const rect = shell.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    if (split === "left") {
      const next = clampLeftWidth((clientX - rect.left) / rect.width, rightPaneRatioRef.current);
      leftPaneRatioRef.current = next;
      setLeftPaneRatio(next);
      return;
    }
    const next = clampRightWidth((rect.right - clientX) / rect.width, leftPaneRatioRef.current);
    rightPaneRatioRef.current = next;
    setRightPaneRatio(next);
  }, []);

  const endSplitDrag = useCallback(() => {
    const split = activeSplitRef.current;
    if (!split) {
      return;
    }
    activeSplitRef.current = null;
    setActiveSplit(null);
    if (split === "center") {
      persistLayout({
        graph_pane_height_ratio: snapGraphPaneHeightRatio(graphPaneRatioRef.current),
        left_pane_width_ratio: leftPaneRatioRef.current,
        right_pane_width_ratio: rightPaneRatioRef.current,
      });
      return;
    }
    const columns = snapColumnLayout(
      leftPaneRatioRef.current,
      rightPaneRatioRef.current,
      split,
    );
    persistLayout({
      graph_pane_height_ratio: graphPaneRatioRef.current,
      left_pane_width_ratio: columns.left,
      right_pane_width_ratio: columns.right,
    });
  }, [persistLayout]);

  const beginSplitDrag = useCallback((
    split: Exclude<ActiveSplit, null>,
    event: PointerEvent<HTMLButtonElement>,
  ) => {
    event.preventDefault();
    activeSplitRef.current = split;
    setActiveSplit(split);
    applyActiveSplit(event.clientX, event.clientY);
    if (typeof event.currentTarget.setPointerCapture === "function") {
      event.currentTarget.setPointerCapture(event.pointerId);
    }
  }, [applyActiveSplit]);

  useEffect(() => {
    if (!activeSplit) {
      return;
    }

    function handleMove(event: globalThis.PointerEvent) {
      if (!activeSplitRef.current) {
        return;
      }
      applyActiveSplit(event.clientX, event.clientY);
    }

    function handleUp() {
      endSplitDrag();
    }

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [activeSplit, applyActiveSplit, endSplitDrag]);

  const useClinicianWikiShell = hideGroundTruth && !homeOpen;
  const wikiLegacyRunKey = wikiRunStoreKey(selectedGraphPath, selectedSignalId);
  const wikiPatientId = activeCaseSession?.patientId || diagnosePatientId;
  const wikiCaseKey = wikiCaseStoreKey(wikiPatientId, selectedSignalId) || wikiLegacyRunKey;
  const currentScreen = screenStores[wikiCaseKey] ?? screenStores[wikiLegacyRunKey];
  const wikiCaseDockLayoutRaw = currentScreen?.wiki.dock;
  const wikiDockLayoutRaw = wikiCaseDockLayoutRaw ?? wikiDockDefaultLayout;
  const wikiTabState = useMemo(
    () => {
      if (currentScreen) {
        return wikiTabStateFromScreen(currentScreen.wiki);
      }
      return restoreWikiTabStateForCase({
        stored: undefined,
        layout: wikiCaseDockLayoutRaw,
        defaultLayout: wikiDockDefaultLayout,
      });
    },
    [currentScreen, wikiCaseDockLayoutRaw, wikiDockDefaultLayout],
  );
  const wikiDockLayout = useMemo(
    () => (wikiDockLayoutRaw
      ? pruneWikiDockLayout(wikiDockLayoutRaw, wikiTabState.tabs.map((tab) => tab.id))
      : undefined),
    [wikiDockLayoutRaw, wikiTabState],
  );
  const wikiGraphTabActive = useClinicianWikiShell && wikiTabState.activeTabId === WIKI_GRAPH_TAB_ID;
  focusedWikiTabIdRef.current = wikiTabState.activeTabId || null;
  useClinicianWikiShellRef.current = useClinicianWikiShell;

  useEffect(() => {
    if (!isPersistedWikiStoreKey(wikiCaseKey) || !uiPreferencesReady) {
      return;
    }
    const stores = screenStoresRef.current;
    if (stores[wikiCaseKey]) {
      return;
    }
    if (wikiLegacyRunKey && stores[wikiLegacyRunKey] && wikiLegacyRunKey !== wikiCaseKey) {
      const next = { ...stores, [wikiCaseKey]: {
        ...stores[wikiLegacyRunKey],
        wiki: { ...stores[wikiLegacyRunKey].wiki, caseKey: wikiCaseKey },
      } };
      delete next[wikiLegacyRunKey];
      screenStoresRef.current = next;
      setScreenStores(next);
      persistUi({ screen_states: next });
      return;
    }
    const layout = wikiDockDefaultLayoutRef.current;
    const reconstructed = restoreWikiTabStateForCase({
      stored: undefined,
      layout: undefined,
      defaultLayout: layout,
    });
    const seeded: ScreenState = {
      ...defaultScreenState(wikiCaseKey),
      flags: { ...screenFlagsRef.current },
      wiki: screenWikiFromTabState(wikiCaseKey, reconstructed, layout),
    };
    const next = { ...stores, [wikiCaseKey]: seeded };
    screenStoresRef.current = next;
    setScreenStores(next);
    persistUi({ screen_states: next });
  }, [persistUi, uiPreferencesReady, wikiCaseKey, wikiLegacyRunKey]);

  const wikiCaseKeyRef = useRef(wikiCaseKey);
  wikiCaseKeyRef.current = wikiCaseKey;
  const uiPreferencesReadyRef = useRef(uiPreferencesReady);
  uiPreferencesReadyRef.current = uiPreferencesReady;
  const persistUiRef = useRef(persistUi);
  persistUiRef.current = persistUi;

  const screenFlagsRef = useRef<ScreenFlags>(emptyScreenFlags());
  screenFlagsRef.current = {
    homeOpen,
    patientContextOpen,
    diagnoseOpen,
    selectKbOpen,
    builderOpen,
    extractorOpen,
    compareOpen,
    evaluationOpen,
    llmProviderOpen,
    graphBrowserOpen,
    diagnosisReasoningOpen,
    inspectorOpen,
  };

  const readScreenSnapshot = useCallback((): ScreenState => {
    const key = wikiCaseKeyRef.current;
    const stored = screenStoresRef.current[key];
    if (stored) {
      return {
        ...stored,
        flags: { ...screenFlagsRef.current },
        inspectorRunId: inspectorRunIdRef.current,
        wiki: {
          ...stored.wiki,
          caseKey: key,
          dock: stored.wiki.dock ?? wikiCurrentDockLayoutRef.current,
        },
      };
    }
    return {
      ...defaultScreenState(key),
      flags: { ...screenFlagsRef.current },
      wiki: {
        ...defaultScreenState(key).wiki,
        caseKey: key,
        dock: wikiCurrentDockLayoutRef.current ?? wikiDockDefaultLayoutRef.current,
      },
      inspectorRunId: inspectorRunIdRef.current,
    };
  }, []);

  const writeScreenStore = useCallback((key: string, next: ScreenState, persist: boolean) => {
    const mapped = { ...screenStoresRef.current, [key]: next };
    screenStoresRef.current = mapped;
    setScreenStores(mapped);
    wikiCurrentDockLayoutRef.current = next.wiki.dock;
    if (persist && uiPreferencesReadyRef.current && isPersistedWikiStoreKey(key)) {
      persistUiRef.current({ screen_states: mapped });
    }
  }, []);

  const applyScreenSnapshot = useCallback((snapshot: ScreenState, reason: AppHistoryApplyReason) => {
    const flags = snapshot.flags;
    setHomeOpen(flags.homeOpen);
    setPatientContextOpen(flags.patientContextOpen);
    setDiagnoseOpen(flags.diagnoseOpen);
    setSelectKbOpen(flags.selectKbOpen);
    setBuilderOpen(flags.builderOpen);
    setExtractorOpen(flags.extractorOpen);
    setCompareOpen(flags.compareOpen);
    setEvaluationOpen(flags.evaluationOpen);
    setLlmProviderOpen(flags.llmProviderOpen);
    setGraphBrowserOpen(flags.graphBrowserOpen);
    setDiagnosisReasoningOpen(flags.diagnosisReasoningOpen);
    setInspectorOpen(Boolean(flags.inspectorOpen));
    const nextInspectorRunId = typeof snapshot.inspectorRunId === "string" && snapshot.inspectorRunId.trim()
      ? snapshot.inspectorRunId
      : null;
    inspectorRunIdRef.current = nextInspectorRunId;
    setInspectorRunId(nextInspectorRunId);
    const key = snapshot.wiki.caseKey || wikiCaseKeyRef.current;
    const wikiTabs = normalizeWikiTabStateForLoad(wikiTabStateFromScreen(snapshot.wiki));
    const wikiDockLayout = snapshot.wiki.dock
      ? migrateLegacyWikiDockPanelIds(snapshot.wiki.dock)
      : undefined;
    const next: ScreenState = {
      v: 2,
      flags,
      wiki: screenWikiFromTabState(key, wikiTabs, wikiDockLayout),
      ...(snapshot.windows ? { windows: snapshot.windows } : {}),
      ...(nextInspectorRunId ? { inspectorRunId: nextInspectorRunId } : {}),
    };
    if (reason === "reset") {
      const mapped = { [key]: next };
      screenStoresRef.current = mapped;
      setScreenStores(mapped);
      wikiCurrentDockLayoutRef.current = wikiDockLayout;
      if (uiPreferencesReadyRef.current) {
        persistUiRef.current({ screen_states: mapped });
      }
      setWikiLayoutEpoch((value) => value + 1);
      return;
    }
    writeScreenStore(key, next, true);
    if (reason === "restore") {
      setWikiLayoutEpoch((value) => value + 1);
    }
  }, [writeScreenStore]);

  const defaultHistorySnapshot = useCallback((): ScreenState => {
    const key = wikiCaseKeyRef.current;
    return {
      ...defaultScreenState(key),
      wiki: {
        ...defaultScreenState(key).wiki,
        dock: wikiDockDefaultLayoutRef.current,
      },
    };
  }, []);

  const applyScreenSnapshotRef = useRef(applyScreenSnapshot);
  applyScreenSnapshotRef.current = applyScreenSnapshot;
  const defaultHistorySnapshotRef = useRef(defaultHistorySnapshot);
  defaultHistorySnapshotRef.current = defaultHistorySnapshot;

  const appHistoryRef = useRef<AppHistory | null>(null);
  if (!appHistoryRef.current) {
    appHistoryRef.current = new AppHistory(window.history, {
      apply: (snapshot, reason) => applyScreenSnapshotRef.current(snapshot, reason),
      defaultSnapshot: () => defaultHistorySnapshotRef.current(),
    });
  }
  const appHistory = appHistoryRef.current;

  const navigateScreen = useCallback((updater: (current: ScreenState) => ScreenState) => {
    const current = appHistory.currentSnapshot() ?? readScreenSnapshot();
    appHistory.navigate(updater(current));
  }, [appHistory, readScreenSnapshot]);

  const navigateFlags = useCallback((patch: Partial<ScreenFlags>) => {
    navigateScreen((current) => {
      const key = wikiCaseKeyRef.current;
      const stored = screenStoresRef.current[key];
      return {
        ...current,
        flags: { ...current.flags, ...patch },
        wiki: stored?.wiki ?? current.wiki,
        ...(patch.inspectorOpen === undefined ? {} : { inspectorRunId: null }),
      };
    });
  }, [navigateScreen]);
  navigateFlagsRef.current = navigateFlags;

  useEffect(() => {
    setInspectorOpener((runId) => {
      navigateScreen((current) => ({
        ...current,
        flags: { ...current.flags, inspectorOpen: true },
        inspectorRunId: runId,
      }));
    });
    return () => setInspectorOpener(() => {});
  }, [navigateScreen]);

  useEffect(() => {
    appHistory.bind(readScreenSnapshot());
    const stopCache = subscribeCacheInputsChanged(() => {
      appHistory.reset(defaultHistorySnapshotRef.current());
    });
    return () => {
      stopCache();
      appHistory.unbind();
    };
  }, [appHistory, readScreenSnapshot]);

  useEffect(() => {
    if (!uiPreferencesReady || appHistory.currentIndex() !== 0) {
      return;
    }
    appHistory.patchCurrent(() => readScreenSnapshot());
  }, [appHistory, readScreenSnapshot, uiPreferencesReady, screenStores]);

  const liveReplaceRafRef = useRef(0);
  const pendingLiveReplaceRef = useRef<((current: ScreenState) => ScreenState) | null>(null);
  const scheduleLiveReplace = useCallback((patch: (current: ScreenState) => ScreenState) => {
    const previous = pendingLiveReplaceRef.current;
    pendingLiveReplaceRef.current = (current) => patch(previous ? previous(current) : current);
    if (liveReplaceRafRef.current) {
      return;
    }
    liveReplaceRafRef.current = window.requestAnimationFrame(() => {
      liveReplaceRafRef.current = 0;
      const apply = pendingLiveReplaceRef.current;
      pendingLiveReplaceRef.current = null;
      if (!apply) {
        return;
      }
      appHistory.replaceCurrent(apply);
      const key = wikiCaseKeyRef.current;
      const current = appHistory.currentSnapshot();
      if (current) {
        screenStoresRef.current = { ...screenStoresRef.current, [key]: current };
      }
    });
  }, [appHistory]);

  const setWikiTabState = useCallback((next: WikiTabState) => {
    navigateScreen((current) => {
      const key = wikiCaseKeyRef.current;
      return {
        ...current,
        wiki: screenWikiFromTabState(key, next, current.wiki.dock ?? wikiCurrentDockLayoutRef.current),
      };
    });
  }, [navigateScreen]);

  const handleWikiTabScroll = useCallback((tabId: string, scroll: WikiTabScroll) => {
    scheduleLiveReplace((current) => {
      const tabs = wikiSetTabScroll(wikiTabStateFromScreen(current.wiki), tabId, scroll);
      return {
        ...current,
        wiki: screenWikiFromTabState(current.wiki.caseKey, tabs, current.wiki.dock),
      };
    });
  }, [scheduleLiveReplace]);

  const handleWikiDockLayoutChange = useCallback((layout: WikiDockLayoutSnapshot) => {
    const sanitized = sanitizeWikiDockLayout(layout);
    wikiCurrentDockLayoutRef.current = sanitized;
    scheduleLiveReplace((current) => ({
      ...current,
      wiki: { ...current.wiki, dock: sanitized },
    }));
    if (!uiPreferencesReady || !isPersistedWikiStoreKey(wikiCaseKey)) {
      return;
    }
    const key = wikiCaseKey;
    const stored = screenStoresRef.current[key];
    const nextState: ScreenState = stored
      ? { ...stored, wiki: { ...stored.wiki, dock: sanitized } }
      : {
        ...defaultScreenState(key),
        flags: { ...screenFlagsRef.current },
        wiki: screenWikiFromTabState(key, createWikiTabState(), sanitized),
      };
    const mapped = { ...screenStoresRef.current, [key]: nextState };
    screenStoresRef.current = mapped;
    persistUi({ screen_states: mapped });
  }, [persistUi, scheduleLiveReplace, uiPreferencesReady, wikiCaseKey]);

  const handleWikiDockDrop = useCallback((layout: WikiDockLayoutSnapshot) => {
    const sanitized = sanitizeWikiDockLayout(layout);
    navigateScreen((current) => {
      if (docksEqual(current.wiki.dock, sanitized)) {
        return current;
      }
      return {
        ...current,
        wiki: { ...current.wiki, dock: sanitized },
      };
    });
  }, [navigateScreen]);

  const handleSaveWikiDefaultView = useCallback(() => {
    const current = wikiCurrentDockLayoutRef.current;
    if (!current) {
      return;
    }
    const extracted = extractWikiDefaultDockLayout(current);
    if (!extracted) {
      return;
    }
    wikiDockDefaultLayoutRef.current = extracted;
    setWikiDockDefaultLayout(extracted);
    if (uiPreferencesReady) {
      persistUi({ wiki_dock_default_layout: extracted });
    }
  }, [persistUi, uiPreferencesReady]);

  const handleResetWikiDefaultView = useCallback(() => {
    wikiDockDefaultLayoutRef.current = undefined;
    setWikiDockDefaultLayout(undefined);
    if (uiPreferencesReady) {
      persistUi({ wiki_dock_default_layout: null });
    }
  }, [persistUi, uiPreferencesReady]);

  applyClinicianReportLinkRef.current = (link: ReportLink) => {
    const navigation = reportLinkToWikiTarget(link);
    if (!navigation) {
      return;
    }
    if (navigation.kind === "wiki") {
      wikiWorkspaceRef.current?.openTab(navigation.target);
      return;
    }
    setWikiTabState(wikiOpenTab(wikiTabState, { type: "signal", id: WIKI_SIGNAL_TAB_ID, label: "Signal" }));
    const focus = resolveReportLinkSignalFocus(
      link,
      heartbeatIntervals,
      displaySignal?.sampling_rate ?? 0,
    );
    if (!focus) {
      return;
    }
    window.requestAnimationFrame(() => {
      if (focus.lead) {
        requestScrollLead(focus.lead);
      }
      if (focus.range) {
        setFocusRequest({ token: Date.now(), start: focus.range.start, end: focus.range.end });
      }
    });
  };

  const graphTabDisplay = useMemo(
    () => resolveGraphTabDisplay({
      view: wikiActiveGraphTabView(wikiTabState),
      scopedGraph,
      fullGraph: graph,
      defaultFoldRootId: graphFoldRootId,
    }),
    [graph, graphFoldRootId, scopedGraph, wikiTabState],
  );

  const onNavigateGraphView = useCallback((target: WikiTarget) => {
    setWikiTabState(wikiOpenGraphView(wikiTabState, target));
  }, [setWikiTabState, wikiTabState]);

  const openWikiReportTab = useCallback(() => {
    setWikiTabState(wikiOpenTab(wikiTabState, { type: "report", id: "report", label: "Report" }));
  }, [setWikiTabState, wikiTabState]);

  const openWikiMappingReviewTab = useCallback(() => {
    setWikiTabState(wikiOpenTab(wikiTabState, wikiMappingReviewTarget()));
  }, [setWikiTabState, wikiTabState]);

  const caseSessionCachedRanges = useMemo(
    () => (activeCaseSession?.coveredRanges ?? []).map((row) => ({
      start_sample: row.start_sample,
      end_sample: row.end_sample,
    })),
    [activeCaseSession?.coveredRanges],
  );
  const annotationsPatientId = useMemo(() => {
    const owner = patients.find((patient) => patientHasSignal(patient, selectedSignalId));
    return owner?.id ?? "";
  }, [patients, selectedSignalId]);

  const signalMainPane = (
    <SignalMainPane
      signalPayload={
        activeCaseSession
          ? (caseSessionSignalPayload ?? displaySignal)
          : waitingForFirstEvaluation
            ? null
            : displaySignal
      }
      rawSignalPayload={
        activeCaseSession
          ? (caseSessionSignalPayload ?? displaySignal)
          : waitingForFirstEvaluation
            ? null
            : rawSignalPayload
      }
      loading={activeCaseSession ? false : plotsLoading}
      selectedRule={selectedRule}
      hoverTraceOverlays={hoverTraceOverlays}
      hoverIndexGuideOverlays={indexGuideOverlays}
      pinnedTraceOverlays={pinnedTraceOverlays}
      focusRequest={focusRequest}
      scrollLeadRequest={scrollLeadRequest}
      plotHeight={plotHeight}
      onPlotHeightChange={setPlotHeight}
      onFollowSettingsChange={setPlotFollow}
      analysisOverview={analysisOverview}
      analysisNSamples={recordingSampleCount(rawSignalPayload)}
      analysisSamplingRate={rawSignalPayload?.sampling_rate}
      analysisWindowStart={windowStartSample}
      analysisWindowEnd={windowEndSample}
      analysisCachedRanges={activeCaseSession ? caseSessionCachedRanges : cachedRanges}
      visibleLeads={visibleLeads}
      onHideLead={onHideLead}
      onShowLead={onShowLead}
      onShowAllLeads={onShowAllLeads}
      comparingDelineation={delineationComparing}
      delineationStrategies={delineationStrategies}
      primaryDelineationStrategy={selectedDelineationStrategy}
      compareDelineationStrategy={compareDelineationStrategy}
      compareDelineation={compareDelineation?.delineation}
      compareHeartbeatBoundaries={compareDelineation?.heartbeat_boundaries}
      compareDelineationLoading={delineationCompareLoading}
      onDelineationStrategyChange={setSelectedDelineationStrategy}
      onCompareDelineationStrategyChange={setCompareDelineationStrategy}
      onDelineationCompareClear={() => {
        setCompareDelineationStrategy("");
        setCompareDelineation(null);
      }}
      onSwapDelineationStrategies={() => {
        const left = selectedDelineationStrategy;
        const right = compareDelineationStrategy;
        if (!canCompareStrategies(left, right)) {
          return;
        }
        setCompareDelineationStrategy(left);
        setSelectedDelineationStrategy(right);
      }}
      onAnalysisWindowCommit={(start, end) => {
        setFollowLive(false);
        setWindowStartSample(start);
        setWindowEndSample(end);
      }}
      livePlotMode={liveSessionId ? liveSession.plotMode : null}
      followLive={followLive}
      onFollowLiveChange={setFollowLive}
      liveTokensUsed={liveSessionId ? liveSession.tokensUsed : null}
      reasoningAuto={liveSession.reasoningAuto}
      reasoningPaused={liveSession.reasoningPaused}
      onReasoningAutoChange={liveSession.setReasoningAuto}
      liveOfferId={liveOfferId}
      onStartLiveReplay={(start) => { void onStartLiveReplay(start); }}
      hideGroundTruth={hideGroundTruth}
      hideDiagnosisTimeline={useClinicianWikiShell}
      signalIconScale={signalIconScale}
      onSignalIconScaleChange={(scale) => {
        setSignalIconScale(scale);
        persistUi({ signal_icon_scale: scale });
      }}
      patientId={annotationsPatientId}
      annotationsRevision={annotationsRevision}
    />
  );

  const graphSearchEnabled = (
    !extractorOpen
    && !builderOpen
    && !patientContextOpen
    && !homeOpen
    && !llmProviderOpen
    && !diagnoseOpen
    && !evaluationOpen
    && !compareOpen
    && !selectKbOpen
    && !inspectorOpen
    && (useClinicianWikiShell ? wikiGraphTabActive : rightPaneRatio > 0)
  );
  graphSearchEnabledRef.current = graphSearchEnabled;

  const graphMainPane = (
    <GraphMainPane
      selectedGraphPath={selectedGraphPath}
      graph={scopedGraph}
      searchGraph={graph}
      foldRootId={graphFoldRootId}
      loading={graphLoading || (!activeCaseSession && waitingForFirstEvaluation)}
      error={graphError}
      selectedNodeId={selectedNodeId}
      selectedEdgeId={selectedEdgeId}
      externalHighlightedNodeIds={hoveredGraphNodeIds}
      externalHighlightedEdgeIds={graphSelection.highlightedEdgeIds}
      externalFitRequest={externalFitRequest}
      externalNodeFocusRequest={graphNodeFocusRequest}
      externalSearchRequest={externalSearchRequest}
      externalPinRequest={graphNodePinRequest}
      searchResultsHeightRatio={searchResultsHeightRatio}
      searchResultsOpenHeightRatio={searchResultsOpenHeightRatio}
      searchHotkeyEnabled={graphSearchEnabled}
      sources={sourceMap}
      onSearchResultsHeightRatioChange={(ratio) => {
        searchResultsHeightRatioRef.current = ratio;
        setSearchResultsHeightRatio(ratio);
        if (ratio > SNAP_GRAPH_PANE_EDGE_RATIO) {
          searchResultsOpenHeightRatioRef.current = ratio;
          setSearchResultsOpenHeightRatio(ratio);
        }
      }}
      onSearchResultsHeightRatioCommit={() => {
        const normalized = persistUi();
        searchResultsHeightRatioRef.current = normalized.search_results_height_ratio;
        searchResultsOpenHeightRatioRef.current = normalized.search_results_open_height_ratio;
        setSearchResultsHeightRatio(normalized.search_results_height_ratio);
        setSearchResultsOpenHeightRatio(normalized.search_results_open_height_ratio);
      }}
      onNodeClick={onGraphNodeClick}
      onEdgeClick={onGraphEdgeClick}
      onCanvasClick={onGraphCanvasClick}
      onDismissSelection={onGraphDismissSelection}
      onBeforeDismissSelection={consumeStickyEscape}
      caseSessionMode={Boolean(activeCaseSession)}
    />
  );

  const graphTabPane = (
    <GraphTab
      selectedGraphPath={selectedGraphPath}
      display={graphTabDisplay}
      searchGraph={graph}
      catalogGraph={graph}
      loading={graphLoading || waitingForFirstEvaluation}
      error={graphError}
      sources={sourceMap}
      nodeHistory={graph?.node_history ?? []}
      selectedEntity={selectedEntity}
      externalHighlightedNodeIds={hoveredGraphNodeIds}
      externalHighlightedEdgeIds={graphSelection.highlightedEdgeIds}
      externalFitRequest={externalFitRequest}
      externalNodeFocusRequest={graphNodeFocusRequest}
      externalSearchRequest={externalSearchRequest}
      externalPinRequest={graphNodePinRequest}
      searchHotkeyEnabled={
        !extractorOpen
        && !builderOpen
        && !patientContextOpen
        && !homeOpen
        && !llmProviderOpen
        && !diagnoseOpen
        && !evaluationOpen
        && !compareOpen
        && !selectKbOpen
        && !inspectorOpen
        && wikiGraphTabActive
      }
      onNodeClick={onGraphNodeClick}
      onEdgeClick={onGraphEdgeClick}
      onCanvasClick={onGraphCanvasClick}
      onDismissSelection={onGraphDismissSelection}
      onBeforeDismissSelection={consumeStickyEscape}
      onOpenDetailsTab={() => {
        wikiWorkspaceRef.current?.openTab(wikiPanelRootTarget("details"));
      }}
      caseSessionMode={Boolean(activeCaseSession)}
    />
  );

  const reportMainPane = (
    <>
      <UpdateReportBar />
      {caseReportSource.kind === "run" ? (
        <ReasoningReportPanel
          key={`${caseReportSource.path}-${reportRefresh}`}
          path={caseReportSource.path}
          live={false}
          showAiMarker={useClinicianWikiShell}
          onReportLink={onReportLink}
        />
      ) : (
        <p className="source-viewer-state" data-testid="case-no-report">{caseReportSource.text}</p>
      )}
    </>
  );

  const wikiReportPane = (
    <WikiStagePane
      panelKind="report"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <div className="wiki-report-pane">
        {activeCaseSession ? (
          <ReportOutOfDateBanner
            outOfDate={activeCaseSession.report.out_of_date}
            changes={activeCaseSession.report.changes}
          />
        ) : null}
        <MissingPatientContextLine visible={Boolean(activeCaseSession?.patientContextMissing)} />
        {reportMainPane}
      </div>
    </WikiStagePane>
  );

  const wikiSignalPane = (
    <WikiStagePane
      panelKind="signal"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <WikiSignalBusSink
        focusRequest={focusRequest}
        scrollLeadRequest={scrollLeadRequest}
      >
        {signalMainPane}
      </WikiSignalBusSink>
    </WikiStagePane>
  );

  const wikiTimelinePane = (
    <WikiStagePane
      panelKind="timeline"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <WikiTimelinePane
        payload={(
          activeCaseSession
            ? (caseSessionSignalPayload ?? displaySignal)
            : displaySignal
        )?.diagnosis_timeline ?? null}
        samplingRate={
          (activeCaseSession ? caseSessionSignalPayload : displaySignal)?.sampling_rate
          ?? rawSignalPayload?.sampling_rate
          ?? 0
        }
      />
    </WikiStagePane>
  );

  const wikiGraphPane = (
    <WikiStagePane
      panelKind="graph"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      {graphTabPane}
    </WikiStagePane>
  );

  const wikiPatientContextPane = (
    <WikiStagePane
      panelKind="patient_context"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <WikiPatientContextPane
        graphPath={selectedGraphPath}
        runPath={activeCaseSession?.reasoningRunId || ""}
        sessionId={activeCaseSession?.sessionId || ""}
        stages={activeCaseSession?.stages}
      />
    </WikiStagePane>
  );

  const wikiMappingReviewPane = (
    <WikiStagePane
      panelKind="mapping_review"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <WikiMappingReviewPane
        sessionId={activeCaseSession?.sessionId || ""}
        stages={activeCaseSession?.stages}
      />
    </WikiStagePane>
  );

  const wikiRuleCardsPane = (
    <WikiStagePane
      panelKind="rule_cards"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <WikiRuleCardsPane
        ruleViews={activeCaseSession ? caseSessionRuleViews : ruleViews}
        selectedRuleName={selectedRuleName}
        onSelectedRuleNameChange={setSelectedRuleName}
        pinnedCardSelection={pinnedCardSelection}
        pinnedTraceOverlays={pinnedTraceOverlays}
        hoverTraceOverlays={hoverTraceOverlays}
        hoveredGraphNodeIds={hoveredGraphNodeIds}
        onTraceNodeHover={onTraceNodeHover}
        onTraceNodeHoverEnd={onTraceNodeHoverEnd}
        onTraceIndexesHover={onTraceIndexesHover}
        onTraceIndexesHoverEnd={onTraceIndexesHoverEnd}
        selectedTraceGuideIds={stickyGuides.map((guide) => guide.id)}
        onToggleTraceGuide={onToggleTraceGuide}
        onTraceNodePin={onTraceNodePin}
        onRuleNameClick={onRuleNameClick}
        onRuleHover={onRuleHover}
        onDiagnosisNameClick={onDiagnosisNameClick}
        onChildrenSearch={onChildrenSearch}
        onDiagnosisHover={onDiagnosisHover}
        selectedDiagnosisName={selectedDiagnosisName}
        onClearPinnedTrace={onClearPinnedTrace}
        loadingRules={
          activeCaseSession
            ? !caseSessionEvaluation && !stageIsReady(activeCaseSession.stages, "math")
            : waitingForFirstEvaluation
        }
        diagnosisRanking={
          activeCaseSession
            ? (caseSessionDiagnosisRanking ?? diagnosisRanking)
            : diagnosisRanking
        }
        onOpenMotivation={(name) => {
          setMotivationDiagnosis(name);
          setDiagnosisViewerOpen(true);
          setDiagnosisViewerMaximizeToken((value) => value + 1);
        }}
        onOpenDiagnosisReasoning={() => {
          setEvaluationReturn(false);
          setEvaluationSource(null);
          navigateFlags({ diagnosisReasoningOpen: true });
        }}
        reasoningReady={sessionAccepted && !kbStale && !isEvaluating && rulesCached}
        reasoningBlockedReason={
          kbStale
            ? "Accept this knowledge base again in Diagnose Patient."
            : isEvaluating
              ? "Rules for this stretch are still loading."
              : "Rules for this stretch are not ready."
        }
        kbStale={kbStale}
        onOpenAllReasoning={() => {
          setMotivationDiagnosis(null);
          setDiagnosisViewerOpen(true);
          setDiagnosisViewerMaximizeToken((value) => value + 1);
        }}
        reasoningOverlayAvailable={Boolean(reasoningLog?.diagnoses?.length)}
        diagnosisApplied={diagnosisApplied}
        onToggleDiagnosisApplied={() => void onToggleDiagnosisApplied()}
        graph={graph}
        reasoningAgent={diagnosisApplied === "reasoning"}
        onSideNodeClick={onSideNodeClick}
        expectedBeatCount={heartbeatIntervals.length}
        heartbeatIntervals={heartbeatIntervals}
        readOnly={Boolean(activeCaseSession)}
        sessionVerdicts={sessionMathVerdicts}
        onSessionEvidenceClick={(diagnosisId) => {
          onReportLink({
            scheme: "node",
            id: diagnosisId,
            href: `node:${diagnosisId}`,
            query: { block: diagnosisId },
            label: "Evidence",
          });
        }}
        diagnosisPanel={activeCaseSession ? (
          <PatientContextPanel
            stages={activeCaseSession.stages}
            fields={activeCaseSession.patientContext ?? []}
          />
        ) : undefined}
      />
    </WikiStagePane>
  );

  const wikiDetailsPane = (
    <WikiStagePane
      panelKind="details"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <DetailsTab
        graphPath={selectedGraphPath}
        runPath={activeCaseSession?.reasoningRunId || ""}
        sources={sourceMap}
        nodeHistory={graph?.node_history ?? []}
        graph={graph}
        onSourceClick={onSourceChip}
        onOpenInSource={onOpenSourceViewer}
        onCiteClick={onOpenSourceArticle}
        onGraphWriteClick={onGraphWriteClick}
        onNavigateGraphView={onNavigateGraphView}
      />
    </WikiStagePane>
  );

  const wikiAgentChangesPane = (
    <WikiStagePane
      panelKind="agent_changes"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <WikiAgentChangesPane
        graphPath={selectedGraphPath}
        runPath={activeCaseSession?.reasoningRunId || ""}
      />
    </WikiStagePane>
  );

  const wikiSourcesPane = (
    <WikiStagePane
      panelKind="sources"
      stages={activeCaseSession?.stages}
      onOpenMappingReview={openWikiMappingReviewTab}
    >
      <WikiSourcesPane
        loading={bookLoading}
        error={bookError}
        bookData={bookData}
        sourceUsageIds={sourceUsageIds}
        targetSectionIndex={sourceViewerTargetSectionIndex}
        targetSourceId={sourceViewerTargetSourceId}
        targetArticleId={sourceViewerTargetArticleId}
        focusRequestToken={sourceViewerFocusRequestToken}
        searchFocusRequestToken={sourceViewerSearchFocusRequestToken}
        emptyMessage={sourceViewerEmptyMessage(bookData)}
        onIndexClick={onSourceChip}
        onGraphWriteClick={onGraphWriteClick}
        onGraphWriteDoubleClick={onGraphWriteDoubleClick}
        onGraphWriteMiddleClick={onGraphWriteMiddleClick}
      />
    </WikiStagePane>
  );

  const wikiCaseSessionHeader = activeCaseSession ? (
    <>
    <ModelUnreachableNotice
      visible={activeCaseSession.modelUnreachable}
      notice={activeCaseSession.modelUnreachableNotice}
    />
    <OpenInInspectorLink runId={activeCaseSession.inspectorRunId} />
    <StageProgress
      stages={activeCaseSession.stages}
      onReportReadyClick={openWikiReportTab}
      onMappingClick={openWikiMappingReviewTab}
      reasoningAgent={caseSessionReasoningAgent || "V10"}
      onReasoningAgentChange={(agent) => {
        const normalized = normalizeCaseSessionReasoningAgent(agent);
        setCaseSessionReasoningAgent(normalized);
        caseSessionReasoningAgentRef.current = normalized;
        persistUi({ case_session_reasoning_agent: normalized });
      }}
      runEnabled={runButtonEnabled({
        live: Boolean(activeCaseSession.live || liveSessionId),
        stages: activeCaseSession.stages,
        coveredRanges:
          liveSessionId && liveSession.coveredRanges.length
            ? liveSession.coveredRanges
            : activeCaseSession.coveredRanges,
        samplingRate: Number(activeCaseSession.signalMeta.sampling_rate || liveSession.samplingRate || 0),
        lastRunEndSample: activeCaseSession.lastRunEndSample,
      })}
      onRunClick={(cost) => {
        if (!caseSessionId) {
          return;
        }
        void runCaseSession(caseSessionId, {
          agent: caseSessionReasoningAgentRef.current,
          costLimitUsd: cost,
        }).catch((error: unknown) => {
          setErrorMessage(`Failed to start reasoning: ${formatApiError(error)}`);
        });
      }}
    />
    </>
  ) : null;

  return (
    <PatientDraftsProvider value={patientDrafts}>
    <main
      className={`unified-app-shell${useClinicianWikiShell ? " is-clinician-wiki" : ""}${wikiHasTaskbar ? " has-taskbar" : ""}`}
      ref={shellRef}
      style={{
        gridTemplateColumns: useClinicianWikiShell
          ? "minmax(0, 1fr)"
          : threePaneColumnTemplate(leftPaneRatio, rightPaneRatio),
      }}
    >
      {!useClinicianWikiShell ? (
      <div className={`left-pane ${leftPaneRatio <= 0 ? "is-collapsed" : ""}`}>
        {leftPaneRatio > 0 && <SharedLeftPanel
          selectedGraphPath={selectedGraphPath}
          onOpenHome={() => navigateFlags({ homeOpen: true })}
          onOpenGraphBrowser={() => navigateFlags({ graphBrowserOpen: true })}
          hideKbControls={hideGroundTruth}
          graphLoaded={graphLoaded}
          graphError={graphError}
          signals={signals}
          patients={patients}
          selectedSignalId={selectedSignalId}
          signalPayload={signalPayload}
          onReasoningAgentChange={(enabled) => {
            setReasoningAgent(enabled);
            reasoningAgentRef.current = enabled;
            persistUi({ reasoning_agent: enabled });
          }}
          isEvaluating={isEvaluating}
          reasoningReady={sessionAccepted && !kbStale && !isEvaluating && rulesCached}
          reasoningBlockedReason={
            kbStale
              ? "Accept this knowledge base again in Diagnose Patient."
              : isEvaluating
                ? "Rules for this stretch are still loading."
                : "Rules for this stretch are not ready."
          }
          kbStale={kbStale}
          ruleViews={ruleViews}
          selectedRuleName={selectedRuleName}
          onSelectedRuleNameChange={setSelectedRuleName}
          pinnedCardSelection={pinnedCardSelection}
          onTraceNodeHover={onTraceNodeHover}
          onTraceNodeHoverEnd={onTraceNodeHoverEnd}
          onTraceIndexesHover={onTraceIndexesHover}
          onTraceIndexesHoverEnd={onTraceIndexesHoverEnd}
          selectedTraceGuideIds={stickyGuides.map((guide) => guide.id)}
          onToggleTraceGuide={onToggleTraceGuide}
          onTraceNodePin={onTraceNodePin}
          onRuleNameClick={onRuleNameClick}
          onRuleHover={onRuleHover}
          onDiagnosisNameClick={onDiagnosisNameClick}
          onChildrenSearch={onChildrenSearch}
          onDiagnosisHover={onDiagnosisHover}
          selectedDiagnosisName={selectedDiagnosisName}
          onClearPinnedTrace={onClearPinnedTrace}
          errorMessage={errorMessage}
          loadingRules={waitingForFirstEvaluation}
          diagnosisRanking={diagnosisRanking}
          onOpenMotivation={(name) => {
            setMotivationDiagnosis(name);
            setDiagnosisViewerOpen(true);
            setDiagnosisViewerMaximizeToken((value) => value + 1);
          }}
          onOpenDiagnosisReasoning={() => {
            setEvaluationReturn(false);
            setEvaluationSource(null);
            navigateFlags({ diagnosisReasoningOpen: true });
          }}
          onOpenAllReasoning={() => {
            setMotivationDiagnosis(null);
            setDiagnosisViewerOpen(true);
            setDiagnosisViewerMaximizeToken((value) => value + 1);
          }}
          reasoningOverlayAvailable={Boolean(reasoningLog?.diagnoses?.length)}
          correctionsAvailable={overlayView.overlayOn}
          correctionsUnavailableReason={
            overlayView.reason || undefined
          }
          diagnosisApplied={diagnosisApplied}
          onToggleDiagnosisApplied={() => void onToggleDiagnosisApplied()}
          graph={graph}
          reasoningAgent={diagnosisApplied === "reasoning"}
          onSideNodeClick={onSideNodeClick}
          expectedBeatCount={heartbeatIntervals.length}
          heartbeatIntervals={heartbeatIntervals}
        />}
      </div>
      ) : null}

      {!useClinicianWikiShell ? (
      <PaneSplit
        axis="vertical"
        label="Resize diagnosis and details panes"
        valueNow={Math.round(leftPaneRatio * 100)}
        testId="left-center-split"
        dragging={activeSplit === "left"}
        onPointerDown={(event) => beginSplitDrag("left", event)}
        onPointerUp={endSplitDrag}
      />
      ) : null}

      {useClinicianWikiShell ? (
        <WikiWorkspace
          ref={wikiWorkspaceRef}
          state={wikiTabState}
          onStateChange={setWikiTabState}
          dockLayout={wikiDockLayout}
          onDockLayoutChange={handleWikiDockLayoutChange}
          onDockDrop={handleWikiDockDrop}
          onTabScroll={handleWikiTabScroll}
          layoutEpoch={wikiLayoutEpoch}
          fallbackDockLayout={wikiDockDefaultLayout}
          dockRunKey={wikiCaseKey}
          header={wikiCaseSessionHeader}
          panes={{
            report: wikiReportPane,
            signal: wikiSignalPane,
            timeline: wikiTimelinePane,
            graph: wikiGraphPane,
            patient_context: wikiPatientContextPane,
            mapping_review: wikiMappingReviewPane,
            rule_cards: wikiRuleCardsPane,
            details: wikiDetailsPane,
            sources: wikiSourcesPane,
            agent_changes: wikiAgentChangesPane,
          }}
          graphPath={selectedGraphPath}
          runPath={activeCaseSession?.reasoningRunId || ""}
          caseSessionId={caseSessionId ?? ""}
          caseSessionStages={activeCaseSession?.stages}
          highlightMetrics={activeCaseSession?.linkedMetrics}
          windowTopInset={SOURCE_VIEWER_TOP_INSET}
          onOpenHome={() => navigateFlags({ homeOpen: true })}
          hasDefaultView={Boolean(wikiDockDefaultLayout)}
          onSaveDefaultView={handleSaveWikiDefaultView}
          onResetDefaultView={handleResetWikiDefaultView}
          onHasTaskbarChange={setWikiHasTaskbar}
        />
      ) : (
        <>
      <section
        className={`main-panel ${detailsHidden ? "is-plots-only" : ""} ${signalsHidden ? "is-details-only" : ""} ${centerHidden ? "is-collapsed" : ""}`}
        ref={mainPanelRef}
        style={{
          gridTemplateRows: graphSignalGridTemplate(graphPaneRatio),
        }}
      >
        <div className={`main-panel-details ${detailsHidden ? "is-collapsed" : ""}`}>
          {!detailsHidden && (
          <DetailsPanel
            entity={selectedEntity}
            sources={sourceMap}
            nodeHistory={graph?.node_history ?? []}
            onSourceClick={onSourceChip}
            onOpenInSource={onOpenSourceViewer}
            onCiteClick={onOpenSourceArticle}
            onGraphWriteClick={onGraphWriteClick}
            graph={graph}
          />
          )}
        </div>
        <PaneSplit
          axis="horizontal"
          label="Resize details and signal panes"
          valueNow={Math.round(graphPaneRatio * 100)}
          testId="graph-signal-split"
          dragging={activeSplit === "center"}
          onPointerDown={(event) => beginSplitDrag("center", event)}
          onPointerUp={endSplitDrag}
        />
        <div className={`main-panel-signals ${signalsHidden ? "is-collapsed" : ""}`}>
          {!signalsHidden && signalMainPane}
        </div>
      </section>

      <PaneSplit
        axis="vertical"
        label="Resize details and graph panes"
        valueNow={Math.round(rightPaneRatio * 100)}
        testId="center-graph-split"
        dragging={activeSplit === "right"}
        onPointerDown={(event) => beginSplitDrag("right", event)}
        onPointerUp={endSplitDrag}
      />

      <section className={`right-graph-pane ${rightPaneRatio <= 0 ? "is-collapsed" : ""}`}>
        {rightPaneRatio > 0 && graphMainPane}
      </section>
        </>
      )}

      {useClinicianWikiShell ? null : (
      <SourceViewer
        isOpen={sourceViewerOpen}
        loading={bookLoading}
        error={bookError}
        sections={bookData?.sections ?? []}
        documents={bookData?.documents}
        sourceUsageIds={sourceUsageIds}
        targetSectionIndex={sourceViewerTargetSectionIndex}
        targetSourceId={sourceViewerTargetSourceId}
        targetArticleId={sourceViewerTargetArticleId}
        focusRequestToken={sourceViewerFocusRequestToken}
        searchFocusRequestToken={sourceViewerSearchFocusRequestToken}
        maximizeRequestToken={sourceViewerMaximizeRequestToken}
        topInset={SOURCE_VIEWER_TOP_INSET}
        maximizedLeftInset={sourceViewerMaximizedLeftInset}
        maximizedRightInset={sourceViewerMaximizedRightInset}
        onIndexClick={onSourceChip}
        onGraphWriteClick={onGraphWriteClick}
        onGraphWriteDoubleClick={onGraphWriteDoubleClick}
        onGraphWriteMiddleClick={onGraphWriteMiddleClick}
        onClose={() => setSourceViewerOpen(false)}
        enableCompare={false}
        emptyMessage={sourceViewerEmptyMessage(bookData)}
      />
      )}

      <HomeScreen
        open={homeOpen}
        kbCount={graphOptions.length}
        canContinue={sessionAccepted && !kbStale && Boolean(selectedGraphPath && selectedSignalId)}
        onContinue={() => {
          navigateFlags({ llmProviderOpen: false, homeOpen: false });
        }}
        onOpenSelectLlmProvider={() => {
          navigateFlags({ extractorOpen: false, builderOpen: false, llmProviderOpen: true });
        }}
        onOpenExtractSources={() => {
          navigateFlags({ llmProviderOpen: false, builderOpen: false, extractorOpen: true });
        }}
        onOpenBuildKb={() => {
          navigateFlags({ llmProviderOpen: false, extractorOpen: false, builderOpen: true });
        }}
        onOpenManagePatientContext={() => {
          setContextSignalId(selectedSignalId);
          navigateFlags({ patientContextOpen: true });
        }}
        onOpenSelectKnowledgeBase={() => navigateFlags({ selectKbOpen: true })}
        onOpenDiagnose={() => {
          void fetchActiveKb()
            .then(({ path }) => {
              if (path) {
                diagnoseGraphPathRef.current = path;
                setDiagnoseGraphPath(path);
              }
              navigateFlags({ diagnoseOpen: true });
            })
            .catch((error: unknown) => {
              setErrorMessage(`Failed to load active KB: ${formatApiError(error)}`);
            });
        }}
        onOpenEvaluate={() => navigateFlags({ evaluationOpen: true })}
        onOpenCompare={() => navigateFlags({ compareOpen: true })}
        onOpenInspector={() => navigateFlags({ inspectorOpen: true })}
      />
      {compareOpen ? (
        <ComparePage open onClose={() => navigateFlags({ compareOpen: false })} />
      ) : null}
      <SelectKnowledgeBaseWindow
        open={selectKbOpen}
        graphs={graphOptions}
        activePath={activeKbPath}
        onPublished={(path) => {
          setActiveKbPath(path);
          diagnoseGraphPathRef.current = path;
          setDiagnoseGraphPath(path);
          setSelectedGraphPath(path);
        }}
        onDeleted={(graphs) => {
          setGraphOptions(graphs);
          setSelectedGraphPath((current) => (current && graphs.includes(current) ? current : ""));
        }}
        onClose={() => navigateFlags({ selectKbOpen: false })}
      />
      <EvaluationProvider activeKb={activeKbPath}>
        {evaluationOpen ? (
          <EvaluationPage
            open
            onClose={() => navigateFlags({ evaluationOpen: false })}
            onOpenStoredRun={(selection) => {
              void (async () => {
                try {
                  const payload = await fetchEvaluationRunTest(selection.folder, selection.signalId);
                  setEvaluationSource(buildEvaluationSource(selection, payload));
                  setEvaluationReturn(true);
                  navigateFlags({
                    evaluationOpen: false,
                    homeOpen: false,
                    llmProviderOpen: false,
                    diagnosisReasoningOpen: true,
                  });
                } catch {
                  /* Stay on Evaluation; opening a stored run must not start a job. */
                }
              })();
            }}
          />
        ) : null}
      </EvaluationProvider>
      <SelectLlmProviderWindow
        open={llmProviderOpen}
        onClose={() => navigateFlags({ llmProviderOpen: false })}
      />
      <DiagnosePatientWindow
        open={diagnoseOpen}
        patients={patients}
        graphPath={diagnoseGraphPath}
        patientId={diagnosePatientId}
        signalId={diagnoseSignalId}
        hideKb={hideGroundTruth}
        picksRatio={diagnosePicksRatio}
        kbRatio={diagnoseKbRatio}
        signalRatio={diagnoseSignalRatio}
        inspectorRunId={activeCaseSession?.inspectorRunId ?? null}
        onLayoutChange={(next) => {
          diagnosePicksRatioRef.current = next.picks;
          diagnoseKbRatioRef.current = next.kb;
          diagnoseSignalRatioRef.current = next.signal;
          setDiagnosePicksRatio(next.picks);
          setDiagnoseKbRatio(next.kb);
          setDiagnoseSignalRatio(next.signal);
        }}
        onLayoutCommit={(next) => {
          diagnosePicksRatioRef.current = next.picks;
          diagnoseKbRatioRef.current = next.kb;
          diagnoseSignalRatioRef.current = next.signal;
          setDiagnosePicksRatio(next.picks);
          setDiagnoseKbRatio(next.kb);
          setDiagnoseSignalRatio(next.signal);
          if (!uiPreferencesReady) {
            return;
          }
          persistUi({
            diagnose_picks_ratio: next.picks,
            diagnose_kb_ratio: next.kb,
            diagnose_signal_ratio: next.signal,
          });
        }}
        onSelectionChange={(next) => {
          diagnoseGraphPathRef.current = next.graphPath;
          diagnosePatientIdRef.current = next.patientId;
          diagnoseSignalIdRef.current = next.signalId;
          setDiagnoseGraphPath(next.graphPath);
          setDiagnosePatientId(next.patientId);
          setDiagnoseSignalId(next.signalId);
          if (!uiPreferencesReady) {
            return;
          }
          persistUi({
            diagnose_graph_path: next.graphPath,
            diagnose_patient_id: next.patientId,
            diagnose_signal_id: next.signalId,
          });
        }}
        onAccept={(selection) => {
          acceptSessionRef.current = true;
          setSessionAccepted(true);
          setKbStale(false);
          setDiagnosisPatientValues({
            signalId: selection.signalId,
            graphPath: selection.graphPath,
            values: selection.values,
          });
          setSelectedGraphPath(selection.graphPath);
          setSelectedSignalId(selection.signalId);
          const patientId = diagnosePatientIdRef.current || diagnosePatientId;
          const caseKey = wikiCaseStoreKey(patientId, selection.signalId)
            || wikiRunStoreKey(selection.graphPath, selection.signalId);
          setScreenStores((prev) => {
            if (prev[caseKey]) {
              return prev;
            }
            const mapped = {
              ...prev,
              [caseKey]: {
                ...defaultScreenState(caseKey),
                flags: { ...screenFlagsRef.current, diagnoseOpen: false, llmProviderOpen: false, homeOpen: false },
              },
            };
            screenStoresRef.current = mapped;
            return mapped;
          });
          navigateFlags({ diagnoseOpen: false, llmProviderOpen: false, homeOpen: false });
          if (navModeRef.current === "clinician") {
            setCaseSessionId(null);
            void startCaseSession({
              patient_id: diagnosePatientIdRef.current || diagnosePatientId,
              signal_id: selection.signalId,
              graph_path: selection.graphPath,
              patient_values: selection.values,
              delineation_strategy: selectedDelineationStrategy || null,
              window_start_sample: windowStartSample,
              window_end_sample: windowEndSample,
            })
              .then((session) => setCaseSessionId(session.id))
              .catch(() => setCaseSessionId(null));
          } else {
            setCaseSessionId(null);
          }
        }}
        onRuleCacheCleared={onRuleCacheCleared}
        onClose={() => navigateFlags({ diagnoseOpen: false })}
      />
      <ExtractSourcesWindow
        open={extractorOpen}
        leftRatio={extractorLeftRatio}
        pdfRatio={extractorPdfRatio}
        rawRatio={extractorRawRatio}
        promptRatio={extractorPromptRatio}
        chatRatio={extractorChatRatio}
        onLayoutChange={(next) => {
          setExtractorLeftRatio(next.left);
          setExtractorPdfRatio(next.pdf);
          setExtractorRawRatio(next.raw);
          setExtractorPromptRatio(next.prompt);
          setExtractorChatRatio(next.chat);
        }}
        onLayoutCommit={(next) => {
          persistUi({
            extractor_left_ratio: next.left,
            extractor_pdf_ratio: next.pdf,
            extractor_raw_ratio: next.raw,
            extractor_prompt_ratio: next.prompt,
            extractor_chat_ratio: next.chat,
          });
        }}
        selectedSource={extractorSelectedSource}
        selectedVersions={extractorSelectedVersions}
        onSelectionChange={(source, versions) => {
          extractorSelectedSourceRef.current = source;
          extractorSelectedVersionsRef.current = versions;
          setExtractorSelectedSource(source);
          setExtractorSelectedVersions(versions);
          persistUi({
            extractor_selected_source: source,
            extractor_selected_versions: versions,
          });
        }}
        onClose={() => navigateFlags({ extractorOpen: false })}
      />

      <BuildKbWindow
        open={builderOpen}
        liveRunId={builderLiveRunId}
        leftRatio={builderLeftRatio}
        rightRatio={builderRightRatio}
        sourceListRatio={builderSourceListRatio}
        notesRatio={builderSourceNotesRatio}
        selectedSource={builderSelectedSource}
        selectedVersions={builderSelectedVersions}
        enabledSources={builderEnabledSources}
        userPrompt={builderUserPrompt}
        contextTokens={builderContextTokens}
        sourceNotes={builderSourceNotes}
        onLiveRunIdChange={setBuilderLiveRunId}
        onLayoutChange={(next) => {
          builderLeftRatioRef.current = next.left;
          builderRightRatioRef.current = next.right;
          setBuilderLeftRatio(next.left);
          setBuilderRightRatio(next.right);
        }}
        onLayoutCommit={(next) => {
          persistUi({
            builder_left_ratio: next.left,
            builder_right_ratio: next.right,
          });
        }}
        onSourceListRatioChange={(list) => {
          builderSourceListRatioRef.current = list;
          setBuilderSourceListRatio(list);
        }}
        onSourceListRatioCommit={(list) => {
          persistUi({
            builder_source_list_ratio: list,
          });
        }}
        onNotesRatioChange={(notes) => {
          builderSourceNotesRatioRef.current = notes;
          setBuilderSourceNotesRatio(notes);
        }}
        onNotesRatioCommit={(notes) => {
          persistUi({
            builder_source_notes_ratio: notes,
          });
        }}
        onUserPromptChange={(value) => {
          builderUserPromptRef.current = value;
          setBuilderUserPrompt(value);
          persistUi({
            builder_user_prompt: value,
          });
        }}
        onContextTokensChange={(value) => {
          builderContextTokensRef.current = value;
          setBuilderContextTokens(value);
          persistUi({
            builder_context_tokens: value,
          });
        }}
        onSourceNotesChange={(notes) => {
          builderSourceNotesRef.current = notes;
          setBuilderSourceNotes(notes);
          persistUi({
            builder_source_notes: notes,
          });
        }}
        onSourceSelectionChange={(next) => {
          builderSelectedSourceRef.current = next.selected;
          builderSelectedVersionsRef.current = next.versions;
          builderEnabledSourcesRef.current = next.enabled;
          setBuilderSelectedSource(next.selected);
          setBuilderSelectedVersions(next.versions);
          setBuilderEnabledSources(next.enabled);
          persistUi({
            builder_selected_source: next.selected,
            builder_selected_versions: next.versions,
            builder_enabled_sources: next.enabled,
          });
        }}
        onGraphsReload={reloadGraphs}
        onOpenCompare={() => navigateFlags({ compareOpen: true })}
        onClose={() => navigateFlags({ builderOpen: false })}
      />

      <InspectorWindow
        open={inspectorOpen}
        initialRunId={inspectorRunId}
        onClose={() => navigateFlags({ inspectorOpen: false })}
      />

      <GraphBrowserDialog
        open={graphBrowserOpen}
        graphs={graphOptions}
        selectedGraphPath={selectedGraphPath}
        onSelect={(path) => {
          if (!path) {
            navigateFlags({ graphBrowserOpen: false });
            return;
          }
          diagnoseGraphPathRef.current = path;
          setDiagnoseGraphPath(path);
          navigateFlags({ graphBrowserOpen: false, diagnoseOpen: true });
        }}
        onClose={() => navigateFlags({ graphBrowserOpen: false })}
      />
      <PatientContextWindow
        open={patientContextOpen}
        patients={patients}
        selectedSignalId={contextSignalId}
        listRatio={patientListRatio}
        docsRatio={patientDocsRatio}
        onLayoutChange={(next) => {
          patientListRatioRef.current = next.list;
          patientDocsRatioRef.current = next.docs;
          setPatientListRatio(next.list);
          setPatientDocsRatio(next.docs);
        }}
        onLayoutCommit={(next) => {
          patientListRatioRef.current = next.list;
          patientDocsRatioRef.current = next.docs;
          setPatientListRatio(next.list);
          setPatientDocsRatio(next.docs);
          if (!uiPreferencesReady) {
            return;
          }
          persistUi({
            patient_list_ratio: next.list,
            patient_docs_ratio: next.docs,
          });
        }}
        onSelectSignal={setContextSignalId}
        onUploadSignal={onUploadSignal}
        onRefresh={refreshSignalCatalog}
        onAnnotationsSaved={() => setAnnotationsRevision((current) => current + 1)}
        onClose={() => navigateFlags({ patientContextOpen: false })}
      />
      {uploadReports ? (
        <UploadReportDialog reports={uploadReports} onClose={() => setUploadReports(null)} />
      ) : null}
      <DiagnosisReasoningWindow
        open={diagnosisReasoningOpen}
        graphPath={evaluationSource ? null : selectedGraphPath}
        signalId={evaluationSource?.signalId ?? selectedSignalId}
        delineationStrategy={selectedDelineationStrategy || undefined}
        windowStartSample={windowStartSample}
        windowEndSample={windowEndSample}
        savedLog={evaluationSource ? null : reasoningLog}
        runPath={evaluationSource?.runPath ?? null}
        evaluationSource={evaluationSource}
        contextTokens={reasoningContextTokens}
        leftRatio={builderLeftRatio}
        rightRatio={builderRightRatio}
        onLayoutChange={(next) => {
          builderLeftRatioRef.current = next.left;
          builderRightRatioRef.current = next.right;
          setBuilderLeftRatio(next.left);
          setBuilderRightRatio(next.right);
        }}
        onLayoutCommit={(next) => {
          builderLeftRatioRef.current = next.left;
          builderRightRatioRef.current = next.right;
          setBuilderLeftRatio(next.left);
          setBuilderRightRatio(next.right);
          if (!uiPreferencesReady) {
            return;
          }
          persistUi({
            builder_left_ratio: next.left,
            builder_right_ratio: next.right,
          });
        }}
        onLog={setReasoningLog}
        onFinished={onDiagnosisReasoningFinished}
        onContextTokensChange={(value) => {
          reasoningContextTokensRef.current = value;
          setReasoningContextTokens(value);
          persistUi({
            reasoning_context_tokens: value,
          });
        }}
        requestedJobId={evaluationSource ? null : reasoningRequestedJobId}
        hideDeveloperControls={hideGroundTruth || Boolean(evaluationSource)}
        onClose={() => {
          if (evaluationReturn) {
            setEvaluationReturn(false);
            setEvaluationSource(null);
            navigateFlags({ diagnosisReasoningOpen: false, evaluationOpen: true });
            return;
          }
          navigateFlags({ diagnosisReasoningOpen: false });
        }}
      />
      <DiagnosisViewer
        open={diagnosisViewerOpen}
        log={reasoningLog}
        focusDiagnosis={motivationDiagnosis}
        topInset={SOURCE_VIEWER_TOP_INSET}
        leftPaneWidth={paneTrackWidth(leftPaneRatio, viewportWidth)}
        maximizedLeftInset={sourceViewerMaximizedLeftInset}
        maximizedRightInset={sourceViewerMaximizedRightInset}
        maximizeRequestToken={diagnosisViewerMaximizeToken}
        onReportLink={onReportLink}
        ruleViews={ruleViews}
        signal={displaySignal}
        heartbeatIntervals={heartbeatIntervals}
        graph={graph}
        sources={sourceMap}
        plotFollow={plotFollow}
        hideGroundTruth={hideGroundTruth}
        interactionHoverOverlays={hoverTraceOverlays}
        interactionPinnedOverlays={pinnedTraceOverlays}
        indexGuideOverlays={indexGuideOverlays}
        windowStartSample={windowStartSample}
        onOpenSource={(sourceId) => { void onOpenSourceViewer(sourceId); }}
        live={liveSessionId ? { tokensUsed: liveSession.tokensUsed, tokenCap: liveSession.tokenCap } : null}
        graphPath={selectedGraphPath}
        patientId={diagnosePatientId}
        signalId={selectedSignalId}
        delineationStrategy={selectedDelineationStrategy || undefined}
        windowEndSample={windowEndSample}
        onMissingInfoApplied={(result) => {
          if (selectedGraphPath && selectedSignalId) {
            setDiagnosisPatientValues({
              signalId: selectedSignalId,
              graphPath: selectedGraphPath,
              values: result.values,
            });
          }
          applyEvaluationResult(result.evaluation, { resetPins: false });
          setReasoningRequestedJobId(result.runId);
          navigateFlags({ diagnosisReasoningOpen: true });
        }}
        onClose={() => {
          setDiagnosisViewerOpen(false);
          setMotivationDiagnosis(null);
        }}
      />

      <RecalcPointerCursor active={isWindowRecalc} />
    </main>
    </PatientDraftsProvider>
  );
}

export default App;
