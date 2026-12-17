import { OrderedDiagnosisPanel } from "./signal/OrderedDiagnosisPanel";
import type { ReactNode } from "react";

import type {
  DiagnosisRankingEntry,
  GraphResponse,
  PatientRecord,
  PinnedCardSelection,
  PinnedTraceSelection,
  RuleVisualization,
  SignalDataPayload,
  SignalSummary,
} from "../types";
import type { BeatVerdict, StickyTraceGuide, TraceGuideKind } from "../utils/signalTrace";

/** Temporary: hide the reasoning-agent checkbox until that feature is ready again. */
const SHOW_REASONING_AGENT_TOGGLE = false; // Replaced by Apply Diagnosis Reasoning

type SharedLeftPanelProps = {
  selectedGraphPath: string;
  onOpenHome: () => void;
  onOpenGraphBrowser: () => void;
  hideKbControls?: boolean;
  graphLoaded: boolean;
  graphError?: string | null;
  signals: SignalSummary[];
  patients: PatientRecord[];
  selectedSignalId: string;
  signalPayload: SignalDataPayload | null;
  reasoningAgent: boolean;
  onReasoningAgentChange: (enabled: boolean) => void;
  isEvaluating: boolean;
  reasoningReady?: boolean;
  reasoningBlockedReason?: string;
  kbStale?: boolean;
  ruleViews: RuleVisualization[];
  selectedRuleName: string;
  onSelectedRuleNameChange: (ruleName: string) => void;
  pinnedCardSelection: PinnedCardSelection | null;
  onTraceNodeHover: (selection: PinnedTraceSelection) => void;
  onTraceNodeHoverEnd: () => void;
  onTraceIndexesHover: (
    node: PinnedTraceSelection["node"],
    kind?: TraceGuideKind,
    usedBeatIds?: number[],
    verdict?: BeatVerdict | null,
  ) => void;
  onTraceIndexesHoverEnd: () => void;
  selectedTraceGuideIds?: readonly string[];
  onToggleTraceGuide?: (guide: StickyTraceGuide, releaseAreas?: readonly StickyTraceGuide[]) => void;
  onTraceNodePin: (selection: PinnedTraceSelection) => void;
  onRuleNameClick: (ruleName: string, diagnosisName?: string) => void;
  onRuleHover?: (ruleName: string) => void;
  /** Optional diagnosis focus handlers (defaults to rule-name handlers). */
  onDiagnosisNameClick?: (diagnosisName: string) => void;
  onDiagnosisHover?: (diagnosisName: string) => void;
  onChildrenSearch?: (nodeName: string) => void;
  selectedDiagnosisName?: string;
  onClearPinnedTrace: () => void;
  errorMessage: string | null;
  loadingRules?: boolean;
  diagnosisRanking?: DiagnosisRankingEntry[] | null;
  onOpenMotivation?: (diagnosisName: string) => void;
  onOpenDiagnosisReasoning?: () => void;
  onOpenAllReasoning?: () => void;
  reasoningOverlayAvailable?: boolean;
  correctionsAvailable?: boolean;
  correctionsUnavailableReason?: string;
  diagnosisApplied?: "math" | "reasoning";
  onToggleDiagnosisApplied?: () => void;
  graph?: GraphResponse | null;
  onSideNodeClick?: (nodeName: string, diagnosisName: string) => void;
  expectedBeatCount?: number;
  heartbeatIntervals?: Array<[number, number]>;
  diagnosisPanel?: ReactNode;
};

function currentPatientLine(
  patients: PatientRecord[],
  signals: SignalSummary[],
  selectedSignalId: string,
): string {
  const recording = signals.find((item) => item.signal_id === selectedSignalId)?.label
    || selectedSignalId
    || "None";
  const named = signals.find((item) => item.signal_id === selectedSignalId)?.patient_name?.trim() || "";
  const owner = patients.find((patient) => (
    patient.datasets.some((dataset) => dataset.records.some((record) => record.signal_id === selectedSignalId))
  ));
  const patientName = named || owner?.name || "";
  return patientName && selectedSignalId ? `${patientName} · ${recording}` : recording;
}

export function SharedLeftPanel({
  selectedGraphPath,
  onOpenHome,
  onOpenGraphBrowser,
  hideKbControls = false,
  graphLoaded,
  graphError = null,
  signals,
  patients,
  selectedSignalId,
  signalPayload,
  reasoningAgent,
  onReasoningAgentChange,
  isEvaluating,
  reasoningReady = false,
  reasoningBlockedReason,
  kbStale = false,
  ruleViews,
  selectedRuleName,
  onSelectedRuleNameChange,
  pinnedCardSelection,
  onTraceNodeHover,
  onTraceNodeHoverEnd,
  onTraceIndexesHover,
  onTraceIndexesHoverEnd,
  selectedTraceGuideIds,
  onToggleTraceGuide,
  onTraceNodePin,
  onRuleNameClick,
  onRuleHover,
  onDiagnosisNameClick,
  onDiagnosisHover,
  onChildrenSearch,
  selectedDiagnosisName,
  onClearPinnedTrace,
  errorMessage,
  loadingRules = false,
  diagnosisRanking = null,
  onOpenMotivation,
  onOpenDiagnosisReasoning,
  onOpenAllReasoning,
  reasoningOverlayAvailable = false,
  correctionsAvailable,
  correctionsUnavailableReason,
  diagnosisApplied = "math",
  onToggleDiagnosisApplied,
  graph = null,
  onSideNodeClick,
  expectedBeatCount = 0,
  heartbeatIntervals = [],
  diagnosisPanel,
}: SharedLeftPanelProps) {
  return (
    <aside className="left-panel">
      <div className="left-panel-body">
      <div className="left-panel-controls">
      <div className="left-control-block">
        <div className="left-control-row">
          <button
            type="button"
            className="signal-open-button"
            data-testid="open-home"
            onClick={onOpenHome}
          >
            Home
          </button>
        </div>
      </div>

      {!hideKbControls ? (
      <div className="left-control-block">
        <div className="left-control-row">
          <span className="signal-field-label">Knowledge Base</span>
          <div className="signal-open-actions">
            <button
              type="button"
              className="signal-open-button"
              onClick={onOpenGraphBrowser}
              data-testid="graph-open-browser"
            >
              Open Knowledge Base
            </button>
          </div>
        </div>
        <p className="signal-current-label" data-testid="graph-current-label">
          {selectedGraphPath || "None"}
        </p>
      </div>
      ) : null}

      <div className="left-control-block">
        <div className="left-control-row">
          <span className="signal-field-label">Patient</span>
        </div>
        <p className="signal-current-label" data-testid="signal-current-label">
          {currentPatientLine(patients, signals, selectedSignalId)}
          {signalPayload ? (
            <span className="signal-meta-hz">Sampling: {signalPayload.sampling_rate} Hz</span>
          ) : null}
        </p>
      </div>

      {SHOW_REASONING_AGENT_TOGGLE && (
        <label className="signal-field-label" htmlFor="shared-reasoning-agent">
          <input
            id="shared-reasoning-agent"
            type="checkbox"
            checked={reasoningAgent}
            onChange={(event) => onReasoningAgentChange(event.target.checked)}
            data-testid="reasoning-agent-toggle"
          />
          {" "}Reasoning agent
        </label>
      )}

      {isEvaluating && !loadingRules && (
        <p className="signal-meta-hz">Evaluating rules...</p>
      )}

      {!graphLoaded && selectedGraphPath && (
        <p className="signal-warning">
          {graphError
            ? `Failed to load graph: ${graphError}`
            : "Selected graph could not be loaded by backend."}
        </p>
      )}
      </div>

      {diagnosisPanel ?? (
      <OrderedDiagnosisPanel
        ruleViews={ruleViews}
        selectedRuleName={selectedRuleName}
        onSelectedRuleNameChange={onSelectedRuleNameChange}
        pinnedCardSelection={pinnedCardSelection}
        onTraceNodeHover={onTraceNodeHover}
        onTraceNodeHoverEnd={onTraceNodeHoverEnd}
        onTraceIndexesHover={onTraceIndexesHover}
        onTraceIndexesHoverEnd={onTraceIndexesHoverEnd}
        selectedTraceGuideIds={selectedTraceGuideIds}
        onToggleTraceGuide={onToggleTraceGuide}
        onTraceNodePin={onTraceNodePin}
        onRuleNameClick={onRuleNameClick}
        onRuleHover={onRuleHover}
        onDiagnosisNameClick={onDiagnosisNameClick}
        onDiagnosisHover={onDiagnosisHover}
        onChildrenSearch={onChildrenSearch}
        selectedDiagnosisName={selectedDiagnosisName}
        onClearPinnedTrace={onClearPinnedTrace}
        loading={loadingRules}
        diagnosisRanking={diagnosisRanking}
        onOpenMotivation={onOpenMotivation}
        onOpenDiagnosisReasoning={onOpenDiagnosisReasoning}
        reasoningReady={reasoningReady}
        reasoningBlockedReason={reasoningBlockedReason}
        kbStale={kbStale}
        onOpenAllReasoning={onOpenAllReasoning}
        reasoningOverlayAvailable={reasoningOverlayAvailable}
        correctionsAvailable={correctionsAvailable}
        correctionsUnavailableReason={correctionsUnavailableReason}
        diagnosisApplied={diagnosisApplied}
        onToggleDiagnosisApplied={onToggleDiagnosisApplied}
        graph={graph}
        reasoningAgent={reasoningAgent}
        onSideNodeClick={onSideNodeClick}
        expectedBeatCount={expectedBeatCount}
        heartbeatIntervals={heartbeatIntervals}
      />
      )}

      {errorMessage && <p className="signal-error">{errorMessage}</p>}
      </div>
    </aside>
  );
}