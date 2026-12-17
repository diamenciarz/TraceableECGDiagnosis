import { useEffect, useMemo, useState } from "react";

import { SignalPlots } from "./signal/SignalPlots";
import { fetchSignalAnnotations } from "../services/api";
import type { LivePlotMode } from "../utils/livePlot";
import type {
  AnnotationsPayload,
  RuleVisualization,
  SignalDataPayload,
  SignalFocusRequest,
  SignalLeadOverlay,
  SignalPlotFollowSettings,
  SignalScrollLeadRequest,
} from "../types";
import { isUploadedPatientSignal } from "../utils/patientSignals";
import { demoDifficultyBadge } from "../utils/demoDifficulty";
import { collectRuleTraceOverlays } from "../utils/signalTrace";
import type { WikiEventBus } from "./wiki/wikiEventBus";
import type { SignalIconScale } from "../utils/uiPreferences";

type SignalMainPaneProps = {
  signalPayload: SignalDataPayload | null;
  rawSignalPayload: SignalDataPayload | null;
  selectedRule: RuleVisualization | null;
  hoverTraceOverlays: SignalLeadOverlay[];
  hoverIndexGuideOverlays: SignalLeadOverlay[];
  pinnedTraceOverlays: SignalLeadOverlay[];
  focusRequest: SignalFocusRequest | null;
  scrollLeadRequest?: SignalScrollLeadRequest | null;
  plotHeight: number;
  onPlotHeightChange: (height: number) => void;
  analysisOverview?: Array<number | null>;
  analysisNSamples?: number;
  analysisSamplingRate?: number;
  analysisWindowStart?: number;
  analysisWindowEnd?: number;
  onAnalysisWindowChange?: (startSample: number, endSample: number) => void;
  onAnalysisWindowCommit?: (startSample: number, endSample: number) => void;
  analysisCachedRanges?: Array<{ start_sample: number; end_sample: number }>;
  visibleLeads?: string[] | null;
  onHideLead?: (lead: string) => void;
  onShowLead?: (lead: string) => void;
  onShowAllLeads?: () => void;
  loading?: boolean;
  comparingDelineation?: boolean;
  delineationStrategies?: string[];
  primaryDelineationStrategy?: string;
  compareDelineationStrategy?: string;
  compareDelineation?: SignalDataPayload["delineation"];
  compareHeartbeatBoundaries?: number[];
  compareDelineationLoading?: boolean;
  onDelineationStrategyChange?: (strategy: string) => void;
  onCompareDelineationStrategyChange?: (strategy: string) => void;
  onDelineationCompareClear?: () => void;
  onSwapDelineationStrategies?: () => void;
  onFollowSettingsChange?: (settings: SignalPlotFollowSettings) => void;
  livePlotMode?: LivePlotMode | null;
  followLive?: boolean;
  onFollowLiveChange?: (follow: boolean) => void;
  liveTokensUsed?: number | null;
  reasoningAuto?: boolean;
  reasoningPaused?: "off" | "token_cap" | null;
  onReasoningAutoChange?: (enabled: boolean) => void;
  liveOfferId?: string | null;
  onStartLiveReplay?: (start: LiveReplayStart) => void;
  hideGroundTruth?: boolean;
  hideDiagnosisTimeline?: boolean;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
  signalIconScale?: SignalIconScale;
  onSignalIconScaleChange?: (scale: SignalIconScale) => void;
  patientId?: string;
  annotationsRevision?: number;
};

export type LiveReplayStart = {
  record: string;
  speed: number;
  chunkSeconds: number;
  windowSeconds: number;
  reasoningIntervalSeconds: number;
  tokenCap: number | null;
  plotMode: LivePlotMode;
};

export function SignalMainPane({
  signalPayload,
  rawSignalPayload,
  selectedRule,
  hoverTraceOverlays,
  hoverIndexGuideOverlays,
  pinnedTraceOverlays,
  focusRequest,
  scrollLeadRequest = null,
  plotHeight,
  onPlotHeightChange,
  analysisOverview,
  analysisNSamples,
  analysisSamplingRate,
  analysisWindowStart,
  analysisWindowEnd,
  onAnalysisWindowChange,
  onAnalysisWindowCommit,
  analysisCachedRanges = [],
  visibleLeads = null,
  onHideLead,
  onShowLead,
  onShowAllLeads,
  loading = false,
  comparingDelineation = false,
  delineationStrategies = [],
  primaryDelineationStrategy,
  compareDelineationStrategy,
  compareDelineation,
  compareHeartbeatBoundaries,
  compareDelineationLoading = false,
  onDelineationStrategyChange,
  onCompareDelineationStrategyChange,
  onDelineationCompareClear,
  onSwapDelineationStrategies,
  onFollowSettingsChange,
  livePlotMode = null,
  followLive = false,
  onFollowLiveChange,
  liveTokensUsed = null,
  reasoningAuto = true,
  reasoningPaused = null,
  onReasoningAutoChange,
  liveOfferId = null,
  onStartLiveReplay,
  hideGroundTruth = false,
  hideDiagnosisTimeline = false,
  wikiEventBus,
  wikiTabId,
  signalIconScale,
  onSignalIconScaleChange,
  patientId = "",
  annotationsRevision = 0,
}: SignalMainPaneProps) {
  const ruleTraceOverlays = useMemo(
    () => collectRuleTraceOverlays(selectedRule),
    [selectedRule],
  );
  const demoBadge = hideGroundTruth ? null : demoDifficultyBadge(rawSignalPayload?.labels);
  const plotSignalId = rawSignalPayload?.signal_id || signalPayload?.signal_id || "";
  const [annotations, setAnnotations] = useState<AnnotationsPayload | null>(null);

  useEffect(() => {
    if (!patientId || !isUploadedPatientSignal(plotSignalId)) {
      setAnnotations(null);
      return;
    }
    let cancelled = false;
    fetchSignalAnnotations(patientId, plotSignalId)
      .then((payload) => {
        if (!cancelled) {
          setAnnotations(payload);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAnnotations(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [annotationsRevision, patientId, plotSignalId]);

  return (
    <section className="signal-main-pane">
      <div className="signal-main-content">
        <div className="signal-main-plots-column">
          {demoBadge ? (
            <p className="demo-difficulty-badge" data-testid="demo-difficulty-badge">{demoBadge}</p>
          ) : null}
          {SHOW_LIVE_REPLAY_FORM && onStartLiveReplay ? (
            <LiveReplayForm offerId={liveOfferId} onStart={onStartLiveReplay} />
          ) : null}
          <SignalPlots
            signal={signalPayload}
            plotHeight={plotHeight}
            onPlotHeightChange={onPlotHeightChange}
            singleColumnMode
            visibleLeads={visibleLeads}
            onHideLead={onHideLead}
            onShowLead={onShowLead}
            onShowAllLeads={onShowAllLeads}
            ruleTraceOverlays={ruleTraceOverlays}
            interactionHoverOverlays={hoverTraceOverlays}
            indexGuideOverlays={hoverIndexGuideOverlays}
            interactionPinnedOverlays={pinnedTraceOverlays}
            focusRequest={focusRequest}
            scrollLeadRequest={scrollLeadRequest}
            analysisOverview={analysisOverview}
            analysisNSamples={analysisNSamples}
            analysisSamplingRate={analysisSamplingRate}
            analysisWindowStart={analysisWindowStart}
            analysisWindowEnd={analysisWindowEnd}
            onAnalysisWindowChange={onAnalysisWindowChange}
            onAnalysisWindowCommit={onAnalysisWindowCommit}
            analysisCachedRanges={analysisCachedRanges}
            analysisLabels={rawSignalPayload?.labels}
            annotations={annotations}
            loading={loading}
            comparingDelineation={comparingDelineation}
            delineationStrategies={delineationStrategies}
            primaryDelineationStrategy={primaryDelineationStrategy}
            compareDelineationStrategy={compareDelineationStrategy}
            compareDelineation={compareDelineation}
            compareHeartbeatBoundaries={compareHeartbeatBoundaries}
            compareDelineationLoading={compareDelineationLoading}
            onDelineationStrategyChange={onDelineationStrategyChange}
            onCompareDelineationStrategyChange={onCompareDelineationStrategyChange}
            onDelineationCompareClear={onDelineationCompareClear}
            onSwapDelineationStrategies={onSwapDelineationStrategies}
            onFollowSettingsChange={onFollowSettingsChange}
            livePlotMode={livePlotMode}
            followLive={followLive}
            onFollowLiveChange={onFollowLiveChange}
            liveTokensUsed={liveTokensUsed}
            reasoningAuto={reasoningAuto}
            reasoningPaused={reasoningPaused}
            onReasoningAutoChange={onReasoningAutoChange}
            hideGroundTruth={hideGroundTruth}
            hideDiagnosisTimeline={hideDiagnosisTimeline}
            wikiEventBus={wikiEventBus}
            wikiTabId={wikiTabId}
            iconScale={signalIconScale}
            onIconScaleChange={onSignalIconScaleChange}
          />
        </div>
      </div>
    </section>
  );
}

// Hidden for the demo; set to true to bring back the live replay controls.
export const SHOW_LIVE_REPLAY_FORM = false;

function LiveReplayForm({
  offerId,
  onStart,
}: {
  offerId?: string | null;
  onStart: (start: LiveReplayStart) => void;
}) {
  const [record, setRecord] = useState("");
  const [speed, setSpeed] = useState(1);
  const [chunkSeconds, setChunkSeconds] = useState(2);
  const windowSeconds = 10;
  const reasoningIntervalSeconds = 10;
  const [tokenCap, setTokenCap] = useState("");
  const [plotMode, setPlotMode] = useState<LivePlotMode>("scroll");

  return (
    <form
      className="live-replay-form"
      data-testid="live-replay-form"
      onSubmit={(event) => {
        event.preventDefault();
        const trimmed = record.trim();
        if (!trimmed) {
          return;
        }
        const cap = tokenCap.trim();
        onStart({
          record: trimmed,
          speed,
          chunkSeconds,
          windowSeconds,
          reasoningIntervalSeconds,
          tokenCap: cap === "" ? null : Number(cap),
          plotMode,
        });
      }}
    >
      <label>
        Record
        <input
          value={record}
          onChange={(event) => setRecord(event.target.value)}
          placeholder="dataset/name"
          data-testid="live-replay-record"
        />
      </label>
      <label>
        Speed
        <input
          type="number"
          min={0.1}
          step={0.1}
          value={speed}
          onChange={(event) => setSpeed(Number(event.target.value))}
          data-testid="live-replay-speed"
        />
      </label>
      <label>
        Chunk s
        <input
          type="number"
          min={0.1}
          step={0.1}
          value={chunkSeconds}
          onChange={(event) => setChunkSeconds(Number(event.target.value))}
          data-testid="live-replay-chunk"
        />
      </label>
      <p data-testid="live-replay-slot-grid">Rules and reasoning use a fixed 10 s slot grid.</p>
      <label>
        Token cap
        <input
          value={tokenCap}
          onChange={(event) => setTokenCap(event.target.value)}
          placeholder="off"
          data-testid="live-replay-token-cap"
        />
      </label>
      <label>
        Plot
        <select
          value={plotMode}
          onChange={(event) => setPlotMode(event.target.value === "sweep" ? "sweep" : "scroll")}
          data-testid="live-replay-plot"
        >
          <option value="scroll">scroll</option>
          <option value="sweep">sweep</option>
        </select>
      </label>
      <button type="submit" disabled={!record.trim()}>Start live replay</button>
      {offerId ? (
        <p data-testid="live-replay-offer">{`Live recording ready: ${offerId}. Open it from the signal list.`}</p>
      ) : null}
    </form>
  );
}
