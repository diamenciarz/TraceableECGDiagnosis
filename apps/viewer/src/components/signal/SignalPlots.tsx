import { scaleLinear } from "d3";
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ChangeEvent, type CSSProperties, type PointerEvent, type ReactNode } from "react";

import { domainFromZoomFractions, lockedXZoomFractions, recordingTimeSeconds, remapDomainAcrossWindows } from "../../analysisWindow";
import {
  layoutLiveSweep,
  liveWindowAtEdge,
  sweepCursorSample,
  sweepGapSamples,
  type LivePlotMode,
} from "../../utils/livePlot";
import { PaneLoadingBar } from "../PaneLoadingBar";
import { PaneSplit } from "../PaneSplit";
import { AnalysisWindowSlider } from "./AnalysisWindowSlider";
import { DiagnosisTimeline } from "./DiagnosisTimeline";
import { SignalLabelsStrip } from "./SignalLabelsStrip";
import {
  LeadPlot,
  type ExternalZoomFrame,
  type LeadDragPreview,
  type LeadViewportCommand,
} from "./LeadPlot";
import {
  DELINEATION_ICON_SCALES,
  DELINEATION_MARKER_SIZE,
  DEFAULT_SIGNAL_ICON_SCALE,
  TRACE_ALIGNED_MARKER_SIZE,
  type SignalIconScale,
} from "./signalIconScale";
import {
  DIAGNOSIS_TIMELINE_COLLAPSE_PX,
  DIAGNOSIS_TIMELINE_DEFAULT_HEIGHT,
  absoluteToWindowLocal,
  SIGNAL_PLOT_MARGIN_LEFT,
  snapDiagnosisTimelineHeight,
  windowLocalToAbsolute,
} from "../../utils/diagnosisTimeline";
import { WIKI_SIGNAL_TAB_ID } from "../wiki/wikiTabs";
import type { WikiEventBus } from "../wiki/wikiEventBus";
import {
  DELINEATION_COLOR_P,
  DELINEATION_COLOR_Q,
  DELINEATION_COLOR_R,
  DELINEATION_COLOR_S,
  DELINEATION_COLOR_T,
  type DelineationWave,
} from "../../utils/delineationMarkers";
import type {
  AnnotationsPayload,
  SignalDataPayload,
  SignalDelineationPayload,
  RrWidthBracket,
  SignalFocusRequest,
  SignalLeadOverlay,
  SignalPlotFollowSettings,
  SignalScrollLeadRequest,
} from "../../types";
import { annotationEventOverlays, annotationRangeOverlays } from "../../utils/annotations";
import {
  buildDelineationMarkersForLeadPlot,
  buildEcgPaperGrid,
  buildSignalSampleSeries,
  computeSignalBaseYDomains,
  waveLine,
  svgGlyphInverseScaleX,
  toWindowLocalSample,
  viewTransformForLeadPlot,
} from "./signalLeadPlotShared";
import { heartbeatIntervalsFromBoundaries } from "../../utils/signalTrace";
import { DelineationStrategyBox } from "./DelineationStrategyBox";
import { overlaysFromInteraction, visibleLeadInteractionMarks } from "../../utils/interactionMarks";
import {
  EMPTY_SIGNAL_LABELS,
  normalizeSignalLabels,
  regionBoundaryCaptions,
  territoriesForLead,
  visibleEventsForDomain,
  visibleRegionsForLead,
} from "../../utils/signalLabels";
import {
  PLOT_MIN_Y_SPAN,
  clamp,
  clampYDomain,
  normalizeDomain,
} from "../../utils/plotGeometry";

export { steArrowVoltages, steBarPath } from "./LeadPlot";

type SignalPlotsProps = {
  signal: SignalDataPayload | null;
  plotHeight?: number;
  onPlotHeightChange?: (height: number) => void;
  singleColumnMode?: boolean;
  /** Optional depth-aware overlays from the full selected-rule prediction tree. */
  ruleTraceOverlays?: SignalLeadOverlay[];
  interactionHoverOverlays?: SignalLeadOverlay[];
  indexGuideOverlays?: SignalLeadOverlay[];
  interactionPinnedOverlays?: SignalLeadOverlay[];
  focusRequest?: SignalFocusRequest | null;
  scrollLeadRequest?: SignalScrollLeadRequest | null;
  analysisOverview?: Array<number | null>;
  analysisNSamples?: number;
  analysisSamplingRate?: number;
  analysisWindowStart?: number;
  analysisWindowEnd?: number;
  onAnalysisWindowChange?: (startSample: number, endSample: number) => void;
  onAnalysisWindowCommit?: (startSample: number, endSample: number) => void;
  analysisCachedRanges?: Array<{ start_sample: number; end_sample: number }>;
  analysisLabels?: SignalDataPayload["labels"];
  annotations?: AnnotationsPayload | null;
  header?: ReactNode;
  visibleLeads?: string[] | null;
  onHideLead?: (lead: string) => void;
  onShowLead?: (lead: string) => void;
  onShowAllLeads?: () => void;
  loading?: boolean;
  comparingDelineation?: boolean;
  delineationStrategies?: string[];
  delineationStatuses?: { strategy: string; status: string; reason: string }[];
  primaryDelineationStrategy?: string;
  compareDelineationStrategy?: string;
  compareDelineation?: SignalDelineationPayload;
  compareHeartbeatBoundaries?: number[];
  compareDelineationLoading?: boolean;
  onDelineationStrategyChange?: (strategy: string) => void;
  onCompareDelineationStrategyChange?: (strategy: string) => void;
  onDelineationCompareClear?: () => void;
  onSwapDelineationStrategies?: () => void;
  onFollowSettingsChange?: (settings: SignalPlotFollowSettings) => void;
  /** Optional external zoom, pan, or reset. A new token applies once. */
  viewportCommand?: LeadViewportCommand | null;
  /** Set while the open signal is this live session. Scroll is the default. */
  livePlotMode?: LivePlotMode | null;
  followLive?: boolean;
  onFollowLiveChange?: (follow: boolean) => void;
  liveTokensUsed?: number | null;
  reasoningAuto?: boolean;
  reasoningPaused?: "off" | "token_cap" | null;
  onReasoningAutoChange?: (enabled: boolean) => void;
  hideGroundTruth?: boolean;
  hideDiagnosisTimeline?: boolean;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
  iconScale?: SignalIconScale;
  onIconScaleChange?: (scale: SignalIconScale) => void;
};

export const DEFAULT_SIGNAL_CHART_HEIGHT = 81;
const PLOT_HEIGHT_STEPS = [81, 162, 243, 486] as const;
const PLOT_HEIGHT_STEP_LABELS = ["x1", "x2", "x3", "x6"] as const;
export const DEFAULT_SIGNAL_PLOT_HEIGHT = PLOT_HEIGHT_STEPS[2];
const PLOT_MARGIN = { top: 6, right: 0, bottom: 16, left: 40 };
/** Standard ECG paper: 1 mm squares at 25 mm/s and 10 mm/mV. */
export {
  ECG_PAPER_MINOR_SECONDS,
  ECG_PAPER_MAJOR_SECONDS,
  ECG_PAPER_MINOR_MV,
  ECG_PAPER_MAJOR_MV,
} from "./signalLeadPlotShared";
const MIN_Y_SPAN = PLOT_MIN_Y_SPAN;
const HOVER_TOOLTIP_ROWS_BELOW = 3;
const PLOTS_PER_ROW = 2;
const PREFERRED_LEAD_ORDER = [
  "I", "II", "III", "aVR", "aVL", "aVF",
  "V1", "V2", "V3", "V4", "V5", "V6",
];
type Domain = [number, number];
type LeadDomainMap = Record<string, Domain>;
type LeadLockMap = Record<string, boolean>;

type NormalizedViewport = {
  centerRatio: number;
  spanRatio: number;
};

function clampDomain(domain: [number, number], fullDomain: [number, number]): [number, number] {
  const [fullStart, fullEnd] = fullDomain;
  const span = domain[1] - domain[0];
  if (span <= 1) {
    return [Math.max(fullStart, domain[0]), Math.min(fullEnd, domain[1])];
  }

  let start = domain[0];
  let end = domain[1];
  if (start < fullStart) {
    end += fullStart - start;
    start = fullStart;
  }
  if (end > fullEnd) {
    start -= end - fullEnd;
    end = fullEnd;
  }

  start = Math.max(fullStart, start);
  end = Math.min(fullEnd, end);

  if (end - start < 1) {
    return [start, Math.min(fullEnd, start + 1)];
  }

  return [start, end];
}

const FULL_VIEWPORT: NormalizedViewport = { centerRatio: 0.5, spanRatio: 1 };

function domainToViewport(domain: Domain, baseDomain: Domain): NormalizedViewport {
  const clampedDomain = clampYDomain(domain, baseDomain);
  const [baseStart, baseEnd] = normalizeDomain(baseDomain);
  const baseSpan = Math.max(MIN_Y_SPAN, baseEnd - baseStart);
  const span = Math.max(MIN_Y_SPAN, clampedDomain[1] - clampedDomain[0]);
  const center = (clampedDomain[0] + clampedDomain[1]) / 2;

  const spanRatio = clamp(span / baseSpan, MIN_Y_SPAN / baseSpan, 1);
  const halfRatio = spanRatio / 2;
  const centerRatio = clamp((center - baseStart) / baseSpan, halfRatio, 1 - halfRatio);

  return { centerRatio, spanRatio };
}

function viewportToDomain(viewport: NormalizedViewport, baseDomain: Domain): Domain {
  const [baseStart, baseEnd] = normalizeDomain(baseDomain);
  const baseSpan = Math.max(MIN_Y_SPAN, baseEnd - baseStart);
  const spanRatio = clamp(viewport.spanRatio, MIN_Y_SPAN / baseSpan, 1);
  const halfRatio = spanRatio / 2;
  const centerRatio = clamp(viewport.centerRatio, halfRatio, 1 - halfRatio);
  const span = spanRatio * baseSpan;
  const center = baseStart + centerRatio * baseSpan;

  return [center - span / 2, center + span / 2];
}

function panViewport(viewport: NormalizedViewport, dy: number, plotHeight: number): NormalizedViewport {
  const spanRatio = viewport.spanRatio;
  const deltaRatio = (dy / Math.max(1, plotHeight)) * spanRatio;
  const halfRatio = spanRatio / 2;
  return {
    spanRatio,
    centerRatio: clamp(viewport.centerRatio + deltaRatio, halfRatio, 1 - halfRatio),
  };
}

function zoomYDomainByFractions(domain: Domain, baseDomain: Domain, topFraction: number, bottomFraction: number): Domain {
  const [start, end] = domain;
  const span = Math.max(MIN_Y_SPAN, end - start);
  const topValue = end - topFraction * span;
  const bottomValue = end - bottomFraction * span;
  const [nextStart, nextEnd] = normalizeDomain([topValue, bottomValue]);
  if (nextEnd - nextStart < MIN_Y_SPAN) {
    return domain;
  }
  return clampYDomain([nextStart, nextEnd], baseDomain);
}

export const __signalPlotYDomainUtils = {
  FULL_VIEWPORT,
  clampYDomain,
  domainToViewport,
  viewportToDomain,
  panViewport,
  zoomYDomainByFractions,
};

export const __signalPlotViewTransform = viewTransformForLeadPlot;
export const __ecgPaperGrid = buildEcgPaperGrid;

export { svgGlyphInverseScaleX as __svgGlyphInverseScaleX };

function mergeRrBrackets(...groups: RrWidthBracket[][]): RrWidthBracket[] {
  const merged: RrWidthBracket[] = [];
  for (const group of groups) {
    for (const bracket of group) {
      if (!merged.some((item) => item.start === bracket.start && item.end === bracket.end)) {
        merged.push(bracket);
      }
    }
  }
  return merged;
}

const LIMB_LEAD_KEYS = ["I", "II", "III", "AVR", "AVL", "AVF"];
const PRECORDIAL_LEAD_KEYS = ["V1", "V2", "V3", "V4", "V5", "V6"];
const DELINEATION_LEGEND_ITEMS: Array<{ wave: DelineationWave; color: string }> = [
  { wave: "P", color: DELINEATION_COLOR_P },
  { wave: "Q", color: DELINEATION_COLOR_Q },
  { wave: "R", color: DELINEATION_COLOR_R },
  { wave: "S", color: DELINEATION_COLOR_S },
  { wave: "T", color: DELINEATION_COLOR_T },
];

function leadWaveClass(): string {
  return "signal-wave--black";
}

function getOrderedLeads(leadOrder: string[]): string[] {
  const preferredOrderSet = new Set(PREFERRED_LEAD_ORDER.map((lead) => lead.toUpperCase()));
  const normalizedLeadMap = new Map(leadOrder.map((lead) => [lead.toUpperCase(), lead]));
  return [
    ...PREFERRED_LEAD_ORDER.map((lead) => normalizedLeadMap.get(lead.toUpperCase())).filter((lead): lead is string => Boolean(lead)),
    ...leadOrder.filter((lead) => !preferredOrderSet.has(lead.toUpperCase())),
  ];
}

function leadNameSet(leads: string[]): Set<string> {
  return new Set(leads.map((lead) => lead.toUpperCase()));
}

function partitionLeadColumns(leads: string[]): [string[], string[]] {
  const byKey = new Map(leads.map((lead) => [lead.toUpperCase(), lead]));
  const limb = LIMB_LEAD_KEYS
    .map((key) => byKey.get(key))
    .filter((lead): lead is string => Boolean(lead));
  const precordial = PRECORDIAL_LEAD_KEYS
    .map((key) => byKey.get(key))
    .filter((lead): lead is string => Boolean(lead));
  const used = new Set([...limb, ...precordial].map((lead) => lead.toUpperCase()));
  const other = leads.filter((lead) => !used.has(lead.toUpperCase()));
  if (limb.length > 0 || precordial.length > 0) {
    return [limb, [...precordial, ...other]];
  }
  const mid = Math.ceil(leads.length / 2);
  return [leads.slice(0, mid), leads.slice(mid)];
}

function CockpitCheck({
  label,
  pressed,
  onClick,
  disabled,
  title,
  testId,
}: {
  label: string;
  pressed: boolean;
  onClick: () => void;
  disabled?: boolean;
  title?: string;
  testId?: string;
}) {
  return (
    <button
      type="button"
      className={`signal-cockpit-check ${pressed ? "is-active" : ""}`}
      onClick={onClick}
      aria-pressed={pressed}
      disabled={disabled}
      title={title}
      data-testid={testId}
    >
      <span className="signal-cockpit-box" aria-hidden="true">{pressed ? "✓" : ""}</span>
      <span className="signal-cockpit-label">{label}</span>
    </button>
  );
}

function SignalPlotSvgHost({
  iconScale,
  children,
}: {
  iconScale: number;
  children: (plotWidth: number) => ReactNode;
}) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [hostWidth, setHostWidth] = useState(980);

  useLayoutEffect(() => {
    const node = hostRef.current;
    if (!node) {
      return;
    }
    const readWidth = () => {
      const raw = node.getBoundingClientRect().width;
      if (!Number.isFinite(raw) || raw < 1) {
        return;
      }
      const width = Math.max(1, Math.round(raw));
      setHostWidth((current) => (current === width ? current : width));
      const invX = svgGlyphInverseScaleX(width, raw);
      if (Math.abs(invX - 1) < 0.01) {
        node.style.removeProperty("--signal-glyph-inv-x");
      } else {
        node.style.setProperty("--signal-glyph-inv-x", String(invX));
      }
    };
    const observer = new ResizeObserver(readWidth);
    observer.observe(node);
    readWidth();
    return () => {
      observer.disconnect();
    };
  }, []);

  return (
    <div
      ref={hostRef}
      className="signal-plot-svg-host"
      style={{ "--signal-icon-scale": String(iconScale) } as CSSProperties}
    >
      {children(hostWidth)}
    </div>
  );
}

export function SignalPlots({
  signal,
  plotHeight = DEFAULT_SIGNAL_CHART_HEIGHT,
  onPlotHeightChange,
  singleColumnMode = true,
  visibleLeads = null,
  onHideLead,
  onShowLead,
  interactionHoverOverlays = [],
  indexGuideOverlays = [],
  interactionPinnedOverlays = [],
  focusRequest = null,
  scrollLeadRequest = null,
  analysisOverview = [],
  analysisNSamples = 0,
  analysisSamplingRate,
  analysisWindowStart = 0,
  analysisWindowEnd = 0,
  onAnalysisWindowChange,
  onAnalysisWindowCommit,
  analysisCachedRanges = [],
  analysisLabels,
  annotations = null,
  header,
  loading = false,
  comparingDelineation = false,
  delineationStrategies = [],
  delineationStatuses = [],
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
  viewportCommand = null,
  livePlotMode = null,
  followLive = false,
  onFollowLiveChange,
  liveTokensUsed = null,
  reasoningAuto = true,
  reasoningPaused = null,
  onReasoningAutoChange,
  hideGroundTruth = false,
  hideDiagnosisTimeline = false,
  wikiEventBus,
  wikiTabId = WIKI_SIGNAL_TAB_ID,
  iconScale: iconScaleProp,
  onIconScaleChange,
}: SignalPlotsProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const plotsScrollAreaRef = useRef<HTMLDivElement | null>(null);
  const cardRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const viewportIdentityRef = useRef<{ signalId: string | null; sampleCount: number }>({
    signalId: null,
    sampleCount: 0,
  });
  const [plotWidth, setPlotWidth] = useState(980);

  const sampleCount = signal?.lead_order.length ? signal.data[signal.lead_order[0]].length : 0;
  const fullDomain = useMemo<Domain>(
    () => [0, Math.max(1, sampleCount - 1)],
    [sampleCount],
  );

  const [globalXDomain, setGlobalXDomain] = useState<Domain>(fullDomain);
  const [localXDomains, setLocalXDomains] = useState<LeadDomainMap>({});
  const [globalYViewport, setGlobalYViewport] = useState<NormalizedViewport>(FULL_VIEWPORT);
  const [localYDomains, setLocalYDomains] = useState<LeadDomainMap>({});
  const [xLockByLead, setXLockByLead] = useState<LeadLockMap>({});
  const [yLockByLead, setYLockByLead] = useState<LeadLockMap>({});
  const [dragFrame, setDragFrame] = useState<LeadDragPreview | null>(null);
  const [showDelineation, setShowDelineation] = useState(true);
  const [showHeartbeatBoundaries, setShowHeartbeatBoundaries] = useState(true);
  const [showDiagnosisLabels, setShowDiagnosisLabels] = useState(false);
  const [showGroundTruthDelineation, setShowGroundTruthDelineation] = useState(true);
  const [showRegionLabels, setShowRegionLabels] = useState(true);
  const [showEventLabels, setShowEventLabels] = useState(true);
  const [showTerritoryLabels, setShowTerritoryLabels] = useState(true);
  const [internalIconScale, setInternalIconScale] = useState<SignalIconScale>(DEFAULT_SIGNAL_ICON_SCALE);
  const delineationIconScale = iconScaleProp ?? internalIconScale;
  const setDelineationIconScale = (scale: SignalIconScale) => {
    if (onIconScaleChange) {
      onIconScaleChange(scale);
    } else {
      setInternalIconScale(scale);
    }
  };
  useEffect(() => {
    onFollowSettingsChange?.({
      showHeartbeats: showHeartbeatBoundaries,
      showDelineation,
      showGroundTruth: showGroundTruthDelineation && !hideGroundTruth,
      plotHeight,
      iconScale: delineationIconScale,
    });
  }, [
    delineationIconScale,
    hideGroundTruth,
    onFollowSettingsChange,
    plotHeight,
    showDelineation,
    showGroundTruthDelineation,
    showHeartbeatBoundaries,
  ]);
  const [timelineHeight, setTimelineHeight] = useState(0);
  const [plotsHidden, setPlotsHidden] = useState(false);
  const [timelineDragging, setTimelineDragging] = useState(false);
  const [timelineXLocked, setTimelineXLocked] = useState(true);
  const [timelineLocalDomain, setTimelineLocalDomain] = useState<Domain | null>(null);
  const topPanelRef = useRef<HTMLDivElement | null>(null);
  const timelineDragRef = useRef<{ startY: number; lastY: number; startHeight: number; maxHeight: number } | null>(null);

  const labels = useMemo(
    () => (hideGroundTruth ? EMPTY_SIGNAL_LABELS : normalizeSignalLabels(signal?.labels)),
    [hideGroundTruth, signal?.labels],
  );
  const jsonLabels = useMemo(
    () => (hideGroundTruth ? EMPTY_SIGNAL_LABELS : normalizeSignalLabels(analysisLabels ?? signal?.labels)),
    [analysisLabels, hideGroundTruth, signal?.labels],
  );
  const annotationRegions = useMemo(
    () => annotationRangeOverlays(annotations?.ranges ?? []),
    [annotations],
  );
  const annotationEvents = useMemo(
    () => annotationEventOverlays(annotations?.events ?? []),
    [annotations],
  );
  const hasDiagnosisLabels = jsonLabels.diagnoses.length > 0;
  const hasRegionLabels = jsonLabels.regions.length > 0;
  const hasEventLabels = jsonLabels.events.length > 0;
  const hasTerritoryLabels = jsonLabels.territories.length > 0;
  const hasGroundTruthDelineation = Object.keys(jsonLabels.delineation ?? {}).length > 0;

  const availableLeads = useMemo(() => {
    if (!signal) return [];
    return getOrderedLeads(signal.lead_order);
  }, [signal]);

  const displayLeads = useMemo(() => {
    if (visibleLeads == null) {
      return availableLeads;
    }
    const allowed = leadNameSet(visibleLeads);
    return availableLeads.filter((lead) => allowed.has(lead.toUpperCase()));
  }, [availableLeads, visibleLeads]);

  const baseYDomains = useMemo(() => {
    if (!signal) return {};
    return computeSignalBaseYDomains(signal);
  }, [signal]);

  const leadRowByLead = useMemo<Record<string, number>>(() => {
    if (!signal) return {};
    const next: Record<string, number> = {};
    const rowSpan = singleColumnMode ? 1 : PLOTS_PER_ROW;
    for (let index = 0; index < displayLeads.length; index += 1) {
      next[displayLeads[index]] = Math.floor(index / rowSpan);
    }
    return next;
  }, [displayLeads, signal, singleColumnMode]);

  const chartHeight = Math.max(DEFAULT_SIGNAL_CHART_HEIGHT, plotHeight);
  const samplingFrequency = Math.max(1, signal?.sampling_rate ?? 1);
  const plotHeightStepIndex = useMemo(() => {
    let nearestIndex = 0;
    let smallestDistance = Number.POSITIVE_INFINITY;
    PLOT_HEIGHT_STEPS.forEach((step, index) => {
      const distance = Math.abs(step - plotHeight);
      if (distance < smallestDistance) {
        smallestDistance = distance;
        nearestIndex = index;
      }
    });
    return nearestIndex;
  }, [plotHeight]);
  const plotHeightStepLabel = PLOT_HEIGHT_STEP_LABELS[plotHeightStepIndex] ?? "x1";
  const delineationIconScaleIndex = Math.max(0, DELINEATION_ICON_SCALES.indexOf(delineationIconScale));
  const delineationMarkerSize = DELINEATION_MARKER_SIZE * delineationIconScale;
  const traceAlignedMarkerSize = TRACE_ALIGNED_MARKER_SIZE * delineationIconScale;
  const visibleLeadKeys = leadNameSet(displayLeads);
  const [limbLeadColumn, precordialLeadColumn] = partitionLeadColumns(availableLeads);

  useEffect(() => {
    if (!signal) {
      viewportIdentityRef.current = { signalId: null, sampleCount: 0 };
      setGlobalXDomain(fullDomain);
      setLocalXDomains({});
      setGlobalYViewport(FULL_VIEWPORT);
      setLocalYDomains({});
      setXLockByLead({});
      setYLockByLead({});
      setDragFrame(null);
      return;
    }

    const previous = viewportIdentityRef.current;
    const sameRecording = previous.signalId === signal.signal_id;
    viewportIdentityRef.current = { signalId: signal.signal_id, sampleCount };

    if (sameRecording && previous.sampleCount === sampleCount && sampleCount > 0) {
      setGlobalXDomain((current) => {
        const next = clampDomain(current, fullDomain);
        return next[0] === current[0] && next[1] === current[1] ? current : next;
      });
      setLocalXDomains((current) => {
        const next: LeadDomainMap = {};
        let changed = false;
        for (const [lead, domain] of Object.entries(current)) {
          const clamped = clampDomain(domain, fullDomain);
          next[lead] = clamped[0] === domain[0] && clamped[1] === domain[1] ? domain : clamped;
          if (next[lead] !== domain) {
            changed = true;
          }
        }
        return changed ? next : current;
      });
      return;
    }

    if (sameRecording && previous.sampleCount > 1 && sampleCount > 1) {
      const previousFull: Domain = [0, Math.max(1, previous.sampleCount - 1)];
      setGlobalXDomain((current) => clampDomain(
        remapDomainAcrossWindows(current, previousFull, fullDomain),
        fullDomain,
      ));
      setLocalXDomains((current) => {
        const next: LeadDomainMap = {};
        for (const [lead, domain] of Object.entries(current)) {
          next[lead] = clampDomain(
            remapDomainAcrossWindows(domain, previousFull, fullDomain),
            fullDomain,
          );
        }
        return next;
      });
      return;
    }

    const nextXLocks: LeadLockMap = {};
    const nextYLocks: LeadLockMap = {};
    for (const lead of signal.lead_order) {
      nextXLocks[lead] = true;
      nextYLocks[lead] = false;
    }

    setGlobalXDomain(fullDomain);
    setLocalXDomains({});
    setGlobalYViewport(FULL_VIEWPORT);
    setLocalYDomains({});
    setXLockByLead(nextXLocks);
    setYLockByLead(nextYLocks);
    setDragFrame(null);
  }, [baseYDomains, signal, sampleCount]);

  useEffect(() => {
    setShowDelineation(true);
    setShowHeartbeatBoundaries(true);
    setTimelineHeight(0);
    setPlotsHidden(false);
    setTimelineXLocked(true);
    setTimelineLocalDomain(null);
  }, [signal?.signal_id]);

  function applyTimelineSplitHeight(nextHeight: number, maxHeight: number, snap: boolean) {
    const ceiling = Math.max(0, maxHeight);
    const clamped = Math.min(Math.max(nextHeight, 0), ceiling);
    const height = snap ? snapDiagnosisTimelineHeight(clamped, ceiling) : clamped;
    if (height <= 0) {
      setTimelineHeight(0);
      setPlotsHidden(false);
      return;
    }
    if (ceiling > 0 && height >= ceiling) {
      setTimelineHeight(ceiling);
      setPlotsHidden(true);
      return;
    }
    setTimelineHeight(height);
    setPlotsHidden(false);
  }

  const heartbeatBoundarySamples = useMemo(() => {
    if (!showHeartbeatBoundaries) {
      return [];
    }
    const raw = Array.isArray(signal?.heartbeat_boundaries) ? signal.heartbeat_boundaries : [];
    return Array.from(new Set(
      raw
        .map((value) => toWindowLocalSample(Number(value), sampleCount, analysisWindowStart))
        .filter((value): value is number => value !== null && value > 0 && value < sampleCount),
    )).sort((left, right) => left - right);
  }, [analysisWindowStart, sampleCount, showHeartbeatBoundaries, signal?.heartbeat_boundaries]);

  useEffect(() => {
    if (!signal || !focusRequest) {
      return;
    }

    const nextDomain = clampDomain([focusRequest.start, focusRequest.end], fullDomain);
    setGlobalXDomain(nextDomain);
    setLocalXDomains({});
  }, [focusRequest, fullDomain, signal]);

  useEffect(() => {
    if (!scrollLeadRequest || plotsHidden) {
      return;
    }
    const area = plotsScrollAreaRef.current;
    const card = cardRefs.current[scrollLeadRequest.lead];
    if (!area || !card) {
      return;
    }
    const areaRect = area.getBoundingClientRect();
    const cardRect = card.getBoundingClientRect();
    if (!Number.isFinite(areaRect.top) || !Number.isFinite(cardRect.top)) {
      return;
    }
    area.scrollTop += cardRect.top - areaRect.top;
  }, [plotsHidden, scrollLeadRequest]);

  useLayoutEffect(() => {
    const root = containerRef.current;
    if (!root) {
      return;
    }

    const readWidth = () => {
      const raw = root.getBoundingClientRect().width;
      if (!Number.isFinite(raw) || raw < 1) {
        return;
      }
      const width = Math.max(1, Math.round(raw));
      setPlotWidth((current) => (current === width ? current : width));
    };

    const observer = new ResizeObserver(readWidth);
    observer.observe(root);
    const signalsPanel = root.closest(".main-panel-signals");
    if (signalsPanel) {
      observer.observe(signalsPanel);
    }
    readWidth();
    return () => {
      observer.disconnect();
    };
  }, [displayLeads.length, singleColumnMode]);

  function isLeadXLocked(lead: string): boolean {
    return xLockByLead[lead] !== false;
  }

  function isLeadYLocked(lead: string): boolean {
    return yLockByLead[lead] === true;
  }

  function getLeadXDomain(lead: string): Domain {
    return isLeadXLocked(lead) ? globalXDomain : (localXDomains[lead] ?? globalXDomain);
  }

  function getLeadYDomain(lead: string): Domain {
    const baseDomain = baseYDomains[lead] ?? [-1, 1];
    if (isLeadYLocked(lead)) {
      return viewportToDomain(globalYViewport, baseDomain);
    }
    return localYDomains[lead] ?? baseDomain;
  }

  function commitLeadX(lead: string, domain: Domain) {
    const next = clampDomain(domain, fullDomain);
    if (isLeadXLocked(lead)) {
      setGlobalXDomain(next);
      return;
    }
    setLocalXDomains((current) => ({ ...current, [lead]: next }));
  }

  function commitLeadY(lead: string, domain: Domain) {
    const base = baseYDomains[lead] ?? [-1, 1];
    if (isLeadYLocked(lead)) {
      setGlobalYViewport(domainToViewport(domain, base));
      return;
    }
    setLocalYDomains((current) => ({ ...current, [lead]: clampYDomain(domain, base) }));
  }

  function resetAllLeadViews() {
    setGlobalXDomain(fullDomain);
    setLocalXDomains({});
    setGlobalYViewport(FULL_VIEWPORT);
    setLocalYDomains({});
    setDragFrame(null);
  }

  function onLeadDragPreview(preview: LeadDragPreview) {
    if (preview.phase === "end" || preview.mode == null || preview.mode === "pan") {
      setDragFrame((current) => (current && current.plotKey === preview.plotKey ? null : current));
      return;
    }
    setDragFrame(preview);
  }

  function externalZoomFor(
    plotKey: string,
    lead: string,
    xLocked: boolean,
    yLocked: boolean,
  ): ExternalZoomFrame | null {
    const frame = dragFrame;
    if (!frame || frame.phase !== "move" || frame.mode == null || frame.mode === "pan") {
      return null;
    }
    if (frame.plotKey === plotKey) {
      return null;
    }
    const shadeX = (frame.mode === "x" || frame.mode === "xy") && (frame.xLocked ? xLocked : frame.lead === lead);
    const shadeY = (frame.mode === "y" || frame.mode === "xy") && (frame.yLocked ? yLocked : frame.lead === lead);
    if (!shadeX && !shadeY) {
      return null;
    }
    const mode = shadeX && shadeY ? "xy" : shadeX ? "x" : "y";
    return {
      mode,
      x0: frame.x0,
      x1: frame.x1,
      y0: frame.y0,
      y1: frame.y1,
      shadeX,
      shadeY,
    };
  }

  const waveformPlots = useMemo(() => {
    if (!signal || plotsHidden) return [];
    const windowLength = Math.max(0, analysisWindowEnd - analysisWindowStart);
    const sweep = Boolean(
      livePlotMode === "sweep"
      && windowLength > 0
      && liveWindowAtEdge(analysisWindowEnd, analysisNSamples),
    );
    const cursor = sweep ? sweepCursorSample(analysisNSamples, windowLength) : null;
    const gap = sweepGapSamples(analysisSamplingRate ?? samplingFrequency);

    return displayLeads.map((lead) => {
      const values = signal.data[lead] ?? [];
      const fullYDomain = baseYDomains[lead] ?? [-1, 1];
      const points = buildSignalSampleSeries(values, fullDomain);
      const fullXScale = scaleLinear().domain(fullDomain).range([PLOT_MARGIN.left, plotWidth - PLOT_MARGIN.right]);
      const fullYScale = scaleLinear().domain(fullYDomain).range([chartHeight - PLOT_MARGIN.bottom, PLOT_MARGIN.top]);
      const pathBuilder = waveLine(
        (item) => fullXScale(item[0]),
        (item) => fullYScale(item[1] as number),
      );
      const path = sweep
        ? layoutLiveSweep(points, analysisWindowStart, windowLength, analysisNSamples, gap)
            .map((segment) => pathBuilder(segment) ?? "")
            .filter(Boolean)
            .join(" ")
        : (pathBuilder(points) ?? "");

      return {
        lead,
        waveClass: leadWaveClass(),
        values,
        path,
        fullXScale,
        fullYScale,
        fullYDomain,
        liveCursorSample: cursor,
      };
    });
  }, [
    analysisNSamples,
    analysisSamplingRate,
    analysisWindowEnd,
    analysisWindowStart,
    baseYDomains,
    chartHeight,
    displayLeads,
    fullDomain,
    livePlotMode,
    plotWidth,
    plotsHidden,
    samplingFrequency,
    signal,
  ]);

  const leadPlots = useMemo(() => {
    const heartbeatIntervals = heartbeatIntervalsFromBoundaries(signal?.heartbeat_boundaries, sampleCount);

    return waveformPlots.map((plot) => {
      const xDomain = getLeadXDomain(plot.lead);
      const yDomain = getLeadYDomain(plot.lead);
      const xScale = scaleLinear().domain(xDomain).range([PLOT_MARGIN.left, plotWidth - PLOT_MARGIN.right]);
      const yScale = scaleLinear().domain(yDomain).range([chartHeight - PLOT_MARGIN.bottom, PLOT_MARGIN.top]);
      const pinnedOverlay = overlaysFromInteraction(plot.lead, interactionPinnedOverlays);
      const hoverOverlay = overlaysFromInteraction(plot.lead, interactionHoverOverlays);
      const indexGuideOverlay = overlaysFromInteraction(plot.lead, indexGuideOverlays);
      const interactionMarks = visibleLeadInteractionMarks(
        plot.lead,
        interactionHoverOverlays,
        interactionPinnedOverlays,
        indexGuideOverlays,
        heartbeatIntervals,
      );
      const visibleInteractionRangeMarkers = interactionMarks.rangeMarkers.filter(
        (marker) => marker.end >= xDomain[0] && marker.start <= xDomain[1],
      );
      const indexGuideSamples = interactionMarks.indexGuides.filter(
        (guide) => guide.sample >= xDomain[0] && guide.sample <= xDomain[1],
      );
      const hoverAlignedFeatures = interactionMarks.hoverAlignedFeatures;
      const pinnedAlignedFeatures = interactionMarks.pinnedAlignedFeatures;
      const hoverEvaluatedIntervals = interactionMarks.hoverEvaluatedIntervals;
      const pinnedEvaluatedIntervals = interactionMarks.pinnedEvaluatedIntervals;
      const heartbeatFills = interactionMarks.heartbeatFills.filter(
        (fill) => fill.end > xDomain[0] && fill.start < xDomain[1],
      );
      const rrBrackets = mergeRrBrackets(
        hoverOverlay.rrBrackets,
        indexGuideOverlay.rrBrackets,
        pinnedOverlay.rrBrackets,
      ).filter((bracket) => bracket.end > xDomain[0] && bracket.start < xDomain[1]);
      const steArrows = interactionMarks.steArrows
        .filter((arrow) => arrow.sample >= xDomain[0] && arrow.sample <= xDomain[1]);
      const visibleHeartbeatBoundarySamples = heartbeatBoundarySamples
        .filter((item) => item >= xDomain[0] && item <= xDomain[1]);
      const delineationMarkers = showDelineation
        ? buildDelineationMarkersForLeadPlot(
          plot.lead,
          signal?.delineation,
          xDomain,
          plot.values.length,
          analysisWindowStart,
        )
        : [];
      const groundTruthMarkers = showGroundTruthDelineation && !hideGroundTruth
        ? buildDelineationMarkersForLeadPlot(
          plot.lead,
          labels.delineation,
          xDomain,
          plot.values.length,
          analysisWindowStart,
        )
        : [];
      const regionOverlays = [
        ...(showRegionLabels ? visibleRegionsForLead(labels.regions, plot.lead, xDomain) : []),
        ...visibleRegionsForLead(annotationRegions, plot.lead, xDomain),
      ];
      const boundaryCaptions = showRegionLabels
        ? regionBoundaryCaptions(labels.regions, plot.lead, xDomain)
        : [];
      const eventOverlays = [
        ...(showEventLabels ? visibleEventsForDomain(labels.events, xDomain) : []),
        ...visibleEventsForDomain(annotationEvents, xDomain),
      ];
      const territoryOverlays = showTerritoryLabels
        ? territoriesForLead(labels.territories, plot.lead)
        : [];
      const xTickSamples = [xDomain[0], (xDomain[0] + xDomain[1]) / 2, xDomain[1]];
      const xTickSeconds = xTickSamples.map((sample) => (
        recordingTimeSeconds(sample, analysisWindowStart, samplingFrequency)
      ));
      const yTickValues = [yDomain[1], (yDomain[0] + yDomain[1]) / 2, yDomain[0]];
      const paperGrid = buildEcgPaperGrid({
        xDomain,
        yDomain,
        xScale,
        yScale,
        samplingRate: samplingFrequency,
        windowStartSample: analysisWindowStart,
        plotLeft: PLOT_MARGIN.left,
        plotRight: plotWidth - PLOT_MARGIN.right,
        plotTop: PLOT_MARGIN.top,
        plotBottom: chartHeight - PLOT_MARGIN.bottom,
      });

      return {
        ...plot,
        plotKey: plot.lead,
        xScale,
        yScale,
        xDomain,
        yDomain,
        leadDelineation: signal?.delineation?.[plot.lead],
        paperGrid,
        xLocked: isLeadXLocked(plot.lead),
        yLocked: isLeadYLocked(plot.lead),
        viewTransform: viewTransformForLeadPlot(
          plot.fullXScale,
          xScale,
          plot.fullYScale,
          yScale,
          xDomain[0],
          yDomain[0],
        ),
        indexGuideSamples,
        heartbeatBoundarySamples: visibleHeartbeatBoundarySamples,
        visibleInteractionRangeMarkers,
        hoverAlignedFeatures,
        pinnedAlignedFeatures,
        hoverEvaluatedIntervals,
        pinnedEvaluatedIntervals,
        heartbeatFills,
        heartbeatIntervals,
        rrBrackets,
        steArrows,
        delineationMarkers,
        groundTruthMarkers,
        regionOverlays,
        regionBoundaryCaptions: boundaryCaptions,
        eventOverlays,
        territoryOverlays,
        xTickSamples,
        xTickSeconds,
        yTickValues,
      };
    });
  }, [
    analysisWindowStart,
    chartHeight,
    heartbeatBoundarySamples,
    indexGuideOverlays,
    interactionHoverOverlays,
    interactionPinnedOverlays,
    globalXDomain,
    globalYViewport,
    localXDomains,
    localYDomains,
    plotWidth,
    samplingFrequency,
    showDelineation,
    hideGroundTruth,
    showGroundTruthDelineation,
    showRegionLabels,
    showEventLabels,
    showTerritoryLabels,
    labels,
    annotationRegions,
    annotationEvents,
    signal,
    waveformPlots,
    xLockByLead,
    yLockByLead,
  ]);

  const compareHeartbeatBoundarySamples = useMemo(() => {
    if (!showHeartbeatBoundaries) {
      return [];
    }
    const raw = Array.isArray(compareHeartbeatBoundaries) ? compareHeartbeatBoundaries : [];
    return Array.from(new Set(
      raw
        .map((value) => toWindowLocalSample(Number(value), sampleCount, analysisWindowStart))
        .filter((value): value is number => value !== null && value > 0 && value < sampleCount),
    )).sort((left, right) => left - right);
  }, [analysisWindowStart, compareHeartbeatBoundaries, sampleCount, showHeartbeatBoundaries]);

  const compareLeadPlots = useMemo(() => {
    if (!comparingDelineation) {
      return [];
    }
    return leadPlots.map((plot) => {
      const xDomain = plot.xDomain;
      const compareBounds = compareHeartbeatBoundarySamples.filter(
        (item) => item >= xDomain[0] && item <= xDomain[1],
      );
      return {
        ...plot,
        plotKey: `${plot.lead}-compare`,
        heartbeatBoundarySamples: compareBounds.length > 0 ? compareBounds : plot.heartbeatBoundarySamples,
        delineationMarkers: showDelineation
          ? buildDelineationMarkersForLeadPlot(
            plot.lead,
            compareDelineation,
            xDomain,
            plot.values.length,
            analysisWindowStart,
          )
          : [],
        steArrows: [],
        visibleInteractionRangeMarkers: [],
        hoverAlignedFeatures: new Set<string>(),
        pinnedAlignedFeatures: new Set<string>(),
        hoverEvaluatedIntervals: [] as Array<[number, number]>,
        pinnedEvaluatedIntervals: [] as Array<[number, number]>,
      };
    });
  }, [
    analysisWindowStart,
    compareDelineation,
    compareHeartbeatBoundarySamples,
    comparingDelineation,
    leadPlots,
    showDelineation,
  ]);

  function toggleLeadXLock(lead: string) {
    if (isLeadXLocked(lead)) {
      setLocalXDomains((current) => ({ ...current, [lead]: getLeadXDomain(lead) }));
      setXLockByLead((current) => ({ ...current, [lead]: false }));
      return;
    }

    setXLockByLead((current) => ({ ...current, [lead]: true }));
  }

  function toggleLeadYLock(lead: string) {
    if (isLeadYLocked(lead)) {
      setLocalYDomains((current) => ({ ...current, [lead]: getLeadYDomain(lead) }));
      setYLockByLead((current) => ({ ...current, [lead]: false }));
      return;
    }

    const hasOtherLockedLeads = signal?.lead_order.some((candidate) => candidate !== lead && isLeadYLocked(candidate)) ?? false;
    if (!hasOtherLockedLeads) {
      const baseYDomain = baseYDomains[lead];
      if (baseYDomain) {
        setGlobalYViewport(domainToViewport(getLeadYDomain(lead), baseYDomain));
      }
    }

    setYLockByLead((current) => ({ ...current, [lead]: true }));
  }

  function setAllXLocks(locked: boolean) {
    if (!signal) return;

    if (!locked) {
      setLocalXDomains((current) => {
        const next = { ...current };
        for (const lead of signal.lead_order) {
          next[lead] = getLeadXDomain(lead);
        }
        return next;
      });
    }

    const nextLocks: LeadLockMap = {};
    for (const lead of signal.lead_order) {
      nextLocks[lead] = locked;
    }
    setXLockByLead(nextLocks);
  }

  function setAllYLocks(locked: boolean) {
    if (!signal) return;

    if (!locked) {
      setLocalYDomains((current) => {
        const next = { ...current };
        for (const lead of signal.lead_order) {
          next[lead] = getLeadYDomain(lead);
        }
        return next;
      });
    }

    const nextLocks: LeadLockMap = {};
    for (const lead of signal.lead_order) {
      nextLocks[lead] = locked;
    }

    if (locked) {
      const anchorLead = signal.lead_order.find((lead) => isLeadYLocked(lead)) ?? signal.lead_order[0];
      const anchorBaseYDomain = baseYDomains[anchorLead];
      if (anchorBaseYDomain) {
        setGlobalYViewport(domainToViewport(getLeadYDomain(anchorLead), anchorBaseYDomain));
      }
    }

    setYLockByLead(nextLocks);
  }

  function onPlotHeightStepChange(event: ChangeEvent<HTMLInputElement>) {
    const requestedIndex = Number(event.target.value);
    const clampedIndex = clamp(requestedIndex, 0, PLOT_HEIGHT_STEPS.length - 1);
    const nextHeight = PLOT_HEIGHT_STEPS[Math.round(clampedIndex)];
    onPlotHeightChange?.(nextHeight);
  }

  function onDelineationIconScaleChange(event: ChangeEvent<HTMLInputElement>) {
    const requestedIndex = Number(event.target.value);
    const clampedIndex = clamp(requestedIndex, 0, DELINEATION_ICON_SCALES.length - 1);
    setDelineationIconScale(DELINEATION_ICON_SCALES[Math.round(clampedIndex)] ?? 1);
  }

  function toggleLeadVisibility(lead: string) {
    if (visibleLeadKeys.has(lead.toUpperCase())) {
      onHideLead?.(lead);
      return;
    }
    onShowLead?.(lead);
  }

  const absoluteXDomain = windowLocalToAbsolute(globalXDomain, analysisWindowStart);
  const domainSyncRef = useRef({ analysisWindowStart, sampleCount, fullDomain });
  domainSyncRef.current = { analysisWindowStart, sampleCount, fullDomain };

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    wikiEventBus.publish({
      topic: "x-domain",
      tabId: wikiTabId,
      domain: absoluteXDomain,
    });
    return undefined;
  }, [absoluteXDomain[0], absoluteXDomain[1], wikiEventBus, wikiTabId]);

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    const unsubscribe = wikiEventBus.subscribe("x-domain", wikiTabId, (event) => {
      const sync = domainSyncRef.current;
      const next = clampDomain(
        absoluteToWindowLocal(event.domain, sync.analysisWindowStart, sync.sampleCount),
        sync.fullDomain,
      );
      setGlobalXDomain((current) => (
        current[0] === next[0] && current[1] === next[1] ? current : next
      ));
    });
    return () => {
      unsubscribe();
      wikiEventBus.closePublisher(wikiTabId);
    };
  }, [wikiEventBus, wikiTabId]);

  if (!signal) {
    return (
      <>
        {header ? (
          <div className="signal-top-panel">
            {header}
          </div>
        ) : null}
        <div className="signal-empty">
          {loading ? (
            <PaneLoadingBar label="Loading signal plots" testId="signal-plots-loading" />
          ) : (
            "Select a signal to render strip plots."
          )}
        </div>
      </>
    );
  }

  const allXLocked = displayLeads.length > 0 && displayLeads.every((lead) => isLeadXLocked(lead));
  const allYLocked = displayLeads.length > 0 && displayLeads.every((lead) => isLeadYLocked(lead));
  const anyXLocked = displayLeads.some((lead) => isLeadXLocked(lead));
  const lockedZoom = anyXLocked ? lockedXZoomFractions(globalXDomain, fullDomain) : null;
  const recordingCount = Math.max(
    1,
    signal.diagnosis_timeline?.n_samples ?? analysisNSamples ?? sampleCount,
  );
  const recordingDomain: Domain = [0, Math.max(1, recordingCount - 1)];
  const timelineVisible = timelineHeight > 0 && !hideDiagnosisTimeline;
  const timelineDomain = timelineXLocked
    ? clampDomain(windowLocalToAbsolute(globalXDomain, analysisWindowStart), recordingDomain)
    : (timelineLocalDomain ?? recordingDomain);

  function applyTimelineSplitFromClientY(clientY: number, snap: boolean) {
    const shell = containerRef.current;
    const top = topPanelRef.current;
    if (!shell) {
      return;
    }
    const shellRect = shell.getBoundingClientRect();
    const topHeight = top?.getBoundingClientRect().height ?? 0;
    const measuredMax = Math.max(0, shellRect.height - topHeight - 6);
    const nextHeight = clientY - (shellRect.top + topHeight);
    const maxHeight = measuredMax > DIAGNOSIS_TIMELINE_COLLAPSE_PX
      ? measuredMax
      : Math.max(nextHeight, DIAGNOSIS_TIMELINE_DEFAULT_HEIGHT + DIAGNOSIS_TIMELINE_COLLAPSE_PX);
    applyTimelineSplitHeight(nextHeight, maxHeight, snap);
  }

  function beginTimelineSplit(event: PointerEvent<HTMLButtonElement>) {
    event.preventDefault();
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // jsdom throws when no real pointer is active
    }
    timelineDragRef.current = {
      startY: event.clientY,
      lastY: event.clientY,
      startHeight: timelineHeight,
      maxHeight: 0,
    };
    setTimelineDragging(true);
    applyTimelineSplitFromClientY(event.clientY, false);

    const onMove = (moveEvent: globalThis.PointerEvent) => {
      if (timelineDragRef.current) {
        timelineDragRef.current.lastY = moveEvent.clientY;
      }
      applyTimelineSplitFromClientY(moveEvent.clientY, false);
    };
    const onUp = (upEvent: globalThis.PointerEvent) => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      commitTimelineSplit(upEvent.clientY);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  }

  function commitTimelineSplit(clientY: number) {
    if (!timelineDragRef.current) {
      return;
    }
    applyTimelineSplitFromClientY(clientY, true);
    timelineDragRef.current = null;
    setTimelineDragging(false);
  }

  function endTimelineSplit() {
    const lastY = timelineDragRef.current?.lastY;
    if (typeof lastY === "number") {
      commitTimelineSplit(lastY);
      return;
    }
    timelineDragRef.current = null;
    setTimelineDragging(false);
  }

  function toggleTimelineXLock() {
    if (timelineXLocked) {
      setTimelineLocalDomain(timelineDomain);
      setTimelineXLocked(false);
      return;
    }
    setTimelineXLocked(true);
  }

  function onTimelineDomainChange(next: Domain) {
    if (timelineXLocked) {
      setGlobalXDomain(clampDomain(
        absoluteToWindowLocal(next, analysisWindowStart, sampleCount),
        fullDomain,
      ));
      return;
    }
    setTimelineLocalDomain(clampDomain(next, recordingDomain));
  }

  function onTimelineReset() {
    if (timelineXLocked) {
      setGlobalXDomain(fullDomain);
      return;
    }
    setTimelineLocalDomain(recordingDomain);
  }

  return (
    <div
      className="signal-plots-shell"
      ref={containerRef}
      data-testid="signal-plots-shell"
      data-live-plot={livePlotMode ?? undefined}
      data-x-domain={`${globalXDomain[0]}:${globalXDomain[1]}`}
    >
      <div className="signal-top-panel" ref={topPanelRef} data-testid="signal-top-panel">
        {header}
        <SignalLabelsStrip
          labels={labels}
          showDiagnoses={showDiagnosisLabels}
          showTerritories={showTerritoryLabels}
        />
        {onAnalysisWindowCommit && analysisNSamples > 0 && (
          <AnalysisWindowSlider
            overview={analysisOverview}
            nSamples={analysisNSamples}
            samplingRate={analysisSamplingRate ?? samplingFrequency}
            windowStart={analysisWindowStart}
            windowEnd={analysisWindowEnd}
            cachedRanges={analysisCachedRanges}
            lockedZoom={lockedZoom}
            regions={[
              ...(showRegionLabels ? jsonLabels.regions : []),
              ...annotationRegions,
            ]}
            events={[
              ...(showEventLabels ? jsonLabels.events : []),
              ...annotationEvents,
            ]}
            live={Boolean(livePlotMode)}
            followLive={followLive}
            onFollowLiveChange={onFollowLiveChange}
            tokensUsed={liveTokensUsed}
            reasoningAuto={reasoningAuto}
            reasoningPaused={reasoningPaused}
            onReasoningAutoChange={onReasoningAutoChange}
            onWindowChange={onAnalysisWindowChange}
            onZoomPan={(fractions) => {
              setGlobalXDomain(clampDomain(domainFromZoomFractions(fractions, fullDomain), fullDomain));
            }}
            onWindowCommit={onAnalysisWindowCommit}
          />
        )}
      </div>

      {timelineVisible && (
        <DiagnosisTimeline
          payload={signal.diagnosis_timeline ?? null}
          samplingRate={analysisSamplingRate ?? samplingFrequency}
          height={timelineHeight}
          fill={plotsHidden}
          xLocked={timelineXLocked}
          onToggleXLock={toggleTimelineXLock}
          xDomain={timelineDomain}
          onXDomainChange={onTimelineDomainChange}
          onXReset={onTimelineReset}
          alignInnerWidth={timelineXLocked ? Math.max(1, plotWidth - SIGNAL_PLOT_MARGIN_LEFT) : undefined}
        />
      )}
      {hideDiagnosisTimeline ? null : (
      <PaneSplit
        axis="horizontal"
        label="Resize diagnosis timeline"
        valueNow={Math.round(timelineHeight)}
        testId="signal-diagnosis-timeline-split"
        dragging={timelineDragging}
        onPointerDown={beginTimelineSplit}
        onPointerMove={(event) => {
          if (!timelineDragRef.current) {
            return;
          }
          timelineDragRef.current.lastY = event.clientY;
          applyTimelineSplitFromClientY(event.clientY, false);
        }}
        onPointerUp={endTimelineSplit}
      />
      )}

      {!plotsHidden && (
      <div className="signal-bottom-panel" data-testid="signal-bottom-panel">
      <div className="signal-plots-scroll-area" ref={plotsScrollAreaRef} data-testid="signal-plots-scroll-area">
        <div className="signal-lock-toolbar-row">
        <div className="signal-lock-toolbar-scroll" data-testid="signal-lock-toolbar-scroll">
        <div
          className="signal-lock-toolbar"
          data-testid="signal-lock-toolbar"
        >
          <section className="signal-cockpit-group signal-cockpit-group--settings" aria-label="Plot Settings">
            <h3 className="signal-cockpit-heading">Plot Settings</h3>
            <div className="signal-cockpit-checks">
              <CockpitCheck
                label="Lock All X"
                pressed={allXLocked}
                onClick={() => setAllXLocks(!allXLocked)}
              />
              <CockpitCheck
                label="Lock All Y"
                pressed={allYLocked}
                onClick={() => setAllYLocks(!allYLocked)}
              />
              <CockpitCheck
                label="Heartbeats"
                pressed={showHeartbeatBoundaries}
                onClick={() => setShowHeartbeatBoundaries((current) => !current)}
                disabled={
                  (!Array.isArray(signal.heartbeat_boundaries) || signal.heartbeat_boundaries.length === 0)
                  && (!Array.isArray(compareHeartbeatBoundaries) || compareHeartbeatBoundaries.length === 0)
                }
                title={
                  (Array.isArray(signal.heartbeat_boundaries) && signal.heartbeat_boundaries.length > 0)
                  || (Array.isArray(compareHeartbeatBoundaries) && compareHeartbeatBoundaries.length > 0)
                    ? "Toggle heartbeat boundary lines"
                    : "Run Evaluate to load heartbeat boundaries"
                }
                testId="signal-heartbeat-boundaries-toggle"
              />
              <CockpitCheck
                label="Delineation"
                pressed={showDelineation}
                onClick={() => setShowDelineation((current) => !current)}
                disabled={!signal.delineation && !compareDelineation}
                title={
                  signal.delineation || compareDelineation
                    ? "Toggle delineation markers"
                    : "Run Evaluate to load delineation"
                }
                testId="signal-show-delineation"
              />
            </div>
          </section>

          {hideGroundTruth ? null : (
          <section className="signal-cockpit-group signal-cockpit-group--info" aria-label="Signal Information">
            <h3 className="signal-cockpit-heading">Signal Information</h3>
            <div className="signal-cockpit-checks">
              {hasGroundTruthDelineation ? (
                <CockpitCheck
                  label="Ground Truth"
                  pressed={showGroundTruthDelineation}
                  onClick={() => setShowGroundTruthDelineation((current) => !current)}
                  title="Toggle ground-truth delineation (hollow markers)"
                  testId="signal-show-gt-delineation"
                />
              ) : null}
              {hasDiagnosisLabels ? (
                <CockpitCheck
                  label="Diagnoses"
                  pressed={showDiagnosisLabels}
                  onClick={() => setShowDiagnosisLabels((current) => !current)}
                  testId="signal-show-diagnoses"
                />
              ) : null}
              {hasRegionLabels ? (
                <CockpitCheck
                  label="Regions"
                  pressed={showRegionLabels}
                  onClick={() => setShowRegionLabels((current) => !current)}
                  testId="signal-show-regions"
                />
              ) : null}
              {hasEventLabels ? (
                <CockpitCheck
                  label="Events"
                  pressed={showEventLabels}
                  onClick={() => setShowEventLabels((current) => !current)}
                  testId="signal-show-events"
                />
              ) : null}
              {hasTerritoryLabels ? (
                <CockpitCheck
                  label="Territories"
                  pressed={showTerritoryLabels}
                  onClick={() => setShowTerritoryLabels((current) => !current)}
                  testId="signal-show-territories"
                />
              ) : null}
            </div>
          </section>
          )}

          <section className="signal-cockpit-group signal-cockpit-group--leads" aria-label="Show Leads">
            <h3 className="signal-cockpit-heading">Show Leads</h3>
            <div className="signal-cockpit-leads">
              <div className="signal-cockpit-lead-column">
                {limbLeadColumn.map((lead) => (
                  <CockpitCheck
                    key={lead}
                    label={lead}
                    pressed={visibleLeadKeys.has(lead.toUpperCase())}
                    onClick={() => toggleLeadVisibility(lead)}
                    testId={`signal-show-lead-${lead}`}
                  />
                ))}
              </div>
              <div className="signal-cockpit-lead-column">
                {precordialLeadColumn.map((lead) => (
                  <CockpitCheck
                    key={lead}
                    label={lead}
                    pressed={visibleLeadKeys.has(lead.toUpperCase())}
                    onClick={() => toggleLeadVisibility(lead)}
                    testId={`signal-show-lead-${lead}`}
                  />
                ))}
              </div>
            </div>
          </section>

          <section className="signal-cockpit-group signal-cockpit-group--slider signal-cockpit-group--height" aria-label="Plot Height">
            <h3 className="signal-cockpit-heading">Plot Height</h3>
            <div className="signal-cockpit-slider-wrap">
              <div className="signal-cockpit-slider-ticks" aria-hidden="true">
                <span>x6</span>
                <span>x3</span>
                <span>x2</span>
                <span>x1</span>
              </div>
              <input
                id="signal-plot-height-step-slider"
                className="signal-cockpit-slider"
                type="range"
                min={0}
                max={PLOT_HEIGHT_STEPS.length - 1}
                step={1}
                value={plotHeightStepIndex}
                onChange={onPlotHeightStepChange}
                aria-label="Plot height"
                data-testid="signal-plot-height-slider"
              />
              <span className="signal-cockpit-slider-value" data-testid="signal-plot-height-value">
                {plotHeightStepLabel}
              </span>
            </div>
          </section>

          <section className="signal-cockpit-group signal-cockpit-group--slider signal-cockpit-group--icon" aria-label="Icon Size">
            <h3 className="signal-cockpit-heading">Icon Size</h3>
            <div className="signal-cockpit-slider-wrap">
              <div className="signal-cockpit-slider-ticks" aria-hidden="true">
                <span>1.25</span>
                <span>1</span>
                <span>0.75</span>
              </div>
              <input
                className="signal-cockpit-slider"
                type="range"
                min={0}
                max={DELINEATION_ICON_SCALES.length - 1}
                step={1}
                value={delineationIconScaleIndex}
                onChange={onDelineationIconScaleChange}
                aria-label="Icon size"
                data-testid="signal-delineation-icon-slider"
              />
              <span className="signal-cockpit-slider-value" data-testid="signal-delineation-icon-value">
                {delineationIconScale}
              </span>
            </div>
          </section>
        </div>
        </div>
          {delineationStrategies.length > 0 ? (
            <DelineationStrategyBox
              strategies={delineationStrategies}
              statuses={delineationStatuses}
              primary={primaryDelineationStrategy ?? ""}
              onPrimaryChange={onDelineationStrategyChange ?? (() => undefined)}
              compare={compareDelineationStrategy ?? ""}
              onCompareChange={onCompareDelineationStrategyChange ?? (() => undefined)}
              onClear={onDelineationCompareClear ?? (() => undefined)}
              onSwap={onSwapDelineationStrategies ?? (() => undefined)}
            />
          ) : null}
        </div>

        {showDelineation && (
          <div className="signal-delineation-legend" data-testid="signal-delineation-legend" aria-label="Delineation legend">
            <div className="signal-delineation-legend-waves">
              {DELINEATION_LEGEND_ITEMS.map((item) => (
                <span key={item.wave} className="signal-delineation-legend-item">
                  <span className="signal-delineation-legend-swatch" style={{ background: item.color }} />
                  {item.wave}
                </span>
              ))}
            </div>
            <div className="signal-delineation-legend-shapes">
              <span className="signal-delineation-legend-item">
                <svg className="signal-delineation-legend-icon" viewBox="0 0 14 14" aria-hidden="true">
                  <path d="M7 1.5 L12.5 11.5 L1.5 11.5 Z" fill="#dce9f6" />
                </svg>
                onset
              </span>
              <span className="signal-delineation-legend-item">
                <svg className="signal-delineation-legend-icon" viewBox="0 0 14 14" aria-hidden="true">
                  <circle cx="7" cy="7" r="4.2" fill="#dce9f6" />
                </svg>
                peak
              </span>
              <span className="signal-delineation-legend-item">
                <svg className="signal-delineation-legend-icon" viewBox="0 0 14 14" aria-hidden="true">
                  <path d="M7 12.5 L12.5 2.5 L1.5 2.5 Z" fill="#dce9f6" />
                </svg>
                offset
              </span>
            </div>
          </div>
        )}

        {displayLeads.length === 0 && (
          <div className="signal-empty" data-testid="signal-no-visible-leads">
            No leads selected for this diagnosis. Use Show Leads to display plots.
          </div>
        )}
        <div className={`signal-plots-grid-2 ${singleColumnMode ? "signal-plots-grid-single" : ""} ${comparingDelineation ? "is-comparing" : ""}`}>
          {leadPlots.map((primaryPlot, plotIndex) => {
          const comparePlot = compareLeadPlots.find((item) => item.lead === primaryPlot.lead);
          const panes = comparingDelineation
            ? [
                {
                  chart: primaryPlot,
                  plotKey: primaryPlot.plotKey ?? primaryPlot.lead,
                  strategyName: primaryDelineationStrategy ?? "",
                },
                {
                  chart: comparePlot ?? primaryPlot,
                  plotKey: comparePlot?.plotKey ?? `${primaryPlot.lead}-compare`,
                  strategyName: compareDelineationStrategy ?? "",
                },
              ]
            : [
                {
                  chart: primaryPlot,
                  plotKey: primaryPlot.plotKey ?? primaryPlot.lead,
                  strategyName: primaryDelineationStrategy ?? "",
                },
              ];
          const plot = primaryPlot;
            return (
            <div
              key={plot.lead}
              className={`signal-plot-card ${comparingDelineation ? "is-comparing" : ""}`}
              data-testid={`signal-plot-card-${plot.lead}`}
              ref={(element) => {
                cardRefs.current[plot.lead] = element;
              }}
            >
              <div className="signal-plot-header">
                <span className="signal-lead-label-text">{plot.lead}</span>
                {plot.territoryOverlays.map((territory) => (
                  <span
                    key={territory.id}
                    className="signal-lead-territory"
                    data-testid={`signal-lead-territory-${plot.lead}-${territory.id}`}
                  >
                    {territory.artery}
                  </span>
                ))}
                <div className="signal-lead-lock-buttons">
                  <button
                    type="button"
                    className={`signal-lead-lock-button ${plot.xLocked ? "is-active" : ""}`}
                    onClick={() => toggleLeadXLock(plot.lead)}
                    aria-label={`Toggle X lock for lead ${plot.lead}`}
                    aria-pressed={plot.xLocked}
                  >
                    X
                  </button>
                  <button
                    type="button"
                    className={`signal-lead-lock-button ${plot.yLocked ? "is-active" : ""}`}
                    onClick={() => toggleLeadYLock(plot.lead)}
                    aria-label={`Toggle Y lock for lead ${plot.lead}`}
                    aria-pressed={plot.yLocked}
                  >
                    Y
                  </button>
                  {onHideLead && (
                    <button
                      type="button"
                      className="signal-lead-hide-button"
                      onClick={() => onHideLead(plot.lead)}
                      aria-label={`Hide lead ${plot.lead}`}
                      data-testid={`signal-hide-lead-${plot.lead}`}
                    >
                      <svg
                        className="signal-lead-hide-button-x"
                        viewBox="0 0 8 8"
                        aria-hidden="true"
                        focusable="false"
                      >
                        <path d="M1.6 1.6 L6.4 6.4 M6.4 1.6 L1.6 6.4" />
                      </svg>
                    </button>
                  )}
                </div>
              </div>

              <div className="signal-plot-stack">
              {panes.map((pane, paneIndex) => {
              const plot = pane.chart;
              const plotKey = pane.plotKey;
              const clipId = `signal-clip-${plotIndex}-${paneIndex}`;
              return (
              <div
                key={plotKey}
                className={`signal-plot-pane ${paneIndex > 0 ? "is-compare" : ""}`}
                data-testid={paneIndex > 0 ? `signal-compare-pane-${plot.lead}` : `signal-plot-pane-${plot.lead}`}
              >
              {comparingDelineation && pane.strategyName ? (
                <div
                  className="signal-plot-strategy-title"
                  data-testid={`signal-plot-strategy-title-${plotKey}`}
                >
                  {pane.strategyName}
                </div>
              ) : null}
              {paneIndex > 0 && compareDelineationLoading ? (
                <div className="signal-plot-compare-loading" data-testid={`signal-compare-loading-${plot.lead}`}>
                  Loading comparison…
                </div>
              ) : null}
              <SignalPlotSvgHost iconScale={delineationIconScale}>
              {(hostWidth) => (
                <LeadPlot
                  variant="time"
                  scene={{
                    lead: plot.lead,
                    plotKey,
                    values: plot.values,
                    xDomain: plot.xDomain,
                    yDomain: plot.yDomain,
                    baseYDomain: plot.fullYDomain,
                    xScale: plot.xScale,
                    yScale: plot.yScale,
                    path: plot.path,
                    liveCursorSample: plot.liveCursorSample,
                    viewTransform: plot.viewTransform,
                    waveClass: plot.waveClass,
                    paperGrid: plot.paperGrid,
                    heartbeatFills: plot.heartbeatFills,
                    regionOverlays: plot.regionOverlays,
                    eventOverlays: plot.eventOverlays,
                    heartbeatBoundarySamples: plot.heartbeatBoundarySamples,
                    seamSamples: [],
                    rrBrackets: plot.rrBrackets,
                    steArrows: plot.steArrows,
                    heartbeatIntervals: plot.heartbeatIntervals,
                    leadDelineation: plot.leadDelineation,
                    rangeMarkers: plot.visibleInteractionRangeMarkers,
                    delineationMarkers: plot.delineationMarkers,
                    groundTruthMarkers: plot.groundTruthMarkers,
                    hoverAlignedFeatures: plot.hoverAlignedFeatures,
                    pinnedAlignedFeatures: plot.pinnedAlignedFeatures,
                    hoverEvaluatedIntervals: plot.hoverEvaluatedIntervals,
                    pinnedEvaluatedIntervals: plot.pinnedEvaluatedIntervals,
                    indexGuideSamples: plot.indexGuideSamples,
                    regionBoundaryCaptions: plot.regionBoundaryCaptions,
                    xTickSamples: plot.xTickSamples,
                    xTickSeconds: plot.xTickSeconds,
                    yTickValues: plot.yTickValues,
                    beatTicks: [],
                    axis: "time",
                  }}
                  width={hostWidth}
                  height={chartHeight}
                  margin={PLOT_MARGIN}
                  fullXDomain={fullDomain}
                  samplingRate={samplingFrequency}
                  windowStartSample={analysisWindowStart}
                  showDelineation={showDelineation}
                  showEvents={showEventLabels || annotationEvents.length > 0}
                  events={[
                    ...(showEventLabels ? labels.events : []),
                    ...annotationEvents,
                  ]}
                  markerSize={delineationMarkerSize}
                  traceMarkerSize={traceAlignedMarkerSize}
                  tooltipPreferBelow={(leadRowByLead[plot.lead] ?? 0) < HOVER_TOOLTIP_ROWS_BELOW}
                  xLocked={plot.xLocked}
                  yLocked={plot.yLocked}
                  onXDomainChange={(domain) => commitLeadX(plot.lead, domain)}
                  onYDomainChange={(domain) => commitLeadY(plot.lead, domain)}
                  onResetView={resetAllLeadViews}
                  onDragPreview={onLeadDragPreview}
                  externalZoom={externalZoomFor(plotKey, plot.lead, plot.xLocked, plot.yLocked)}
                  viewportCommand={paneIndex === 0 ? viewportCommand : null}
                  svgTestId={
                    paneIndex > 0
                      ? `signal-compare-svg-${plot.lead}`
                      : plotIndex === 0
                        ? "signal-lead-svg"
                        : `signal-lead-svg-${plot.lead}`
                  }
                  ariaLabel={
                    comparingDelineation && pane.strategyName
                      ? `Lead ${plot.lead} ${pane.strategyName}`
                      : `Lead ${plot.lead}`
                  }
                  clipId={clipId}
                />
              )}
              </SignalPlotSvgHost>
              </div>
              );
              })}
              </div>
            </div>
            );
          })}
        </div>
      </div>
      </div>
      )}
    </div>
  );
}
