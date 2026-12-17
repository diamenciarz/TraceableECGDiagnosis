import { scaleLinear } from "d3";
import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";

import { recordingTimeSeconds } from "../../analysisWindow";
import {
  ECG_PAPER_MAJOR_EVERY,
  ECG_PAPER_MIN_MINOR_PX,
  ECG_PAPER_MINOR_MV,
  ECG_PAPER_MINOR_SECONDS,
  buildSignalSampleSeries,
  finiteSampleRange,
  gridStepIndicesEveryStep,
  waveLine,
} from "./signalLeadPlotShared";
import type {
  HeartbeatFillMarker,
  IndexGuideMarker,
  RrWidthBracket,
  SignalEventLabel,
  SignalRangeMarker,
  SignalRegionLabel,
  SteArrowMarker,
} from "../../types";
import {
  DELINEATION_FEATURE_STYLES,
  delineationGroupColor,
  delineationGroupName,
  type DelineationMarkerKind,
  type DelineationWave,
} from "../../utils/delineationMarkers";
import {
  clamp,
  clampPlotDomain,
  clampYDomain,
  formatAxisNumber,
  normalizeDomain,
  panYDomain,
  trianglePath,
  zoomOutDomainByFractions,
  zoomOutYDomainByFractions,
  zoomYDomainByFractions,
  type PlotDomain,
} from "../../utils/plotGeometry";
import {
  MIN_PLOT_ZOOM_DRAG_PX,
  buildPlotZoomPreview,
  pointerToSvgCoordinates,
  resolvePlotZoomMode,
  type PlotZoomMode,
  type PlotZoomPreview,
} from "../../utils/signalPlotZoom";
import type { RegionBoundaryCaption } from "../../utils/signalLabels";
import {
  formatSteBarValue,
  plotControlsTooltip,
  plotHoverTooltip,
  PlotTooltipHost,
  useHoverDot,
  type HoverDot,
  type NearbyDelineationMarker,
  type NearbyEventMarker,
  type NearbyRrBracket,
  type NearbySteBar,
} from "./plotTooltips";
import { formatHeartRateBpm } from "../../utils/signalTrace";
import {
  remapClosedToStitch,
  remapDelineationToStitch,
  remapHalfOpenToStitch,
  remapSamplesToStitch,
  sourceSampleForStitch,
  stitchBeatWaveform,
  type BeatSegment,
} from "../../utils/stitchBeats";
import { SignalZoomOverlay } from "./SignalZoomOverlay";

export type LeadViewportCommand = {
  token: number;
  op: "zoom" | "translate" | "reset";
  /** When set, only the matching lead applies the command. */
  lead?: string;
  xDomain?: PlotDomain;
  yDomain?: PlotDomain;
  /** Samples added to both ends of the x domain. Positive moves the window right. */
  dx?: number;
  /** Millivolts added to both ends of the y domain. Positive moves the window up. */
  dy?: number;
};

export type LeadDragPreview = {
  phase: "move" | "end";
  lead: string;
  plotKey: string;
  mode: PlotZoomMode | null;
  xLocked: boolean;
  yLocked: boolean;
  /** Fractions of this plot's box. 0 is the left or top edge. */
  x0: number;
  x1: number;
  y0: number;
  y1: number;
};

export type ExternalZoomFrame = {
  mode: "x" | "y" | "xy";
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  shadeX: boolean;
  shadeY: boolean;
};

type Domain = PlotDomain;

type AxisScale = {
  (value: number): number;
  invert: (pixel: number) => number;
};

type PlotMargin = { top: number; right: number; bottom: number; left: number };

type DelineationMarker = {
  feature: string;
  sample: number;
  wave: DelineationWave;
  kind: DelineationMarkerKind;
  color: string;
};

type RangeMarker = SignalRangeMarker & { tone: "pinned" | "hover" };

export type LeadScene = {
  lead: string;
  plotKey: string;
  values: Array<number | null>;
  xDomain: Domain;
  yDomain: Domain;
  baseYDomain: Domain;
  xScale: AxisScale;
  yScale: AxisScale;
  path: string;
  /** Sweep cursor in the same sample space as `xScale`. Omitted on a normal trace. */
  liveCursorSample?: number | null;
  viewTransform?: string;
  waveClass: string;
  waveTestId?: string;
  paperGrid: { minorPath: string; majorPath: string };
  heartbeatFills: HeartbeatFillMarker[];
  regionOverlays: SignalRegionLabel[];
  eventOverlays: SignalEventLabel[];
  heartbeatBoundarySamples: number[];
  seamSamples: number[];
  rrBrackets: RrWidthBracket[];
  steArrows: SteArrowMarker[];
  heartbeatIntervals: Array<[number, number]>;
  leadDelineation?: Record<string, number[]>;
  rangeMarkers: RangeMarker[];
  delineationMarkers: DelineationMarker[];
  groundTruthMarkers: DelineationMarker[];
  hoverAlignedFeatures: Set<string>;
  pinnedAlignedFeatures: Set<string>;
  hoverEvaluatedIntervals: Array<[number, number]>;
  pinnedEvaluatedIntervals: Array<[number, number]>;
  indexGuideSamples: Array<{ sample: number; status: "used" | "unused" }>;
  regionBoundaryCaptions: RegionBoundaryCaption[];
  xTickSamples: number[];
  xTickSeconds: number[];
  yTickValues: number[];
  beatTicks: Array<{ sample: number; label: string }>;
  axis: "time" | "beats";
  segments?: BeatSegment[];
};

const HOVER_MARKER_X_WINDOW_FRACTION = 0.025;
const RANGE_BRACKET_TOP_Y = 7.5;
const RANGE_BRACKET_TICK = 5;
const RANGE_BRACKET_DEPTH_STEP = 3.5;
const RANGE_BRACKET_MAX_DEPTH_OFFSET = 4;
const RR_BRACKET_HEIGHT_RATIO = 0.95;
const RR_BRACKET_LANE_OFFSET = 8;
const RR_BRACKET_LABEL_GAP = 3;
const STE_BAR_CAP = 5;
const STE_BAR_LABEL_GAP = 4;
const FIGURE_MARGIN: PlotMargin = { top: 6, right: 8, bottom: 22, left: 40 };
const DELINEATION_MARKER_SIZE = 4.625;
const TRACE_ALIGNED_MARKER_SIZE = 5.875;

type DragState = {
  button: 0 | 2;
  startX: number;
  startY: number;
  currentX: number;
  currentY: number;
  startXDomain: Domain;
  startYDomain: Domain;
  xLocked: boolean;
  yLocked: boolean;
  shiftKey: boolean;
  mode: PlotZoomMode | null;
};

type PlotBox = { left: number; right: number; top: number; bottom: number };

function plotBox(width: number, height: number, margin: PlotMargin): PlotBox {
  return {
    left: margin.left,
    right: width - margin.right,
    top: margin.top,
    bottom: height - margin.bottom,
  };
}

function formatDelineationFeatureLabel(feature: string, wave: DelineationWave, kind: DelineationMarkerKind): string {
  if (feature === "P2_peaks") return "P2 peak";
  if (feature === "T2_peaks") return "T2 peak";
  if (kind === "peak") return `${wave} peak`;
  if (kind === "onset") return `${wave} onset`;
  return `${wave} offset`;
}

function shownSample(sample: number, segments: BeatSegment[] | undefined): number {
  if (!segments) {
    return sample;
  }
  return sourceSampleForStitch(sample, segments)?.source ?? sample;
}

function collectNearbyMarkers(
  markers: DelineationMarker[],
  sampleIndex: number,
  values: Array<number | null>,
  xDomain: Domain,
  samplingFrequency: number,
  windowStartSample: number,
  segments: BeatSegment[] | undefined,
): NearbyDelineationMarker[] {
  const windowSamples = Math.max(1, Math.max(1, xDomain[1] - xDomain[0]) * HOVER_MARKER_X_WINDOW_FRACTION);
  const nearby = markers
    .map((marker) => {
      const displaySample = shownSample(marker.sample, segments);
      return {
        feature: marker.feature,
        label: formatDelineationFeatureLabel(marker.feature, marker.wave, marker.kind),
        kind: marker.kind,
        sample: marker.sample,
        shownSample: displaySample,
        seconds: recordingTimeSeconds(displaySample, windowStartSample, samplingFrequency),
        millivolts: values[marker.sample] ?? 0,
        color: marker.color,
        distanceSamples: Math.abs(marker.sample - sampleIndex),
      } satisfies NearbyDelineationMarker;
    })
    .filter((marker) => marker.distanceSamples <= windowSamples)
    .sort((a, b) => a.distanceSamples - b.distanceSamples || a.sample - b.sample || a.label.localeCompare(b.label));
  const seen = new Set<string>();
  const unique: NearbyDelineationMarker[] = [];
  for (const marker of nearby) {
    if (seen.has(marker.feature)) continue;
    seen.add(marker.feature);
    unique.push(marker);
  }
  unique.sort((a, b) => a.sample - b.sample || a.label.localeCompare(b.label));
  return unique;
}

function collectNearbySte(
  arrows: SteArrowMarker[],
  sampleIndex: number,
  xDomain: Domain,
  windowStartSample: number,
  samplingFrequency: number,
  segments: BeatSegment[] | undefined,
): NearbySteBar[] {
  const windowSamples = Math.max(1, Math.max(1, xDomain[1] - xDomain[0]) * HOVER_MARKER_X_WINDOW_FRACTION);
  return arrows
    .map((arrow) => {
      const sample = Math.round(arrow.sample);
      const displaySample = shownSample(sample, segments);
      return {
        sample,
        shownSample: displaySample,
        seconds: recordingTimeSeconds(displaySample, windowStartSample, samplingFrequency),
        value: arrow.value,
        positive: arrow.value > 0,
        distanceSamples: Math.abs(sample - sampleIndex),
      };
    })
    .filter((item) => item.distanceSamples <= windowSamples)
    .sort((left, right) => left.sample - right.sample || left.value - right.value)
    .map(({ distanceSamples: _distance, ...item }) => item);
}

function collectNearbyRr(
  brackets: RrWidthBracket[],
  sampleIndex: number,
  xDomain: Domain,
): NearbyRrBracket[] {
  const windowSamples = Math.max(1, Math.max(1, xDomain[1] - xDomain[0]) * HOVER_MARKER_X_WINDOW_FRACTION);
  return brackets
    .map((bracket) => {
      const sample = Math.round(bracket.start);
      const distanceSamples = Math.abs(sample - sampleIndex);
      const onBracket = sampleIndex >= bracket.start && sampleIndex <= bracket.end;
      if (distanceSamples > windowSamples && !onBracket) {
        return null;
      }
      return {
        sample,
        bpm: bracket.bpm,
        delta: bracket.delta,
        color: bracket.color,
      } satisfies NearbyRrBracket;
    })
    .filter((item): item is NearbyRrBracket => item != null)
    .sort((left, right) => left.sample - right.sample || left.bpm - right.bpm);
}

function collectNearbyEvents(
  events: SignalEventLabel[],
  sampleIndex: number,
  values: Array<number | null>,
  samplingFrequency: number,
  xDomain: Domain,
  windowStartSample: number,
): NearbyEventMarker[] {
  const windowSamples = Math.max(1, Math.max(1, xDomain[1] - xDomain[0]) * HOVER_MARKER_X_WINDOW_FRACTION);
  const nearby = events
    .filter((event) => event.sample >= xDomain[0] && event.sample <= xDomain[1])
    .map((event) => {
      const sample = Math.round(event.sample);
      return {
        id: event.id,
        label: event.label,
        sample,
        seconds: recordingTimeSeconds(sample, windowStartSample, samplingFrequency),
        millivolts: values[sample] ?? 0,
        color: event.color ?? "#2980b9",
        distanceSamples: Math.abs(sample - sampleIndex),
      };
    })
    .filter((event) => event.distanceSamples <= windowSamples)
    .sort((a, b) => a.distanceSamples - b.distanceSamples || a.sample - b.sample || a.label.localeCompare(b.label));
  const seen = new Set<string>();
  const unique: NearbyEventMarker[] = [];
  for (const event of nearby) {
    if (seen.has(event.id)) continue;
    seen.add(event.id);
    unique.push(event);
  }
  unique.sort((a, b) => a.sample - b.sample || a.label.localeCompare(b.label));
  return unique;
}

export function steBarPath(x: number, yStart: number, yTip: number, cap = STE_BAR_CAP): string {
  return [
    `M ${x - cap} ${yStart} L ${x + cap} ${yStart}`,
    `M ${x} ${yStart} L ${x} ${yTip}`,
    `M ${x - cap} ${yTip} L ${x + cap} ${yTip}`,
  ].join(" ");
}

function formatSteVoltageAttr(value: number): string {
  return String(Number(value.toFixed(6)));
}

export function steArrowVoltages(jVoltage: number, steValue: number): { baseline: number; tip: number } {
  return { baseline: jVoltage - steValue, tip: jVoltage };
}

function rangeBracketPath(x1: number, x2: number, y: number, tick = RANGE_BRACKET_TICK): string {
  const left = Math.min(x1, x2);
  const right = Math.max(x1, x2);
  const bottom = y + tick;
  return `M ${left} ${bottom} L ${left} ${y} L ${right} ${y} L ${right} ${bottom}`;
}

function rangeBracketY(depth: number): number {
  const cappedDepth = Math.min(Math.max(0, depth), RANGE_BRACKET_MAX_DEPTH_OFFSET);
  return RANGE_BRACKET_TOP_Y + cappedDepth * RANGE_BRACKET_DEPTH_STEP;
}

function rrBracketY(top: number, bottom: number, lane: 0 | 1): number {
  const height = Math.max(1, bottom - top);
  const base = top + (1 - RR_BRACKET_HEIGHT_RATIO) * height;
  return lane === 0 ? base : base + RR_BRACKET_LANE_OFFSET;
}

function sampleInHalfOpenIntervals(sample: number, intervals: Array<[number, number]>): boolean {
  return intervals.some(([start, end]) => sample >= start && sample < end);
}

function highlightTone(
  feature: string,
  sample: number,
  scene: LeadScene,
): "hover" | "pinned" | null {
  if (scene.pinnedAlignedFeatures.has(feature) && sampleInHalfOpenIntervals(sample, scene.pinnedEvaluatedIntervals)) {
    return "pinned";
  }
  if (scene.hoverAlignedFeatures.has(feature) && sampleInHalfOpenIntervals(sample, scene.hoverEvaluatedIntervals)) {
    return "hover";
  }
  return null;
}

function markerClassName(tone: "hover" | "pinned" | null): string {
  if (tone === "pinned") return "signal-delineation-marker signal-delineation-marker--pinned";
  if (tone === "hover") return "signal-delineation-marker signal-delineation-marker--hover";
  return "signal-delineation-marker";
}

function brightenColor(hexColor: string, amount: number): string {
  const normalized = hexColor.replace("#", "");
  if (!/^[0-9a-fA-F]{6}$/.test(normalized)) return hexColor;
  const channel = (hex: string) => {
    const base = parseInt(hex, 16);
    return clamp(Math.round(base + (255 - base) * amount), 0, 255).toString(16).padStart(2, "0");
  };
  return `#${channel(normalized.slice(0, 2))}${channel(normalized.slice(2, 4))}${channel(normalized.slice(4, 6))}`;
}

function darkenColor(hexColor: string, amount: number): string {
  const normalized = hexColor.replace("#", "");
  if (!/^[0-9a-fA-F]{6}$/.test(normalized)) return hexColor;
  const channel = (hex: string) => {
    const base = parseInt(hex, 16);
    return clamp(Math.round(base * (1 - amount)), 0, 255).toString(16).padStart(2, "0");
  };
  return `#${channel(normalized.slice(0, 2))}${channel(normalized.slice(2, 4))}${channel(normalized.slice(4, 6))}`;
}


function buildBeatPaperGrid(
  xDomain: Domain,
  yDomain: Domain,
  xScale: (value: number) => number,
  yScale: (value: number) => number,
  samplingRate: number,
  box: PlotBox,
): { minorPath: string; majorPath: string } {
  const fs = Math.max(1, samplingRate);
  const yMin = Math.min(yDomain[0], yDomain[1]);
  const yMax = Math.max(yDomain[0], yDomain[1]);
  const xPxPerMinor = Math.abs(xScale(xDomain[0] + ECG_PAPER_MINOR_SECONDS * fs) - xScale(xDomain[0]));
  const yPxPerMinor = Math.abs(yScale(yMin + ECG_PAPER_MINOR_MV) - yScale(yMin));
  const minor: string[] = [];
  const major: string[] = [];
  for (const k of gridStepIndicesEveryStep(xDomain[0] / fs, xDomain[1] / fs, ECG_PAPER_MINOR_SECONDS)) {
    const x = xScale(k * ECG_PAPER_MINOR_SECONDS * fs);
    if (x < box.left - 0.5 || x > box.right + 0.5) continue;
    const segment = `M${x.toFixed(2)} ${box.top} V${box.bottom}`;
    if (k % ECG_PAPER_MAJOR_EVERY === 0) major.push(segment);
    else if (xPxPerMinor >= ECG_PAPER_MIN_MINOR_PX) minor.push(segment);
  }
  for (const k of gridStepIndicesEveryStep(yMin, yMax, ECG_PAPER_MINOR_MV)) {
    const y = yScale(k * ECG_PAPER_MINOR_MV);
    if (y < box.top - 0.5 || y > box.bottom + 0.5) continue;
    const segment = `M${box.left} ${y.toFixed(2)} H${box.right}`;
    if (k % ECG_PAPER_MAJOR_EVERY === 0) major.push(segment);
    else if (yPxPerMinor >= ECG_PAPER_MIN_MINOR_PX) minor.push(segment);
  }
  return { minorPath: minor.join(""), majorPath: major.join("") };
}

function markersFromFeatureStyles(
  features: Record<string, number[]> | undefined,
  xDomain: Domain,
): DelineationMarker[] {
  if (!features) return [];
  const markers: DelineationMarker[] = [];
  for (const [feature, samples] of Object.entries(features)) {
    const styleEntry = DELINEATION_FEATURE_STYLES[feature];
    if (!styleEntry || !Array.isArray(samples)) continue;
    for (const sample of samples) {
      if (sample < xDomain[0] || sample > xDomain[1]) continue;
      markers.push({
        feature,
        sample,
        wave: styleEntry.wave,
        kind: styleEntry.kind,
        color: styleEntry.color,
      });
    }
  }
  return markers;
}

function paddedY(values: Array<number | null | undefined>): Domain {
  const [min, max] = finiteSampleRange(values);
  if (!values.some((value) => typeof value === "number" && Number.isFinite(value))) {
    return [-1, 1];
  }
  const pad = (max - min || 1) * 0.1;
  return [min - pad, max + pad];
}

function withinDomain(sample: number, domain: Domain): boolean {
  return sample >= domain[0] && sample <= domain[1];
}

/** Cursor rounding can land half a sample outside the visible domain. */
function sampleNearXDomain(sample: number, domain: Domain): boolean {
  const lo = Math.min(domain[0], domain[1]);
  const hi = Math.max(domain[0], domain[1]);
  return sample >= lo - 0.5 && sample <= hi + 0.5;
}

function plotSampleForSource(scene: LeadScene, sourceSample: number): number | null {
  const sample = Math.round(sourceSample);
  if (!Number.isFinite(sample)) return null;
  const segments = scene.segments;
  if (segments && segments.length > 0) {
    for (const segment of segments) {
      if (sample >= segment.srcStart && sample < segment.srcEnd) {
        const dest = segment.destStart + (sample - segment.srcStart);
        if (dest < 0 || dest >= scene.values.length) return null;
        return dest;
      }
    }
    return null;
  }
  if (sample < 0 || sample >= scene.values.length) return null;
  return sample;
}

function hoverDotPlacement(
  scene: LeadScene,
  dot: HoverDot | null,
): { x: number; y: number; color: string; sourceSample: number; plotSample: number } | null {
  if (!dot || dot.lead !== scene.lead) return null;
  const plotSample = plotSampleForSource(scene, dot.sourceSample);
  if (plotSample == null || !sampleNearXDomain(plotSample, scene.xDomain)) return null;
  const millivolts = scene.values[plotSample];
  if (typeof millivolts !== "number" || !Number.isFinite(millivolts)) return null;
  return {
    x: scene.xScale(plotSample),
    y: scene.yScale(millivolts),
    color: dot.color,
    sourceSample: dot.sourceSample,
    plotSample,
  };
}

type InteractionOptions = {
  sceneRef: { current: LeadScene | null };
  lead: string;
  plotKey: string;
  width: number;
  height: number;
  margin: PlotMargin;
  fullXDomain: Domain;
  baseYDomain: Domain;
  xDomain?: Domain;
  yDomain?: Domain;
  onXDomainChange?: (domain: Domain) => void;
  onYDomainChange?: (domain: Domain) => void;
  onResetView?: () => void;
  onDragPreview?: (preview: LeadDragPreview) => void;
  externalZoom?: ExternalZoomFrame | null;
  viewportCommand?: LeadViewportCommand | null;
  xLocked: boolean;
  yLocked: boolean;
  samplingRate: number;
  windowStartSample: number;
  showDelineation: boolean;
  showEvents: boolean;
  events: SignalEventLabel[];
  tooltipPreferBelow: boolean;
  mentionAxisLock: boolean;
};

function useLeadInteraction(options: InteractionOptions) {
  const controlledX = options.xDomain != null && options.onXDomainChange != null;
  const controlledY = options.yDomain != null && options.onYDomainChange != null;
  const [internalX, setInternalX] = useState<Domain>(options.fullXDomain);
  const [internalY, setInternalY] = useState<Domain>(options.baseYDomain);
  const xDomain = controlledX ? options.xDomain! : internalX;
  const yDomain = controlledY ? options.yDomain! : internalY;
  const [dragState, setDragState] = useState<DragState | null>(null);
  const dragStateRef = useRef<DragState | null>(null);
  dragStateRef.current = dragState;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const movedRef = useRef(false);
  const suppressClickRef = useRef(false);
  const appliedCommand = useRef<number | null>(null);
  const domainKey = `${options.fullXDomain[0]}:${options.fullXDomain[1]}:${options.baseYDomain[0]}:${options.baseYDomain[1]}`;
  const seenDomainKey = useRef(domainKey);

  const latestRef = useRef(options);
  latestRef.current = options;
  const domainRef = useRef({ x: xDomain, y: yDomain });
  domainRef.current = { x: xDomain, y: yDomain };

  const box = plotBox(options.width, options.height, options.margin);

  function commitX(next: Domain) {
    const clamped = clampPlotDomain(next, latestRef.current.fullXDomain);
    if (latestRef.current.onXDomainChange) latestRef.current.onXDomainChange(clamped);
    else setInternalX(clamped);
  }

  function commitY(next: Domain) {
    const clamped = clampYDomain(next, latestRef.current.baseYDomain);
    if (latestRef.current.onYDomainChange) latestRef.current.onYDomainChange(clamped);
    else setInternalY(clamped);
  }

  const commitXRef = useRef(commitX);
  const commitYRef = useRef(commitY);
  commitXRef.current = commitX;
  commitYRef.current = commitY;

  useEffect(() => {
    if (controlledX || controlledY) return;
    if (seenDomainKey.current === domainKey) return;
    seenDomainKey.current = domainKey;
    setInternalX(options.fullXDomain);
    setInternalY(options.baseYDomain);
  }, [controlledX, controlledY, domainKey, options.baseYDomain, options.fullXDomain]);

  useEffect(() => {
    const command = options.viewportCommand;
    if (!command || command.token === appliedCommand.current) return;
    if (command.lead && command.lead !== options.lead) return;
    appliedCommand.current = command.token;
    const current = domainRef.current;
    if (command.op === "reset") {
      commitXRef.current(latestRef.current.fullXDomain);
      commitYRef.current(latestRef.current.baseYDomain);
      setDragState(null);
      return;
    }
    if (command.op === "zoom") {
      if (command.xDomain) commitXRef.current(command.xDomain);
      if (command.yDomain) commitYRef.current(command.yDomain);
      return;
    }
    if (command.dx) commitXRef.current([current.x[0] + command.dx, current.x[1] + command.dx]);
    if (command.dy) commitYRef.current([current.y[0] + command.dy, current.y[1] + command.dy]);
  }, [options.lead, options.viewportCommand]);

  function clearHover() {
    plotHoverTooltip.hide(latestRef.current.plotKey);
  }

  function clearControls() {
    plotControlsTooltip.hide();
  }

  function scheduleControls(clientX: number, clientY: number) {
    plotControlsTooltip.show({
      ownerId: latestRef.current.plotKey,
      x: clientX,
      y: clientY,
      mentionAxisLock: latestRef.current.mentionAxisLock,
    });
  }

  function scheduleHover(clientX: number, clientY: number) {
    if (dragStateRef.current) {
      clearHover();
      return;
    }
    const svg = svgRef.current;
    const scene = latestRef.current.sceneRef.current;
    if (!svg || !scene || scene.values.length === 0) {
      clearHover();
      return;
    }
    const currentBox = plotBox(latestRef.current.width, latestRef.current.height, latestRef.current.margin);
    const [localX, localY] = pointerToSvgCoordinates(svg, clientX, clientY);
    if (localX < currentBox.left || localX > currentBox.right || localY < currentBox.top || localY > currentBox.bottom) {
      return;
    }
    const sampleIndex = clamp(Math.round(scene.xScale.invert(localX)), 0, scene.values.length - 1);
    const located = scene.segments ? sourceSampleForStitch(sampleIndex, scene.segments) : null;
    const displayIndex = located?.source ?? sampleIndex;
    const millivolts = scene.values[sampleIndex] ?? 0;
    const svgBounds = svg.getBoundingClientRect();
    plotHoverTooltip.show({
      ownerId: scene.plotKey,
      anchor: {
        x: clientX,
        y: latestRef.current.tooltipPreferBelow ? svgBounds.bottom : svgBounds.top,
        placement: latestRef.current.tooltipPreferBelow ? "below" : "above",
      },
      content: {
        lead: scene.lead,
        seconds: recordingTimeSeconds(displayIndex, latestRef.current.windowStartSample, latestRef.current.samplingRate),
        millivolts,
        sampleIndex: displayIndex,
        beatOrdinal: located?.ordinal ?? null,
        nearbyMarkers: latestRef.current.showDelineation
          ? collectNearbyMarkers(
            scene.delineationMarkers,
            sampleIndex,
            scene.values,
            scene.xDomain,
            latestRef.current.samplingRate,
            latestRef.current.windowStartSample,
            scene.segments,
          )
          : [],
        nearbyEvents: latestRef.current.showEvents
          ? collectNearbyEvents(
            latestRef.current.events,
            sampleIndex,
            scene.values,
            latestRef.current.samplingRate,
            scene.xDomain,
            latestRef.current.windowStartSample,
          )
          : [],
        nearbySteBars: collectNearbySte(
          scene.steArrows,
          sampleIndex,
          scene.xDomain,
          latestRef.current.windowStartSample,
          latestRef.current.samplingRate,
          scene.segments,
        ),
        nearbyRrBrackets: collectNearbyRr(scene.rrBrackets, sampleIndex, scene.xDomain),
      },
      dot: {
        lead: scene.lead,
        sourceSample: displayIndex,
        color: brightenColor("#111111", 0.22),
      },
    });
  }

  useEffect(() => () => {
    plotHoverTooltip.hide(latestRef.current.plotKey);
    plotControlsTooltip.hide(latestRef.current.plotKey);
  }, []);

  function reportDrag(drag: DragState | null, phase: "move" | "end") {
    const notify = latestRef.current.onDragPreview;
    if (!notify) return;
    const currentBox = plotBox(latestRef.current.width, latestRef.current.height, latestRef.current.margin);
    const preview = drag ? buildPlotZoomPreview(drag, currentBox) : null;
    const width = Math.max(1, currentBox.right - currentBox.left);
    const height = Math.max(1, currentBox.bottom - currentBox.top);
    notify({
      phase: phase === "move" && preview ? "move" : "end",
      lead: latestRef.current.lead,
      plotKey: latestRef.current.plotKey,
      mode: preview?.mode ?? drag?.mode ?? null,
      xLocked: drag?.xLocked ?? latestRef.current.xLocked,
      yLocked: drag?.yLocked ?? latestRef.current.yLocked,
      x0: preview ? (preview.xMin - currentBox.left) / width : 0,
      x1: preview ? (preview.xMax - currentBox.left) / width : 0,
      y0: preview ? (preview.yMin - currentBox.top) / height : 0,
      y1: preview ? (preview.yMax - currentBox.top) / height : 0,
    });
  }

  function applyPan(drag: DragState, currentXRaw: number, currentYRaw: number) {
    const currentBox = plotBox(latestRef.current.width, latestRef.current.height, latestRef.current.margin);
    const startX = clamp(drag.startX, currentBox.left, currentBox.right);
    const currentX = clamp(currentXRaw, currentBox.left, currentBox.right);
    const startY = clamp(drag.startY, currentBox.top, currentBox.bottom);
    const currentY = clamp(currentYRaw, currentBox.top, currentBox.bottom);
    const plotHeight = Math.max(1, currentBox.bottom - currentBox.top);
    const xSpan = drag.startXDomain[1] - drag.startXDomain[0];
    const deltaX = -((currentX - startX) / Math.max(1, currentBox.right - currentBox.left)) * xSpan;
    commitXRef.current([drag.startXDomain[0] + deltaX, drag.startXDomain[1] + deltaX]);
    commitYRef.current(panYDomain(drag.startYDomain, latestRef.current.baseYDomain, currentY - startY, plotHeight));
  }

  const dragging = dragState !== null;
  useEffect(() => {
    if (!dragging) return;
    const onMove = (event: PointerEvent) => {
      const svg = svgRef.current;
      const drag = dragStateRef.current;
      if (!svg || !drag) return;
      const [nextX, nextY] = pointerToSvgCoordinates(svg, event.clientX, event.clientY);
      const mode = resolvePlotZoomMode(nextX - drag.startX, nextY - drag.startY, drag.shiftKey);
      if (mode) movedRef.current = true;
      const next = { ...drag, currentX: nextX, currentY: nextY, mode };
      dragStateRef.current = next;
      if (mode === "pan") {
        applyPan(drag, nextX, nextY);
        if (drag.mode !== "pan") setDragState(next);
        reportDrag(next, "end");
        return;
      }
      setDragState(next);
      reportDrag(next, "move");
    };
    const onUp = (event: PointerEvent) => {
      const svg = svgRef.current;
      const drag = dragStateRef.current;
      if (!svg || !drag) {
        setDragState(null);
        reportDrag(null, "end");
        return;
      }
      const [releaseX, releaseY] = pointerToSvgCoordinates(svg, event.clientX, event.clientY);
      const mode = resolvePlotZoomMode(releaseX - drag.startX, releaseY - drag.startY, drag.shiftKey);
      const currentBox = plotBox(latestRef.current.width, latestRef.current.height, latestRef.current.margin);
      if (!mode) {
        if (drag.button === 0 && (event.detail ?? 1) < 2 && !suppressClickRef.current && !movedRef.current) {
          scheduleControls(event.clientX, event.clientY);
        }
        suppressClickRef.current = false;
        setDragState(null);
        reportDrag(null, "end");
        return;
      }
      const startX = clamp(drag.startX, currentBox.left, currentBox.right);
      const currentX = clamp(releaseX, currentBox.left, currentBox.right);
      const startY = clamp(drag.startY, currentBox.top, currentBox.bottom);
      const currentY = clamp(releaseY, currentBox.top, currentBox.bottom);
      const isZoomOut = drag.button === 2;
      if (mode === "pan") {
        applyPan(drag, releaseX, releaseY);
        setDragState(null);
        reportDrag(null, "end");
        return;
      }
      if ((mode === "x" || mode === "xy") && Math.abs(currentX - startX) >= MIN_PLOT_ZOOM_DRAG_PX) {
        const startFraction = (Math.min(startX, currentX) - currentBox.left) / Math.max(1, currentBox.right - currentBox.left);
        const endFraction = (Math.max(startX, currentX) - currentBox.left) / Math.max(1, currentBox.right - currentBox.left);
        if (isZoomOut) {
          commitXRef.current(zoomOutDomainByFractions(drag.startXDomain, startFraction, endFraction));
        } else {
          const scale = scaleLinear().domain(drag.startXDomain).range([currentBox.left, currentBox.right]);
          commitXRef.current(normalizeDomain([
            scale.invert(Math.min(startX, currentX)),
            scale.invert(Math.max(startX, currentX)),
          ]));
        }
      }
      if ((mode === "y" || mode === "xy") && Math.abs(currentY - startY) >= MIN_PLOT_ZOOM_DRAG_PX) {
        const plotHeight = Math.max(1, currentBox.bottom - currentBox.top);
        const topFraction = clamp((Math.min(startY, currentY) - currentBox.top) / plotHeight, 0, 1);
        const bottomFraction = clamp((Math.max(startY, currentY) - currentBox.top) / plotHeight, 0, 1);
        commitYRef.current(isZoomOut
          ? zoomOutYDomainByFractions(drag.startYDomain, topFraction, bottomFraction)
          : zoomYDomainByFractions(drag.startYDomain, latestRef.current.baseYDomain, topFraction, bottomFraction));
      }
      setDragState(null);
      reportDrag(null, "end");
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [dragging]);

  function onPointerDown(event: ReactPointerEvent<SVGSVGElement>) {
    if (event.button !== 0 && event.button !== 2) return;
    const svg = svgRef.current ?? event.currentTarget;
    const [localX, localY] = pointerToSvgCoordinates(svg, event.clientX, event.clientY);
    if (localX < box.left || localX > box.right || localY < box.top || localY > box.bottom) return;
    event.preventDefault();
    clearHover();
    movedRef.current = false;
    suppressClickRef.current = plotControlsTooltip.isVisible();
    clearControls();
    const next: DragState = {
      button: event.button === 2 ? 2 : 0,
      startX: localX,
      startY: localY,
      currentX: localX,
      currentY: localY,
      startXDomain: domainRef.current.x,
      startYDomain: domainRef.current.y,
      xLocked: latestRef.current.xLocked,
      yLocked: latestRef.current.yLocked,
      shiftKey: event.button === 0 && event.shiftKey,
      mode: null,
    };
    dragStateRef.current = next;
    setDragState(next);
  }

  function onClick(event: ReactMouseEvent<SVGSVGElement>) {
    if (event.button !== 0 || event.detail !== 1) return;
    if (movedRef.current || suppressClickRef.current) {
      suppressClickRef.current = false;
      return;
    }
    scheduleControls(event.clientX, event.clientY);
  }

  function onDoubleClick(event: ReactMouseEvent<SVGSVGElement>) {
    event.preventDefault();
    clearHover();
    clearControls();
    setDragState(null);
    reportDrag(null, "end");
    if (latestRef.current.onResetView) {
      latestRef.current.onResetView();
      return;
    }
    commitXRef.current(latestRef.current.fullXDomain);
    commitYRef.current(latestRef.current.baseYDomain);
  }

  const localPreview = buildPlotZoomPreview(dragState, box);
  const externalPreview = !localPreview && options.externalZoom
    ? frameToPreview(options.externalZoom, box)
    : null;

  return {
    svgRef,
    xDomain,
    yDomain,
    localPreview,
    externalPreview,
    onPointerDown,
    onClick,
    onDoubleClick,
    onPointerMove: (event: ReactPointerEvent<SVGSVGElement>) => scheduleHover(event.clientX, event.clientY),
    onMouseMove: (event: ReactMouseEvent<SVGSVGElement>) => scheduleHover(event.clientX, event.clientY),
    onPointerLeave: () => clearHover(),
    onMouseLeave: () => clearHover(),
  };
}

function frameToPreview(frame: ExternalZoomFrame, box: PlotBox): PlotZoomPreview {
  const width = box.right - box.left;
  const height = box.bottom - box.top;
  return {
    mode: frame.mode,
    xMin: box.left + Math.min(frame.x0, frame.x1) * width,
    xMax: box.left + Math.max(frame.x0, frame.x1) * width,
    yMin: box.top + Math.min(frame.y0, frame.y1) * height,
    yMax: box.top + Math.max(frame.y0, frame.y1) * height,
  };
}

function renderDelineationMarker(
  marker: DelineationMarker,
  scene: LeadScene,
  gt: boolean,
  index: number,
  markerSize: number,
  traceMarkerSize: number,
) {
  const yValue = scene.values[marker.sample] ?? 0;
  const cx = scene.xScale(marker.sample);
  const cy = scene.yScale(yValue);
  const tone = gt ? null : highlightTone(marker.feature, marker.sample, scene);
  const size = !gt && tone ? traceMarkerSize : markerSize;
  const testId = scene.axis === "beats"
    ? `${gt ? "report-gt-delineation" : "report-delineation"}-${scene.lead}-${marker.feature}-${marker.sample}`
    : gt
      ? `signal-gt-delineation-${scene.lead}-${marker.feature}-${marker.sample}`
      : `signal-delineation-${scene.plotKey}-${marker.feature}-${marker.sample}`;
  const shared = gt
    ? {
      className: "signal-delineation-marker signal-delineation-marker--gt",
      style: { color: delineationGroupColor(marker.wave) },
      "data-testid": testId,
      "data-delineation-feature": marker.feature,
      "data-delineation-kind": marker.kind,
      "data-delineation-group": delineationGroupName(marker.wave),
    }
    : {
      className: markerClassName(tone),
      fill: marker.color,
      "data-testid": testId,
      "data-delineation-feature": marker.feature,
      "data-delineation-kind": marker.kind,
      "data-trace-aligned": tone ? "true" : "false",
      "data-trace-tone": tone ?? "",
    };
  const key = `${scene.plotKey}-${gt ? "gt" : "d"}-${marker.feature}-${marker.sample}-${index}`;
  if (marker.kind === "onset") return <path key={key} d={trianglePath(cx, cy, size, "up")} {...shared} />;
  if (marker.kind === "offset") return <path key={key} d={trianglePath(cx, cy, size, "down")} {...shared} />;
  return <circle key={key} cx={cx} cy={cy} r={size * 0.72} {...shared} />;
}

type FrameProps = {
  scene: LeadScene;
  interaction: ReturnType<typeof useLeadInteraction>;
  width: number;
  height: number;
  margin: PlotMargin;
  markerSize: number;
  traceMarkerSize: number;
  svgClassName: string;
  svgTestId: string;
  ariaLabel: string;
  clipId: string;
  chrome: "time" | "beats";
  externalZoom: ExternalZoomFrame | null | undefined;
};

function LeadPlotFrame({
  scene,
  interaction,
  width,
  height,
  margin,
  markerSize,
  traceMarkerSize,
  svgClassName,
  svgTestId,
  ariaLabel,
  clipId,
  chrome,
  externalZoom,
}: FrameProps) {
  const sharedHoverDot = useHoverDot(scene.lead);
  const hoverDot = hoverDotPlacement(scene, sharedHoverDot);
  const box = plotBox(width, height, margin);
  const plotWidthPx = Math.max(1, box.right - box.left);
  const plotHeightPx = Math.max(1, box.bottom - box.top);
  return (
    <>
      <PlotTooltipHost />
      <svg
        ref={interaction.svgRef}
        className={svgClassName}
        width="100%"
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        style={chrome === "time" ? { width: "100%", height } : undefined}
        role={chrome === "time" ? "img" : undefined}
        aria-label={ariaLabel}
        data-testid={svgTestId}
        data-x-domain={`${interaction.xDomain[0]},${interaction.xDomain[1]}`}
        data-y-domain={`${interaction.yDomain[0]},${interaction.yDomain[1]}`}
        onPointerDown={interaction.onPointerDown}
        onPointerMove={interaction.onPointerMove}
        onMouseMove={interaction.onMouseMove}
        onPointerLeave={interaction.onPointerLeave}
        onMouseLeave={interaction.onMouseLeave}
        onClick={interaction.onClick}
        onDoubleClick={interaction.onDoubleClick}
        onContextMenu={(event) => event.preventDefault()}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={box.left} y={box.top} width={plotWidthPx} height={plotHeightPx} />
          </clipPath>
        </defs>
        <rect x={box.left} y={box.top} width={plotWidthPx} height={plotHeightPx} className="signal-plot-bg" />
        <g clipPath={`url(#${clipId})`}>
          {scene.heartbeatFills.map((fill, index) => {
            const left = scene.xScale(Math.max(fill.start, scene.xDomain[0]));
            const right = scene.xScale(Math.min(fill.end, scene.xDomain[1]));
            const status = fill.status ?? (fill.present ? "used" : "unused");
            const fillClass = status === "used"
              ? "signal-heartbeat-fill-true"
              : status === "missing"
                ? "signal-heartbeat-fill-missing"
                : "signal-heartbeat-fill-false";
            const centerX = (left + right) / 2;
            const centerY = box.top + plotHeightPx / 2;
            return (
              <g key={`${scene.plotKey}-heartbeat-fill-${fill.start}-${fill.end}-${index}`}>
                <rect
                  x={Math.min(left, right)}
                  y={box.top}
                  width={Math.max(1, Math.abs(right - left))}
                  height={plotHeightPx}
                  className={fillClass}
                  data-testid={`signal-heartbeat-fill-${scene.lead}-${status}-${fill.start}`}
                />
                {status === "missing" ? (
                  <text
                    x={centerX}
                    y={centerY}
                    className="signal-heartbeat-missing-mark"
                    textAnchor="middle"
                    dominantBaseline="middle"
                    data-testid={`signal-heartbeat-missing-${scene.lead}-${fill.start}`}
                  >
                    ?
                  </text>
                ) : null}
              </g>
            );
          })}
          {scene.regionOverlays.map((region) => {
            const left = scene.xScale(Math.max(region.start_sample, scene.xDomain[0]));
            const right = scene.xScale(Math.min(region.end_sample, scene.xDomain[1]));
            return (
              <rect
                key={`${scene.lead}-region-${region.id}`}
                x={Math.min(left, right)}
                y={box.top}
                width={Math.max(1, Math.abs(right - left))}
                height={plotHeightPx}
                fill={region.color ?? "#c0392b"}
                className="signal-label-region"
                data-testid={`signal-region-${scene.lead}-${region.id}`}
              />
            );
          })}
          {scene.paperGrid.minorPath ? (
            <path
              d={scene.paperGrid.minorPath}
              className="signal-ecg-grid-minor"
              data-testid={chrome === "time" ? `signal-ecg-grid-minor-${scene.lead}` : undefined}
            />
          ) : null}
          {scene.paperGrid.majorPath ? (
            <path
              d={scene.paperGrid.majorPath}
              className="signal-ecg-grid-major"
              data-testid={chrome === "time" ? `signal-ecg-grid-major-${scene.lead}` : undefined}
            />
          ) : null}
          {chrome === "time" ? (
            <g transform={scene.viewTransform}>
              <path d={scene.path} className={`signal-wave ${scene.waveClass}`} vectorEffect="non-scaling-stroke" />
            </g>
          ) : (
            <path
              d={scene.path}
              className="signal-wave"
              fill="none"
              vectorEffect="non-scaling-stroke"
              data-testid={scene.waveTestId}
            />
          )}
          {scene.liveCursorSample != null ? (
            <line
              x1={scene.xScale(scene.liveCursorSample)}
              x2={scene.xScale(scene.liveCursorSample)}
              y1={box.top}
              y2={box.bottom}
              className="signal-live-cursor"
            />
          ) : null}
          {scene.eventOverlays.map((event) => (
            <line
              key={`${scene.lead}-event-${event.id}`}
              x1={scene.xScale(event.sample)}
              x2={scene.xScale(event.sample)}
              y1={box.top}
              y2={box.bottom}
              stroke={event.color ?? "#2980b9"}
              className="signal-label-event"
              data-testid={`signal-event-${scene.lead}-${event.id}`}
            />
          ))}
          {scene.heartbeatBoundarySamples.map((sample) => (
            <line
              key={`${scene.plotKey}-heartbeat-boundary-${sample}`}
              x1={scene.xScale(sample)}
              x2={scene.xScale(sample)}
              y1={box.top}
              y2={box.bottom}
              className="signal-heartbeat-boundary"
              data-testid={`signal-heartbeat-boundary-${scene.plotKey}-${sample}`}
            />
          ))}
          {scene.seamSamples.map((sample) => (
            <line
              key={`seam-${sample}`}
              x1={scene.xScale(sample)}
              x2={scene.xScale(sample)}
              y1={box.top}
              y2={box.bottom}
              className="signal-heartbeat-boundary"
              data-testid={`report-beat-seam-${scene.lead}-${sample}`}
            />
          ))}
          {scene.rrBrackets.map((bracket, index) => {
            const x1 = scene.xScale(bracket.start);
            const x2 = scene.xScale(bracket.end);
            const y = rrBracketY(box.top, box.bottom, bracket.lane);
            return (
              <g
                key={`${scene.lead}-rr-bracket-${bracket.start}-${bracket.end}-${index}`}
                className="signal-rr-bracket"
                data-testid={`signal-rr-bracket-${scene.lead}-${index}`}
                data-rr-start={String(bracket.start)}
                data-rr-end={String(bracket.end)}
                data-rr-lane={String(bracket.lane)}
                data-rr-color={bracket.color}
                style={{ color: bracket.color }}
              >
                <path d={rangeBracketPath(x1, x2, y)} fill="none" stroke={bracket.color} vectorEffect="non-scaling-stroke" />
                <text
                  x={(x1 + x2) / 2}
                  y={y - RR_BRACKET_LABEL_GAP}
                  textAnchor="middle"
                  dominantBaseline="auto"
                  className="signal-rr-bracket-label"
                  data-testid={`signal-rr-bracket-label-${scene.lead}-${index}`}
                >
                  {formatHeartRateBpm(bracket.bpm)}
                </text>
              </g>
            );
          })}
          {scene.steArrows.map((arrow) => {
            const sample = Math.round(arrow.sample);
            const jVoltage = scene.values[sample] ?? 0;
            // The bar is always J voltage minus the value, so it matches the
            // baseline rule the metric used (STA-380): one rule for every delineator.
            const baseline = steArrowVoltages(jVoltage, arrow.value).baseline;
            const x = scene.xScale(sample);
            const yStart = scene.yScale(baseline);
            const yTip = scene.yScale(jVoltage);
            const positive = arrow.value > 0;
            const yOuter = positive ? Math.min(yStart, yTip) : Math.max(yStart, yTip);
            return (
              <g
                key={`${scene.lead}-ste-bar-${sample}-${arrow.value}`}
                className={positive ? "signal-ste-bar signal-ste-bar--up" : "signal-ste-bar signal-ste-bar--down"}
                data-testid={`signal-ste-bar-${scene.lead}-${sample}`}
                data-ste-baseline={formatSteVoltageAttr(baseline)}
                data-ste-tip={formatSteVoltageAttr(jVoltage)}
              >
                <path d={steBarPath(x, yStart, yTip)} fill="none" vectorEffect="non-scaling-stroke" />
                <text
                  x={x}
                  y={positive ? yOuter - STE_BAR_LABEL_GAP : yOuter + STE_BAR_LABEL_GAP}
                  textAnchor="middle"
                  dominantBaseline={positive ? "auto" : "hanging"}
                  className="signal-ste-bar-label"
                  data-testid={`signal-ste-bar-label-${scene.lead}-${sample}`}
                >
                  {formatSteBarValue(arrow.value)}
                </text>
              </g>
            );
          })}
          {hoverDot ? (
            <circle
              cx={hoverDot.x}
              cy={hoverDot.y}
              r={4.2}
              fill={hoverDot.color}
              stroke={hoverDot.color}
              className="signal-hover-dot"
              data-testid={`signal-hover-dot-${scene.plotKey}`}
              data-source-sample={hoverDot.sourceSample}
              data-plot-sample={hoverDot.plotSample}
            />
          ) : null}
          {scene.rangeMarkers.map((marker, index) => {
            const x1 = scene.xScale(marker.start);
            const x2 = scene.xScale(marker.end);
            const y = rangeBracketY(marker.depth);
            return (
              <path
                key={`${scene.lead}-active-range-${index}-${marker.start}-${marker.end}-${marker.depth}`}
                d={rangeBracketPath(x1, x2, y)}
                className={`signal-range-bracket ${marker.tone === "pinned" ? "signal-range-trace-pinned" : "signal-range-trace-hover"}`}
                stroke="#ff9800"
                fill="none"
                vectorEffect="non-scaling-stroke"
                data-testid={`signal-range-bracket-active-${scene.lead}-${index}`}
                data-range-start={marker.start}
                data-range-end={marker.end}
                data-range-depth={marker.depth}
              />
            );
          })}
          {scene.delineationMarkers.map((marker, index) => (
            renderDelineationMarker(marker, scene, false, index, markerSize, traceMarkerSize)
          ))}
          {scene.groundTruthMarkers.map((marker, index) => (
            renderDelineationMarker(marker, scene, true, index, markerSize, traceMarkerSize)
          ))}
          {scene.indexGuideSamples.map((guide) => (
            <line
              key={`${scene.plotKey}-index-guide-${guide.sample}`}
              x1={scene.xScale(guide.sample)}
              x2={scene.xScale(guide.sample)}
              y1={box.top}
              y2={box.bottom}
              className={guide.status === "unused" ? "signal-index-hover-guide is-unused" : "signal-index-hover-guide"}
              data-testid={`signal-index-hover-guide-${scene.plotKey}-${guide.sample}`}
            />
          ))}
          {scene.regionBoundaryCaptions.map((caption) => {
            const x = scene.xScale(caption.sample);
            const leftColor = darkenColor(caption.left.color ?? "#c0392b", 0.42);
            const rightColor = darkenColor(caption.right.color ?? "#c0392b", 0.42);
            return (
              <g
                key={`${scene.lead}-region-boundary-${caption.left.id}-${caption.right.id}`}
                className="signal-region-boundary-caption"
                data-testid={`signal-region-boundary-${scene.lead}-${caption.left.id}-${caption.right.id}`}
              >
                <text x={x - 5} y={box.top + 2} textAnchor="end" dominantBaseline="hanging" fill={leftColor} className="signal-region-boundary-label signal-region-boundary-label-left">
                  {caption.left.label}
                </text>
                <text x={x} y={box.top + 2} textAnchor="middle" dominantBaseline="hanging" className="signal-region-boundary-separator">
                  |
                </text>
                <text x={x + 5} y={box.top + 2} textAnchor="start" dominantBaseline="hanging" fill={rightColor} className="signal-region-boundary-label signal-region-boundary-label-right">
                  {caption.right.label}
                </text>
              </g>
            );
          })}
        </g>
        {chrome === "time" ? (
          <>
            <line x1={box.left} x2={box.right} y1={box.bottom} y2={box.bottom} className="signal-axis" />
            <line x1={box.left} x2={box.left} y1={box.top} y2={box.bottom} className="signal-axis" />
            {scene.xTickSamples.map((sample, index) => {
              const anchor = index === 0 ? "start" : index === scene.xTickSamples.length - 1 ? "end" : "middle";
              const seconds = scene.xTickSeconds[index] ?? sample;
              return (
                <g key={`${scene.lead}-xtick-${index}-${sample}`}>
                  <line x1={scene.xScale(sample)} x2={scene.xScale(sample)} y1={box.bottom} y2={box.bottom + 3} className="signal-axis-tick" />
                  <text
                    x={scene.xScale(sample)}
                    y={height - 1}
                    textAnchor={anchor}
                    className="signal-axis-label"
                    data-testid={`signal-xaxis-${scene.lead}-${index}`}
                  >
                    {formatAxisNumber(seconds)}s
                  </text>
                </g>
              );
            })}
            {scene.yTickValues.map((value, index) => (
              <g key={`${scene.lead}-ytick-${index}-${value}`}>
                <line x1={box.left - 3} x2={box.left} y1={scene.yScale(value)} y2={scene.yScale(value)} className="signal-axis-tick" />
                <text x={box.left - 5} y={scene.yScale(value)} textAnchor="end" dominantBaseline="middle" className="signal-axis-label">
                  {formatAxisNumber(value)}
                </text>
              </g>
            ))}
            <text x={box.left + 2} y={box.top + 1} dominantBaseline="hanging" className="signal-axis-unit">mV</text>
          </>
        ) : (
          <>
            {scene.yTickValues.map((value, index) => (
              <text
                key={`y-${index}`}
                x={box.left - 4}
                y={scene.yScale(value)}
                textAnchor="end"
                dominantBaseline="middle"
                className="signal-axis-label"
              >
                {formatAxisNumber(value)}
              </text>
            ))}
            {scene.beatTicks.map((tick) => (
              <text
                key={`x-${tick.label}-${tick.sample}`}
                x={scene.xScale(tick.sample)}
                y={box.bottom + 14}
                textAnchor="middle"
                className="signal-axis-label"
                data-testid={`report-beat-tick-${scene.lead}-${tick.label}`}
              >
                {tick.label}
              </text>
            ))}
          </>
        )}
        <SignalZoomOverlay
          preview={interaction.localPreview ?? interaction.externalPreview}
          plotLeft={box.left}
          plotRight={box.right}
          plotTop={box.top}
          plotBottom={box.bottom}
          shadeX={interaction.localPreview ? true : externalZoom?.shadeX}
          shadeY={interaction.localPreview ? true : externalZoom?.shadeY}
        />
      </svg>
    </>
  );
}

type TimeLeadPlotProps = {
  variant: "time";
  scene: LeadScene;
  width: number;
  height: number;
  margin: PlotMargin;
  fullXDomain: Domain;
  samplingRate: number;
  windowStartSample: number;
  showDelineation: boolean;
  showEvents: boolean;
  events: SignalEventLabel[];
  markerSize: number;
  traceMarkerSize: number;
  tooltipPreferBelow: boolean;
  xLocked: boolean;
  yLocked: boolean;
  onXDomainChange: (domain: Domain) => void;
  onYDomainChange: (domain: Domain) => void;
  onResetView: () => void;
  onDragPreview?: (preview: LeadDragPreview) => void;
  externalZoom?: ExternalZoomFrame | null;
  viewportCommand?: LeadViewportCommand | null;
  svgTestId: string;
  ariaLabel: string;
  clipId: string;
};

type BeatLeadPlotProps = {
  variant: "beats";
  lead: string;
  values: Array<number | null>;
  beats: number[];
  heartbeatIntervals: Array<[number, number]>;
  samplingRate: number;
  windowStartSample?: number;
  delineation?: Record<string, number[]>;
  groundTruth?: Record<string, number[]>;
  showDelineation: boolean;
  showGroundTruth: boolean;
  showHeartbeats: boolean;
  plotHeight: number;
  iconScale: number;
  heartbeatFills?: HeartbeatFillMarker[];
  indexGuides?: IndexGuideMarker[];
  steArrows?: SteArrowMarker[];
  rangeMarkers?: RangeMarker[];
  rrBrackets?: RrWidthBracket[];
  hoverAlignedFeatures?: Set<string>;
  pinnedAlignedFeatures?: Set<string>;
  hoverEvaluatedIntervals?: Array<[number, number]>;
  pinnedEvaluatedIntervals?: Array<[number, number]>;
  viewportCommand?: LeadViewportCommand | null;
  onDragPreview?: (preview: LeadDragPreview) => void;
};

export type LeadPlotProps = TimeLeadPlotProps | BeatLeadPlotProps;

function TimeLeadPlot(props: TimeLeadPlotProps) {
  const sceneRef = useRef<LeadScene | null>(props.scene);
  sceneRef.current = props.scene;
  const interaction = useLeadInteraction({
    sceneRef,
    lead: props.scene.lead,
    plotKey: props.scene.plotKey,
    width: props.width,
    height: props.height,
    margin: props.margin,
    fullXDomain: props.fullXDomain,
    baseYDomain: props.scene.baseYDomain,
    xDomain: props.scene.xDomain,
    yDomain: props.scene.yDomain,
    onXDomainChange: props.onXDomainChange,
    onYDomainChange: props.onYDomainChange,
    onResetView: props.onResetView,
    onDragPreview: props.onDragPreview,
    externalZoom: props.externalZoom,
    viewportCommand: props.viewportCommand,
    xLocked: props.xLocked,
    yLocked: props.yLocked,
    samplingRate: props.samplingRate,
    windowStartSample: props.windowStartSample,
    showDelineation: props.showDelineation,
    showEvents: props.showEvents,
    events: props.events,
    tooltipPreferBelow: props.tooltipPreferBelow,
    mentionAxisLock: true,
  });
  return (
    <LeadPlotFrame
      scene={props.scene}
      interaction={interaction}
      width={props.width}
      height={props.height}
      margin={props.margin}
      markerSize={props.markerSize}
      traceMarkerSize={props.traceMarkerSize}
      svgClassName="signal-lead-svg"
      svgTestId={props.svgTestId}
      ariaLabel={props.ariaLabel}
      clipId={props.clipId}
      chrome="time"
      externalZoom={props.externalZoom}
    />
  );
}

const EMPTY_SET: Set<string> = new Set();
const EMPTY_INTERVALS: Array<[number, number]> = [];

function buildBeatScene(
  lead: string,
  stitchedValues: Array<number | null>,
  segments: BeatSegment[],
  seamSamples: number[],
  tickLabels: Array<{ sample: number; label: string }>,
  xDomain: Domain,
  yDomain: Domain,
  baseYDomain: Domain,
  box: PlotBox,
  samplingRate: number,
  sourceCount: number,
  windowStart: number,
  delineation: Record<string, number[]> | undefined,
  groundTruth: Record<string, number[]> | undefined,
  showDelineation: boolean,
  showGroundTruth: boolean,
  showHeartbeats: boolean,
  fills: HeartbeatFillMarker[],
  guides: IndexGuideMarker[],
  arrows: SteArrowMarker[],
  ranges: RangeMarker[],
  brackets: RrWidthBracket[],
  hoverAlignedFeatures: Set<string>,
  pinnedAlignedFeatures: Set<string>,
  hoverEvaluatedIntervals: Array<[number, number]>,
  pinnedEvaluatedIntervals: Array<[number, number]>,
): LeadScene {
  const xScale = scaleLinear().domain(xDomain).range([box.left, box.right]);
  const yScale = scaleLinear().domain(yDomain).range([box.bottom, box.top]);
  const remappedDelineation = remapDelineationToStitch(delineation, segments, sourceCount, windowStart);
  const remappedGroundTruth = remapDelineationToStitch(groundTruth, segments, sourceCount, windowStart);
  const points = buildSignalSampleSeries(stitchedValues, xDomain);
  const generator = waveLine(
    (point) => xScale(point[0]),
    (point) => yScale(point[1] as number),
  );
  const heartbeatFills: HeartbeatFillMarker[] = [];
  for (const fill of fills) {
    for (const piece of remapHalfOpenToStitch(fill.start, fill.end, segments, sourceCount, windowStart)) {
      if (piece.end > xDomain[0] && piece.start < xDomain[1]) {
        heartbeatFills.push({ ...fill, start: piece.start, end: piece.end });
      }
    }
  }
  const indexGuideSamples = guides.flatMap((guide) => {
    const [sample] = remapSamplesToStitch([guide.sample], segments, sourceCount, windowStart);
    if (sample === undefined || !withinDomain(sample, xDomain)) return [];
    const status = guide.status === "unused" ? "unused" as const : "used" as const;
    return [{ sample, status }];
  });
  const steArrows = arrows.flatMap((arrow) => {
    const [sample] = remapSamplesToStitch([arrow.sample], segments, sourceCount, windowStart);
    if (sample === undefined || !withinDomain(sample, xDomain)) return [];
    return [{ sample, value: arrow.value }];
  });
  const rangeMarkers = ranges.flatMap((marker) => (
    remapClosedToStitch(marker.start, marker.end, segments, sourceCount, windowStart)
      .filter((piece) => piece.end >= xDomain[0] && piece.start <= xDomain[1])
      .map((piece) => ({ ...marker, start: piece.start, end: piece.end, tone: marker.tone ?? "hover" as const }))
  ));
  const rrBrackets = brackets.flatMap((bracket) => (
    remapClosedToStitch(bracket.start, bracket.end, segments, sourceCount, windowStart)
      .filter((piece) => piece.end > xDomain[0] && piece.start < xDomain[1])
      .map((piece) => ({ ...bracket, start: piece.start, end: piece.end }))
  ));
  const remapEvaluated = (intervals: Array<[number, number]>): Array<[number, number]> => {
    const remapped: Array<[number, number]> = [];
    for (const [start, end] of intervals) {
      for (const piece of remapHalfOpenToStitch(start, end, segments, sourceCount, windowStart)) {
        if (piece.end > xDomain[0] && piece.start < xDomain[1]) {
          remapped.push([piece.start, piece.end]);
        }
      }
    }
    return remapped;
  };
  return {
    lead,
    plotKey: lead,
    values: stitchedValues,
    xDomain,
    yDomain,
    baseYDomain,
    xScale,
    yScale,
    path: generator(points) ?? "",
    waveClass: "",
    waveTestId: `report-beat-wave-${lead}`,
    paperGrid: buildBeatPaperGrid(xDomain, yDomain, xScale, yScale, samplingRate, box),
    heartbeatFills,
    regionOverlays: [],
    eventOverlays: [],
    heartbeatBoundarySamples: [],
    seamSamples: showHeartbeats ? seamSamples.filter((sample) => withinDomain(sample, xDomain)) : [],
    rrBrackets,
    steArrows,
    heartbeatIntervals: segments.map((segment) => [segment.destStart, segment.destEnd]),
    leadDelineation: remappedDelineation,
    rangeMarkers,
    delineationMarkers: showDelineation ? markersFromFeatureStyles(remappedDelineation, xDomain) : [],
    groundTruthMarkers: showGroundTruth ? markersFromFeatureStyles(remappedGroundTruth, xDomain) : [],
    hoverAlignedFeatures,
    pinnedAlignedFeatures,
    hoverEvaluatedIntervals: remapEvaluated(hoverEvaluatedIntervals),
    pinnedEvaluatedIntervals: remapEvaluated(pinnedEvaluatedIntervals),
    indexGuideSamples,
    regionBoundaryCaptions: [],
    xTickSamples: [],
    xTickSeconds: [],
    yTickValues: [yDomain[1], (yDomain[0] + yDomain[1]) / 2, yDomain[0]],
    beatTicks: tickLabels.filter((tick) => withinDomain(tick.sample, xDomain)),
    axis: "beats",
    segments,
  };
}

function BeatLeadPlot(props: BeatLeadPlotProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [measuredWidth, setMeasuredWidth] = useState(520);
  const sceneRef = useRef<LeadScene | null>(null);
  const stitched = useMemo(
    () => stitchBeatWaveform(props.lead, props.values, props.heartbeatIntervals, props.beats),
    [props.beats, props.heartbeatIntervals, props.lead, props.values],
  );
  const fullXDomain = useMemo<Domain>(
    () => [0, Math.max(1, (stitched?.values.length ?? 1) - 1)],
    [stitched],
  );
  const baseYDomain = useMemo(() => paddedY(stitched?.values ?? []), [stitched]);
  const interaction = useLeadInteraction({
    sceneRef,
    lead: props.lead,
    plotKey: props.lead,
    width: measuredWidth,
    height: props.plotHeight,
    margin: FIGURE_MARGIN,
    fullXDomain,
    baseYDomain,
    onDragPreview: props.onDragPreview,
    viewportCommand: props.viewportCommand,
    xLocked: false,
    yLocked: false,
    samplingRate: props.samplingRate,
    windowStartSample: props.windowStartSample ?? 0,
    showDelineation: props.showDelineation,
    showEvents: false,
    events: [],
    tooltipPreferBelow: true,
    mentionAxisLock: false,
  });
  const box = plotBox(measuredWidth, props.plotHeight, FIGURE_MARGIN);
  const scene = useMemo(() => {
    if (!stitched) return null;
    return buildBeatScene(
      props.lead,
      stitched.values,
      stitched.segments,
      stitched.seamSamples,
      stitched.tickLabels,
      interaction.xDomain,
      interaction.yDomain,
      baseYDomain,
      box,
      props.samplingRate,
      props.values.length,
      props.windowStartSample ?? 0,
      props.delineation,
      props.groundTruth,
      props.showDelineation,
      props.showGroundTruth,
      props.showHeartbeats,
      props.heartbeatFills ?? [],
      props.indexGuides ?? [],
      props.steArrows ?? [],
      props.rangeMarkers ?? [],
      props.rrBrackets ?? [],
      props.hoverAlignedFeatures ?? EMPTY_SET,
      props.pinnedAlignedFeatures ?? EMPTY_SET,
      props.hoverEvaluatedIntervals ?? EMPTY_INTERVALS,
      props.pinnedEvaluatedIntervals ?? EMPTY_INTERVALS,
    );
  }, [
    baseYDomain,
    box.bottom,
    box.left,
    box.right,
    box.top,
    interaction.xDomain,
    interaction.yDomain,
    props.delineation,
    props.groundTruth,
    props.heartbeatFills,
    props.indexGuides,
    props.lead,
    props.rangeMarkers,
    props.rrBrackets,
    props.samplingRate,
    props.showDelineation,
    props.showGroundTruth,
    props.showHeartbeats,
    props.hoverAlignedFeatures,
    props.hoverEvaluatedIntervals,
    props.pinnedAlignedFeatures,
    props.pinnedEvaluatedIntervals,
    props.steArrows,
    props.values.length,
    props.windowStartSample,
    stitched,
  ]);
  sceneRef.current = scene;

  useEffect(() => {
    const root = hostRef.current;
    if (!root || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect.width ?? 0;
      if (width > 40) setMeasuredWidth(Math.round(width));
    });
    observer.observe(root);
    return () => observer.disconnect();
  }, []);

  if (!stitched || !scene) {
    return (
      <p className="report-figure-values" data-testid="report-beat-plot-empty">
        {props.lead ? `No in-window beats for lead ${props.lead}` : "Figure needs a lead and beats"}
      </p>
    );
  }

  const markerSize = DELINEATION_MARKER_SIZE * (props.iconScale || 1);
  const traceMarkerSize = TRACE_ALIGNED_MARKER_SIZE * (props.iconScale || 1);
  return (
    <div className="report-beat-plot" ref={hostRef} data-testid="report-beat-plot" data-lead={props.lead}>
      <LeadPlotFrame
        scene={scene}
        interaction={interaction}
        width={measuredWidth}
        height={props.plotHeight}
        margin={FIGURE_MARGIN}
        markerSize={markerSize}
        traceMarkerSize={traceMarkerSize}
        svgClassName="signal-plot-svg"
        svgTestId={`report-beat-plot-svg-${props.lead}`}
        ariaLabel={`Lead ${props.lead}`}
        clipId={`report-beat-clip-${props.lead}`}
        chrome="beats"
        externalZoom={null}
      />
    </div>
  );
}

export function LeadPlot(props: LeadPlotProps) {
  if (props.variant === "beats") return <BeatLeadPlot {...props} />;
  return <TimeLeadPlot {...props} />;
}

