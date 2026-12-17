import type { DiagnosisTimelineKind } from "../types";
import { SNAP_GRAPH_PANE_EDGE_RATIO } from "./uiPreferences";

export const DIAGNOSIS_BOOLEAN_TRUE = "#dc2626";
export const DIAGNOSIS_UNKNOWN = "rgba(148, 163, 184, 0.38)";
export const DIAGNOSIS_FRACTION_GREEN = "#22c55e";
export const DIAGNOSIS_FRACTION_ORANGE = "#f97316";
export const DIAGNOSIS_FRACTION_RED = "#dc2626";
export const DIAGNOSIS_TIMELINE_DEFAULT_HEIGHT = 160;
export const DIAGNOSIS_TIMELINE_COLLAPSE_PX = 24;
export const DIAGNOSIS_TIMELINE_ROW_HEIGHT = 22;
/** Keep in sync with `.signal-plot-header` width and `PLOT_MARGIN` in SignalPlots. */
export const SIGNAL_PLOT_HEADER_WIDTH = 52;
export const SIGNAL_PLOT_MARGIN_LEFT = 40;
export const SIGNAL_PLOT_SCROLL_PAD_RIGHT = 8;
/** Left gutter for names: lead-header column plus the ECG y-axis margin. */
export const DIAGNOSIS_TIMELINE_LABEL_WIDTH = SIGNAL_PLOT_HEADER_WIDTH + SIGNAL_PLOT_MARGIN_LEFT;

type Domain = [number, number];

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function hexToRgb(hex: string): [number, number, number] {
  const normalized = hex.replace("#", "");
  return [
    Number.parseInt(normalized.slice(0, 2), 16),
    Number.parseInt(normalized.slice(2, 4), 16),
    Number.parseInt(normalized.slice(4, 6), 16),
  ];
}

function lerpChannel(start: number, end: number, t: number): number {
  return Math.round(start + (end - start) * t);
}

function lerpHex(start: string, end: string, t: number): string {
  const from = hexToRgb(start);
  const to = hexToRgb(end);
  const amount = clamp(t, 0, 1);
  const rgb = from.map((channel, index) => lerpChannel(channel, to[index] ?? channel, amount));
  return `#${rgb.map((channel) => channel.toString(16).padStart(2, "0")).join("")}`;
}

export function diagnosisCellFill(
  value: boolean | number | null | undefined,
  kind: DiagnosisTimelineKind = "boolean",
): string | null {
  if (value == null) {
    return DIAGNOSIS_UNKNOWN;
  }
  if (kind === "boolean" || typeof value === "boolean") {
    return value ? DIAGNOSIS_BOOLEAN_TRUE : null;
  }
  const amount = clamp(Number(value), 0, 1);
  if (!Number.isFinite(amount)) {
    return DIAGNOSIS_UNKNOWN;
  }
  if (amount <= 0.5) {
    return lerpHex(DIAGNOSIS_FRACTION_GREEN, DIAGNOSIS_FRACTION_ORANGE, amount * 2);
  }
  return lerpHex(DIAGNOSIS_FRACTION_ORANGE, DIAGNOSIS_FRACTION_RED, (amount - 0.5) * 2);
}

export function snapDiagnosisTimelineHeight(height: number, maxHeight: number): number {
  if (!Number.isFinite(height) || !Number.isFinite(maxHeight)) {
    return 0;
  }
  const ceiling = Math.max(0, maxHeight);
  const clamped = clamp(height, 0, ceiling);
  if (ceiling <= 0) {
    return 0;
  }
  const ratio = clamped / ceiling;
  if (ratio <= SNAP_GRAPH_PANE_EDGE_RATIO) {
    return 0;
  }
  if (ratio >= 1 - SNAP_GRAPH_PANE_EDGE_RATIO) {
    return ceiling;
  }
  return clamped;
}

export function windowLocalToAbsolute(domain: Domain, windowStart: number): Domain {
  const offset = Math.max(0, windowStart);
  return [domain[0] + offset, domain[1] + offset];
}

export function absoluteToWindowLocal(
  domain: Domain,
  windowStart: number,
  windowSampleCount: number,
): Domain {
  const offset = Math.max(0, windowStart);
  const span = Math.max(1, windowSampleCount - 1);
  const start = clamp(domain[0] - offset, 0, span);
  const end = clamp(domain[1] - offset, start + 1e-6, span);
  return [start, end];
}

export function complementRanges(
  nSamples: number,
  cached: Array<{ start_sample: number; end_sample: number }>,
): Array<[number, number]> {
  const count = Math.max(0, Math.floor(nSamples));
  if (count <= 0) {
    return [];
  }
  const sorted = [...cached]
    .map((range) => [Math.max(0, range.start_sample), Math.min(count, range.end_sample)] as [number, number])
    .filter(([start, end]) => end > start)
    .sort((left, right) => left[0] - right[0]);
  const gaps: Array<[number, number]> = [];
  let cursor = 0;
  for (const [start, end] of sorted) {
    if (start > cursor) {
      gaps.push([cursor, start]);
    }
    cursor = Math.max(cursor, end);
  }
  if (cursor < count) {
    gaps.push([cursor, count]);
  }
  return gaps;
}
