import { shiftLabelsForWindow } from "./utils/signalLabels";
import type { SignalLabelsPayload } from "./types";

/** Keep in sync with src/symptom_detection/analysis_window.py */

export const ANALYSIS_WINDOW_SECONDS = 10;
export const EVALUATE_DEBOUNCE_MS = 250;
export const AXIOS_EVALUATE_TIMEOUT_MS = 180_000;
export const ANALYSIS_OVERVIEW_POINTS = 800;

export type AnalysisWindow = {
  startSample: number;
  endSample: number;
};

export function samplesForSeconds(seconds: number, samplingRate: number): number {
  const fs = Math.max(1, Math.round(samplingRate));
  return Math.max(1, Math.round(seconds * fs));
}

export function slotSpanSamples(
  samplingRate: number,
  slotSeconds: number = ANALYSIS_WINDOW_SECONDS,
): number {
  return samplesForSeconds(slotSeconds, samplingRate);
}

export function slotIndexForSample(
  sample: number,
  samplingRate: number,
  slotSeconds: number = ANALYSIS_WINDOW_SECONDS,
): number {
  const span = slotSpanSamples(samplingRate, slotSeconds);
  if (Math.floor(sample) <= 0) {
    return 0;
  }
  return Math.floor(Math.floor(sample) / span);
}

export function slotBounds(
  slotIndex: number,
  nSamples: number,
  samplingRate: number,
  slotSeconds: number = ANALYSIS_WINDOW_SECONDS,
): AnalysisWindow {
  const count = Math.max(0, Math.floor(nSamples));
  const span = slotSpanSamples(samplingRate, slotSeconds);
  const start = Math.max(0, Math.floor(slotIndex)) * span;
  return { startSample: start, endSample: Math.min(count, start + span) };
}

export function slotsOverlapping(
  startSample: number,
  endSample: number,
  nSamples: number,
  samplingRate: number,
  slotSeconds: number = ANALYSIS_WINDOW_SECONDS,
): number[] {
  const count = Math.max(0, Math.floor(nSamples));
  let start = Math.floor(startSample);
  let end = Math.floor(endSample);
  if (count <= 0 || end <= start) {
    return [];
  }
  start = Math.max(0, start);
  end = Math.min(count, end);
  if (end <= start) {
    return [];
  }
  const span = slotSpanSamples(samplingRate, slotSeconds);
  const first = Math.floor(start / span);
  const last = Math.floor((end - 1) / span);
  const indexes: number[] = [];
  for (let index = first; index <= last; index += 1) {
    indexes.push(index);
  }
  return indexes;
}

/** Interior grid lines. Sample 0 and the recording end are not ticks. */
export function slotBoundarySamples(
  nSamples: number,
  samplingRate: number,
  slotSeconds: number = ANALYSIS_WINDOW_SECONDS,
): number[] {
  const count = Math.max(0, Math.floor(nSamples));
  const span = slotSpanSamples(samplingRate, slotSeconds);
  if (span <= 0 || count <= span) {
    return [];
  }
  const bounds: number[] = [];
  for (let sample = span; sample < count; sample += span) {
    bounds.push(sample);
  }
  return bounds;
}

export function analysisWindowSampleCount(nSamples: number, samplingRate: number): number {
  const count = Math.max(0, Math.floor(nSamples));
  if (count === 0) {
    return 0;
  }
  return Math.min(count, samplesForSeconds(ANALYSIS_WINDOW_SECONDS, samplingRate));
}

export function clampAnalysisWindow(
  startSample: number | null,
  endSample: number | null,
  nSamples: number,
  samplingRate: number,
): AnalysisWindow {
  const count = Math.max(0, Math.floor(nSamples));
  if (count === 0) {
    return { startSample: 0, endSample: 0 };
  }
  const length = analysisWindowSampleCount(count, samplingRate);
  if (count <= length) {
    return { startSample: 0, endSample: count };
  }
  if (startSample === null || endSample === null) {
    return { startSample: 0, endSample: length };
  }
  const requested = endSample - startSample;
  const span = Math.min(length, requested > 0 ? requested : length);
  const start = Math.max(0, Math.min(Math.floor(startSample), count - span));
  return { startSample: start, endSample: start + span };
}

export function sliceSignalForWindow<T extends {
  lead_order: string[];
  data: Record<string, Array<number | null>>;
  delineation?: Record<string, Record<string, number[]>>;
  heartbeat_boundaries?: number[];
  window?: unknown;
  labels?: SignalLabelsPayload;
}>(signal: T, startSample: number, endSample: number): T {
  const data: Record<string, Array<number | null>> = {};
  for (const lead of signal.lead_order) {
    data[lead] = (signal.data[lead] ?? []).slice(startSample, endSample);
  }
  return {
    ...signal,
    data,
    delineation: undefined,
    heartbeat_boundaries: [],
    window: undefined,
    labels: shiftLabelsForWindow(signal.labels, startSample, endSample),
  };
}

export function rollingAverageOverview(
  values: Array<number | null>,
  maxPoints: number,
): Array<[number, number | null]> {
  if (values.length === 0 || maxPoints <= 0) {
    return [];
  }
  const finite = (value: number | null | undefined): value is number =>
    typeof value === "number" && Number.isFinite(value);
  if (values.length <= maxPoints) {
    return values.map((value, index) => [index, finite(value) ? value : null]);
  }

  const points: Array<[number, number | null]> = [];
  for (let bin = 0; bin < maxPoints; bin += 1) {
    const start = Math.floor((bin * values.length) / maxPoints);
    const end = Math.floor(((bin + 1) * values.length) / maxPoints);
    const last = Math.max(start + 1, end);
    let sum = 0;
    let count = 0;
    for (let index = start; index < last; index += 1) {
      const value = values[index];
      if (finite(value)) {
        sum += value;
        count += 1;
      }
    }
    points.push([(start + last - 1) / 2, count > 0 ? sum / count : null]);
  }
  return points;
}

export function recordingTimeSeconds(
  windowLocalSample: number,
  windowStartSample: number,
  samplingRate: number,
): number {
  const fs = Math.max(1, samplingRate);
  return (windowLocalSample + Math.max(0, windowStartSample)) / fs;
}

export function lockedXZoomFractions(
  visibleDomain: [number, number],
  fullDomain: [number, number],
): { startFraction: number; endFraction: number } {
  const span = Math.max(1e-9, fullDomain[1] - fullDomain[0]);
  const start = (visibleDomain[0] - fullDomain[0]) / span;
  const end = (visibleDomain[1] - fullDomain[0]) / span;
  return {
    startFraction: Math.min(1, Math.max(0, start)),
    endFraction: Math.min(1, Math.max(0, Math.max(start, end))),
  };
}

export function domainFromZoomFractions(
  fractions: { startFraction: number; endFraction: number },
  fullDomain: [number, number],
): [number, number] {
  const span = fullDomain[1] - fullDomain[0];
  const start = fullDomain[0] + fractions.startFraction * span;
  const end = fullDomain[0] + fractions.endFraction * span;
  if (!(end > start)) {
    return [fullDomain[0], fullDomain[1]];
  }
  return [start, end];
}

export function remapDomainAcrossWindows(
  domain: [number, number],
  previousFull: [number, number],
  nextFull: [number, number],
): [number, number] {
  return domainFromZoomFractions(lockedXZoomFractions(domain, previousFull), nextFull);
}

export function recordingSampleCount(signal: {
  n_samples?: number;
  lead_order: string[];
  data: Record<string, Array<number | null>>;
} | null | undefined): number {
  if (!signal) {
    return 0;
  }
  if (typeof signal.n_samples === "number" && Number.isFinite(signal.n_samples) && signal.n_samples > 0) {
    return Math.floor(signal.n_samples);
  }
  const lead = signal.lead_order[0];
  return signal.data[lead]?.length ?? 0;
}
