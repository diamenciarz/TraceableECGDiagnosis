import { line as d3Line } from "d3";

import { recordingTimeSeconds } from "../../analysisWindow";
import type { SignalDataPayload, SignalDelineationPayload } from "../../types";
import {
  DELINEATION_FEATURE_STYLES,
  type DelineationMarkerKind,
  type DelineationWave,
} from "../../utils/delineationMarkers";

type Domain = [number, number];
type LeadDomainMap = Record<string, Domain>;

export const SIGNAL_LEAD_PLOT_MARGIN = { top: 6, right: 0, bottom: 16, left: 40 };

const MAX_DRAW_POINTS = 8000;
export const ECG_PAPER_MINOR_SECONDS = 0.04;
export const ECG_PAPER_MAJOR_SECONDS = 0.2;
export const ECG_PAPER_MINOR_MV = 0.1;
export const ECG_PAPER_MAJOR_MV = 0.5;
export const ECG_PAPER_MAJOR_EVERY = 5;
export const ECG_PAPER_MIN_MINOR_PX = 2;

type DelineationMarker = {
  feature: string;
  sample: number;
  wave: DelineationWave;
  kind: DelineationMarkerKind;
  color: string;
};

export type EcgPaperGrid = {
  minorPath: string;
  majorPath: string;
  timeSeconds: number[];
  majorTimeSeconds: number[];
  voltages: number[];
  majorVoltages: number[];
};

/** LeadPlot beat paper grid: every step while max > min. */
export function gridStepIndicesEveryStep(min: number, max: number, step: number): number[] {
  if (!(step > 0) || !(max > min)) {
    return [];
  }
  const first = Math.ceil(min / step - 1e-9);
  const last = Math.floor(max / step + 1e-9);
  if (last < first) {
    return [];
  }
  const indices: number[] = [];
  for (let k = first; k <= last; k += 1) {
    indices.push(k);
  }
  return indices;
}

/** SignalPlots full lead grid: includes max === min; caps stride at ~limit indices. */
export function gridStepIndicesCapped(min: number, max: number, step: number, limit = 600): number[] {
  if (!(step > 0) || !(max >= min)) {
    return [];
  }
  const first = Math.ceil(min / step - 1e-9);
  const last = Math.floor(max / step + 1e-9);
  if (last < first) {
    return [];
  }
  const count = last - first + 1;
  const stride = count > limit ? Math.ceil(count / limit) : 1;
  const indices: number[] = [];
  for (let k = first; k <= last; k += stride) {
    indices.push(k);
  }
  return indices;
}

export function buildEcgPaperGrid(options: {
  xDomain: Domain;
  yDomain: Domain;
  xScale: (sample: number) => number;
  yScale: (value: number) => number;
  samplingRate: number;
  windowStartSample: number;
  plotLeft: number;
  plotRight: number;
  plotTop: number;
  plotBottom: number;
}): EcgPaperGrid {
  const fs = Math.max(1, options.samplingRate);
  const windowStart = Math.max(0, options.windowStartSample);
  const t0 = recordingTimeSeconds(options.xDomain[0], windowStart, fs);
  const t1 = recordingTimeSeconds(options.xDomain[1], windowStart, fs);
  const yMin = Math.min(options.yDomain[0], options.yDomain[1]);
  const yMax = Math.max(options.yDomain[0], options.yDomain[1]);

  const xPxPerMinor = Math.abs(
    options.xScale(options.xDomain[0] + ECG_PAPER_MINOR_SECONDS * fs) - options.xScale(options.xDomain[0]),
  );
  const yPxPerMinor = Math.abs(
    options.yScale(yMin + ECG_PAPER_MINOR_MV) - options.yScale(yMin),
  );
  const showMinorX = xPxPerMinor >= ECG_PAPER_MIN_MINOR_PX;
  const showMinorY = yPxPerMinor >= ECG_PAPER_MIN_MINOR_PX;

  const minorSegments: string[] = [];
  const majorSegments: string[] = [];
  const timeSeconds: number[] = [];
  const majorTimeSeconds: number[] = [];
  const voltages: number[] = [];
  const majorVoltages: number[] = [];

  for (const k of gridStepIndicesCapped(t0, t1, ECG_PAPER_MINOR_SECONDS)) {
    const time = k * ECG_PAPER_MINOR_SECONDS;
    const sample = time * fs - windowStart;
    const x = options.xScale(sample);
    if (x < options.plotLeft - 0.5 || x > options.plotRight + 0.5) {
      continue;
    }
    const segment = `M${x.toFixed(2)} ${options.plotTop} V${options.plotBottom}`;
    const isMajor = k % ECG_PAPER_MAJOR_EVERY === 0;
    timeSeconds.push(time);
    if (isMajor) {
      majorTimeSeconds.push(time);
      majorSegments.push(segment);
    } else if (showMinorX) {
      minorSegments.push(segment);
    }
  }

  for (const k of gridStepIndicesCapped(yMin, yMax, ECG_PAPER_MINOR_MV)) {
    const voltage = k * ECG_PAPER_MINOR_MV;
    const y = options.yScale(voltage);
    if (y < options.plotTop - 0.5 || y > options.plotBottom + 0.5) {
      continue;
    }
    const segment = `M${options.plotLeft} ${y.toFixed(2)} H${options.plotRight}`;
    const isMajor = k % ECG_PAPER_MAJOR_EVERY === 0;
    voltages.push(voltage);
    if (isMajor) {
      majorVoltages.push(voltage);
      majorSegments.push(segment);
    } else if (showMinorY) {
      minorSegments.push(segment);
    }
  }

  return {
    minorPath: minorSegments.join(""),
    majorPath: majorSegments.join(""),
    timeSeconds,
    majorTimeSeconds,
    voltages,
    majorVoltages,
  };
}

export function viewTransformForLeadPlot(
  fullXScale: (sample: number) => number,
  visXScale: (sample: number) => number,
  fullYScale: (value: number) => number,
  visYScale: (value: number) => number,
  xAnchor: number,
  yAnchor: number,
): string | undefined {
  const fullXSpan = fullXScale(xAnchor + 1) - fullXScale(xAnchor);
  const visXSpan = visXScale(xAnchor + 1) - visXScale(xAnchor);
  const fullYSpan = fullYScale(yAnchor + 1) - fullYScale(yAnchor);
  const visYSpan = visYScale(yAnchor + 1) - visYScale(yAnchor);
  const sx = visXSpan / (fullXSpan || 1);
  const sy = visYSpan / (fullYSpan || 1);
  const tx = visXScale(xAnchor) - sx * fullXScale(xAnchor);
  const ty = visYScale(yAnchor) - sy * fullYScale(yAnchor);
  if (![sx, sy, tx, ty].every(Number.isFinite)) {
    return undefined;
  }
  if (Math.abs(sx - 1) < 1e-6 && Math.abs(sy - 1) < 1e-6 && Math.abs(tx) < 1e-4 && Math.abs(ty) < 1e-4) {
    return undefined;
  }
  return `translate(${tx} ${ty}) scale(${sx} ${sy})`;
}

export type WavePoint = [number, number | null];

/** A sample the trace can draw. Null, NaN, and infinity are gaps. */
export function isDrawnSample(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function buildSignalSampleSeries(
  signal: Array<number | null | undefined>,
  domain: [number, number],
): WavePoint[] {
  const start = Math.max(0, Math.floor(domain[0]));
  const end = Math.min(signal.length - 1, Math.ceil(domain[1]));
  const span = Math.max(1, end - start + 1);
  const step = Math.max(1, Math.ceil(span / MAX_DRAW_POINTS));

  const points: WavePoint[] = [];
  for (let index = start; index <= end; index += step) {
    const strideEnd = Math.min(end, index + step - 1);
    let broken = !isDrawnSample(signal[index]);
    if (!broken && step > 1) {
      for (let cursor = index + 1; cursor <= strideEnd; cursor += 1) {
        if (!isDrawnSample(signal[cursor])) {
          broken = true;
          break;
        }
      }
    }
    const sample = signal[index];
    points.push([index, !broken && isDrawnSample(sample) ? sample : null]);
  }

  if (points.length === 0 && signal.length > 0) {
    const sample = signal[0];
    points.push([0, isDrawnSample(sample) ? sample : null]);
  }
  return points;
}

/** Line that lifts the pen at null and non-finite samples instead of drawing them as 0. */
export function waveLine(x: (point: WavePoint) => number, y: (point: WavePoint) => number) {
  return d3Line<WavePoint>()
    .defined((point) => isDrawnSample(point[1]))
    .x(x)
    .y(y);
}

export function finiteSampleRange(values: Array<number | null | undefined>): [number, number] {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (!isDrawnSample(value)) {
      continue;
    }
    if (value < min) min = value;
    if (value > max) max = value;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return [-1, 1];
  }
  return [min, max];
}

export function computeSignalBaseYDomains(signal: SignalDataPayload): LeadDomainMap {
  const domains: LeadDomainMap = {};
  for (const lead of signal.lead_order) {
    const values = signal.data[lead] ?? [];
    const [yMin, yMax] = finiteSampleRange(values);
    const yPad = (yMax - yMin || 1) * 0.1;
    domains[lead] = [yMin - yPad, yMax + yPad];
  }
  return domains;
}

export function leadFeatureMap(
  delineation: SignalDelineationPayload | undefined,
  lead: string,
): Record<string, number[]> | undefined {
  if (!delineation) {
    return undefined;
  }
  const direct = delineation[lead];
  if (direct) {
    return direct;
  }
  const needle = lead.toUpperCase();
  for (const [key, value] of Object.entries(delineation)) {
    if (key.toUpperCase() === needle) {
      return value;
    }
  }
  return undefined;
}

export function toWindowLocalSample(raw: number, sampleCount: number, windowStart: number): number | null {
  if (!Number.isFinite(raw)) {
    return null;
  }
  const sample = Math.round(raw);
  if (sample >= 0 && sample < sampleCount) {
    return sample;
  }
  const shifted = sample - Math.max(0, windowStart);
  if (shifted >= 0 && shifted < sampleCount) {
    return shifted;
  }
  return null;
}

export function buildDelineationMarkersForLeadPlot(
  lead: string,
  delineation: SignalDataPayload["delineation"] | undefined,
  xDomain: Domain,
  sampleCount: number,
  windowStart = 0,
): DelineationMarker[] {
  const leadFeatures = leadFeatureMap(delineation, lead);
  if (!leadFeatures) {
    return [];
  }

  const markers: DelineationMarker[] = [];
  for (const [feature, samples] of Object.entries(leadFeatures)) {
    const style = DELINEATION_FEATURE_STYLES[feature];
    if (!style || !Array.isArray(samples)) {
      continue;
    }
    for (const raw of samples) {
      const sample = toWindowLocalSample(Number(raw), sampleCount, windowStart);
      if (sample === null) {
        continue;
      }
      if (sample < xDomain[0] || sample > xDomain[1]) {
        continue;
      }
      markers.push({
        feature,
        sample,
        wave: style.wave,
        kind: style.kind,
        color: style.color,
      });
    }
  }
  return markers;
}

export function svgGlyphInverseScaleX(viewBoxWidth: number, renderedWidth: number): number {
  if (!(viewBoxWidth > 0) || !(renderedWidth > 0)) {
    return 1;
  }
  const scaleX = renderedWidth / viewBoxWidth;
  if (Math.abs(scaleX - 1) < 0.01) {
    return 1;
  }
  return 1 / scaleX;
}
