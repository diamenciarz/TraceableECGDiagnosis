export { leadFeatureMap } from "../components/signal/signalLeadPlotShared";

export type BeatSegment = {
  ordinal: number;
  srcStart: number;
  srcEnd: number;
  destStart: number;
  destEnd: number;
};

export type StitchedBeatWaveform = {
  lead: string;
  values: Array<number | null>;
  segments: BeatSegment[];
  seamSamples: number[];
  tickLabels: Array<{ sample: number; label: string }>;
};

function toLocalSample(raw: number, sampleCount: number, windowStart: number): number | null {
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

export function stitchBeatWaveform(
  lead: string,
  values: Array<number | null> | undefined,
  intervals: Array<[number, number]>,
  ordinals: number[],
): StitchedBeatWaveform | null {
  if (!values?.length || !ordinals.length) {
    return null;
  }
  const unique = [...new Set(ordinals.filter((item) => Number.isInteger(item)))].sort(
    (left, right) => left - right,
  );
  const segments: BeatSegment[] = [];
  const stitched: Array<number | null> = [];
  for (const ordinal of unique) {
    const interval = intervals[ordinal];
    if (!interval) {
      continue;
    }
    const srcStart = Math.max(0, Math.round(interval[0]));
    const srcEnd = Math.min(values.length, Math.round(interval[1]));
    if (srcEnd <= srcStart) {
      continue;
    }
    const destStart = stitched.length;
    for (let index = srcStart; index < srcEnd; index += 1) {
      const sample = values[index];
      stitched.push(typeof sample === "number" && Number.isFinite(sample) ? sample : null);
    }
    segments.push({
      ordinal,
      srcStart,
      srcEnd,
      destStart,
      destEnd: stitched.length,
    });
  }
  if (!segments.length || stitched.length < 2) {
    return null;
  }
  const seamSamples = segments.slice(1).map((segment) => segment.destStart);
  const tickLabels = segments.map((segment) => ({
    sample: (segment.destStart + Math.max(segment.destStart, segment.destEnd - 1)) / 2,
    label: String(segment.ordinal),
  }));
  return {
    lead,
    values: stitched,
    segments,
    seamSamples,
    tickLabels,
  };
}

export function remapSamplesToStitch(
  samples: number[] | undefined,
  segments: BeatSegment[],
  sampleCount: number,
  windowStart = 0,
): number[] {
  if (!samples?.length || !segments.length) {
    return [];
  }
  const remapped: number[] = [];
  for (const raw of samples) {
    const local = toLocalSample(Number(raw), sampleCount, windowStart);
    if (local === null) {
      continue;
    }
    for (const segment of segments) {
      if (local >= segment.srcStart && local < segment.srcEnd) {
        remapped.push(segment.destStart + (local - segment.srcStart));
        break;
      }
    }
  }
  return remapped;
}

export function remapDelineationToStitch(
  features: Record<string, number[]> | undefined,
  segments: BeatSegment[],
  sampleCount: number,
  windowStart = 0,
): Record<string, number[]> {
  const out: Record<string, number[]> = {};
  if (!features) {
    return out;
  }
  for (const [name, samples] of Object.entries(features)) {
    const remapped = remapSamplesToStitch(samples, segments, sampleCount, windowStart);
    if (remapped.length) {
      out[name] = remapped;
    }
  }
  return out;
}

function toLocalEndpoint(raw: number, sampleCount: number, windowStart: number): number | null {
  const local = toLocalSample(raw, sampleCount, windowStart);
  if (local !== null) {
    return local;
  }
  if (!Number.isFinite(raw)) {
    return null;
  }
  const sample = Math.round(raw);
  if (sample === sampleCount) {
    return sampleCount;
  }
  const shifted = sample - Math.max(0, windowStart);
  if (shifted === sampleCount) {
    return sampleCount;
  }
  return null;
}

/** Half-open recording interval clipped to each chosen beat. Gaps between beats are not bridged. */
export function remapHalfOpenToStitch(
  start: number,
  end: number,
  segments: BeatSegment[],
  sampleCount: number,
  windowStart = 0,
): Array<{ start: number; end: number }> {
  const srcStart = toLocalEndpoint(Math.min(start, end), sampleCount, windowStart);
  const srcEnd = toLocalEndpoint(Math.max(start, end), sampleCount, windowStart);
  if (srcStart === null || srcEnd === null || srcEnd <= srcStart) {
    return [];
  }
  const pieces: Array<{ start: number; end: number }> = [];
  for (const segment of segments) {
    const overlapStart = Math.max(srcStart, segment.srcStart);
    const overlapEnd = Math.min(srcEnd, segment.srcEnd);
    if (overlapEnd <= overlapStart) {
      continue;
    }
    pieces.push({
      start: segment.destStart + (overlapStart - segment.srcStart),
      end: segment.destStart + (overlapEnd - segment.srcStart),
    });
  }
  return pieces;
}

/** Inclusive recording interval. A marker is omitted when either endpoint is outside the chosen beats. */
export function remapClosedToStitch(
  start: number,
  end: number,
  segments: BeatSegment[],
  sampleCount: number,
  windowStart = 0,
): Array<{ start: number; end: number }> {
  const srcStart = toLocalSample(Math.min(start, end), sampleCount, windowStart);
  const srcEnd = toLocalSample(Math.max(start, end), sampleCount, windowStart);
  if (srcStart === null || srcEnd === null) {
    return [];
  }
  const pieces: Array<{ start: number; end: number }> = [];
  for (const segment of segments) {
    const left = Math.max(srcStart, segment.srcStart);
    const right = Math.min(srcEnd, segment.srcEnd - 1);
    if (right < left) {
      continue;
    }
    pieces.push({
      start: segment.destStart + (left - segment.srcStart),
      end: segment.destStart + (right - segment.srcStart),
    });
  }
  return pieces;
}

export function sourceSampleForStitch(
  sample: number,
  segments: BeatSegment[],
): { ordinal: number; source: number } | null {
  const index = Math.round(sample);
  for (const segment of segments) {
    if (index >= segment.destStart && index < segment.destEnd) {
      return {
        ordinal: segment.ordinal,
        source: segment.srcStart + (index - segment.destStart),
      };
    }
  }
  return null;
}
