import type { DiagnosisTimelinePayload, SignalEventLabel } from "../types";

/** Own choice. Scrolling follows the tail. Sweep is the other live plot mode. */
export const DEFAULT_LIVE_PLOT_MODE = "scroll" as const;
/** Own choice. Blank this much of the trace just ahead of the sweep cursor. */
export const SWEEP_GAP_SECONDS = 0.25;

export type LivePlotMode = "scroll" | "sweep";

export type TimelineDelta = {
  kind?: string;
  n_samples?: number;
  keep?: number;
  heartbeats_added?: DiagnosisTimelinePayload["heartbeats"];
  diagnoses?: DiagnosisTimelinePayload["diagnoses"];
  values_added?: DiagnosisTimelinePayload["values"];
  cached_ranges?: DiagnosisTimelinePayload["cached_ranges"];
};

/** Session id for `uploaded:live/<id>`. Any other signal is not a live session. */
export function liveSessionIdFromSignal(signalId: string | null | undefined): string | null {
  if (!signalId) {
    return null;
  }
  const match = /^uploaded:live\/([^/]+)$/.exec(signalId.trim());
  return match?.[1] ?? null;
}

export function sweepGapSamples(samplingRate: number, gapSeconds = SWEEP_GAP_SECONDS): number {
  return Math.max(1, Math.round(gapSeconds * Math.max(1, samplingRate)));
}

export function sweepCursorSample(nSamples: number, windowLength: number): number {
  const length = Math.max(1, Math.floor(windowLength));
  return ((Math.floor(nSamples) % length) + length) % length;
}

/** Sweep only while the visible window sits on the newest sample. */
export function liveWindowAtEdge(windowEnd: number, nSamples: number): boolean {
  return nSamples > 0 && windowEnd >= nSamples;
}

function sampleInSweepGap(sample: number, cursor: number, gap: number, length: number): boolean {
  if (gap <= 0) {
    return false;
  }
  const end = cursor + gap;
  if (end <= length) {
    return sample >= cursor && sample < end;
  }
  const wrapped = end % length;
  return sample >= cursor || sample < wrapped;
}

/**
 * Lay window-local points onto a fixed sweep.
 * `windowStart + local` is wrapped into the window, and a gap is left at the cursor.
 * A wrap or a gap starts a new segment so the trace does not draw across the blank.
 */
export function layoutLiveSweep(
  points: Array<[number, number | null]>,
  windowStart: number,
  windowLength: number,
  nSamples: number,
  gapSamples: number,
): Array<Array<[number, number | null]>> {
  const length = Math.max(1, Math.floor(windowLength));
  const cursor = sweepCursorSample(nSamples, length);
  const segments: Array<Array<[number, number | null]>> = [];
  let current: Array<[number, number | null]> = [];
  let previousX: number | null = null;
  for (const [local, value] of points) {
    const absolute = windowStart + local;
    const x = ((absolute % length) + length) % length;
    if (sampleInSweepGap(x, cursor, gapSamples, length)) {
      if (current.length > 0) {
        segments.push(current);
        current = [];
      }
      previousX = null;
      continue;
    }
    if (previousX !== null && x < previousX && current.length > 0) {
      segments.push(current);
      current = [];
    }
    current.push([x, value]);
    previousX = x;
  }
  if (current.length > 0) {
    segments.push(current);
  }
  return segments;
}

export function mergeEventMarkers(
  existing: SignalEventLabel[],
  incoming: SignalEventLabel[],
): SignalEventLabel[] {
  const byId = new Map(existing.map((event) => [event.id, event]));
  for (const event of incoming) {
    const previous = byId.get(event.id);
    byId.set(event.id, previous ? { ...previous, ...event } : event);
  }
  return [...byId.values()].sort((left, right) => left.sample - right.sample || left.id.localeCompare(right.id));
}

/** A result or an error replaces the flushed base. A plot delta does not. */
export function liveEventRefetchesSignal(event: { kind?: string } | null | undefined): boolean {
  const kind = event?.kind;
  return kind === "result" || kind === "error" || kind == null || kind === "";
}

export function nextLiveRanking<T>(
  current: T[],
  event: { kind?: string; ranking?: T[] | null },
): T[] {
  if (!Array.isArray(event.ranking)) {
    return current;
  }
  if (event.kind === "delta" && event.ranking.length === 0 && current.length > 0) {
    return current;
  }
  return event.ranking;
}

/** Place `[start, end)` samples by index. A replayed or overlapping delta overwrites the same indexes. */
export function applyLiveSampleDelta<T extends {
  lead_order?: string[];
  data?: Record<string, Array<number | null>>;
  n_samples?: number;
}>(
  previous: T | null | undefined,
  delta: { start_sample?: number; end_sample?: number; samples?: Record<string, Array<number | null>> | null } | null | undefined,
): T | null {
  if (!previous || !delta?.samples || delta.start_sample == null || delta.end_sample == null) {
    return previous ?? null;
  }
  const start = Math.max(0, Math.floor(delta.start_sample));
  const end = Math.max(start, Math.floor(delta.end_sample));
  const leads = previous.lead_order?.length
    ? previous.lead_order
    : Object.keys(previous.data ?? {});
  const data: Record<string, Array<number | null>> = {};
  for (const lead of leads) {
    const row = [...(previous.data?.[lead] ?? [])];
    if (row.length < end) {
      row.length = end;
    }
    const incoming = delta.samples[lead] ?? [];
    for (let index = 0; index < incoming.length && start + index < end; index += 1) {
      row[start + index] = incoming[index];
    }
    data[lead] = row;
  }
  return {
    ...previous,
    data,
    n_samples: Math.max(previous.n_samples ?? 0, end),
  };
}

/** Keep samples past the flushed base when a result refetch returns only `n_flushed` points. */
export function applyLiveBase<T extends {
  lead_order?: string[];
  data?: Record<string, Array<number | null>>;
  n_samples?: number;
}>(
  previous: T | null | undefined,
  fetched: T,
  nFlushed?: number | null,
): T {
  if (!previous?.data) {
    return fetched;
  }
  const limit = Math.max(0, Math.floor(nFlushed ?? fetched.n_samples ?? 0));
  const leads = fetched.lead_order?.length
    ? fetched.lead_order
    : Object.keys({ ...(previous.data ?? {}), ...(fetched.data ?? {}) });
  const data: Record<string, Array<number | null>> = {};
  for (const lead of leads) {
    const base = [...(fetched.data?.[lead] ?? [])].slice(0, limit);
    const tail = previous.data[lead] ?? [];
    data[lead] = tail.length > base.length ? base.concat(tail.slice(base.length)) : base;
  }
  const lengths = Object.values(data).map((row) => row.length);
  return {
    ...fetched,
    data,
    n_samples: lengths.length ? Math.max(...lengths) : 0,
  };
}

export function applyTimelineDelta(
  previous: DiagnosisTimelinePayload | null | undefined,
  delta: TimelineDelta | null | undefined,
): DiagnosisTimelinePayload | null {
  if (!delta) {
    return previous ?? null;
  }
  const keep = Math.max(0, Number(delta.keep ?? 0));
  const previousBeats = previous?.heartbeats ?? [];
  const startFresh = previous == null || (keep === 0 && previousBeats.length === 0);
  const base = startFresh || previous == null
    ? {
        n_samples: Number(delta.n_samples ?? 0),
        diagnoses: [],
        heartbeats: [],
        values: {},
        cached_ranges: [],
      }
    : previous;
  const heartbeats = [...(base.heartbeats ?? [])].slice(0, keep);
  heartbeats.push(...(delta.heartbeats_added ?? []));
  const diagnoses = delta.diagnoses ?? base.diagnoses ?? [];
  const names = diagnoses.map((item) => item.name);
  const valuesAdded = delta.values_added ?? {};
  const prevValues = base.values ?? {};
  const values: DiagnosisTimelinePayload["values"] = {};
  for (const name of names) {
    const kept = [...(prevValues[name] ?? [])].slice(0, keep);
    kept.push(...(valuesAdded[name] ?? []));
    values[name] = kept;
  }
  return {
    n_samples: Number(delta.n_samples ?? 0),
    diagnoses,
    heartbeats,
    values,
    cached_ranges: delta.cached_ranges ?? [],
  };
}
