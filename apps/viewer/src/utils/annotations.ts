import type {
  AnnotationEvent,
  AnnotationRange,
  AnnotationsPayload,
  SignalEventLabel,
  SignalRegionLabel,
} from "../types";

export const AGENT_READS_NOTE = "The reasoning agent reads these. They are never scored.";

export function annotationRangeOverlays(ranges: AnnotationRange[]): SignalRegionLabel[] {
  return ranges.map((range, index) => ({
    id: `ann-range-${index}`,
    label: range.label,
    start_sample: range.start_sample,
    end_sample: range.end_sample,
    color: range.color,
    leads: range.leads ?? null,
  }));
}

export function annotationEventOverlays(events: AnnotationEvent[]): SignalEventLabel[] {
  return events.map((event, index) => ({
    id: `ann-event-${index}`,
    label: event.label,
    sample: event.sample,
    color: event.color,
  }));
}

export function annotationCounts(payload: AnnotationsPayload | null | undefined): {
  labels: number;
  events: number;
  ranges: number;
} {
  return {
    labels: payload?.diagnoses.length ?? 0,
    events: payload?.events.length ?? 0,
    ranges: payload?.ranges.length ?? 0,
  };
}

export function validateAnnotationDraft(
  payload: AnnotationsPayload,
  nSamples: number,
  channels: string[],
): string | null {
  const allowed = new Set(channels.map((name) => name.trim().toUpperCase()));
  for (const event of payload.events) {
    if (!Number.isFinite(event.sample) || event.sample < 0 || event.sample >= nSamples) {
      return `Sample ${event.sample} is outside the recording (length ${nSamples})`;
    }
  }
  for (const range of payload.ranges) {
    if (range.start_sample >= range.end_sample) {
      return "Range start must be before end";
    }
    if (range.start_sample < 0 || range.start_sample >= nSamples || range.end_sample < 0 || range.end_sample >= nSamples) {
      return `Sample range ${range.start_sample}–${range.end_sample} is outside the recording (length ${nSamples})`;
    }
    for (const lead of range.leads ?? []) {
      if (!allowed.has(lead.trim().toUpperCase())) {
        return `Lead ${lead} is not in this recording`;
      }
    }
  }
  for (const item of payload.diagnoses) {
    if (!item.label.trim()) {
      return "Annotation label is required";
    }
  }
  for (const item of [...payload.events, ...payload.ranges]) {
    if (!item.label.trim()) {
      return "Annotation label is required";
    }
  }
  return null;
}
