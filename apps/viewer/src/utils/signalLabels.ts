import type {
  SignalDocumentLink,
  SignalEventLabel,
  SignalLabelsPayload,
  SignalRegionLabel,
  SignalTerritoryLabel,
} from "../types";

/** Same mapping as evaluation/staff_eval.py ARTERY_LEADS. */
export const ARTERY_LEADS: Record<string, readonly string[]> = {
  LAD: ["V1", "V2", "V3", "V4", "I", "aVL"],
  RCA: ["II", "III", "aVF"],
  LCX: ["I", "aVL", "V5", "V6"],
  LM: ["I", "aVL", "V1", "V2", "V3", "V4", "V5", "V6", "aVR"],
};

const LABEL_COLOR_PALETTE = [
  "#c0392b",
  "#2980b9",
  "#27ae60",
  "#8e44ad",
  "#d35400",
  "#16a085",
  "#2c3e50",
  "#e67e22",
  "#1abc9c",
  "#9b59b6",
  "#c0396b",
  "#2471a3",
];

export const EMPTY_SIGNAL_LABELS: SignalLabelsPayload = {
  dataset: null,
  record_id: null,
  documents: [],
  diagnoses: [],
  delineation: {},
  regions: [],
  events: [],
  territories: [],
};

export function emptySignalLabels(): SignalLabelsPayload {
  return {
    dataset: null,
    record_id: null,
    documents: [],
    diagnoses: [],
    delineation: {},
    regions: [],
    events: [],
    territories: [],
  };
}

function documentLinks(raw: SignalLabelsPayload["documents"]): SignalDocumentLink[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const documents: SignalDocumentLink[] = [];
  for (const item of raw) {
    const link = item?.link?.trim();
    if (!link) {
      continue;
    }
    const name = item.name?.trim() || link;
    documents.push({ name, link });
  }
  return documents;
}

export function normalizeSignalLabels(raw: SignalLabelsPayload | null | undefined): SignalLabelsPayload {
  const labels: SignalLabelsPayload = {
    dataset: raw?.dataset ?? null,
    record_id: raw?.record_id ?? null,
    documents: documentLinks(raw?.documents),
    diagnoses: [...(raw?.diagnoses ?? [])],
    delineation: raw?.delineation ? { ...raw.delineation } : {},
    regions: [...(raw?.regions ?? [])],
    events: [...(raw?.events ?? [])],
    territories: [...(raw?.territories ?? [])].map(withTerritoryLeads),
  };
  assignMissingLabelColors(labels);
  return labels;
}

export function territoryLeads(territory: SignalTerritoryLabel): string[] {
  if (territory.leads.length > 0) {
    return territory.leads;
  }
  return [...(ARTERY_LEADS[territory.artery.trim().toUpperCase()] ?? [])];
}

export function withTerritoryLeads(territory: SignalTerritoryLabel): SignalTerritoryLabel {
  const leads = territoryLeads(territory);
  return leads === territory.leads ? territory : { ...territory, leads };
}

export function territoryCaption(territory: SignalTerritoryLabel): string {
  const head = territory.label ? `${territory.artery} · ${territory.label}` : territory.artery;
  const leads = territoryLeads(territory);
  if (!leads.length) {
    return head;
  }
  return `${head} \u2192 ${leads.join(", ")}`;
}

export function assignMissingLabelColors(labels: SignalLabelsPayload): void {
  const used = new Set<string>();
  for (const item of [...labels.regions, ...labels.events]) {
    const color = item.color?.trim();
    if (color) {
      used.add(color.toLowerCase());
    }
  }
  let paletteIndex = 0;
  const nextColor = () => {
    for (let step = 0; step < LABEL_COLOR_PALETTE.length; step += 1) {
      const candidate = LABEL_COLOR_PALETTE[paletteIndex % LABEL_COLOR_PALETTE.length];
      paletteIndex += 1;
      if (!used.has(candidate.toLowerCase())) {
        used.add(candidate.toLowerCase());
        return candidate;
      }
    }
    const fallback = LABEL_COLOR_PALETTE[paletteIndex % LABEL_COLOR_PALETTE.length];
    paletteIndex += 1;
    return fallback;
  };
  for (const item of [...labels.regions, ...labels.events]) {
    if (!item.color?.trim()) {
      item.color = nextColor();
    }
  }
}

export function regionAppliesToLead(region: SignalRegionLabel, lead: string): boolean {
  if (!region.leads || region.leads.length === 0) {
    return true;
  }
  const wanted = lead.trim().toUpperCase();
  return region.leads.some((name) => name.trim().toUpperCase() === wanted);
}

export function territoriesForLead(
  territories: SignalTerritoryLabel[],
  lead: string,
): SignalTerritoryLabel[] {
  const wanted = lead.trim().toUpperCase();
  return territories.filter((territory) => (
    territoryLeads(territory).some((name) => name.trim().toUpperCase() === wanted)
  ));
}

export function shiftLabelsForWindow(
  labels: SignalLabelsPayload | null | undefined,
  startSample: number,
  endSample: number,
): SignalLabelsPayload {
  const source = normalizeSignalLabels(labels);
  const start = Math.max(0, Math.floor(startSample));
  const end = Math.max(start, Math.floor(endSample));
  const length = end - start;
  const delineation: SignalLabelsPayload["delineation"] = {};
  for (const [lead, features] of Object.entries(source.delineation ?? {})) {
    const nextFeatures: Record<string, number[]> = {};
    for (const [feature, samples] of Object.entries(features)) {
      const local = samples
        .map((sample) => sample - start)
        .filter((sample) => sample >= 0 && sample < length);
      if (local.length > 0) {
        nextFeatures[feature] = local;
      }
    }
    if (Object.keys(nextFeatures).length > 0) {
      delineation[lead] = nextFeatures;
    }
  }
  return {
    dataset: source.dataset,
    record_id: source.record_id,
    documents: source.documents,
    diagnoses: source.diagnoses,
    delineation,
    regions: source.regions.flatMap((region) => {
      const regionStart = Math.max(region.start_sample, start);
      const regionEnd = Math.min(region.end_sample, end);
      if (regionEnd <= regionStart) {
        return [];
      }
      return [{
        ...region,
        start_sample: regionStart - start,
        end_sample: regionEnd - start,
      }];
    }),
    events: source.events.flatMap((event) => {
      if (event.sample < start || event.sample >= end) {
        return [];
      }
      return [{ ...event, sample: event.sample - start }];
    }),
    territories: source.territories.flatMap((territory) => {
      if (territory.start_sample == null && territory.end_sample == null) {
        return [withTerritoryLeads(territory)];
      }
      const regionStart = Math.max(territory.start_sample ?? start, start);
      const regionEnd = Math.min(territory.end_sample ?? end, end);
      if (regionEnd <= regionStart) {
        return [];
      }
      return [{
        ...withTerritoryLeads(territory),
        start_sample: regionStart - start,
        end_sample: regionEnd - start,
      }];
    }),
  };
}

export function visibleRegionsForLead(
  regions: SignalRegionLabel[],
  lead: string,
  xDomain: [number, number],
): SignalRegionLabel[] {
  return regions.filter((region) => (
    regionAppliesToLead(region, lead)
    && region.end_sample > xDomain[0]
    && region.start_sample < xDomain[1]
  ));
}

/** Inclusive sample gap at which two regions still count as sharing a boundary. */
export const REGION_BOUNDARY_MAX_GAP_SAMPLES = 1;

export type RegionBoundaryCaption = {
  sample: number;
  left: SignalRegionLabel;
  right: SignalRegionLabel;
};

/** Abutting region pairs whose shared boundary falls inside `xDomain`. */
export function regionBoundaryCaptions(
  regions: SignalRegionLabel[],
  lead: string,
  xDomain: [number, number],
  maxGapSamples = REGION_BOUNDARY_MAX_GAP_SAMPLES,
): RegionBoundaryCaption[] {
  const applicable = regions.filter((region) => (
    regionAppliesToLead(region, lead)
    && region.end_sample > region.start_sample
  ));
  const captions: RegionBoundaryCaption[] = [];
  const seen = new Set<string>();
  for (const left of applicable) {
    for (const right of applicable) {
      if (left.id === right.id) {
        continue;
      }
      const gap = right.start_sample - left.end_sample;
      if (gap < 0 || gap > maxGapSamples) {
        continue;
      }
      const sample = gap === 0
        ? left.end_sample
        : (left.end_sample + right.start_sample) / 2;
      if (sample < xDomain[0] || sample > xDomain[1]) {
        continue;
      }
      const key = `${left.id}|${right.id}|${sample}`;
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      captions.push({ sample, left, right });
    }
  }
  captions.sort((a, b) => (
    a.sample - b.sample
    || a.left.id.localeCompare(b.left.id)
    || a.right.id.localeCompare(b.right.id)
  ));
  return captions;
}

export function visibleEventsForDomain(
  events: SignalEventLabel[],
  xDomain: [number, number],
): SignalEventLabel[] {
  return events.filter((event) => event.sample >= xDomain[0] && event.sample <= xDomain[1]);
}
