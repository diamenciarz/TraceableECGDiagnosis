import type {
  BeatSlotStatus,
  HeartbeatFillMarker,
  IndexGuideMarker,
  RrWidthBracket,
  RuleVisualization,
  SignalDelineationPayload,
  SignalIndexPayload,
  SignalLeadOverlay,
  SignalRangeMarker,
  SignalTraceNode,
  TraceTreeNode,
} from "../types";

const AUTO_FOCUS_CONTEXT_PADDING = 160;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asNumber(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  if (Array.isArray(value) && value.length === 1) {
    return asNumber(value[0]);
  }
  return null;
}

function asNumberList(value: unknown): number[] {
  if (!Array.isArray(value)) return [];
  return value
    .map((item) => asNumber(item))
    .filter((item): item is number => item != null);
}

export function normalizeIndexes(raw: unknown): SignalIndexPayload {
  if (isRecord(raw)) {
    const rawKind = typeof raw.kind === "string" ? raw.kind : null;
    const kind = rawKind === "ranges" ? "ranges" : rawKind === "points" ? "points" : null;
    const points = asNumberList(raw.points);
    const rangeCandidates = Array.isArray(raw.ranges) ? raw.ranges : [];
    const ranges: [number, number][] = rangeCandidates
      .filter((entry): entry is [unknown, unknown] => Array.isArray(entry) && entry.length === 2)
      .map((entry) => [Number(entry[0]), Number(entry[1])])
      .filter((entry): entry is [number, number] => Number.isFinite(entry[0]) && Number.isFinite(entry[1]));

    if (rawKind === "empty") {
      return {
        kind: "points",
        points: [],
        ranges: [],
      };
    }

    if (rawKind === "matrix") {
      return normalizeIndexes(Array.isArray(raw.values) ? raw.values : []);
    }

    if (kind) {
      return { kind, points, ranges };
    }

    return {
      kind: ranges.length ? "ranges" : "points",
      points,
      ranges,
    };
  }

  if (Array.isArray(raw)) {
    const isRangeArray = raw.length > 0 && raw.every((entry) => Array.isArray(entry) && entry.length === 2);
    if (isRangeArray) {
      const ranges = raw
        .map((entry) => [Number(entry[0]), Number(entry[1])])
        .filter((entry): entry is [number, number] => Number.isFinite(entry[0]) && Number.isFinite(entry[1]));
      return {
        kind: "ranges",
        points: [],
        ranges,
      };
    }

    return {
      kind: "points",
      points: asNumberList(raw),
      ranges: [],
    };
  }

  return {
    kind: "points",
    points: [],
    ranges: [],
  };
}

export function normalizeTraceNode(raw: unknown): SignalTraceNode | null {
  if (!isRecord(raw)) {
    return null;
  }

  const nodeName = typeof raw.node_name === "string" ? raw.node_name : null;
  if (!nodeName) {
    return null;
  }

  const childrenRaw = Array.isArray(raw.components) ? raw.components : [];
  const children = childrenRaw
    .map((child) => normalizeTraceNode(child))
    .filter((child): child is SignalTraceNode => Boolean(child));

  const delineationFeatures = Array.isArray(raw.delineation_features)
    ? raw.delineation_features.filter((item): item is string => typeof item === "string")
    : undefined;

  return {
    node_name: nodeName,
    source: typeof raw.source === "string" ? raw.source : null,
    formula: typeof raw.formula === "string" ? raw.formula : null,
    lead: typeof raw.lead === "string" ? raw.lead : null,
    metric_name: typeof raw.metric_name === "string" ? raw.metric_name : null,
    delineation_features: delineationFeatures,
    value: raw.value,
    indexes: normalizeIndexes(raw.indexes),
    beat_ids: Array.isArray(raw.beat_ids)
      ? raw.beat_ids.map((item) => Number(item)).filter((item) => Number.isFinite(item))
      : undefined,
    components: children,
    datatype: typeof raw.datatype === "string" ? raw.datatype : undefined,
    available: typeof raw.available === "boolean" ? raw.available : undefined,
    value_quote: typeof raw.value_quote === "string" ? raw.value_quote : undefined,
  };
}

export type TracePresentation = {
  lead: string;
  indexes: SignalIndexPayload;
  beatIds: number[];
  showIndexes: boolean;
  showHeartbeats: boolean;
};

export function isConcreteLead(lead: string | null | undefined): lead is string {
  const value = lead?.trim() ?? "";
  return value.length > 0 && value.toLowerCase() !== "derived" && value.toLowerCase() !== "n/a";
}

export function isBooleanTraceValue(value: unknown): boolean {
  if (typeof value === "boolean") {
    return true;
  }
  return Array.isArray(value) && value.length > 0 && value.every((item) => typeof item === "boolean");
}

/**
 * Beat ids of a value list, or null when the list is unattributed.
 * Ids attribute the values only when they are an integer list of the same length (STA-480).
 * No `0..n-1` is ever invented from list positions.
 */
export function attributedBeatIds(value: unknown, beatIds: unknown): number[] | null {
  if (!Array.isArray(value) || !Array.isArray(beatIds) || beatIds.length !== value.length) {
    return null;
  }
  const ids: number[] = [];
  for (const raw of beatIds) {
    if (typeof raw === "boolean" || raw === null || raw === "" || !Number.isInteger(Number(raw))) {
      return null;
    }
    ids.push(Number(raw));
  }
  return ids;
}

function booleanList(value: unknown): boolean[] {
  if (typeof value === "boolean") {
    return [value];
  }
  if (Array.isArray(value)) {
    return value.filter((item): item is boolean => typeof item === "boolean");
  }
  return [];
}

function boundingIndexes(indexesList: SignalIndexPayload[]): SignalIndexPayload {
  const samples: number[] = [];
  for (const indexes of indexesList) {
    for (const point of indexes.points ?? []) {
      samples.push(point);
    }
    for (const [start, end] of indexes.ranges ?? []) {
      samples.push(start, end);
    }
  }
  if (samples.length === 0) {
    return { kind: "points", points: [], ranges: [] };
  }
  const min = Math.min(...samples);
  const max = Math.max(...samples);
  if (min === max) {
    return { kind: "points", points: [min], ranges: [] };
  }
  return { kind: "ranges", points: [], ranges: [[min, max]] };
}

function indexesArePresent(indexes: SignalIndexPayload | null | undefined): boolean {
  if (!indexes) {
    return false;
  }
  return (indexes.points?.length ?? 0) > 0 || (indexes.ranges?.length ?? 0) > 0;
}

export function isScalarTraceValue(value: unknown): boolean {
  return value !== undefined && value !== null && !Array.isArray(value);
}

export function broadcastScalarToCount(value: unknown, count: number): unknown {
  if (Array.isArray(value) || count <= 0 || !isScalarTraceValue(value)) {
    return value;
  }
  return Array.from({ length: count }, () => value);
}

export function resolveTracePresentation(node: SignalTraceNode): TracePresentation {
  const children = node.components ?? [];
  const childPresentations = children.map(resolveTracePresentation);
  const concreteLeads = Array.from(
    new Set(childPresentations.map((child) => child.lead).filter(isConcreteLead)),
  );

  if (children.length === 0) {
    const lead = isConcreteLead(node.lead) ? node.lead : (node.lead ?? "").trim() || "n/a";
    const indexes = normalizeIndexes(node.indexes);
    return {
      lead,
      indexes,
      beatIds: node.beat_ids ?? [],
      showIndexes: indexesArePresent(indexes),
      showHeartbeats: false,
    };
  }

  if (concreteLeads.length === 1) {
    const lead = concreteLeads[0];
    if (children.length === 1) {
      const child = childPresentations[0];
      return {
        lead,
        indexes: child.indexes,
        beatIds: child.beatIds,
        showIndexes: child.showIndexes,
        showHeartbeats: false,
      };
    }
    const indexes = boundingIndexes(childPresentations.map((child) => child.indexes));
    return {
      lead,
      indexes,
      beatIds: node.beat_ids ?? [],
      showIndexes: indexesArePresent(indexes),
      showHeartbeats: false,
    };
  }

  if (concreteLeads.length > 1) {
    if (isBooleanTraceValue(node.value)) {
      const beatIds = attributedBeatIds(node.value, node.beat_ids) ?? [];
      return {
        lead: "derived",
        indexes: { kind: "points", points: [], ranges: [] },
        beatIds,
        showIndexes: false,
        showHeartbeats: beatIds.length > 0,
      };
    }
    return {
      lead: "derived",
      indexes: { kind: "points", points: [], ranges: [] },
      beatIds: [],
      showIndexes: false,
      showHeartbeats: false,
    };
  }

  const indexes = normalizeIndexes(node.indexes);
  return {
    lead: node.lead?.trim() || "derived",
    indexes,
    beatIds: node.beat_ids ?? [],
    showIndexes: indexesArePresent(indexes),
    showHeartbeats: false,
  };
}

export function heartbeatIntervalsFromBoundaries(
  boundaries: number[] | undefined,
  sampleCount: number,
): Array<[number, number]> {
  if (!Number.isFinite(sampleCount) || sampleCount <= 0) {
    return [];
  }
  const starts = [0];
  for (const raw of boundaries ?? []) {
    const sample = Math.round(Number(raw));
    if (Number.isFinite(sample) && sample > 0 && sample < sampleCount) {
      starts.push(sample);
    }
  }
  const uniqueStarts = Array.from(new Set(starts)).sort((left, right) => left - right);
  if (uniqueStarts.length < 2) {
    return [];
  }
  const intervals: Array<[number, number]> = [];
  for (let index = 0; index < uniqueStarts.length; index += 1) {
    const start = uniqueStarts[index];
    const end = index + 1 < uniqueStarts.length ? uniqueStarts[index + 1] : sampleCount;
    if (end > start) {
      intervals.push([start, end]);
    }
  }
  return intervals;
}

export function mapBeatIdsToFills(
  beatIds: number[],
  value: unknown,
  intervals: Array<[number, number]>,
): HeartbeatFillMarker[] {
  if (beatIds.length === 0 || intervals.length === 0) {
    return [];
  }
  const flags = booleanList(value);
  const asOrdinals = beatIds.every((id) => Number.isInteger(id) && id >= 0 && id < intervals.length);
  const fills: HeartbeatFillMarker[] = [];
  for (let index = 0; index < beatIds.length; index += 1) {
    const id = beatIds[index];
    const present = flags[index] ?? flags[0] ?? false;
    const status: BeatSlotStatus = present ? "used" : "unused";
    if (asOrdinals) {
      const interval = intervals[id];
      if (interval) {
        fills.push({ start: interval[0], end: interval[1], present, status });
      }
      continue;
    }
    const containing = intervals.find(([start, end]) => id >= start && id < end);
    if (containing) {
      fills.push({ start: containing[0], end: containing[1], present, status });
    }
  }
  return fills;
}

export type BeatSlot = {
  beatId: number;
  sample: number | null;
  value?: unknown;
  label: string;
  status: BeatSlotStatus;
};

function statusFromTraceValue(value: unknown): BeatSlotStatus {
  if (value === null) {
    return "missing";
  }
  if (value === true) {
    return "used";
  }
  if (value === false) {
    return "unused";
  }
  if (value === undefined) {
    return "used";
  }
  return "used";
}

export type HeartbeatSource = {
  beat_ids?: number[];
  value?: unknown;
  indexes?: SignalIndexPayload | null;
  components?: SignalTraceNode[];
};

type HeartbeatRow = {
  beatId: number;
  value: unknown;
  sample: number | null;
};

function indexSampleAt(indexes: SignalIndexPayload, position: number): number | null {
  const point = indexes.points[position];
  if (Number.isFinite(point)) {
    return Math.round(point);
  }
  const range = indexes.ranges[position];
  if (range && Number.isFinite(range[0])) {
    return Math.round(range[0]);
  }
  return null;
}

function valueList(value: unknown): unknown[] {
  if (Array.isArray(value)) {
    return value;
  }
  return value === undefined ? [] : [value];
}

function uniqueChildLeads(source: HeartbeatSource): string[] {
  const leads = new Set<string>();
  for (const child of source.components ?? []) {
    if (isConcreteLead(child.lead)) {
      leads.add(child.lead.trim());
      continue;
    }
    for (const lead of uniqueChildLeads(child)) {
      leads.add(lead);
    }
  }
  return [...leads];
}

/** This node itself has no beat ids, no per-beat value, and no sample indexes. */
export function isRecordingScopedSource(source: HeartbeatSource): boolean {
  const beatIds = (source.beat_ids ?? []).filter((id) => Number.isInteger(id) && id >= 0);
  if (beatIds.length > 0 || Array.isArray(source.value)) {
    return false;
  }
  const indexes = normalizeIndexes(source.indexes);
  return indexes.points.length === 0 && indexes.ranges.length === 0;
}

/**
 * The whole subtree is recording-scoped.
 * A rule can omit its own value and still be beat-scoped through ECG children.
 */
export function isRecordingScopedTree(source: HeartbeatSource): boolean {
  if (!isRecordingScopedSource(source)) {
    return false;
  }
  return (source.components ?? []).every((child) => isRecordingScopedTree(child));
}

function zipHeartbeatRows(source: HeartbeatSource): HeartbeatRow[] {
  if (isRecordingScopedSource(source)) {
    return [];
  }
  const indexes = normalizeIndexes(source.indexes);
  const beatIds = (source.beat_ids ?? []).filter((id) => Number.isInteger(id) && id >= 0);
  const values = valueList(source.value);
  const children = source.components ?? [];
  const hasOwnIndexes = indexes.points.length > 0 || indexes.ranges.length > 0;
  const count = Math.max(
    beatIds.length,
    values.length,
    hasOwnIndexes ? Math.max(indexes.points.length, indexes.ranges.length) : 0,
  );
  const rows: HeartbeatRow[] = [];
  for (let index = 0; index < count; index += 1) {
    rows.push({
      beatId: beatIds[index] ?? index,
      value: values[index],
      sample: hasOwnIndexes ? indexSampleAt(indexes, index) : null,
    });
  }
  if (!hasOwnIndexes && children.length > 0 && uniqueChildLeads(source).length <= 1) {
    const byBeat = new Map(rows.map((row) => [row.beatId, row]));
    for (const child of children) {
      for (const childRow of zipHeartbeatRows(child)) {
        const existing = byBeat.get(childRow.beatId);
        if (existing) {
          if (existing.sample == null) {
            existing.sample = childRow.sample;
          }
        } else {
          byBeat.set(childRow.beatId, childRow);
          rows.push(childRow);
        }
      }
    }
  }
  return rows;
}

function toWindowOrdinal(
  beatId: number,
  windowSize: number,
  intervals: Array<[number, number]>,
): number {
  if (Number.isInteger(beatId) && beatId >= 0 && (windowSize <= 0 || beatId < windowSize)) {
    return beatId;
  }
  const containing = intervals.findIndex(([start, end]) => beatId >= start && beatId < end);
  return containing >= 0 ? containing : beatId;
}

export function usedBeatsFromNode(node: SignalTraceNode): Set<number> | null {
  if (isRecordingScopedSource(node)) {
    return null;
  }
  const beatIds = (node.beat_ids ?? []).filter((id) => Number.isInteger(id) && id >= 0);
  if (isBooleanTraceValue(node.value)) {
    const flags = booleanList(node.value);
    if (beatIds.length > 0) {
      return new Set(
        beatIds.filter((_id, index) => flags[index] === true || (flags.length === 1 && flags[0] === true)),
      );
    }
    return new Set(flags.flatMap((flag, index) => (flag ? [index] : [])));
  }
  return beatIds.length > 0 ? new Set(beatIds) : null;
}

export function slotDisplayLabel(slot: BeatSlot, mode: "index" | "heartbeat" | "value"): string {
  if (mode === "value") {
    if (slot.value === undefined || slot.value === null) {
      return "-";
    }
    return formatTraceValueItem(slot.value);
  }
  if (slot.sample != null) {
    return String(slot.sample);
  }
  if (mode === "index" || slot.status === "missing") {
    return "-";
  }
  return String(slot.beatId);
}

export function alignHeartbeats(
  source: HeartbeatSource,
  options: {
    expectedCount?: number;
    intervals?: Array<[number, number]>;
    usedBeatIds?: Set<number> | null;
    label?: "index" | "heartbeat";
  } = {},
): BeatSlot[] {
  const intervals = options.intervals ?? [];
  const windowSize = Math.max(options.expectedCount ?? 0, intervals.length);
  const byBeat = new Map<number, HeartbeatRow>();
  for (const row of zipHeartbeatRows(source)) {
    const beatId = toWindowOrdinal(row.beatId, windowSize, intervals);
    if (!byBeat.has(beatId)) {
      byBeat.set(beatId, { ...row, beatId });
    }
  }
  const slotCount = Math.max(windowSize, byBeat.size > 0 ? Math.max(...byBeat.keys()) + 1 : 0);
  if (slotCount <= 0) {
    return [];
  }
  if (byBeat.size === 0 && (isRecordingScopedSource(source) || windowSize <= 0)) {
    return [];
  }
  const used = options.usedBeatIds;
  const mode = options.label ?? "index";
  const slots: BeatSlot[] = [];
  for (let beatId = 0; beatId < slotCount; beatId += 1) {
    const row = byBeat.get(beatId);
    if (!row) {
      slots.push({ beatId, sample: null, value: undefined, label: "-", status: "missing" });
      continue;
    }
    const valueStatus = statusFromTraceValue(row.value);
    let status: BeatSlotStatus = "used";
    if (valueStatus === "missing" && row.sample == null) {
      status = "missing";
    } else if (used && !used.has(beatId)) {
      status = "unused";
    } else if (valueStatus === "unused") {
      status = "unused";
    } else if (valueStatus === "missing") {
      status = "missing";
    }
    const slot: BeatSlot = { beatId, sample: row.sample, value: row.value, label: "-", status };
    slot.label = slotDisplayLabel(slot, mode);
    slots.push(slot);
  }
  return slots;
}

export function buildAlignedBeatSlots(options: {
  beatIds?: number[];
  value: unknown;
  indexes?: SignalIndexPayload | null;
  expectedCount?: number;
  intervals?: Array<[number, number]>;
}): BeatSlot[] {
  return alignHeartbeats(
    { beat_ids: options.beatIds, value: options.value, indexes: options.indexes },
    { expectedCount: options.expectedCount, intervals: options.intervals, label: "heartbeat" },
  );
}

export function buildAlignedIndexSlots(options: {
  indexes?: SignalIndexPayload | null;
  beatIds?: number[];
  value?: unknown;
  expectedCount?: number;
  intervals?: Array<[number, number]>;
  usedBeatIds?: Set<number> | null;
}): BeatSlot[] {
  return alignHeartbeats(
    { beat_ids: options.beatIds, value: options.value, indexes: options.indexes },
    {
      expectedCount: options.expectedCount,
      intervals: options.intervals,
      usedBeatIds: options.usedBeatIds,
      label: "index",
    },
  );
}

export function collectIndexSamples(node: SignalTraceNode): number[] {
  return zipHeartbeatRows(node)
    .map((row) => row.sample)
    .filter((sample): sample is number => sample != null);
}

export function mapSlotsToFills(
  slots: BeatSlot[],
  intervals: Array<[number, number]>,
): HeartbeatFillMarker[] {
  const fills: HeartbeatFillMarker[] = [];
  for (const slot of slots) {
    const interval = intervals[slot.beatId];
    if (!interval) {
      continue;
    }
    fills.push({
      start: interval[0],
      end: interval[1],
      present: slot.status === "used",
      status: slot.status,
    });
  }
  return fills;
}

export function ruleAsTraceNode(rule: RuleVisualization): SignalTraceNode {
  return {
    node_name: rule.rule_name,
    source: "rule_formula",
    formula: rule.formula ?? null,
    lead: null,
    metric_name: null,
    value: rule.value,
    indexes: normalizeIndexes(rule.indexes),
    beat_ids: rule.beat_ids,
    components: rule.triggered_symptoms ?? [],
  };
}

function guideLeadForNode(node: SignalTraceNode): string | null {
  const presentation = resolveTracePresentation(node);
  if (isConcreteLead(presentation.lead)) {
    return presentation.lead;
  }
  if (isConcreteLead(node.lead)) {
    return node.lead;
  }
  return null;
}

export type TraceGuideKind = "areas" | "indexes";

/** Per-beat colors inherited from a parent formula. Missing slots stay missing. */
export type BeatVerdict = Array<{ beatId: number; status: BeatSlotStatus }>;

/** A parent recolors unmentioned beats only when its children span more than one lead. */
export function parentCoversUnmentionedBeats(source: HeartbeatSource): boolean {
  return uniqueChildLeads(source).length > 1;
}

/**
 * Copy a parent formula's used/unused beat colors onto a child.
 * A parent with no accepted or rejected beat leaves the child unchanged.
 * Missing child slots stay missing. Unmentioned beats turn unused only when
 * `coverUnmentioned` is set.
 */
export function slotsColoredByParent(
  childSlots: BeatSlot[],
  parentSlots: readonly BeatSlot[],
  coverUnmentioned: boolean,
): BeatSlot[] {
  const parentHasVerdict = parentSlots.some((slot) => slot.status === "used" || slot.status === "unused");
  if (!parentHasVerdict) {
    return childSlots;
  }
  const parentStatusByBeat = new Map(parentSlots.map((slot) => [slot.beatId, slot.status]));
  return childSlots.map((slot) => {
    if (slot.status === "missing") {
      return slot;
    }
    const parentStatus = parentStatusByBeat.get(slot.beatId);
    if (parentStatus === "used" || parentStatus === "unused") {
      return parentStatus === slot.status ? slot : { ...slot, status: parentStatus };
    }
    if (coverUnmentioned && slot.status !== "unused") {
      return { ...slot, status: "unused" };
    }
    return slot;
  });
}

function applyVerdict(slots: BeatSlot[], verdict: BeatVerdict | null | undefined): BeatSlot[] {
  if (!verdict || verdict.length === 0) {
    return slots;
  }
  const byBeat = new Map(verdict.map((item) => [item.beatId, item.status]));
  return slots.map((slot) => {
    if (slot.status === "missing") {
      return slot;
    }
    const status = byBeat.get(slot.beatId);
    if ((status === "used" || status === "unused") && status !== slot.status) {
      return { ...slot, status };
    }
    return slot;
  });
}

function areaOverlayFromSlots(
  lead: string,
  slots: BeatSlot[],
  intervals: Array<[number, number]>,
): SignalLeadOverlay {
  return {
    lead,
    points: [],
    ranges: [],
    heartbeat_fills: mapSlotsToFills(slots, intervals),
  };
}

function indexOverlayFromSlots(
  lead: string,
  slots: BeatSlot[],
  delineationFeatures: string[] = [],
): SignalLeadOverlay {
  const guides: IndexGuideMarker[] = [];
  const points: number[] = [];
  for (const slot of slots) {
    if (slot.status === "missing" || slot.sample == null) {
      continue;
    }
    guides.push({ sample: slot.sample, status: slot.status === "unused" ? "unused" : "used" });
    points.push(slot.sample);
  }
  return {
    lead,
    points,
    ranges: [],
    index_guides: guides,
    delineation_features: delineationFeatures,
  };
}

function delineationFeaturesForLeadNode(node: SignalTraceNode): string[] {
  const features = [...(node.delineation_features ?? [])];
  const lead = guideLeadForNode(node);
  if (!lead) {
    return features;
  }
  for (const child of node.components ?? []) {
    if (guideLeadForNode(child) !== lead) {
      continue;
    }
    for (const feature of child.delineation_features ?? []) {
      if (!features.includes(feature)) {
        features.push(feature);
      }
    }
  }
  return features;
}

function slotsForNode(
  node: SignalTraceNode,
  intervals: Array<[number, number]>,
  usedBeatIds?: Set<number> | null,
  label: "index" | "heartbeat" = "heartbeat",
): BeatSlot[] {
  return alignHeartbeats(node, {
    expectedCount: intervals.length,
    intervals,
    usedBeatIds,
    label,
  });
}

export function collectHeartbeatGuideOverlays(
  node: SignalTraceNode,
  intervals: Array<[number, number]>,
  kind: TraceGuideKind = "areas",
  usedBeatIds?: Set<number> | null,
  verdict?: BeatVerdict | null,
): SignalLeadOverlay[] {
  if (isRecordingScopedTree(node)) {
    return [];
  }
  if (kind === "areas" && isScalarHeartRateNode(node)) {
    return [];
  }
  if (kind === "indexes") {
    const lead = guideLeadForNode(node);
    if (!lead) {
      return [];
    }
    const slots = slotsForNode(node, intervals, usedBeatIds ?? usedBeatsFromNode(node), "index");
    if (slots.every((slot) => slot.sample == null)) {
      return [];
    }
    return [indexOverlayFromSlots(lead, slots, delineationFeaturesForLeadNode(node))];
  }

  const children = node.components ?? [];
  const multiLead = parentCoversUnmentionedBeats(node);
  const painted = applyVerdict(slotsForNode(node, intervals), verdict);
  const childOverlays: SignalLeadOverlay[] = [];
  for (const child of children) {
    if (isScalarHeartRateNode(child)) {
      continue;
    }
    const lead = guideLeadForNode(child);
    const childSlots = slotsColoredByParent(slotsForNode(child, intervals), painted, multiLead);
    if (!lead) {
      childOverlays.push(
        ...collectHeartbeatGuideOverlays(
          child,
          intervals,
          "areas",
          null,
          childSlots.map((slot) => ({ beatId: slot.beatId, status: slot.status })),
        ).filter((overlay) => overlay.lead !== "*"),
      );
      continue;
    }
    if (childSlots.length > 0) {
      childOverlays.push(areaOverlayFromSlots(lead, childSlots, intervals));
    }
  }
  if (childOverlays.length > 0) {
    return mergeLeadOverlays(childOverlays);
  }
  return painted.length === 0 ? [] : [areaOverlayFromSlots(guideLeadForNode(node) ?? "*", painted, intervals)];
}

/** One clicked value, heartbeat, or index chip whose plot marks stay after hover ends. */
export type StickyTraceGuide = {
  id: string;
  kind: TraceGuideKind;
  /** Area-guide ids of ancestors. A selected ancestor already paints this node's areas. */
  ancestorAreaIds: string[];
  node: SignalTraceNode;
  usedBeatIds?: number[];
  verdict?: BeatVerdict | null;
};

/**
 * Guides to add when a click turns off an areas chip that is selected only
 * through an ancestor. The ancestor is cleared by `toggleStickyTraceGuide`.
 * Keeps the shallowest remaining areas chips, so a sibling group stays one
 * selection and the clicked branch is left off.
 */
export function releaseInheritedAreas(
  guide: StickyTraceGuide,
  selectedIds: ReadonlySet<string>,
  catalog: readonly StickyTraceGuide[],
): StickyTraceGuide[] {
  if (guide.kind !== "areas") {
    return [];
  }
  const covering = guide.ancestorAreaIds.filter((id) => selectedIds.has(id));
  if (covering.length === 0) {
    return [];
  }
  const outermost = covering[0];
  const candidates = catalog.filter((keep) => (
    keep.kind === "areas"
    && keep.id !== guide.id
    && !guide.ancestorAreaIds.includes(keep.id)
    && !keep.ancestorAreaIds.includes(guide.id)
    && keep.ancestorAreaIds.includes(outermost)
  ));
  const candidateIds = new Set(candidates.map((item) => item.id));
  return candidates.filter((keep) => !keep.ancestorAreaIds.some((id) => candidateIds.has(id)));
}

/** Add or remove one sticky guide. An inherited areas click splits the parent group. */
export function toggleStickyTraceGuide(
  current: readonly StickyTraceGuide[],
  guide: StickyTraceGuide,
  releaseAreas: readonly StickyTraceGuide[] = [],
): StickyTraceGuide[] {
  const selectedIds = new Set(current.map((item) => item.id));
  const covering = guide.kind === "areas"
    ? guide.ancestorAreaIds.filter((id) => selectedIds.has(id))
    : [];
  if (covering.length > 0) {
    const drop = new Set(covering);
    drop.add(guide.id);
    for (const item of current) {
      if (item.kind === "areas" && item.ancestorAreaIds.includes(guide.id)) {
        drop.add(item.id);
      }
    }
    const next = current.filter((item) => !drop.has(item.id));
    for (const keep of releaseAreas) {
      if (keep.kind !== "areas" || drop.has(keep.id) || next.some((item) => item.id === keep.id)) {
        continue;
      }
      next.push(keep);
    }
    return next;
  }
  if (selectedIds.has(guide.id)) {
    return current.filter((item) => item.id !== guide.id);
  }
  const next = [...current, guide];
  if (guide.kind !== "areas") {
    return next;
  }
  return next.filter((item) => (
    item.id === guide.id
    || item.kind !== "areas"
    || !item.ancestorAreaIds.includes(guide.id)
  ));
}

/**
 * Plot marks for every selected chip.
 * An areas chip is omitted when an ancestor areas chip is also selected, so the
 * same heartbeat fills are not painted twice. Index chips stay.
 */
export function collectStickyGuideOverlays(
  guides: readonly StickyTraceGuide[],
  intervals: Array<[number, number]>,
  heartRateOverlays: (node: SignalTraceNode) => SignalLeadOverlay[] = () => [],
): SignalLeadOverlay[] {
  const selectedAreaIds = new Set(
    guides.filter((guide) => guide.kind === "areas").map((guide) => guide.id),
  );
  const overlays: SignalLeadOverlay[] = [];
  for (const guide of guides) {
    if (guide.kind === "areas" && guide.ancestorAreaIds.some((id) => selectedAreaIds.has(id))) {
      continue;
    }
    if (guide.kind === "areas" && isScalarHeartRateNode(guide.node)) {
      overlays.push(...heartRateOverlays(guide.node));
      continue;
    }
    overlays.push(...collectHeartbeatGuideOverlays(
      guide.node,
      intervals,
      guide.kind,
      guide.usedBeatIds ? new Set(guide.usedBeatIds) : null,
      guide.verdict,
    ));
  }
  return overlays;
}

function formatTraceValueItem(value: unknown): string {
  if (typeof value === "boolean") {
    return value ? "True" : "False";
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? value.toFixed(3) : String(value);
  }
  if (typeof value === "string") {
    return value;
  }
  if (value === null) {
    return "null";
  }
  return "n/a";
}

export function summarizeTraceValue(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map((item) => formatTraceValueItem(item)).join(", ")}]`;
  }
  return formatTraceValueItem(value);
}

export function summarizeTraceIndexes(indexes: SignalIndexPayload | null | undefined): string {
  const normalized = normalizeIndexes(indexes);
  if (normalized.points.length > 0) {
    return `[${normalized.points.join(", ")}]`;
  }
  if (normalized.ranges.length > 0) {
    const ranges = normalized.ranges.map(([start, end]) => `[${start}, ${end}]`).join(", ");
    return `[${ranges}]`;
  }
  return "[]";
}

function ensureOverlay(target: Map<string, SignalLeadOverlay>, lead: string): SignalLeadOverlay {
  const existing = target.get(lead);
  if (existing) {
    if (!existing.range_markers) {
      existing.range_markers = [];
    }
    if (!existing.delineation_features) {
      existing.delineation_features = [];
    }
    if (!existing.ste_arrows) {
      existing.ste_arrows = [];
    }
    if (!existing.heartbeat_fills) {
      existing.heartbeat_fills = [];
    }
    if (!existing.index_guides) {
      existing.index_guides = [];
    }
    if (!existing.rr_brackets) {
      existing.rr_brackets = [];
    }
    return existing;
  }

  const created: SignalLeadOverlay = {
    lead,
    points: [],
    ranges: [],
    delineation_features: [],
    range_markers: [],
    ste_arrows: [],
    heartbeat_fills: [],
    index_guides: [],
    rr_brackets: [],
  };
  target.set(lead, created);
  return created;
}

function addDelineationFeaturesForLead(
  target: Map<string, SignalLeadOverlay>,
  lead: string,
  delineationFeatures: string[] | undefined,
) {
  if (!Array.isArray(delineationFeatures) || delineationFeatures.length === 0) {
    return;
  }
  const item = ensureOverlay(target, lead);
  const existing = item.delineation_features ?? [];
  for (const feature of delineationFeatures) {
    if (!existing.includes(feature)) {
      existing.push(feature);
    }
  }
  item.delineation_features = existing;
}

export function isStDeviationMetricName(name: string | null | undefined): boolean {
  const key = (name ?? "").toLowerCase().replace(/[\s-]+/g, "_");
  return key === "st_deviation_j_point" || key === "st_deviation_60ms" || key === "st_deviation_80ms";
}

/** Builtin ST-deviation traces are millimetres; signal plots stay millivolts (10 mm/mV paper). */
export const STE_MM_PER_MV = 10;

export function steMillimetresToMillivolts(mm: number): number {
  return mm / STE_MM_PER_MV;
}

export function isHeartRateMetric(name: string | null | undefined): boolean {
  const key = (name ?? "").toLowerCase().replace(/[\s-]+/g, "_");
  return key === "heart_rate";
}

export function isScalarHeartRateNode(node: {
  metric_name?: string | null;
  node_name?: string;
  value?: unknown;
}): boolean {
  return isHeartRateMetric(node.metric_name ?? node.node_name) && isScalarTraceValue(node.value);
}

export function heartRateToRrSamples(bpm: number, samplingRate: number): number | null {
  if (!Number.isFinite(bpm) || bpm <= 0 || !Number.isFinite(samplingRate) || samplingRate <= 0) {
    return null;
  }
  return (60 / bpm) * samplingRate;
}

export function rrMismatchRatio(actual: number, average: number): number {
  if (!Number.isFinite(actual) || !Number.isFinite(average) || average <= 0) {
    return 1;
  }
  return Math.abs(actual - average) / average;
}

export function rrLengthDelta(actual: number, average: number): number {
  if (!Number.isFinite(actual) || !Number.isFinite(average) || average <= 0) {
    return 0;
  }
  return (actual - average) / average;
}

export function intervalHeartRateBpm(actualRrSamples: number, samplingRate: number): number | null {
  if (!(actualRrSamples > 0) || !(samplingRate > 0)) {
    return null;
  }
  return (60 * samplingRate) / actualRrSamples;
}

export function formatHeartRateBpm(bpm: number): string {
  if (!Number.isFinite(bpm)) {
    return "n/a";
  }
  const rounded = Math.round(bpm * 10) / 10;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
}

export function formatRrLengthComparison(delta: number): string {
  const percent = Math.round(Math.abs(delta) * 100);
  if (percent === 0) {
    return "same as average";
  }
  return delta > 0 ? `${percent}% longer` : `${percent}% shorter`;
}

const RR_BRACKET_GREEN = { r: 46, g: 204, b: 113 };
const RR_BRACKET_ORANGE = { r: 255, g: 152, b: 0 };
const RR_BRACKET_RED = { r: 231, g: 76, b: 60 };

function mixRgb(
  from: { r: number; g: number; b: number },
  to: { r: number; g: number; b: number },
  t: number,
): string {
  const clamped = Math.min(1, Math.max(0, t));
  const r = Math.round(from.r + (to.r - from.r) * clamped);
  const g = Math.round(from.g + (to.g - from.g) * clamped);
  const b = Math.round(from.b + (to.b - from.b) * clamped);
  return `#${[r, g, b].map((channel) => channel.toString(16).padStart(2, "0")).join("")}`;
}

export function rrBracketColor(mismatch: number): string {
  if (mismatch <= 0.05) {
    return mixRgb(RR_BRACKET_GREEN, RR_BRACKET_ORANGE, mismatch / 0.05);
  }
  if (mismatch <= 0.1) {
    return mixRgb(RR_BRACKET_ORANGE, RR_BRACKET_RED, (mismatch - 0.05) / 0.05);
  }
  return mixRgb(RR_BRACKET_RED, RR_BRACKET_RED, 1);
}

export function collectRPeakSamples(
  delineation: SignalDelineationPayload | undefined,
  preferredLead?: string | null,
): number[] {
  if (!delineation) {
    return [];
  }
  const fromLead = (lead: string): number[] => {
    const features = delineation[lead];
    if (!features) {
      return [];
    }
    const raw = features.R_peaks ?? features.r_peaks ?? [];
    return Array.from(new Set(
      raw.map((item) => Math.round(Number(item))).filter((item) => Number.isFinite(item)),
    )).sort((left, right) => left - right);
  };
  if (preferredLead && isConcreteLead(preferredLead)) {
    const preferred = fromLead(preferredLead);
    if (preferred.length >= 2) {
      return preferred;
    }
  }
  let best: number[] = [];
  for (const lead of Object.keys(delineation)) {
    const peaks = fromLead(lead);
    if (peaks.length > best.length) {
      best = peaks;
    }
  }
  return best;
}

export function collectHeartRateGuideOverlays(
  node: SignalTraceNode,
  options: { samplingRate: number; rPeaks: number[] },
): SignalLeadOverlay[] {
  if (!isScalarHeartRateNode(node)) {
    return [];
  }
  const bpm = asNumber(node.value);
  if (bpm == null) {
    return [];
  }
  const width = heartRateToRrSamples(bpm, options.samplingRate);
  if (width == null || width <= 0) {
    return [];
  }
  const brackets: RrWidthBracket[] = [];
  const peaks = options.rPeaks;
  for (let index = 0; index < peaks.length - 1; index += 1) {
    const start = peaks[index];
    const next = peaks[index + 1];
    const actual = next - start;
    if (!(actual > 0)) {
      continue;
    }
    const bpm = intervalHeartRateBpm(actual, options.samplingRate);
    if (bpm == null) {
      continue;
    }
    const mismatch = rrMismatchRatio(actual, width);
    const delta = rrLengthDelta(actual, width);
    brackets.push({
      start,
      end: start + width,
      mismatch,
      delta,
      bpm,
      lane: (index % 2) as 0 | 1,
      color: rrBracketColor(mismatch),
    });
  }
  if (brackets.length === 0) {
    return [];
  }
  return [{
    lead: "*",
    points: [],
    ranges: [],
    rr_brackets: brackets,
  }];
}

function numericSteValues(value: unknown): number[] {
  if (typeof value === "number" && Number.isFinite(value)) {
    return [value];
  }
  if (Array.isArray(value)) {
    return value.map((item) => Number(item)).filter((item) => Number.isFinite(item));
  }
  return [];
}

function addSteArrowsForLead(
  target: Map<string, SignalLeadOverlay>,
  lead: string,
  node: SignalTraceNode,
) {
  if (!isStDeviationMetricName(node.metric_name)) {
    return;
  }
  const values = numericSteValues(node.value);
  const points = normalizeIndexes(node.indexes).points;
  if (values.length === 0 || points.length === 0) {
    return;
  }
  const item = ensureOverlay(target, lead);
  const arrows = item.ste_arrows ?? [];
  const count = values.length === 1 ? points.length : Math.min(values.length, points.length);
  for (let index = 0; index < count; index += 1) {
    const sample = Math.round(points[index] ?? points[0]);
    const steMm = values[Math.min(index, values.length - 1)] ?? 0;
    const steValue = steMillimetresToMillivolts(steMm);
    if (!Number.isFinite(sample) || !Number.isFinite(steValue) || steValue === 0) {
      continue;
    }
    if (!arrows.some((arrow) => arrow.sample === sample && arrow.value === steValue)) {
      arrows.push({ sample, value: steValue });
    }
  }
  item.ste_arrows = arrows;
}

function addOverlayForLead(
  target: Map<string, SignalLeadOverlay>,
  lead: string,
  indexes: SignalIndexPayload,
  depth: number,
) {
  const item = ensureOverlay(target, lead);
  const safe = normalizeIndexes(indexes);

  for (const point of safe.points) {
    if (!item.points.includes(point)) {
      item.points.push(point);
    }
  }

  for (const range of safe.ranges) {
    const start = Math.min(range[0], range[1]);
    const end = Math.max(range[0], range[1]);
    if (!item.ranges.some((candidate) => candidate[0] === start && candidate[1] === end)) {
      item.ranges.push([start, end]);
    }

    const markers = item.range_markers ?? [];
    const alreadyPresent = markers.some(
      (marker) => marker.start === start && marker.end === end && marker.depth === depth,
    );
    if (!alreadyPresent) {
      markers.push({ start, end, depth });
      item.range_markers = markers;
    }
  }
}

export function collectTraceOverlays(traceNode: SignalTraceNode): SignalLeadOverlay[] {
  const byLead = new Map<string, SignalLeadOverlay>();
  const includeDelineation = isConcreteLead(resolveTracePresentation(traceNode).lead);

  function visit(node: SignalTraceNode, depth: number) {
    const lead = node.lead?.trim() || "";
    if (isConcreteLead(lead)) {
      addOverlayForLead(byLead, lead, node.indexes, depth);
      if (includeDelineation) {
        addDelineationFeaturesForLead(byLead, lead, node.delineation_features);
      }
      addSteArrowsForLead(byLead, lead, node);
    }
    for (const child of node.components ?? []) {
      visit(child, depth + 1);
    }
  }

  visit(traceNode, 0);
  return Array.from(byLead.values()).map((overlay) => ({
    ...overlay,
    delineation_features: overlay.delineation_features ?? [],
    range_markers: sortRangeMarkers(overlay.range_markers ?? toRangeMarkers(overlay.ranges)),
    ste_arrows: overlay.ste_arrows ?? [],
  }));
}

export function toRangeMarkers(ranges: [number, number][], depth = 0): SignalRangeMarker[] {
  return ranges.map(([start, end]) => ({
    start: Math.min(start, end),
    end: Math.max(start, end),
    depth,
  }));
}

export function sortRangeMarkers(markers: SignalRangeMarker[]): SignalRangeMarker[] {
  return [...markers].sort((left, right) => {
    if (left.depth !== right.depth) {
      return left.depth - right.depth;
    }
    if (left.start !== right.start) {
      return left.start - right.start;
    }
    return left.end - right.end;
  });
}

function fillStatus(fill: HeartbeatFillMarker): BeatSlotStatus {
  return fill.status ?? (fill.present ? "used" : "unused");
}

function mergeHeartbeatFills(
  current: HeartbeatFillMarker[],
  incoming: HeartbeatFillMarker[],
): HeartbeatFillMarker[] {
  const rank: Record<BeatSlotStatus, number> = { used: 0, unused: 1, missing: 2 };
  const byStart = new Map<number, HeartbeatFillMarker>();
  for (const fill of [...current, ...incoming]) {
    const previous = byStart.get(fill.start);
    if (!previous) {
      byStart.set(fill.start, fill);
      continue;
    }
    if (rank[fillStatus(fill)] > rank[fillStatus(previous)]) {
      byStart.set(fill.start, fill);
    }
  }
  return Array.from(byStart.values()).sort((left, right) => left.start - right.start);
}

export function mergeLeadOverlays(overlays: SignalLeadOverlay[]): SignalLeadOverlay[] {
  const byLead = new Map<string, SignalLeadOverlay>();

  for (const overlay of overlays) {
    const target = ensureOverlay(byLead, overlay.lead);
    for (const point of overlay.points) {
      if (!target.points.includes(point)) {
        target.points.push(point);
      }
    }

    const markers = sortRangeMarkers([
      ...(overlay.range_markers ?? toRangeMarkers(overlay.ranges)),
    ]);

    for (const feature of overlay.delineation_features ?? []) {
      const existing = target.delineation_features ?? [];
      if (!existing.includes(feature)) {
        existing.push(feature);
      }
      target.delineation_features = existing;
    }

    const arrows = target.ste_arrows ?? [];
    for (const arrow of overlay.ste_arrows ?? []) {
      if (!arrows.some((item) => item.sample === arrow.sample && item.value === arrow.value)) {
        arrows.push(arrow);
      }
    }
    target.ste_arrows = arrows;
    target.heartbeat_fills = mergeHeartbeatFills(
      target.heartbeat_fills ?? [],
      overlay.heartbeat_fills ?? [],
    );
    const guides = target.index_guides ?? [];
    for (const guide of overlay.index_guides ?? []) {
      const existingGuide = guides.find((item) => item.sample === guide.sample);
      if (!existingGuide) {
        guides.push(guide);
      } else if (guide.status === "unused" && existingGuide.status === "used") {
        existingGuide.status = "unused";
      }
    }
    target.index_guides = guides;
    const rrBrackets = target.rr_brackets ?? [];
    for (const bracket of overlay.rr_brackets ?? []) {
      if (!rrBrackets.some((item) => item.start === bracket.start && item.end === bracket.end)) {
        rrBrackets.push(bracket);
      }
    }
    target.rr_brackets = rrBrackets;

    for (const marker of markers) {
      if (!target.ranges.some((range) => range[0] === marker.start && range[1] === marker.end)) {
        target.ranges.push([marker.start, marker.end]);
      }
      const existingMarkers = target.range_markers ?? [];
      if (
        !existingMarkers.some(
          (candidate) =>
            candidate.start === marker.start
            && candidate.end === marker.end
            && candidate.depth === marker.depth,
        )
      ) {
        existingMarkers.push(marker);
        target.range_markers = existingMarkers;
      }
    }
  }

  return Array.from(byLead.values()).map((overlay) => ({
    ...overlay,
    delineation_features: overlay.delineation_features ?? [],
    range_markers: sortRangeMarkers(overlay.range_markers ?? []),
    ste_arrows: overlay.ste_arrows ?? [],
    heartbeat_fills: overlay.heartbeat_fills ?? [],
    index_guides: overlay.index_guides ?? [],
    rr_brackets: overlay.rr_brackets ?? [],
  }));
}

/** Build depth-aware overlays for an entire triggered rule tree. */
export function collectRuleTraceOverlays(rule: RuleVisualization | null | undefined): SignalLeadOverlay[] {
  if (!rule) {
    return [];
  }

  const roots = (rule.triggered_symptoms as unknown[])
    .map((rawNode) => normalizeTraceNode(rawNode))
    .filter((node): node is SignalTraceNode => Boolean(node));

  return mergeLeadOverlays(roots.flatMap((root) => collectTraceOverlays(root)));
}

/** Union overlays for every triggered rule under a diagnosis card. */
export function collectDiagnosisTraceOverlays(rules: RuleVisualization[] | null | undefined): SignalLeadOverlay[] {
  if (!rules || rules.length === 0) {
    return [];
  }
  return mergeLeadOverlays(rules.flatMap((rule) => collectRuleTraceOverlays(rule)));
}

export function focusFromOverlays(overlays: SignalLeadOverlay[]): [number, number] | null {
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;

  for (const overlay of overlays) {
    for (const point of overlay.points) {
      minimum = Math.min(minimum, point);
      maximum = Math.max(maximum, point);
    }
    for (const [start, end] of overlay.ranges) {
      minimum = Math.min(minimum, start);
      maximum = Math.max(maximum, end);
    }
  }

  if (!Number.isFinite(minimum) || !Number.isFinite(maximum)) {
    return null;
  }

  const start = Math.max(0, Math.floor(minimum - AUTO_FOCUS_CONTEXT_PADDING));
  const end = Math.max(start + 1, Math.ceil(maximum + AUTO_FOCUS_CONTEXT_PADDING));
  return [start, end];
}

export function buildTraceTree(node: SignalTraceNode, ruleName: string, path: string): TraceTreeNode {
  const id = `${ruleName}:${path}`;
  return {
    id,
    node,
    children: node.components.map((child, index) => buildTraceTree(child, ruleName, `${path}.${index}`)),
  };
}

export function buildTraceTreesByRule(ruleViews: RuleVisualization[]): Record<string, TraceTreeNode[]> {
  const result: Record<string, TraceTreeNode[]> = {};
  for (const rule of ruleViews) {
    const roots = (rule.triggered_symptoms as unknown[])
      .map((rawNode) => normalizeTraceNode(rawNode))
      .filter((node): node is SignalTraceNode => Boolean(node))
      .map((node, index) => buildTraceTree(node, rule.rule_name, String(index)));
    result[rule.rule_name] = roots;
  }
  return result;
}

/** Ancestor trace ids that must be expanded to make ``traceNodeId`` visible. */
export function findTraceAncestorIds(trees: TraceTreeNode[], traceNodeId: string): string[] {
  function walk(node: TraceTreeNode, ancestors: string[]): string[] | null {
    if (node.id === traceNodeId) {
      return ancestors;
    }
    const nextAncestors = [...ancestors, node.id];
    for (const child of node.children) {
      const found = walk(child, nextAncestors);
      if (found) {
        return found;
      }
    }
    return null;
  }

  for (const tree of trees) {
    const found = walk(tree, []);
    if (found) {
      return found;
    }
  }
  return [];
}

/** One diagnosis card with every rule that points to it. */
export type OrderedDiagnosisGroup = {
  diagnosisName: string;
  rules: RuleVisualization[];
};

export function isRuleSatisfied(rule: RuleVisualization): boolean {
  return rule.satisfied !== false;
}

export function sortRulesActiveFirst(rules: RuleVisualization[]): RuleVisualization[] {
  const active: RuleVisualization[] = [];
  const inactive: RuleVisualization[] = [];
  for (const rule of rules) {
    if (isRuleSatisfied(rule)) {
      active.push(rule);
    } else {
      inactive.push(rule);
    }
  }
  return [...active, ...inactive];
}

export function isDiagnosisSatisfied(group: OrderedDiagnosisGroup): boolean {
  return group.rules.some((rule) => isRuleSatisfied(rule));
}

export function isDiagnosisActive(
  group: OrderedDiagnosisGroup,
  ranking?: Array<{ name: string; active?: boolean }> | null,
): boolean {
  const entry = ranking?.find((item) => item.name === group.diagnosisName);
  if (entry) {
    return Boolean(entry.active);
  }
  return isDiagnosisSatisfied(group);
}

export function sortDiagnosisGroupsActiveFirst(
  groups: OrderedDiagnosisGroup[],
): OrderedDiagnosisGroup[] {
  const active: OrderedDiagnosisGroup[] = [];
  const inactive: OrderedDiagnosisGroup[] = [];
  for (const group of groups) {
    if (isDiagnosisSatisfied(group)) {
      active.push(group);
    } else {
      inactive.push(group);
    }
  }
  return [...active, ...inactive];
}

function diagnosisKey(name: string): string {
  return name.trim().toLowerCase();
}

/** Diagnosis node ids from the graph, even when no Rule views exist. */
export function collectGraphDiagnosisNames(
  graph: { nodes: Array<{ id: string; label: string; type: string }> } | null | undefined,
): string[] {
  if (!graph) {
    return [];
  }
  const names: string[] = [];
  const seen = new Set<string>();
  for (const node of graph.nodes) {
    if (node.type !== "Diagnosis") {
      continue;
    }
    const name = (node.id || node.label).trim();
    const key = diagnosisKey(name);
    if (!name || seen.has(key)) {
      continue;
    }
    seen.add(key);
    names.push(name);
  }
  return names.sort((left, right) => left.localeCompare(right));
}

/**
 * Group rules under their resulting diagnoses (first-seen order).
 * A rule that yields multiple diagnoses appears under each group.
 * Inactive rules stay in the group, after active siblings.
 * `extraDiagnosisNames` (graph Diagnosis nodes) appear even with no rules.
 */
export function buildOrderedDiagnosisGroups(
  ruleViews: RuleVisualization[],
  ranking?: Array<{ name: string; rank: number; active?: boolean }> | null,
  extraDiagnosisNames?: string[] | null,
): OrderedDiagnosisGroup[] {
  const groups = new Map<string, RuleVisualization[]>();
  const order: string[] = [];

  for (const rule of ruleViews) {
    const diagnoses = rule.resulting_diagnoses.length > 0
      ? rule.resulting_diagnoses
      : ["(no diagnosis)"];

    for (const diagnosisName of diagnoses) {
      const key = diagnosisName.trim() || "(no diagnosis)";
      if (!groups.has(key)) {
        groups.set(key, []);
        order.push(key);
      }
      const bucket = groups.get(key)!;
      if (!bucket.some((item) => item.rule_name === rule.rule_name)) {
        bucket.push(rule);
      }
    }
  }

  const existingKeys = new Set(order.map(diagnosisKey));
  for (const raw of extraDiagnosisNames ?? []) {
    const name = raw.trim();
    if (!name || existingKeys.has(diagnosisKey(name))) {
      continue;
    }
    existingKeys.add(diagnosisKey(name));
    groups.set(name, []);
    order.push(name);
  }

  const mapped = order.map((diagnosisName) => ({
    diagnosisName,
    rules: sortRulesActiveFirst(groups.get(diagnosisName) ?? []),
  }));

  if (!ranking || ranking.length === 0) {
    return sortDiagnosisGroupsActiveFirst(mapped);
  }

  const byName = new Map(mapped.map((item) => [item.diagnosisName, item]));
  const ranked: OrderedDiagnosisGroup[] = [];
  const seen = new Set<string>();
  const sorted = [...ranking].sort((left, right) => left.rank - right.rank);
  for (const entry of sorted) {
    const existing = byName.get(entry.name);
    ranked.push(existing ?? { diagnosisName: entry.name, rules: [] });
    seen.add(entry.name);
  }
  for (const item of mapped) {
    if (!seen.has(item.diagnosisName)) {
      ranked.push(item);
    }
  }
  return ranked;
}