import type {
  HeartbeatFillMarker,
  IndexGuideMarker,
  RrWidthBracket,
  SignalLeadOverlay,
  SignalRangeMarker,
  SteArrowMarker,
} from "../types";
import { sortRangeMarkers, toRangeMarkers } from "./signalTrace";

/** Per-lead slice of hover, pin, or index-guide overlays. Samples stay in recording space. */
export type InteractionLeadOverlay = {
  points: number[];
  ranges: [number, number][];
  rangeMarkers: SignalRangeMarker[];
  delineation_features: string[];
  steArrows: SteArrowMarker[];
  heartbeatFills: HeartbeatFillMarker[];
  indexGuides: IndexGuideMarker[];
  rrBrackets: RrWidthBracket[];
};

function collectOverlayFields(overlays: SignalLeadOverlay[]) {
  const points: number[] = [];
  const rangeMarkers: SignalRangeMarker[] = [];
  const delineationFeatures: string[] = [];
  const steArrows: SteArrowMarker[] = [];
  const heartbeatFills: HeartbeatFillMarker[] = [];
  const indexGuides: IndexGuideMarker[] = [];
  const rrBrackets: RrWidthBracket[] = [];
  for (const overlay of overlays) {
    for (const point of overlay.points) {
      if (!points.includes(point)) {
        points.push(point);
      }
    }
    const markers = sortRangeMarkers(overlay.range_markers ?? toRangeMarkers(overlay.ranges ?? []));
    for (const marker of markers) {
      if (!rangeMarkers.some((item) => (
        item.start === marker.start && item.end === marker.end && item.depth === marker.depth
      ))) {
        rangeMarkers.push(marker);
      }
    }
    for (const feature of overlay.delineation_features ?? []) {
      if (!delineationFeatures.includes(feature)) {
        delineationFeatures.push(feature);
      }
    }
    for (const arrow of overlay.ste_arrows ?? []) {
      if (!steArrows.some((item) => item.sample === arrow.sample && item.value === arrow.value)) {
        steArrows.push(arrow);
      }
    }
    heartbeatFills.push(...(overlay.heartbeat_fills ?? []));
    indexGuides.push(...(overlay.index_guides ?? []));
    rrBrackets.push(...(overlay.rr_brackets ?? []));
  }
  return {
    points,
    rangeMarkers,
    delineationFeatures,
    steArrows,
    heartbeatFills,
    indexGuides,
    rrBrackets,
  };
}

export function overlaysFromInteraction(
  lead: string,
  overlays: SignalLeadOverlay[],
): InteractionLeadOverlay {
  const wildcard = overlays.filter((item) => item.lead === "*");
  const exact = overlays.filter((item) => item.lead === lead);
  const shared = collectOverlayFields([...wildcard, ...exact]);
  const exactFields = collectOverlayFields(exact);
  const indexGuides = shared.indexGuides.length > 0
    ? shared.indexGuides
    : exactFields.points.map((sample) => ({ sample, status: "used" as const }));
  return {
    points: exactFields.points,
    ranges: exactFields.rangeMarkers.map((marker) => [marker.start, marker.end]),
    rangeMarkers: exactFields.rangeMarkers,
    delineation_features: exactFields.delineationFeatures,
    steArrows: exactFields.steArrows,
    heartbeatFills: shared.heartbeatFills,
    indexGuides,
    rrBrackets: shared.rrBrackets,
  };
}

export function mergeSteArrows(...groups: SteArrowMarker[][]): SteArrowMarker[] {
  const merged: SteArrowMarker[] = [];
  for (const group of groups) {
    for (const arrow of group) {
      if (!merged.some((item) => item.sample === arrow.sample && item.value === arrow.value)) {
        merged.push(arrow);
      }
    }
  }
  return merged;
}

export type VisibleInteractionRangeMarker = SignalRangeMarker & {
  tone: "pinned" | "hover";
};

export function mergeVisibleInteractionRangeMarkers(
  hoverOverlay: InteractionLeadOverlay,
  pinnedOverlay: InteractionLeadOverlay,
): VisibleInteractionRangeMarker[] {
  const visible = new Map<string, VisibleInteractionRangeMarker>();

  const addMarkers = (
    overlay: InteractionLeadOverlay,
    tone: "pinned" | "hover",
  ) => {
    if (overlay.delineation_features.length === 0) {
      return;
    }

    for (const marker of overlay.rangeMarkers) {
      const key = `${marker.start}:${marker.end}:${marker.depth}`;
      const existing = visible.get(key);
      if (!existing || existing.tone === "hover") {
        visible.set(key, { ...marker, tone });
      }
    }
  };

  addMarkers(hoverOverlay, "hover");
  addMarkers(pinnedOverlay, "pinned");

  return Array.from(visible.values()).sort((left, right) => {
    if (left.depth !== right.depth) {
      return left.depth - right.depth;
    }
    if (left.start !== right.start) {
      return left.start - right.start;
    }
    return left.end - right.end;
  });
}

export function collectTraceAlignedFeatures(
  ...overlays: Array<{ delineation_features?: string[] }>
): Set<string> {
  const features = new Set<string>();
  for (const overlay of overlays) {
    for (const feature of overlay.delineation_features ?? []) {
      if (typeof feature === "string" && feature.length > 0) {
        features.add(feature);
      }
    }
  }
  return features;
}

type OverlayIndexSource = {
  points: number[];
  ranges: [number, number][];
};

function overlayTouchesHeartbeat(overlay: OverlayIndexSource, start: number, end: number): boolean {
  for (const point of overlay.points) {
    if (point >= start && point < end) {
      return true;
    }
  }
  for (const range of overlay.ranges) {
    const rangeStart = Math.min(range[0], range[1]);
    const rangeEnd = Math.max(range[0], range[1]);
    if (rangeStart < end && rangeEnd >= start) {
      return true;
    }
  }
  return false;
}

export function collectEvaluatedHeartbeatIntervals(
  overlay: OverlayIndexSource,
  heartbeatIntervals: Array<[number, number]>,
): Array<[number, number]> {
  if (heartbeatIntervals.length > 0) {
    return heartbeatIntervals.filter(([start, end]) => overlayTouchesHeartbeat(overlay, start, end));
  }
  if (overlay.ranges.length > 0) {
    return overlay.ranges.map((range) => {
      const start = Math.min(range[0], range[1]);
      const end = Math.max(range[0], range[1]);
      return [start, end + 1] as [number, number];
    });
  }
  return overlay.points.map((point) => [point, point + 1] as [number, number]);
}

function uniqueIndexGuides(guides: IndexGuideMarker[]): IndexGuideMarker[] {
  const bySample = new Map<number, IndexGuideMarker>();
  for (const guide of guides) {
    const sample = Math.round(guide.sample);
    const status = guide.status === "unused" ? "unused" as const : "used" as const;
    bySample.set(sample, { sample, status });
  }
  return Array.from(bySample.values()).sort((left, right) => left.sample - right.sample);
}

export type VisibleLeadInteractionMarks = {
  steArrows: SteArrowMarker[];
  rangeMarkers: VisibleInteractionRangeMarker[];
  heartbeatFills: HeartbeatFillMarker[];
  indexGuides: IndexGuideMarker[];
  hoverAlignedFeatures: Set<string>;
  pinnedAlignedFeatures: Set<string>;
  hoverEvaluatedIntervals: Array<[number, number]>;
  pinnedEvaluatedIntervals: Array<[number, number]>;
};

/**
 * Overlay marks the main signal plot draws for a lead: STE bars, duration brackets,
 * heartbeat fills, index guides, and delineation focus.
 * Hover and pinned traces only; selected-rule baseline overlays are omitted.
 * Duration brackets stay hidden unless that overlay lists delineation features.
 */
export function visibleLeadInteractionMarks(
  lead: string,
  hoverOverlays: SignalLeadOverlay[],
  pinnedOverlays: SignalLeadOverlay[],
  indexGuideOverlays: SignalLeadOverlay[] = [],
  heartbeatIntervals: Array<[number, number]> = [],
): VisibleLeadInteractionMarks {
  const hoverOverlay = overlaysFromInteraction(lead, hoverOverlays);
  const pinnedOverlay = overlaysFromInteraction(lead, pinnedOverlays);
  const indexGuideOverlay = overlaysFromInteraction(lead, indexGuideOverlays);
  return {
    steArrows: mergeSteArrows(hoverOverlay.steArrows, pinnedOverlay.steArrows),
    rangeMarkers: mergeVisibleInteractionRangeMarkers(hoverOverlay, pinnedOverlay),
    heartbeatFills: [...hoverOverlay.heartbeatFills, ...indexGuideOverlay.heartbeatFills],
    indexGuides: uniqueIndexGuides(indexGuideOverlay.indexGuides),
    hoverAlignedFeatures: collectTraceAlignedFeatures(hoverOverlay, indexGuideOverlay),
    pinnedAlignedFeatures: collectTraceAlignedFeatures(pinnedOverlay),
    hoverEvaluatedIntervals: collectEvaluatedHeartbeatIntervals(
      {
        points: [...hoverOverlay.points, ...indexGuideOverlay.points],
        ranges: [...hoverOverlay.ranges, ...indexGuideOverlay.ranges],
      },
      heartbeatIntervals,
    ),
    pinnedEvaluatedIntervals: collectEvaluatedHeartbeatIntervals(pinnedOverlay, heartbeatIntervals),
  };
}

/** ST-elevation bars and duration brackets drawn on a lead. Same selection as the main signal plot. */
export function visibleSteAndDurationMarks(
  lead: string,
  hoverOverlays: SignalLeadOverlay[],
  pinnedOverlays: SignalLeadOverlay[],
): { steArrows: SteArrowMarker[]; rangeMarkers: VisibleInteractionRangeMarker[] } {
  const marks = visibleLeadInteractionMarks(lead, hoverOverlays, pinnedOverlays);
  return {
    steArrows: marks.steArrows,
    rangeMarkers: marks.rangeMarkers,
  };
}
