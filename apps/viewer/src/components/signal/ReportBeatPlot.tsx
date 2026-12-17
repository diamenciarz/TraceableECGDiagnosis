import { useMemo } from "react";

import type {
  HeartbeatFillMarker,
  IndexGuideMarker,
  RrWidthBracket,
  SignalDataPayload,
  SignalLeadOverlay,
  SignalPlotFollowSettings,
  SignalRangeMarker,
  SteArrowMarker,
} from "../../types";
import { visibleLeadInteractionMarks } from "../../utils/interactionMarks";
import { leadFeatureMap } from "../../utils/stitchBeats";
import { LeadPlot, type LeadViewportCommand } from "./LeadPlot";

const NO_OVERLAYS: SignalLeadOverlay[] = [];

type ReportBeatPlotProps = {
  lead: string;
  beats: number[];
  signal: SignalDataPayload | null;
  heartbeatIntervals: Array<[number, number]>;
  follow: SignalPlotFollowSettings;
  hideGroundTruth?: boolean;
  windowStartSample?: number;
  heartbeatFills?: HeartbeatFillMarker[];
  indexGuides?: IndexGuideMarker[];
  steArrows?: SteArrowMarker[];
  rangeMarkers?: Array<SignalRangeMarker & { tone?: "pinned" | "hover" }>;
  /** Same hover traces the main signal plot uses for STE, fills, and delineation focus. */
  interactionHoverOverlays?: SignalLeadOverlay[];
  /** Same pinned traces the main signal plot uses for STE, fills, and delineation focus. */
  interactionPinnedOverlays?: SignalLeadOverlay[];
  /** Same index-chip / heartbeat-area overlays the main signal plot uses. */
  indexGuideOverlays?: SignalLeadOverlay[];
  rrBrackets?: RrWidthBracket[];
  viewportCommand?: LeadViewportCommand | null;
};

export function ReportBeatPlot({
  lead,
  beats,
  signal,
  heartbeatIntervals,
  follow,
  hideGroundTruth = false,
  windowStartSample = 0,
  heartbeatFills,
  indexGuides,
  steArrows,
  rangeMarkers,
  interactionHoverOverlays = NO_OVERLAYS,
  interactionPinnedOverlays = NO_OVERLAYS,
  indexGuideOverlays = NO_OVERLAYS,
  rrBrackets,
  viewportCommand = null,
}: ReportBeatPlotProps) {
  const values = signal?.data?.[lead] ?? [];
  const sharedMarks = useMemo(
    () => visibleLeadInteractionMarks(
      lead,
      interactionHoverOverlays,
      interactionPinnedOverlays,
      indexGuideOverlays,
      heartbeatIntervals,
    ),
    [heartbeatIntervals, indexGuideOverlays, interactionHoverOverlays, interactionPinnedOverlays, lead],
  );
  const resolvedSteArrows = steArrows ?? sharedMarks.steArrows;
  const resolvedRangeMarkers = useMemo(
    () => (rangeMarkers ?? sharedMarks.rangeMarkers).map((marker) => ({
      ...marker,
      tone: marker.tone ?? "hover" as const,
    })),
    [rangeMarkers, sharedMarks.rangeMarkers],
  );
  const resolvedFills = heartbeatFills ?? sharedMarks.heartbeatFills;
  const resolvedGuides = indexGuides ?? sharedMarks.indexGuides;
  return (
    <LeadPlot
      variant="beats"
      lead={lead}
      values={values}
      beats={beats}
      heartbeatIntervals={heartbeatIntervals}
      samplingRate={Math.max(1, signal?.sampling_rate ?? 500)}
      windowStartSample={windowStartSample}
      delineation={leadFeatureMap(signal?.delineation, lead)}
      groundTruth={hideGroundTruth ? undefined : leadFeatureMap(signal?.labels?.delineation, lead)}
      showDelineation={follow.showDelineation}
      showGroundTruth={follow.showGroundTruth && !hideGroundTruth}
      showHeartbeats={follow.showHeartbeats}
      plotHeight={Math.max(81, follow.plotHeight)}
      iconScale={follow.iconScale || 1}
      heartbeatFills={resolvedFills}
      indexGuides={resolvedGuides}
      steArrows={resolvedSteArrows}
      rangeMarkers={resolvedRangeMarkers}
      hoverAlignedFeatures={sharedMarks.hoverAlignedFeatures}
      pinnedAlignedFeatures={sharedMarks.pinnedAlignedFeatures}
      hoverEvaluatedIntervals={sharedMarks.hoverEvaluatedIntervals}
      pinnedEvaluatedIntervals={sharedMarks.pinnedEvaluatedIntervals}
      rrBrackets={rrBrackets}
      viewportCommand={viewportCommand}
    />
  );
}
