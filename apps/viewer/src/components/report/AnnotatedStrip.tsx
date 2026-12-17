import type {
  RuleVisualization,
  SignalDataPayload,
  SignalLeadOverlay,
  SignalPlotFollowSettings,
  StripBlock,
} from "../../types";
import { DEFAULT_SIGNAL_PLOT_FOLLOW } from "../../types";
import type { ReportLink } from "../../utils/reportLinks";
import { formatBeats } from "../../utils/reportLinks";
import { ReportBeatPlot } from "../signal/ReportBeatPlot";
import { StepLink, featureValues, formatWidgetValue } from "./widgetData";

const NO_OVERLAYS: SignalLeadOverlay[] = [];

type AnnotatedStripProps = {
  block: StripBlock;
  ruleViews?: RuleVisualization[] | null;
  signal?: SignalDataPayload | null;
  heartbeatIntervals?: Array<[number, number]>;
  plotFollow?: SignalPlotFollowSettings;
  hideGroundTruth?: boolean;
  interactionHoverOverlays?: SignalLeadOverlay[];
  interactionPinnedOverlays?: SignalLeadOverlay[];
  indexGuideOverlays?: SignalLeadOverlay[];
  windowStartSample?: number;
  onReportLink?: (link: ReportLink) => void;
};

export function AnnotatedStrip({
  block,
  ruleViews = null,
  signal = null,
  heartbeatIntervals = [],
  plotFollow = DEFAULT_SIGNAL_PLOT_FOLLOW,
  hideGroundTruth = false,
  interactionHoverOverlays = NO_OVERLAYS,
  interactionPinnedOverlays = NO_OVERLAYS,
  indexGuideOverlays = NO_OVERLAYS,
  windowStartSample = 0,
  onReportLink,
}: AnnotatedStripProps) {
  const lead = (block.lead || "").trim();
  const beats = block.beats ?? [];
  const beatLabel = beats.some((item) => Number.isInteger(item)) ? formatBeats(beats) : "";
  const markers = (block.markers ?? []).map((item) => item.toLowerCase());
  const showJ = markers.some((item) => ["j", "j-point", "jpoint"].includes(item.trim()));
  const named = block.features ?? [];
  const leadNeedle = lead.toLowerCase();
  const filledSignal = block.signal ?? signal;
  const filledIntervals = (block.heartbeat_intervals ?? heartbeatIntervals).map(
    (pair) => [Number(pair[0]), Number(pair[1])] as [number, number],
  );
  const measured = (ruleViews ?? []).flatMap((rule) => {
    function walk(node: (typeof rule.triggered_symptoms)[number]): string[] {
      const names: string[] = [];
      const nodeName = node.node_name || "";
      const matchesLead = leadNeedle && nodeName.toLowerCase().includes(`lead_${leadNeedle}`);
      const namedMatch = named.includes(nodeName);
      if (nodeName && (matchesLead || namedMatch || (showJ && nodeName.toLowerCase().includes("j_point") && matchesLead))) {
        names.push(nodeName);
      }
      for (const child of node.components ?? []) {
        names.push(...walk(child));
      }
      return names;
    }
    return (rule.triggered_symptoms ?? []).flatMap(walk);
  });
  const unique = [...new Set(measured)];

  return (
    <article className="report-widget report-strip" data-testid="report-strip">
      <header className="report-widget-title">
        Annotated strip
        {lead ? <span> · lead {lead}</span> : null}
        {beatLabel ? <span> · beats {beatLabel}</span> : null}
        {showJ ? <span> · J-point markers</span> : null}
      </header>
      <ReportBeatPlot
        lead={lead}
        beats={beats}
        signal={filledSignal}
        heartbeatIntervals={filledIntervals.length ? filledIntervals : heartbeatIntervals}
        follow={plotFollow}
        hideGroundTruth={hideGroundTruth}
        windowStartSample={windowStartSample}
        interactionHoverOverlays={interactionHoverOverlays}
        interactionPinnedOverlays={interactionPinnedOverlays}
        indexGuideOverlays={indexGuideOverlays}
      />
      {unique.length || Object.keys(block.feature_values ?? {}).length ? (
        <ul className="report-strip-values" data-testid="report-strip-values">
          {unique.map((feature) => {
            const values = featureValues(ruleViews, feature);
            const shown = (beats.length ? beats : [...values.keys()]).filter((beat) => values.has(beat));
            return (
              <li key={feature}>
                <StepLink scheme="feature" id={feature} label={feature} onReportLink={onReportLink} />
                {shown.map((beat) => (
                  <span key={beat}>
                    {" "}
                    {beat}:{formatWidgetValue(values.get(beat))}
                  </span>
                ))}
              </li>
            );
          })}
          {Object.entries(block.feature_values ?? {}).map(([feature, byBeat]) => {
            if (unique.includes(feature)) {
              return null;
            }
            return (
              <li key={`filled-${feature}`}>
                <StepLink scheme="feature" id={feature} label={feature} onReportLink={onReportLink} />
                {Object.entries(byBeat).map(([beat, value]) => (
                  <span key={beat}>
                    {" "}
                    {beat}:{formatWidgetValue(value)}
                  </span>
                ))}
              </li>
            );
          })}
        </ul>
      ) : null}
    </article>
  );
}
