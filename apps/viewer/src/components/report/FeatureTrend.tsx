import type { RuleVisualization, TrendBlock, TrendPoint } from "../../types";
import type { ReportLink } from "../../utils/reportLinks";
import { StepLink, formatWidgetValue, pointsFromRule, trendOrdinals } from "./widgetData";

type FeatureTrendProps = {
  block: TrendBlock;
  ruleViews?: RuleVisualization[] | null;
  onReportLink?: (link: ReportLink) => void;
};

function polyline(points: TrendPoint[]): string {
  if (!points.length) {
    return "";
  }
  const values = points.map((point) => point.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  return points
    .map((point, index) => {
      const x = points.length === 1 ? 50 : (index / (points.length - 1)) * 100;
      const y = 28 - ((point.value - min) / span) * 24;
      return `${x},${y}`;
    })
    .join(" ");
}

export function FeatureTrend({ block, ruleViews = null, onReportLink }: FeatureTrendProps) {
  const feature = (block.feature || "").trim();
  const filledPoints = (block.points ?? []).filter(
    (point) => typeof point.value === "number" && Number.isFinite(point.value),
  );
  const points = filledPoints.length
    ? filledPoints
    : pointsFromRule(ruleViews, feature, trendOrdinals(block.range || ""));
  const events = block.events ?? [];
  const comment = (block.comment || "").trim();

  return (
    <article className="report-widget report-trend" data-testid="report-trend" data-series-source="window">
      <header className="report-widget-title">
        Feature trend
        {feature ? (
          <>
            {" · "}
            <StepLink scheme="feature" id={feature} label={feature} onReportLink={onReportLink} />
          </>
        ) : null}
        {block.range ? <span> · {block.range}</span> : null}
      </header>
      {points.length ? (
        <svg className="report-trend-svg" viewBox="0 0 100 32" role="img" aria-label="Feature trend">
          <polyline fill="none" stroke="currentColor" strokeWidth="1.5" points={polyline(points)} />
        </svg>
      ) : (
        <p className="report-figure-values">No values in this range.</p>
      )}
      {points.length ? (
        <ul className="report-trend-points">
          {points.map((point) => (
            <li key={`${point.window ?? "w"}-${point.ordinal}-${point.at ?? ""}`}>
              {point.window != null ? `window ${point.window} ` : ""}
              {point.at ? `${point.at}: ` : `beat ${point.ordinal}: `}
              {formatWidgetValue(point.value)}
            </li>
          ))}
        </ul>
      ) : null}
      {events.length ? (
        <ul className="report-trend-events">
          {events.map((event) => (
            <li key={`${event.at}-${event.label}`} data-testid="report-trend-event">
              {event.at ? `${event.at}: ` : ""}
              {event.label}
            </li>
          ))}
        </ul>
      ) : null}
      {comment ? <p className="report-figure-values" data-testid="report-trend-comment">{comment}</p> : null}
    </article>
  );
}
