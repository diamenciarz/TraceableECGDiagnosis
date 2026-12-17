import type { GaugeBlock, RuleVisualization, SignalDataPayload } from "../../types";
import type { ReportLink } from "../../utils/reportLinks";
import { StepLink, currentFeatureValue, formatWidgetValue, ruleCutPoint, subjectField } from "./widgetData";

type ThresholdGaugeProps = {
  block: GaugeBlock;
  ruleViews?: RuleVisualization[] | null;
  signal?: SignalDataPayload | null;
  onReportLink?: (link: ReportLink) => void;
};

export function ThresholdGauge({ block, ruleViews = null, signal = null, onReportLink }: ThresholdGaugeProps) {
  const feature = (block.feature || "").trim();
  const ruleName = (block.rule || "").trim();
  const value = block.value != null ? block.value : currentFeatureValue(ruleViews, feature, ruleName);
  const threshold = block.threshold != null ? block.threshold : ruleCutPoint(ruleViews, feature, ruleName);
  const unit = (block.unit || "").trim();
  const group = (block.group || "").trim();
  const finite = value != null && threshold != null;
  const low = finite ? Math.min(0, value, threshold) : 0;
  const high = finite ? Math.max(value, threshold, low + 1) : 1;
  const span = high - low || 1;
  const valuePct = finite ? ((value - low) / span) * 100 : 0;
  const cutPct = finite ? ((threshold - low) / span) * 100 : 0;
  const delta = finite ? value - threshold : null;

  return (
    <article className="report-widget report-gauge" data-testid="report-gauge">
      <header className="report-widget-title">
        Threshold
        {feature ? (
          <>
            {" · "}
            <StepLink scheme="feature" id={feature} label={feature} onReportLink={onReportLink} />
          </>
        ) : null}
        {group ? <span> · {group}</span> : null}
      </header>
      <div className="report-gauge-track" aria-hidden="true">
        <span className="report-gauge-cut" style={{ left: `${cutPct}%` }} />
        <span className="report-gauge-value" style={{ left: `${valuePct}%` }} />
      </div>
      <p className="report-widget-line">
        {value != null ? formatWidgetValue(value) : "—"}
        {unit ? ` ${unit}` : ""} against cut-point {threshold != null ? formatWidgetValue(threshold) : "—"}
        {unit ? ` ${unit}` : ""}
        {delta != null ? ` · difference ${delta.toFixed(2)}` : ""}
      </p>
      {(block.patient ?? []).map((field) => {
        const fieldValue = subjectField(signal, field);
        return (
          <p key={field} className="report-widget-line">
            <StepLink scheme="patient" id={field} label={field} onReportLink={onReportLink} />
            {fieldValue ? <span> {fieldValue}</span> : null}
          </p>
        );
      })}
    </article>
  );
}
