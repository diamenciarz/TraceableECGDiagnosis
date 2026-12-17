import type { ImpressionBlock } from "../../types";
import type { ReportLink } from "../../utils/reportLinks";
import { StepLink } from "./widgetData";

type ImpressionBannerProps = {
  block: ImpressionBlock;
  onReportLink?: (link: ReportLink) => void;
};

export function ImpressionBanner({ block, onReportLink }: ImpressionBannerProps) {
  const diagnosis = (block.diagnosis || "").trim();
  const text = (block.text || "").trim();
  return (
    <header className="report-widget report-impression" data-testid="report-impression">
      <p className="report-widget-kicker">Impression</p>
      {diagnosis ? (
        <p className="report-impression-diagnosis">
          <StepLink scheme="node" id={diagnosis} label={diagnosis} onReportLink={onReportLink} />
        </p>
      ) : null}
      {text ? <p className="report-impression-text">{text}</p> : null}
    </header>
  );
}
