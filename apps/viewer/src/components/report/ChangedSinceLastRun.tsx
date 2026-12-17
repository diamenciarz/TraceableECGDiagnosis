import type { ChangedBlock } from "../../types";
import type { ReportLink } from "../../utils/reportLinks";
import { StepLink } from "./widgetData";

type ChangedSinceLastRunProps = {
  block: ChangedBlock;
  onReportLink?: (link: ReportLink) => void;
};

export function ChangedSinceLastRun({ block, onReportLink }: ChangedSinceLastRunProps) {
  const comment = (block.comment || "").trim();
  const items = (block.items ?? []).flatMap((item) => {
    const id = (item.id || "").trim();
    const change = (item.change || "").trim();
    if (!id || !change) {
      return [];
    }
    return [{ scheme: (item.scheme || "").trim() || "node", id, change }];
  });
  return (
    <article className="report-widget report-changed" data-testid="report-changed">
      <header className="report-widget-title">Changed since last run</header>
      {items.length ? (
        <ul>
          {items.map((item) => (
            <li key={`${item.scheme}:${item.id}`}>
              <StepLink scheme={item.scheme} id={item.id} label={item.id} onReportLink={onReportLink} />
              <span> · {item.change}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="report-figure-values">No previous-run changes were passed in.</p>
      )}
      {comment ? <p className="report-figure-values" data-testid="report-changed-comment">{comment}</p> : null}
    </article>
  );
}
