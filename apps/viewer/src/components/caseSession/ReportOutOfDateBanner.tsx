import type { CaseSessionChange } from "../../utils/caseSession";

type ReportOutOfDateBannerProps = {
  outOfDate: boolean;
  changes: CaseSessionChange[];
};

export function ReportOutOfDateBanner({ outOfDate, changes }: ReportOutOfDateBannerProps) {
  if (!outOfDate) {
    return null;
  }
  return (
    <aside className="report-out-of-date-banner" data-testid="report-out-of-date-banner" role="status">
      <p className="report-out-of-date-banner-lead">
        Patient values changed after this report. Start a new reasoning run to update it.
      </p>
      {changes.length ? (
        <ul className="report-out-of-date-banner-changes">
          {changes.map((row) => (
            <li key={row.node} data-testid={`report-out-of-date-change-${row.node}`}>
              {row.node} updated
            </li>
          ))}
        </ul>
      ) : null}
      <p className="report-out-of-date-banner-action">Run reasoning from the toolbar when it is available.</p>
    </aside>
  );
}
