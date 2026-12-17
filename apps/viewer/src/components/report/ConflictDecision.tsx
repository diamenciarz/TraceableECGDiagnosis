import type { SourceConflictQuote, SourceConflictView } from "../../utils/quoteExcerpts";

type ConflictDecisionProps = {
  views: SourceConflictView[];
  onOpenSource?: (sourceId: string) => void;
  showHeading?: boolean;
  showReason?: boolean;
  testId?: string;
};

function QuoteList({
  label,
  quotes,
  testId,
  onOpenSource,
}: {
  label: string;
  quotes: SourceConflictQuote[];
  testId: string;
  onOpenSource?: (sourceId: string) => void;
}) {
  if (!quotes.length) {
    return null;
  }
  const dropped = testId === "report-conflict-not-kept";
  return (
    <div className={dropped ? "report-conflict-dropped" : "report-conflict-group"}>
      <p className="report-conflict-label">{label}</p>
      <ul className="report-conflict-quotes">
        {quotes.map((quote) => (
          <li key={quote.quoteIndex} data-testid={testId}>
            {quote.sentence ? <blockquote className="report-quote-body">{quote.sentence}</blockquote> : null}
            {quote.sourceTitle ? <span className="report-conflict-source">{quote.sourceTitle}</span> : null}
            {quote.decisionLine ? <span className="report-conflict-condition">{quote.decisionLine}</span> : null}
            {quote.sourceId ? (
              <button type="button" className="open-sources-button" onClick={() => onOpenSource?.(quote.sourceId)}>
                Open in Source
              </button>
            ) : null}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ConflictDecision({
  views,
  onOpenSource,
  showHeading = true,
  showReason = true,
  testId = "report-sources-disagree",
}: ConflictDecisionProps) {
  if (!views.length) {
    return null;
  }
  return (
    <section
      className={`report-sources-disagree${showHeading ? "" : " is-embedded"}`}
      data-testid={testId}
    >
      {showHeading ? <p className="report-sources-disagree-title">Sources disagreed</p> : null}
      {views.map((view, index) => {
        const kept = view.quotes.filter((quote) => quote.kept === true);
        const dropped = view.quotes.filter((quote) => quote.kept === false);
        const recorded = view.kind === "unspecified" ? view.quotes : [];
        const reason = showReason ? view.reason : "";
        return (
          <div key={view.eventId || index} className="report-conflict-entry">
            {view.kind === "unspecified" ? (
              <>
                {reason ? (
                  <p className="report-conflict-reason is-primary" data-testid="report-conflict-reason">
                    {reason}
                  </p>
                ) : null}
                <QuoteList
                  label="In the disagreement"
                  quotes={recorded}
                  testId="report-conflict-recorded"
                  onOpenSource={onOpenSource}
                />
              </>
            ) : (
              <>
                <QuoteList label="Kept" quotes={kept} testId="report-conflict-kept" onOpenSource={onOpenSource} />
                <QuoteList
                  label="Not kept"
                  quotes={dropped}
                  testId="report-conflict-not-kept"
                  onOpenSource={onOpenSource}
                />
                {reason ? (
                  <p className="report-conflict-reason" data-testid="report-conflict-reason">
                    {reason}
                  </p>
                ) : null}
              </>
            )}
          </div>
        );
      })}
    </section>
  );
}
