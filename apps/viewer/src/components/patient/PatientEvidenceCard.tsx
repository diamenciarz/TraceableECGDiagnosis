import { QuoteChip } from "../QuoteChip";
import {
  formatPatientEvidencePolarity,
  formatPatientEvidenceValue,
  shouldShowPatientEvidencePolarity,
  type PatientEvidenceCardModel,
} from "./patientEvidence";

type PatientEvidenceCardProps = {
  card: PatientEvidenceCardModel;
  selected?: boolean;
  onSelect?: (card: PatientEvidenceCardModel) => void;
  onQuoteClick?: (quote: string, index: number, span?: PatientEvidenceCardModel["spans"][number]) => void;
};

export function PatientEvidenceCard({ card, selected = false, onSelect, onQuoteClick }: PatientEvidenceCardProps) {
  const isNote = card.kind === "note";
  const valueText = isNote ? (card.text || "") : formatPatientEvidenceValue(card.value, card.unit);
  const polarity = formatPatientEvidencePolarity(card.polarity);
  const showPolarity = shouldShowPatientEvidencePolarity(card.polarity);
  const motivation = (card.motivation || card.why_relevant || "").trim();
  const documentFailed = card.document_status === "failed";
  const className = [
    "wiki-patient-evidence-card",
    selected ? "is-selected" : "",
    documentFailed ? "is-failed" : "",
  ].filter(Boolean).join(" ");

  return (
    <article
      className={className}
      data-testid="patient-evidence-card"
      data-card-id={card.id}
      data-kind={card.kind}
      data-selected={selected ? "true" : undefined}
      data-usage={card.usage || undefined}
      data-document-status={card.document_status || undefined}
    >
      <button
        type="button"
        className="wiki-patient-evidence-card-hit"
        data-testid="patient-evidence-card-select"
        aria-pressed={selected}
        onClick={() => onSelect?.(card)}
      >
        <header className="wiki-patient-evidence-card-header">
          {isNote ? (
            <span className="wiki-value-label">Context note</span>
          ) : (
            <span className="wiki-value-label">{card.label || card.node_name || card.subject_key}</span>
          )}
          {card.usage ? (
            <span className="wiki-patient-evidence-badge" data-testid="patient-evidence-usage">
              {card.usage}
            </span>
          ) : null}
          {documentFailed ? (
            <span className="wiki-patient-evidence-status is-failed" data-testid="patient-evidence-card-status">
              failed
            </span>
          ) : null}
        </header>
        {valueText ? (
          <div className="wiki-value" data-testid="patient-evidence-value">
            <span className="wiki-value-body">{valueText}</span>
          </div>
        ) : null}
        {card.measured_date ? (
          <div className="wiki-patient-evidence-meta">
            <span className="wiki-value-label">measured</span>
            <span>{card.measured_date}</span>
          </div>
        ) : null}
        {showPolarity && polarity ? (
          <div className="wiki-patient-evidence-meta" data-testid="patient-evidence-polarity">
            <span className="wiki-value-label">polarity</span>
            <span>{polarity}</span>
          </div>
        ) : null}
      </button>
      {card.quotes.length > 0 ? (
        <ul className="wiki-patient-evidence-quotes">
          {card.quotes.map((quote, index) => (
            <li key={`${card.id}-quote-${index}`}>
              <QuoteChip
                clickable={Boolean(onQuoteClick)}
                data-testid={`patient-evidence-quote-${index}`}
                onClick={onQuoteClick ? () => onQuoteClick(quote, index, card.spans[index]) : undefined}
              >
                <span className="node-history-quote-item">
                  <span className="node-history-quote-bullet" aria-hidden="true">•</span>
                  <span>{quote}</span>
                </span>
              </QuoteChip>
            </li>
          ))}
        </ul>
      ) : null}
      {motivation ? (
        <p className="wiki-patient-evidence-motivation" data-testid="patient-evidence-motivation">
          {motivation}
        </p>
      ) : null}
    </article>
  );
}
