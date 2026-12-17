import type { AnnotationsPayload } from "../../types";
import { AGENT_READS_NOTE, annotationCounts } from "../../utils/annotations";

type AnnotationSummaryProps = {
  annotations: AnnotationsPayload | null;
  selected: boolean;
  disabled?: boolean;
  onSelect: () => void;
};

export function AnnotationSummary({
  annotations,
  selected,
  disabled = false,
  onSelect,
}: AnnotationSummaryProps) {
  const counts = annotationCounts(annotations);
  const summary = `${counts.labels} label${counts.labels === 1 ? "" : "s"}, ${counts.events} event${counts.events === 1 ? "" : "s"}, ${counts.ranges} range${counts.ranges === 1 ? "" : "s"}`;
  return (
    <div className="annotation-summary" data-testid="annotation-summary">
      <button
        type="button"
        className={`patient-document-name ${selected ? "is-selected" : ""}`}
        data-testid="annotation-summary-open"
        disabled={disabled}
        onClick={onSelect}
      >
        Annotations
      </button>
      <p className="patient-context-note" data-testid="annotation-summary-counts">{summary}</p>
      <p className="patient-context-note" data-testid="annotation-summary-note">{AGENT_READS_NOTE}</p>
    </div>
  );
}
