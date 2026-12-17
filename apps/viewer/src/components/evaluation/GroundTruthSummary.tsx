import type { GroundTruthView } from "../../types";

type GroundTruthSummaryProps = {
  truth?: GroundTruthView | null;
  compact?: boolean;
};

export function GroundTruthSummary({ truth, compact = false }: GroundTruthSummaryProps) {
  const diagnoses = truth?.diagnoses ?? [];
  if (!diagnoses.length) {
    return <span className="evaluation-gt-empty">—</span>;
  }
  return (
    <span className={`evaluation-gt${compact ? " is-compact" : ""}`} data-testid="evaluation-ground-truth">
      {diagnoses.map((item) => (
        <span key={item.label} className="evaluation-gt-chip">{item.label}</span>
      ))}
    </span>
  );
}
