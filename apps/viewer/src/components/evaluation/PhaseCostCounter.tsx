import type { EvaluationPhaseCost } from "../../types";
import { formatPhaseCostLine } from "../../utils/evaluationFormat";

type PhaseCostCounterProps = {
  jobCost?: EvaluationPhaseCost | null;
  kbCost?: EvaluationPhaseCost | null;
};

export function PhaseCostCounter({ jobCost, kbCost }: PhaseCostCounterProps) {
  return (
    <div className="evaluation-cost-counter" data-testid="evaluation-cost-counter">
      <p data-testid="evaluation-job-cost">{formatPhaseCostLine("This job", jobCost)}</p>
      <p data-testid="evaluation-kb-cost">{formatPhaseCostLine("This KB", kbCost)}</p>
    </div>
  );
}
