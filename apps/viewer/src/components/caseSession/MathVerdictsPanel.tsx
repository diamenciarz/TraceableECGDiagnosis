import { ConfidenceLabel } from "../report/ConfidenceLabel";
import { CaseStagePlaceholder } from "./CaseStagePlaceholder";
import {
  mathVerdictsFromDetail,
  stageIsReady,
  type CaseStageRow,
  type MathVerdict,
} from "../../utils/caseSession";
import type { ReportLink } from "../../utils/reportLinks";

type MathVerdictsPanelProps = {
  stages: Record<string, CaseStageRow>;
  onReportLink?: (link: ReportLink) => void;
};

function evidenceLink(verdict: MathVerdict): ReportLink {
  return {
    scheme: "node",
    id: verdict.id,
    href: `node:${verdict.id}`,
    query: { block: verdict.id },
    label: "Evidence",
  };
}

export function MathVerdictsPanel({
  stages,
  onReportLink,
}: MathVerdictsPanelProps) {
  const ready = stageIsReady(stages, "math");
  const verdicts = mathVerdictsFromDetail(stages.math?.detail);
  if (!ready) {
    return (
      <section className="on-request-panel" data-testid="math-verdicts-panel">
        <CaseStagePlaceholder waitStage="math" stages={stages} testId="math-stage-placeholder" />
      </section>
    );
  }
  return (
    <section className="on-request-panel" data-testid="math-verdicts-panel">
      <ul className="math-verdict-list" data-testid="math-verdict-list">
        {verdicts.map((verdict) => (
          <li key={verdict.id} className="math-verdict-row" data-testid={`math-verdict-${verdict.id}`}>
            <div className="math-verdict-heading">
              <span className="math-verdict-id">{verdict.id}</span>
              {verdict.math_status ? (
                <span className="math-verdict-status">{verdict.math_status}</span>
              ) : null}
              <button
                type="button"
                className="motivation-link math-verdict-evidence"
                data-testid={`math-verdict-evidence-${verdict.id}`}
                onClick={() => onReportLink?.(evidenceLink(verdict))}
              >
                Evidence
              </button>
            </div>
            <ConfidenceLabel
              block={{
                type: "confidence",
                node: verdict.id,
                value: verdict.confidence_value,
              }}
              showUnlabelledValue
            />
          </li>
        ))}
      </ul>
    </section>
  );
}
