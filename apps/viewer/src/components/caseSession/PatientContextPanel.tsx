import { renderAttributeValue } from "../details/NodeAttributeList";
import { CaseStagePlaceholder } from "./CaseStagePlaceholder";
import {
  stageIsReady,
  type CaseSessionPatientField,
  type CaseStageRow,
} from "../../utils/caseSession";

type PatientContextPanelProps = {
  stages: Record<string, CaseStageRow>;
  fields: CaseSessionPatientField[];
};

export function PatientContextPanel({
  stages,
  fields,
}: PatientContextPanelProps) {
  const ready = stageIsReady(stages, "mapping");
  if (!ready) {
    return (
      <section className="on-request-panel" data-testid="patient-context-panel">
        <CaseStagePlaceholder waitStage="mapping" stages={stages} testId="mapping-stage-placeholder" />
      </section>
    );
  }
  return (
    <section className="on-request-panel" data-testid="patient-context-panel">
      <ul className="patient-context-list" data-testid="patient-context-list">
        {fields.map((field) => (
          <li key={field.id} className="patient-context-row" data-testid={`patient-context-${field.id}`}>
            <span className="patient-context-id">{field.id}</span>
            <span className="patient-context-value">{renderAttributeValue(field.value)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
