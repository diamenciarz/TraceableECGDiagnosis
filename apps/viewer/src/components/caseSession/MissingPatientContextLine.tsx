import { MISSING_PATIENT_CONTEXT_LINE } from "../../utils/caseSession";

type MissingPatientContextLineProps = {
  visible?: boolean;
};

export function MissingPatientContextLine({ visible = false }: MissingPatientContextLineProps) {
  if (!visible) {
    return null;
  }
  return (
    <p className="missing-patient-context-line" data-testid="missing-patient-context-line">
      {MISSING_PATIENT_CONTEXT_LINE}
    </p>
  );
}
