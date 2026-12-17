import { CASE_STAGE_LABEL, type CaseSessionStageName } from "./caseSession";

export function stageLabel(stage: string | undefined): string {
  if (!stage) {
    return "";
  }
  return CASE_STAGE_LABEL[stage as CaseSessionStageName] ?? stage.replace(/_/g, " ");
}
