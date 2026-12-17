import { WikiStagePlaceholder } from "../wiki/WikiPanelPlaceholder";
import {
  caseStagePlaceholderStatus,
  type CaseSessionStageName,
  type CaseStageRow,
} from "../../utils/caseSession";

type CaseStagePlaceholderProps = {
  waitStage: CaseSessionStageName;
  stages: Record<string, CaseStageRow>;
  testId?: string;
};

export function CaseStagePlaceholder({ waitStage, stages, testId = "case-stage-placeholder" }: CaseStagePlaceholderProps) {
  if (!caseStagePlaceholderStatus(stages, waitStage)) {
    return null;
  }
  return <WikiStagePlaceholder waitStage={waitStage} stages={stages} testId={testId} />;
}
