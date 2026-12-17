import { PaneLoadingBar } from "../PaneLoadingBar";
import {
  CASE_STAGE_UNAVAILABLE_HINT,
  caseStagePlaceholderStatus,
  type CaseSessionStageName,
  type CaseStagePlaceholderStatus,
  type CaseStageRow,
} from "../../utils/caseSession";
import { StageWaiting } from "./StageWaiting";

export type WikiPanelPlaceholderProps = {
  status: CaseStagePlaceholderStatus;
  notStartedHint: string;
  unavailableHint?: string;
  loadingLabel?: string;
  testId?: string;
};

export function WikiPanelPlaceholder({
  status,
  notStartedHint,
  unavailableHint = CASE_STAGE_UNAVAILABLE_HINT,
  loadingLabel = "Loading",
  testId = "wiki-panel-placeholder",
}: WikiPanelPlaceholderProps) {
  if (status === "loading") {
    return (
      <div className="wiki-panel-placeholder" data-testid={testId} data-placeholder-status="loading" role="status" aria-live="polite">
        <PaneLoadingBar label={loadingLabel} testId={`${testId}-loading`} />
      </div>
    );
  }
  const message = status === "unavailable" ? unavailableHint : notStartedHint;
  return (
    <div
      className="wiki-panel-placeholder"
      data-testid={testId}
      data-placeholder-status={status}
      role="status"
      aria-live="polite"
    >
      <p className="wiki-panel-placeholder-message">{message}</p>
    </div>
  );
}

type WikiStagePlaceholderProps = {
  waitStage: CaseSessionStageName;
  stages: Record<string, CaseStageRow> | undefined;
  testId?: string;
  unavailableHint?: string;
};

export function WikiStagePlaceholder({
  waitStage,
  stages,
  testId = "wiki-panel-placeholder",
}: WikiStagePlaceholderProps) {
  if (!caseStagePlaceholderStatus(stages, waitStage) && stages?.[waitStage]?.state !== "action_required") {
    return null;
  }
  return (
    <StageWaiting
      requiredStage={waitStage}
      stages={stages}
      testId={testId}
    />
  );
}
