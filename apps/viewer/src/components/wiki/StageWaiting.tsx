import { PaneLoadingBar } from "../PaneLoadingBar";
import {
  CASE_STAGE_NOT_STARTED_HINT,
  CASE_STAGE_UNAVAILABLE_HINT,
  caseStagePlaceholderStatus,
  mappingClinicianWait,
  panelPlaceholderLabel,
  type CaseSessionStageName,
  type CaseStageRow,
} from "../../utils/caseSession";
import type { WikiPanelKind } from "./wikiTabs";
import { WIKI_PANEL_REGISTRY } from "./wikiTabs";

export type StageWaitingProps = {
  requiredStage: CaseSessionStageName;
  stages: Record<string, CaseStageRow> | undefined;
  panelKind?: WikiPanelKind;
  onOpenMappingReview?: () => void;
  testId?: string;
};

export function StageWaiting({
  requiredStage,
  stages,
  panelKind,
  onOpenMappingReview,
  testId = "stage-waiting",
}: StageWaitingProps) {
  if (mappingClinicianWait(stages, requiredStage, panelKind)) {
    return (
      <div
        className="stage-waiting wiki-panel-placeholder"
        data-testid={testId}
        data-stage-waiting="action_required"
        role="status"
        aria-live="polite"
      >
        <p className="wiki-panel-placeholder-message">{panelPlaceholderLabel("mapping")}</p>
        {onOpenMappingReview ? (
          <button
            type="button"
            className="stage-waiting-mapping-review-button"
            data-testid={`${testId}-mapping-review-button`}
            onClick={onOpenMappingReview}
          >
            Open mapping review
          </button>
        ) : null}
      </div>
    );
  }

  const status = caseStagePlaceholderStatus(stages, requiredStage);
  if (status === "loading") {
    return (
      <div
        className="stage-waiting wiki-panel-placeholder"
        data-testid={testId}
        data-stage-waiting="loading"
        role="status"
        aria-live="polite"
      >
        <PaneLoadingBar
          label={panelPlaceholderLabel(requiredStage)}
          testId={`${testId}-loading`}
        />
      </div>
    );
  }

  const message = status === "unavailable"
    ? CASE_STAGE_UNAVAILABLE_HINT
    : (CASE_STAGE_NOT_STARTED_HINT[requiredStage] || panelPlaceholderLabel(requiredStage));

  return (
    <div
      className="stage-waiting wiki-panel-placeholder"
      data-testid={testId}
      data-stage-waiting={status ?? "not_started"}
      role="status"
      aria-live="polite"
    >
      <p className="wiki-panel-placeholder-message">{message}</p>
      {status !== "unavailable" ? (
        <p className="stage-waiting-stage-name">{panelPlaceholderLabel(requiredStage)}</p>
      ) : null}
    </div>
  );
}

export function wikiPanelStageWaitingTestId(kind: WikiPanelKind): string {
  return `${WIKI_PANEL_REGISTRY[kind].id}-stage-waiting`;
}
