import type { ReactNode } from "react";

import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { Icon } from "../kit/Icon";

export type NavMode = "none" | "clinician" | "developer";

type HomeScreenProps = {
  open: boolean;
  mode: NavMode;
  onModeChange: (mode: NavMode) => void;
  kbCount: number;
  canContinue?: boolean;
  onContinue: () => void;
  onOpenSelectLlmProvider: () => void;
  onOpenExtractSources: () => void;
  onOpenBuildKb: () => void;
  onOpenManagePatientContext: () => void;
  onOpenSelectKnowledgeBase: () => void;
  onOpenDiagnose: () => void;
  onOpenEvaluate: () => void;
  onOpenCompare: () => void;
  onOpenInspector: () => void;
};

function wrapIfDisabled(disabled: boolean, title: string, child: ReactNode) {
  if (!disabled) {
    return child;
  }
  return (
    <span className="home-screen-disabled-wrap" title={title}>
      {child}
    </span>
  );
}

export function HomeScreen({
  open,
  mode,
  onModeChange,
  kbCount,
  canContinue = false,
  onContinue,
  onOpenSelectLlmProvider,
  onOpenExtractSources,
  onOpenBuildKb,
  onOpenManagePatientContext,
  onOpenSelectKnowledgeBase,
  onOpenDiagnose,
  onOpenEvaluate,
  onOpenCompare,
  onOpenInspector,
}: HomeScreenProps) {
  useEscapeToClose(open, () => {
    // Escape never reveals the diagnosis shell. Continue diagnosis does.
  });
  if (!open) {
    return null;
  }

  const diagnoseDisabled = kbCount < 1;
  const continueButton = canContinue ? (
    <button
      type="button"
      className="signal-open-button home-continue-button"
      data-testid="continue-diagnosis"
      onClick={onContinue}
    >
      Continue Diagnosis
    </button>
  ) : null;
  const diagnoseButton = wrapIfDisabled(
    diagnoseDisabled,
    "Build a knowledge base first.",
    <button
      type="button"
      className="signal-open-button"
      data-testid="diagnose-patient"
      disabled={diagnoseDisabled}
      onClick={onOpenDiagnose}
    >
      Diagnose Patient
    </button>,
  );
  const patientContextButton = (
    <button
      type="button"
      className="signal-open-button"
      data-testid="manage-patient-context"
      onClick={onOpenManagePatientContext}
    >
      Manage Patient Context
    </button>
  );

  if (mode === "none") {
    return (
      <div
        className="home-screen"
        role="dialog"
        aria-modal="true"
        aria-labelledby="home-screen-title"
        data-testid="home-screen"
      >
        <header className="home-screen-header">
          <h2 id="home-screen-title">Home</h2>
        </header>
        <div className="home-mode-picker" data-testid="home-mode-picker">
          <button
            type="button"
            className="signal-open-button home-mode-button home-mode-button-clinician"
            data-testid="clinician-mode"
            onClick={() => onModeChange("clinician")}
          >
            Clinician Mode
          </button>
          <button
            type="button"
            className="signal-open-button home-mode-button home-mode-button-developer"
            data-testid="developer-mode"
            onClick={() => onModeChange("developer")}
          >
            Developer Mode
          </button>
        </div>
      </div>
    );
  }

  const isClinician = mode === "clinician";
  return (
    <div
      className="home-screen"
      role="dialog"
      aria-modal="true"
      aria-labelledby="mode-panel-title"
      data-testid={isClinician ? "clinician-mode-panel" : "developer-mode-panel"}
    >
      <header className="home-screen-header">
        <h2 id="mode-panel-title">{isClinician ? "Clinician Mode" : "Developer Mode"}</h2>
        <button type="button" data-testid="mode-back" className="is-icon-only" aria-label="Back" title="Back" onClick={() => onModeChange("none")}>
          <Icon name="back" label="Back" showLabel={false} />
        </button>
      </header>
      <div
        className="home-mode-actions"
        data-testid={isClinician ? "clinician-mode-actions" : "developer-mode-actions"}
      >
        {continueButton}
        {isClinician ? (
          <>
            {diagnoseButton}
            {patientContextButton}
          </>
        ) : (
          <>
            {wrapIfDisabled(
              diagnoseDisabled,
              "Build a knowledge base first.",
            <button
              type="button"
              className="signal-open-button"
              data-testid="open-evaluation"
              disabled={diagnoseDisabled}
              onClick={onOpenEvaluate}
            >
              Evaluate
            </button>,
            )}
            <button
              type="button"
              className="signal-open-button"
              data-testid="open-inspector"
              onClick={onOpenInspector}
            >
              Run Inspector
            </button>
            {diagnoseButton}
            {patientContextButton}
            {wrapIfDisabled(
              diagnoseDisabled,
              "Build a knowledge base first.",
              <button
                type="button"
                className="signal-open-button"
                data-testid="select-knowledge-base"
                disabled={diagnoseDisabled}
                onClick={onOpenSelectKnowledgeBase}
              >
                Select Knowledge Base
              </button>,
            )}
            <button
              type="button"
              className="signal-open-button"
              data-testid="open-compare"
              onClick={onOpenCompare}
            >
              Compare Knowledge Bases
            </button>
            <button
              type="button"
              className="signal-open-button"
              data-testid="build-kb"
              onClick={onOpenBuildKb}
            >
              Build Knowledge Base
            </button>
            <button
              type="button"
              className="signal-open-button"
              data-testid="extract-sources"
              onClick={onOpenExtractSources}
            >
              Extract Sources
            </button>
            <button
              type="button"
              className="signal-open-button"
              data-testid="select-llm-provider"
              onClick={onOpenSelectLlmProvider}
            >
              Select LLM Provider
            </button>
          </>
        )}
      </div>
    </div>
  );
}
