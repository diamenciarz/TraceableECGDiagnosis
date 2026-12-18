import type { ReactNode } from "react";

import { useEscapeToClose } from "../../hooks/useEscapeToClose";

// The clinician (Wiki) view is switched off: it is unfinished. The type keeps the
// "clinician" literal only so the dormant App code paths still typecheck.
export type NavMode = "clinician" | "developer";

type HomeScreenProps = {
  open: boolean;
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

  const needsKb = "Build a knowledge base first.";
  const card = (
    testId: string,
    label: string,
    hint: string,
    onClick: () => void,
    disabled = false,
  ) =>
    wrapIfDisabled(
      disabled,
      needsKb,
      <button
        type="button"
        className="signal-open-button home-menu-card"
        data-testid={testId}
        disabled={disabled}
        onClick={onClick}
      >
        <span className="home-menu-card-label">{label}</span>
        <span className="home-menu-card-hint">{hint}</span>
      </button>,
    );

  return (
    <div
      className="home-screen"
      role="dialog"
      aria-modal="true"
      aria-labelledby="mode-panel-title"
      data-testid="developer-mode-panel"
    >
      <header className="home-screen-header">
        <h2 id="mode-panel-title">Developer Mode</h2>
      </header>
      <div className="home-menu" data-testid="developer-mode-actions">
        {canContinue ? (
          <button
            type="button"
            className="signal-open-button home-continue-button home-menu-continue"
            data-testid="continue-diagnosis"
            onClick={onContinue}
          >
            Continue Diagnosis
          </button>
        ) : null}
        <div className="home-menu-grid">
          <section className="home-menu-group" aria-labelledby="home-group-diagnose">
            <h3 id="home-group-diagnose">Diagnose</h3>
            {card("diagnose-patient", "Diagnose Patient", "Run a knowledge base on an ECG", onOpenDiagnose, diagnoseDisabled)}
            {card("manage-patient-context", "Manage Patient Context", "Documents and annotations per patient", onOpenManagePatientContext)}
          </section>
          <section className="home-menu-group" aria-labelledby="home-group-kb">
            <h3 id="home-group-kb">Knowledge bases</h3>
            {card("select-knowledge-base", "Select Knowledge Base", "Browse and activate a graph", onOpenSelectKnowledgeBase, diagnoseDisabled)}
            {card("open-compare", "Compare Knowledge Bases", "Rule boards side by side", onOpenCompare)}
            {card("build-kb", "Build Knowledge Base", "Agents turn literature into rules", onOpenBuildKb)}
            {card("extract-sources", "Extract Sources", "Prepare literature for building", onOpenExtractSources)}
          </section>
          <section className="home-menu-group" aria-labelledby="home-group-analysis">
            <h3 id="home-group-analysis">Analysis</h3>
            {card("open-evaluation", "Evaluate", "Score a knowledge base on datasets", onOpenEvaluate, diagnoseDisabled)}
            {card("open-inspector", "Run Inspector", "Inspect agent runs and costs", onOpenInspector)}
          </section>
          <section className="home-menu-group" aria-labelledby="home-group-settings">
            <h3 id="home-group-settings">Settings</h3>
            {card("select-llm-provider", "Select LLM Provider", "Models per use case", onOpenSelectLlmProvider)}
          </section>
        </div>
      </div>
    </div>
  );
}
