import { useEffect } from "react";

import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { EvaluationLayout } from "./EvaluationLayout";
import { useEvaluation } from "./state";

type EvaluationPageProps = {
  open: boolean;
  onClose: () => void;
  onOpenStoredRun: (selection: { folder: string; signalId: string }) => void;
};

export function EvaluationPage({ open, onClose, onOpenStoredRun }: EvaluationPageProps) {
  useEscapeToClose(open, onClose);
  const { actions } = useEvaluation();

  useEffect(() => {
    if (open) {
      void actions.ensureLoaded();
    }
  }, [open, actions.ensureLoaded]);

  if (!open) {
    return null;
  }

  return (
    <div
      className="evaluation-page"
      role="dialog"
      aria-modal="true"
      aria-labelledby="evaluation-title"
      data-testid="evaluation-page"
    >
      <header className="evaluation-page-header signal-settings-modal-header">
        <h2 id="evaluation-title">Evaluation</h2>
        <button
          type="button"
          className="signal-settings-close"
          aria-label="Close evaluation"
          title="Close"
          onClick={onClose}
        >
          ×
        </button>
      </header>
      <EvaluationLayout onOpenStoredRun={onOpenStoredRun} />
    </div>
  );
}
