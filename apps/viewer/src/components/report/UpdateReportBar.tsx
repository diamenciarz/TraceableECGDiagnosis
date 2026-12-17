import { usePatientDrafts } from "../../hooks/usePatientDrafts";
import {
  CHANGED_RETRY_NOTE,
  NOT_SAVED_WARNING,
  inputsDisabled,
  paidCallLabel,
  refusalNote,
} from "../../utils/updateReportLogic";

/** The one Update report button: runs the batched update for every saved draft (STA-427). */
export function UpdateReportBar() {
  const drafts = usePatientDrafts();
  if (!drafts || !drafts.state) {
    return null;
  }
  const { state, refusal } = drafts;
  const hint = inputsDisabled(state.mapping_settled).hint;
  return (
    <section className="update-report-bar" data-testid="update-report-bar">
      <button
        type="button"
        className="run-btn is-start"
        data-testid="update-report-button"
        disabled={!drafts.buttonEnabled}
        onClick={() => void drafts.update()}
      >
        {drafts.posting ? "Updating…" : paidCallLabel(state.paid_update, state.cost_limit_usd)}
      </button>
      <span className="signal-meta-hz" data-testid="update-report-count">
        {drafts.draftTotal} saved {drafts.draftTotal === 1 ? "value" : "values"}
      </span>
      {drafts.saveState === "failed" ? (
        <p className="missing-patient-error" role="alert">A value is not saved. Fix it before updating.</p>
      ) : null}
      {hint ? <p className="signal-meta-hz" data-testid="update-report-hint">{hint}</p> : null}
      {refusal && refusal.kind !== "validation" ? (
        <p className="missing-patient-error" role="alert" data-testid="update-report-refusal">
          {refusal.text}
          {refusal.retry ? (
            <button type="button" data-testid="update-report-retry" onClick={() => void drafts.retry()}>Retry</button>
          ) : null}
          {refusalNote(refusal) ? <span> {CHANGED_RETRY_NOTE}</span> : null}
        </p>
      ) : null}
      {drafts.notSaved ? <p className="missing-patient-error" role="alert">{NOT_SAVED_WARNING}</p> : null}
      {drafts.runDeleted ? (
        <p className="signal-meta-hz">The reasoning run was deleted; the values were applied without a report update.</p>
      ) : null}
    </section>
  );
}
