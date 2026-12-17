import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";

import { fetchReasoningReport, type ReasoningReportPayload } from "../../services/api";
import type { ReportLink } from "../../utils/reportLinks";
import { ReportMarkdown } from "../ReportMarkdown";
import { ReasoningReportView } from "./ReasoningReportView";

export type ReasoningReportPanelHandle = {
  scrollToDiagnosis: (diagnosisId: string) => void;
};

export const ReasoningReportPanel = forwardRef<
  ReasoningReportPanelHandle,
  {
    path: string;
    live?: boolean;
    legacyMarkdown?: string;
    incomplete?: boolean;
    stopReason?: string;
    showAiMarker?: boolean;
    onReportLink?: (link: ReportLink) => void;
  }
>(function ReasoningReportPanel(
  {
    path,
    live = false,
    legacyMarkdown = "",
    incomplete: incompleteProp = false,
    stopReason: stopReasonProp = "",
    showAiMarker = false,
    onReportLink,
  },
  ref,
) {
  const [report, setReport] = useState<ReasoningReportPayload | null>(null);
  const [error, setError] = useState("");
  const rootRef = useRef<HTMLDivElement | null>(null);
  const usable = (path || "").trim();

  useImperativeHandle(ref, () => ({
    scrollToDiagnosis(diagnosisId: string) {
      const root = rootRef.current;
      if (!root) {
        return;
      }
      const target = root.querySelector(`[data-diagnosis-id="${CSS.escape(diagnosisId)}"]`);
      if (target instanceof HTMLElement) {
        target.scrollIntoView({ block: "center", behavior: "smooth" });
      }
    },
  }));

  useEffect(() => {
    if (!usable) {
      setReport(null);
      setError("");
      return;
    }
    let cancelled = false;
    let timer = 0;
    const load = () => {
      void fetchReasoningReport(usable)
        .then((payload) => {
          if (!cancelled) {
            setReport(payload);
            setError("");
          }
        })
        .catch((err: unknown) => {
          if (!cancelled) {
            setReport(null);
            setError(err instanceof Error ? err.message : "Could not load report.");
          }
        });
    };
    load();
    if (live) {
      timer = window.setInterval(load, 800);
    }
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [usable, live]);

  const incomplete = Boolean(report?.incomplete || incompleteProp);
  const stopReason = String(
    report?.stop_reason || report?.fallback_reason || stopReasonProp || "",
  ).trim();
  const draft = Boolean(report?.draft) && !incomplete;
  const documentSections = report?.document?.sections ?? [];
  const hasDocument = documentSections.length > 0;

  return (
    <div
      ref={rootRef}
      className={`reasoning-report-panel${draft ? " is-draft" : ""}${incomplete ? " is-incomplete" : ""}`}
      data-testid="reasoning-report-panel"
      data-draft={draft ? "true" : "false"}
      data-incomplete={incomplete ? "true" : "false"}
    >
      {incomplete ? (
        <p className="kb-builder-progress-note" data-testid="reasoning-report-incomplete-label">
          {stopReason ? `Incomplete report — ${stopReason}` : "Incomplete report"}
        </p>
      ) : draft ? (
        <p className="kb-builder-progress-note" data-testid="reasoning-report-draft-label">
          Draft — not submitted
        </p>
      ) : report?.submitted ? (
        <p className="kb-builder-progress-note">Submitted report</p>
      ) : null}
      {error ? <p className="kb-builder-progress-note">{error}</p> : null}
      {!usable && legacyMarkdown ? (
        <ReportMarkdown
          className="reasoning-report-legacy"
          testId="reasoning-report-legacy"
          blocks={[{ type: "text", markdown: legacyMarkdown }]}
          onReportLink={onReportLink}
        />
      ) : null}
      {!usable && !legacyMarkdown ? (
        <p className="kb-builder-progress-note">No report yet. Progress will show the draft during a run.</p>
      ) : null}
      {usable && !hasDocument && !error ? (
        <p className="kb-builder-progress-note">Report sections will appear as the agent writes.</p>
      ) : null}
      {hasDocument ? (
        <ReasoningReportView
          sections={documentSections}
          codeChecks={report?.code_checks}
          showAiMarker={showAiMarker}
          onReportLink={onReportLink}
        />
      ) : null}
    </div>
  );
});
