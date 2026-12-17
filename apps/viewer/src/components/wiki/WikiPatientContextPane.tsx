import { useEffect, useState } from "react";

import { fetchWikiPage, type WikiPagePayload } from "../../services/api";
import { formatApiError } from "../../utils/apiError";
import { WikiPage } from "./WikiPage";
import { WikiPanelPlaceholder } from "./WikiPanelPlaceholder";
import {
  contextPageLoadFailedLine,
  stageIsReady,
  type CaseStageRow,
} from "../../utils/caseSession";
import { PATIENT_CONTEXT_INDEX_ID, PATIENT_CONTEXT_PAGE_TYPE, type WikiTarget } from "./wikiTabs";

type WikiPatientContextPaneProps = {
  graphPath: string;
  runPath: string;
  sessionId?: string;
  stages?: Record<string, CaseStageRow>;
  highlightMetrics?: readonly string[];
  onOpenTarget?: (target: WikiTarget) => void;
  wikiTarget?: WikiTarget | null;
};

export function WikiPatientContextPane({
  graphPath,
  runPath,
  sessionId = "",
  stages,
  highlightMetrics,
  onOpenTarget,
  wikiTarget,
}: WikiPatientContextPaneProps) {
  const contextReady = stages ? stageIsReady(stages, "context") : true;
  const [page, setPage] = useState<WikiPagePayload | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [pageError, setPageError] = useState("");

  useEffect(() => {
    if (!contextReady) {
      setPage(null);
      setStatus("idle");
      setPageError("");
      return;
    }
    if (!graphPath.trim()) {
      setPage(null);
      setStatus("error");
      setPageError("graph is required");
      return;
    }
    let cancelled = false;
    setStatus("loading");
    setPageError("");
    const session = sessionId.trim();
    void fetchWikiPage(PATIENT_CONTEXT_PAGE_TYPE, PATIENT_CONTEXT_INDEX_ID, {
      graph: graphPath,
      run: runPath || undefined,
      audience: "clinician",
      ...(session ? { session } : {}),
    })
      .then((payload) => {
        if (cancelled) {
          return;
        }
        setPage(payload);
        setStatus("ready");
      })
      .catch((error: unknown) => {
        if (cancelled) {
          return;
        }
        setPage(null);
        setStatus("error");
        setPageError(formatApiError(error));
      });
    return () => {
      cancelled = true;
    };
  }, [graphPath, runPath, sessionId, contextReady]);

  if (status === "error") {
    return (
      <WikiPanelPlaceholder
        status="unavailable"
        notStartedHint=""
        unavailableHint={contextPageLoadFailedLine(pageError)}
        testId="patient-context-fetch-placeholder"
      />
    );
  }
  if (status !== "ready" || !page) {
    return (
      <WikiPanelPlaceholder
        status="loading"
        notStartedHint=""
        testId="patient-context-fetch-placeholder"
      />
    );
  }
  return (
    <WikiPage
      pageType={PATIENT_CONTEXT_PAGE_TYPE}
      nodeId={PATIENT_CONTEXT_INDEX_ID}
      graphPath={graphPath}
      runPath={runPath}
      sessionId={sessionId}
      page={page}
      wikiTarget={wikiTarget}
      showAiMarker
      highlightMetrics={highlightMetrics}
      onOpenTarget={onOpenTarget}
    />
  );
}
