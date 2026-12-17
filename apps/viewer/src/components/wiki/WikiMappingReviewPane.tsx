import {
  acceptMappingReview,
  fetchMappingReview,
  saveMappingReviewDraft,
} from "../../services/api";
import { mappingReviewOpen, type CaseStageRow } from "../../utils/caseSession";
import { MappingReview } from "../mapping/MappingReview";
import { MAPPING_NEEDS_RERUN } from "../mapping/mappingReviewModel";
import { useMappingReviewHost } from "../mapping/useMappingReviewHost";
import { WikiPanelPlaceholder } from "./WikiPanelPlaceholder";
import {
  wikiPatientContextHighlightTarget,
  type WikiTarget,
} from "./wikiTabs";

type WikiMappingReviewPaneProps = {
  sessionId?: string;
  stages?: Record<string, CaseStageRow>;
  onOpenTarget?: (target: WikiTarget) => void;
};

export function WikiMappingReviewPane({
  sessionId = "",
  stages,
  onOpenTarget,
}: WikiMappingReviewPaneProps) {
  const mappingState = stages?.mapping?.state;
  const session = sessionId.trim();
  const host = useMappingReviewHost({
    open: mappingReviewOpen(stages),
    identity: session,
    reloadKey: mappingState ?? "",
    api: {
      fetch: () => fetchMappingReview(session),
      saveDraft: (picks) => saveMappingReviewDraft(session, picks),
      accept: (picks) => acceptMappingReview(session, picks),
    },
    loadError: (message) =>
      message.toLowerCase().includes("unknown case session") ? MAPPING_NEEDS_RERUN : message,
  });
  const { status, error, payload } = host;

  if (status === "error") {
    return (
      <div className="mapping-review" data-testid="mapping-review">
        <p className="mapping-review-missing" data-testid="mapping-review-missing">
          {error || MAPPING_NEEDS_RERUN}
        </p>
      </div>
    );
  }
  if (status !== "ready" || !payload) {
    return (
      <WikiPanelPlaceholder
        status="loading"
        notStartedHint=""
        testId="mapping-review-fetch-placeholder"
      />
    );
  }

  return (
    <MappingReview
      payload={payload}
      picks={host.picks}
      onPicksChange={host.persist}
      accepting={host.accepting}
      acceptError={host.acceptError}
      onAccept={host.accept}
      onQuoteClick={(span) => {
        onOpenTarget?.(wikiPatientContextHighlightTarget([{ start: span.start, end: span.end }]));
      }}
    />
  );
}
