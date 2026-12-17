import { useEffect, useMemo, useState } from "react";

import {
  type EvaluationReviewPayload,
  acceptEvaluationReview,
  fetchEvaluationReview,
  saveEvaluationReviewDraft,
} from "../../services/api";
import { MappingReview } from "../mapping/MappingReview";
import { useMappingReviewHost } from "../mapping/useMappingReviewHost";
import { useEvaluation } from "./state";

/** Cells whose rules step waits on the blind mapping review. */
const REVIEW_STATUSES = new Set(["needs_review", "stale"]);

function ReviewHost({ setupId, signalId, onChanged }: {
  setupId: string;
  signalId: string;
  onChanged: () => void;
}) {
  const host = useMappingReviewHost({
    open: true,
    identity: `${setupId}\u0000${signalId}`,
    api: {
      fetch: () => fetchEvaluationReview(setupId, signalId),
      saveDraft: (picks) => saveEvaluationReviewDraft(setupId, signalId, picks),
      accept: async (picks) => {
        const result = await acceptEvaluationReview(setupId, signalId, picks);
        onChanged();
        return result;
      },
    },
  });
  const { status, error } = host;
  const payload = host.payload as EvaluationReviewPayload | null;
  if (status === "error") {
    return <p className="mapping-review-missing" data-testid="evaluation-review-error">{error}</p>;
  }
  if (status !== "ready" || !payload) {
    return <p data-testid="evaluation-review-loading">Loading review…</p>;
  }
  return (
    <div data-testid="evaluation-review-host" data-review-state={payload.review_state}>
      {payload.type_changed ? (
        <p className="evaluation-error" data-testid="evaluation-review-type-changed" role="alert">
          A node type changed since this review. Accepting is blocked; the picks are stale.
        </p>
      ) : null}
      <MappingReview
        payload={payload}
        picks={host.picks}
        onPicksChange={host.persist}
        accepting={host.accepting}
        acceptError={host.acceptError}
        onAccept={host.accept}
        onQuoteClick={() => undefined}
      />
    </div>
  );
}

export function ReviewSection() {
  const { state, actions, setupReady } = useEvaluation();
  const setupId = state.accepted?.setup_id ?? "";
  const [selected, setSelected] = useState("");
  const [reloadKey, setReloadKey] = useState(0);
  const waiting = useMemo(
    () =>
      state.tests
        .filter((row) => REVIEW_STATUSES.has(String(state.cellStatus[row.signal_id]?.rules ?? "")))
        .map((row) => ({
          signalId: row.signal_id,
          recordId: row.record_id,
          status: String(state.cellStatus[row.signal_id]?.rules),
        })),
    [state.tests, state.cellStatus],
  );
  useEffect(() => {
    if (selected && !waiting.some((row) => row.signalId === selected)) {
      setSelected("");
    }
  }, [selected, waiting]);

  if (!setupReady || !setupId || !waiting.length) {
    return null;
  }
  return (
    <section
      className="evaluation-area evaluation-area-review"
      data-testid="evaluation-review"
      aria-label="Review"
    >
      <header className="evaluation-section-header">
        <h3>Review</h3>
      </header>
      <ul className="evaluation-review-list" data-testid="evaluation-review-list">
        {waiting.map((row) => (
          <li key={row.signalId}>
            <button
              type="button"
              className="signal-open-button"
              data-testid={`evaluation-review-open-${row.signalId}`}
              data-status={row.status}
              aria-pressed={selected === row.signalId}
              onClick={() => setSelected(selected === row.signalId ? "" : row.signalId)}
            >
              {row.recordId} · {row.status === "stale" ? "stale picks" : "needs review"}
            </button>
          </li>
        ))}
      </ul>
      {selected ? (
        <ReviewHost
          key={`${selected}:${reloadKey}`}
          setupId={setupId}
          signalId={selected}
          onChanged={() => {
            setReloadKey((value) => value + 1);
            void actions.refreshCells().catch(() => undefined);
          }}
        />
      ) : null}
    </section>
  );
}
