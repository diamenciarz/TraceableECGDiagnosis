import { useMemo, useState } from "react";

import { rangesFromStoredSpans } from "../../utils/patientQuoteSpans";
import { ContextTextPreview } from "../patient/ContextTextPreview";
import { PatientEvidenceCard } from "../patient/PatientEvidenceCard";
import type { PatientEvidenceSpan } from "../patient/patientEvidence";
import {
  MAPPING_CONFLICT_PICK_HINT,
  MAPPING_NEEDS_RERUN,
  MAPPING_UNKNOWN_LABEL,
  conflictPickResolved,
  isMappingConflictNode,
  isNumericInput,
  nodeSelectionComplete,
  parseNumericInput,
  pickForNode,
  unresolvedConflictNodes,
  type MappingReviewNode,
  type MappingReviewPayload,
  type MappingReviewPick,
} from "./mappingReviewModel";

export type MappingReviewProps = {
  payload: MappingReviewPayload;
  picks: MappingReviewPick[];
  onPicksChange: (picks: MappingReviewPick[]) => void;
  onAccept: () => void;
  onQuoteClick?: (span: PatientEvidenceSpan, quote: string) => void;
  accepting?: boolean;
  acceptError?: string;
};

export function MappingReview({
  payload,
  picks,
  onPicksChange,
  onAccept,
  onQuoteClick,
  accepting = false,
  acceptError = "",
}: MappingReviewProps) {
  const [preview, setPreview] = useState<{ docId: string; spans: PatientEvidenceSpan[] } | null>(null);
  const documents = payload.documents ?? [];
  const nodes = [...payload.escalated, ...payload.decided, ...payload.resolved];
  const unresolvedConflicts = unresolvedConflictNodes(nodes, picks);
  const canAccept = nodeSelectionComplete(nodes, picks) && !payload.needs_rerun;
  const previewDoc = documents.find((item) => item.document_id === preview?.docId);
  const previewHighlights = useMemo(
    () => rangesFromStoredSpans(preview?.spans ?? [], previewDoc?.text?.length ?? 0),
    [preview, previewDoc?.text],
  );

  if (payload.needs_rerun) {
    return (
      <div className="mapping-review" data-testid="mapping-review">
        <p className="mapping-review-missing" data-testid="mapping-review-missing">
          {payload.message || MAPPING_NEEDS_RERUN}
        </p>
      </div>
    );
  }

  function openQuote(span: PatientEvidenceSpan | undefined, quote: string, fallbackSpans: PatientEvidenceSpan[]) {
    const chosen = span ?? fallbackSpans[0];
    if (!chosen) {
      return;
    }
    setPreview({ docId: chosen.doc_id, spans: [chosen] });
    onQuoteClick?.(chosen, quote);
  }

  function setNodePick(node: MappingReviewNode, next: Partial<MappingReviewPick>) {
    const existing = pickForNode(picks, node.node_name);
    const row: MappingReviewPick = {
      kind: "node",
      node_name: node.node_name,
      candidate_set_hash: node.candidate_set_hash,
      unknown: false,
      ...existing,
      ...next,
      stale: false,
    };
    onPicksChange(replacePick(picks, row));
  }

  return (
    <div className="mapping-review" data-testid="mapping-review">
      {payload.escalated.length ? (
        <section className="mapping-review-section" data-testid="mapping-review-escalated">
          <h2>Escalations</h2>
          {payload.escalated.map((node) => (
            <NodeRow
              key={node.node_name}
              node={node}
              pick={pickForNode(picks, node.node_name)}
              stalePick={stalePickFor(payload.picks, node.node_name)}
              onPick={(next) => setNodePick(node, next)}
              onQuoteClick={openQuote}
            />
          ))}
        </section>
      ) : null}
      {payload.decided.length || payload.resolved.length ? (
        <section className="mapping-review-section" data-testid="mapping-review-decided">
          <h2>Decided and resolved</h2>
          {[...payload.decided, ...payload.resolved].map((node) => (
            <NodeRow
              key={node.node_name}
              node={node}
              pick={pickForNode(picks, node.node_name)}
              stalePick={stalePickFor(payload.picks, node.node_name)}
              onPick={(next) => setNodePick(node, next)}
              onQuoteClick={openQuote}
            />
          ))}
        </section>
      ) : null}
      {!nodes.length ? (
        <p className="mapping-review-empty" data-testid="mapping-review-empty">Nothing to review.</p>
      ) : null}
      {previewDoc?.text ? (
        <ContextTextPreview
          text={previewDoc.text}
          format="text"
          testId="mapping-review-preview"
          highlights={previewHighlights}
        />
      ) : null}
      <div className="mapping-review-actions">
        {unresolvedConflicts.length ? (
          <p
            className="mapping-review-conflicts-hint"
            data-testid="mapping-review-conflicts-hint"
          >
            {MAPPING_CONFLICT_PICK_HINT}
          </p>
        ) : null}
        {acceptError ? (
          <p className="mapping-review-accept-error" data-testid="mapping-review-accept-error">
            {acceptError}
          </p>
        ) : null}
        <button
          type="button"
          className="mapping-review-accept"
          data-testid="mapping-review-accept"
          disabled={!canAccept || accepting}
          onClick={onAccept}
        >
          Accept
        </button>
      </div>
    </div>
  );
}

function NodeRow({
  node,
  pick,
  stalePick,
  onPick,
  onQuoteClick,
}: {
  node: MappingReviewNode;
  pick?: MappingReviewPick;
  stalePick?: MappingReviewPick;
  onPick: (next: Partial<MappingReviewPick>) => void;
  onQuoteClick: (span: PatientEvidenceSpan | undefined, quote: string, fallback: PatientEvidenceSpan[]) => void;
}) {
  const unknown = pick?.unknown === true;
  const conflict = isMappingConflictNode(node);
  const needsPick = conflict && !conflictPickResolved(pick);
  const card = node.card;
  return (
    <article
      className={needsPick ? "mapping-review-node is-conflict-unresolved" : "mapping-review-node"}
      data-testid="mapping-review-node"
      data-node={node.node_name}
    >
      <header className="mapping-review-node-header">
        <h3>{node.label || node.node_name}</h3>
        {node.reason ? <p className="mapping-review-reason">{node.reason}</p> : null}
        {needsPick ? (
          <p
            className="mapping-review-conflict-row-hint"
            data-testid={`mapping-review-conflict-hint-${node.node_name}`}
          >
            {MAPPING_CONFLICT_PICK_HINT}
          </p>
        ) : null}
        {stalePick ? (
          <p className="mapping-review-stale" data-testid="mapping-review-stale">
            Previous pick: {stalePick.unknown ? MAPPING_UNKNOWN_LABEL : String(stalePick.value)}
          </p>
        ) : null}
      </header>
      <TypedNodeInput node={node} pick={pick} onPick={onPick} conflict={conflict} />
      {!conflict ? (
        <button
          type="button"
          className={unknown ? "mapping-review-choice is-selected" : "mapping-review-choice"}
          data-testid={`mapping-review-unknown-${node.node_name}`}
          aria-pressed={unknown}
          onClick={() => onPick({ unknown: true, value: null, candidate_id: undefined })}
        >
          {MAPPING_UNKNOWN_LABEL}
        </button>
      ) : null}
      {node.candidates.map((candidate) => (
        candidate.card ? (
          <PatientEvidenceCard
            key={candidate.candidate_id}
            card={candidate.card}
            selected={pick?.candidate_id === candidate.candidate_id}
            onSelect={() => onPick({
              unknown: false,
              value: candidate.value ?? null,
              candidate_id: candidate.candidate_id,
            })}
            onQuoteClick={(quote, _index, span) => onQuoteClick(span, quote, candidate.spans)}
          />
        ) : null
      ))}
      {card && !node.candidates.some((item) => item.card) ? (
        <PatientEvidenceCard
          card={card}
          onQuoteClick={(quote, _index, span) => onQuoteClick(span, quote, card.spans)}
        />
      ) : null}
      {conflict ? (
        <label className="mapping-review-comment">
          <span>Comment</span>
          <textarea
            data-testid={`mapping-review-comment-${node.node_name}`}
            value={pick?.comment ?? ""}
            onChange={(event) => onPick({ comment: event.target.value })}
          />
        </label>
      ) : null}
    </article>
  );
}

function TypedNodeInput({
  node,
  pick,
  onPick,
  conflict,
}: {
  node: MappingReviewNode;
  pick?: MappingReviewPick;
  onPick: (next: Partial<MappingReviewPick>) => void;
  conflict: boolean;
}) {
  if (node.datatype === "bool") {
    return (
      <div className="mapping-review-choices" data-testid="mapping-review-bool">
        {[true, false].map((value) => {
          const selected = pick?.unknown !== true && pick?.value === value;
          return (
            <button
              key={String(value)}
              type="button"
              className={selected ? "mapping-review-choice is-selected" : "mapping-review-choice"}
              data-testid={`mapping-review-bool-${value}`}
              aria-pressed={selected}
              onClick={() => onPick({ unknown: false, value })}
            >
              {value ? "True" : "False"}
            </button>
          );
        })}
      </div>
    );
  }
  if (node.datatype === "enum") {
    const allowed = node.allowed_values ?? [];
    return (
      <div className="mapping-review-choices" data-testid="mapping-review-enum">
        {allowed.map((value) => {
          const selected = pick?.unknown !== true && pick?.value === value;
          return (
            <button
              key={value}
              type="button"
              className={selected ? "mapping-review-choice is-selected" : "mapping-review-choice"}
              data-testid={`mapping-review-enum-${value}`}
              aria-pressed={selected}
              onClick={() => onPick({ unknown: false, value })}
            >
              {value}
            </button>
          );
        })}
      </div>
    );
  }
  const current = pick?.unknown || pick?.value == null ? "" : String(pick.value);
  return (
    <label className="mapping-review-number">
      <span>Number</span>
      <input
        type="number"
        inputMode="decimal"
        data-testid="mapping-review-number"
        value={current}
        onChange={(event) => {
          const raw = event.target.value;
          if (!raw.trim()) {
            if (conflict) {
              return;
            }
            onPick({ unknown: true, value: null });
            return;
          }
          if (!isNumericInput(raw)) {
            return;
          }
          const parsed = parseNumericInput(raw);
          if (parsed == null) {
            return;
          }
          onPick({ unknown: false, value: parsed });
        }}
      />
    </label>
  );
}

function replacePick(picks: MappingReviewPick[], next: MappingReviewPick): MappingReviewPick[] {
  const rest = picks.filter((row) => row.node_name !== next.node_name);
  return [...rest, next];
}

function stalePickFor(picks: MappingReviewPick[], nodeName: string): MappingReviewPick | undefined {
  const row = pickForNode(picks, nodeName);
  return row?.stale ? row : undefined;
}
