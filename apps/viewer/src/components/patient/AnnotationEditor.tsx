import { useEffect, useMemo, useState } from "react";

import { saveSignalAnnotations } from "../../services/api";
import type {
  AnnotationDiagnosis,
  AnnotationEvent,
  AnnotationRange,
  AnnotationsPayload,
  AnnotationsResponse,
} from "../../types";
import { formatApiError, httpStatus } from "../../utils/apiError";
import { AGENT_READS_NOTE, validateAnnotationDraft } from "../../utils/annotations";

type AnnotationEditorProps = {
  patientId: string;
  signalId: string;
  value: AnnotationsResponse;
  canEdit: boolean;
  onSaved: (next: AnnotationsResponse) => void;
  onReload: () => Promise<AnnotationsResponse>;
};

function clonePayload(value: AnnotationsPayload): AnnotationsPayload {
  return {
    schema: 1,
    diagnoses: value.diagnoses.map((item) => ({ ...item })),
    events: value.events.map((item) => ({ ...item })),
    ranges: value.ranges.map((item) => ({
      ...item,
      leads: item.leads ? [...item.leads] : undefined,
    })),
    updated_at: value.updated_at,
  };
}

export function AnnotationEditor({
  patientId,
  signalId,
  value,
  canEdit,
  onSaved,
  onReload,
}: AnnotationEditorProps) {
  const [draft, setDraft] = useState<AnnotationsPayload>(() => clonePayload(value));
  const [baseHash, setBaseHash] = useState(value.base_hash);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setDraft(clonePayload(value));
    setBaseHash(value.base_hash);
    setError("");
  }, [value]);

  const validation = useMemo(
    () => validateAnnotationDraft(draft, value.n_samples, value.channels),
    [draft, value.channels, value.n_samples],
  );

  async function save() {
    if (!canEdit || busy) {
      return;
    }
    if (validation) {
      setError(validation);
      return;
    }
    setBusy(true);
    setError("");
    try {
      const saved = await saveSignalAnnotations(patientId, signalId, {
        base_hash: baseHash,
        diagnoses: draft.diagnoses,
        events: draft.events,
        ranges: draft.ranges,
      });
      setDraft(clonePayload(saved));
      setBaseHash(saved.base_hash);
      onSaved(saved);
    } catch (saveError: unknown) {
      if (httpStatus(saveError) === 409) {
        try {
          const latest = await onReload();
          setDraft(clonePayload(latest));
          setBaseHash(latest.base_hash);
        } catch {
          // Keep the 409 message even if reload fails.
        }
      }
      setError(formatApiError(saveError));
    } finally {
      setBusy(false);
    }
  }

  function setDiagnoses(diagnoses: AnnotationDiagnosis[]) {
    setDraft((current) => ({ ...current, diagnoses }));
  }

  function setEvents(events: AnnotationEvent[]) {
    setDraft((current) => ({ ...current, events }));
  }

  function setRanges(ranges: AnnotationRange[]) {
    setDraft((current) => ({ ...current, ranges }));
  }

  return (
    <div className="annotation-editor" data-testid="annotation-editor">
      <p className="patient-context-note" data-testid="annotation-editor-note">{AGENT_READS_NOTE}</p>
      <section className="annotation-editor-section" data-testid="annotation-editor-labels">
        <h4>Labels</h4>
        {draft.diagnoses.map((item, index) => (
          <div key={`dx-${index}`} className="annotation-editor-row">
            <input
              data-testid={`annotation-label-${index}`}
              value={item.label}
              disabled={!canEdit || busy}
              onChange={(event) => {
                const next = [...draft.diagnoses];
                next[index] = { label: event.target.value };
                setDiagnoses(next);
              }}
            />
            {canEdit ? (
              <button
                type="button"
                data-testid={`annotation-label-remove-${index}`}
                onClick={() => setDiagnoses(draft.diagnoses.filter((_, i) => i !== index))}
              >
                Remove
              </button>
            ) : null}
          </div>
        ))}
        {canEdit ? (
          <button
            type="button"
            data-testid="annotation-label-add"
            onClick={() => setDiagnoses([...draft.diagnoses, { label: "" }])}
          >
            Add label
          </button>
        ) : null}
      </section>
      <section className="annotation-editor-section" data-testid="annotation-editor-events">
        <h4>Events</h4>
        {draft.events.map((item, index) => (
          <div key={`ev-${index}`} className="annotation-editor-row">
            <input
              data-testid={`annotation-event-label-${index}`}
              value={item.label}
              disabled={!canEdit || busy}
              onChange={(event) => {
                const next = [...draft.events];
                next[index] = { ...item, label: event.target.value };
                setEvents(next);
              }}
            />
            <input
              type="number"
              min={0}
              max={Math.max(0, value.n_samples - 1)}
              data-testid={`annotation-event-sample-${index}`}
              value={Number.isFinite(item.sample) ? item.sample : ""}
              disabled={!canEdit || busy}
              onChange={(event) => {
                const next = [...draft.events];
                next[index] = { ...item, sample: Number(event.target.value) };
                setEvents(next);
              }}
            />
            {canEdit ? (
              <button
                type="button"
                data-testid={`annotation-event-remove-${index}`}
                onClick={() => setEvents(draft.events.filter((_, i) => i !== index))}
              >
                Remove
              </button>
            ) : null}
          </div>
        ))}
        {canEdit ? (
          <button
            type="button"
            data-testid="annotation-event-add"
            onClick={() => setEvents([...draft.events, { label: "", sample: 0 }])}
          >
            Add event
          </button>
        ) : null}
      </section>
      <section className="annotation-editor-section" data-testid="annotation-editor-ranges">
        <h4>Ranges</h4>
        {draft.ranges.map((item, index) => (
          <div key={`rg-${index}`} className="annotation-editor-row is-range">
            <input
              data-testid={`annotation-range-label-${index}`}
              value={item.label}
              disabled={!canEdit || busy}
              onChange={(event) => {
                const next = [...draft.ranges];
                next[index] = { ...item, label: event.target.value };
                setRanges(next);
              }}
            />
            <input
              type="number"
              min={0}
              max={Math.max(0, value.n_samples - 1)}
              data-testid={`annotation-range-start-${index}`}
              value={Number.isFinite(item.start_sample) ? item.start_sample : ""}
              disabled={!canEdit || busy}
              onChange={(event) => {
                const next = [...draft.ranges];
                next[index] = { ...item, start_sample: Number(event.target.value) };
                setRanges(next);
              }}
            />
            <input
              type="number"
              min={0}
              max={Math.max(0, value.n_samples - 1)}
              data-testid={`annotation-range-end-${index}`}
              value={Number.isFinite(item.end_sample) ? item.end_sample : ""}
              disabled={!canEdit || busy}
              onChange={(event) => {
                const next = [...draft.ranges];
                next[index] = { ...item, end_sample: Number(event.target.value) };
                setRanges(next);
              }}
            />
            <input
              data-testid={`annotation-range-leads-${index}`}
              placeholder="all leads"
              value={(item.leads ?? []).join(", ")}
              disabled={!canEdit || busy}
              onChange={(event) => {
                const raw = event.target.value;
                const leads = raw.trim()
                  ? raw.split(",").map((name) => name.trim()).filter(Boolean)
                  : undefined;
                const next = [...draft.ranges];
                next[index] = { ...item, leads };
                setRanges(next);
              }}
            />
            {canEdit ? (
              <button
                type="button"
                data-testid={`annotation-range-remove-${index}`}
                onClick={() => setRanges(draft.ranges.filter((_, i) => i !== index))}
              >
                Remove
              </button>
            ) : null}
          </div>
        ))}
        {canEdit ? (
          <button
            type="button"
            data-testid="annotation-range-add"
            onClick={() => setRanges([...draft.ranges, { label: "", start_sample: 0, end_sample: 1 }])}
          >
            Add range
          </button>
        ) : null}
      </section>
      {validation ? (
        <p className="patient-context-error" data-testid="annotation-editor-invalid">{validation}</p>
      ) : null}
      {error ? (
        <p className="patient-context-error" role="alert" data-testid="annotation-editor-error">{error}</p>
      ) : null}
      {canEdit ? (
        <button
          type="button"
          className="annotation-editor-save"
          data-testid="annotation-editor-save"
          disabled={busy || Boolean(validation)}
          onClick={() => {
            void save();
          }}
        >
          Save
        </button>
      ) : null}
    </div>
  );
}
