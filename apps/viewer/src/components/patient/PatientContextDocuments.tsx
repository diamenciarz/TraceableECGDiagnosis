import { useMemo, useState } from "react";

import { rangesFromStoredSpans } from "../../utils/patientQuoteSpans";
import { ContextTextPreview } from "./ContextTextPreview";
import { PatientEvidenceCard } from "./PatientEvidenceCard";
import { OpenInInspectorLink } from "../inspector/OpenInInspectorLink";
import {
  PATIENT_EVIDENCE_EMPTY_LINE,
  type PatientEvidenceCardModel,
  type PatientEvidenceDocument,
} from "./patientEvidence";

type PatientContextDocumentsProps = {
  documents: readonly PatientEvidenceDocument[];
  extraHighlights?: ReadonlyArray<{ start: number; end: number }> | null;
};

export function PatientContextDocuments({ documents, extraHighlights = null }: PatientContextDocumentsProps) {
  const [selectedByDoc, setSelectedByDoc] = useState<Record<string, string>>({});

  return (
    <div className="wiki-patient-evidence" data-testid="patient-context-evidence">
      {documents.map((document) => (
        <PatientContextDocumentSection
          key={document.document_id}
          document={document}
          selectedId={selectedByDoc[document.document_id] ?? null}
          extraHighlights={extraHighlights}
          onSelect={(card) => {
            setSelectedByDoc((current) => ({ ...current, [document.document_id]: card.id }));
          }}
        />
      ))}
    </div>
  );
}

function PatientContextDocumentSection({
  document,
  selectedId,
  extraHighlights,
  onSelect,
}: {
  document: PatientEvidenceDocument;
  selectedId: string | null;
  extraHighlights?: ReadonlyArray<{ start: number; end: number }> | null;
  onSelect: (card: PatientEvidenceCardModel) => void;
}) {
  const selected = document.cards.find((card) => card.id === selectedId) ?? null;
  const highlights = useMemo(
    () => {
      const fromCard = rangesFromStoredSpans(selected?.spans ?? [], document.text?.length ?? 0);
      if (fromCard.length) {
        return fromCard;
      }
      return rangesFromStoredSpans(extraHighlights ?? [], document.text?.length ?? 0);
    },
    [document.text, extraHighlights, selected],
  );
  const failed = document.status === "failed";
  return (
    <section
      className="wiki-patient-evidence-doc"
      data-testid="patient-context-document"
      data-document-id={document.document_id}
      data-source={document.source || undefined}
      data-status={document.status}
    >
      <header className="wiki-patient-evidence-doc-header">
        <h3 className="wiki-patient-evidence-doc-title">{document.document_name}</h3>
        <OpenInInspectorLink runId={document.inspector_run_id ?? null} />
        <span
          className={["wiki-patient-evidence-status", failed ? "is-failed" : ""].filter(Boolean).join(" ")}
          data-testid="patient-context-document-status"
        >
          {document.status}
        </span>
      </header>
      {document.cards.length === 0 ? (
        <p className="wiki-patient-evidence-empty" data-testid="patient-context-document-empty">
          {PATIENT_EVIDENCE_EMPTY_LINE}
        </p>
      ) : (
        <div className="wiki-patient-evidence-cards">
          {document.cards.map((card) => (
            <PatientEvidenceCard
              key={card.id}
              card={card}
              selected={card.id === selectedId}
              onSelect={onSelect}
            />
          ))}
        </div>
      )}
      {document.text ? (
        <ContextTextPreview
          text={document.text}
          format="text"
          testId={`patient-context-document-preview-${document.document_id}`}
          highlights={highlights}
        />
      ) : null}
    </section>
  );
}
