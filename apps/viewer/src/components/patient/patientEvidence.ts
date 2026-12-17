export const PATIENT_EVIDENCE_USAGE_USED = "used";
export const PATIENT_EVIDENCE_USAGE_OVERRIDDEN = "not used / overridden";
export const PATIENT_EVIDENCE_EMPTY_LINE = "No assignments from this document.";

export type PatientEvidencePolarity = "asserted" | "explicitly_negative";
export type PatientEvidenceUsage = typeof PATIENT_EVIDENCE_USAGE_USED | typeof PATIENT_EVIDENCE_USAGE_OVERRIDDEN;
export type PatientEvidenceDocumentStatus = "read" | "failed";
export type PatientEvidenceCardKind = "value" | "note";

export type PatientEvidenceSpan = {
  doc_id: string;
  start: number;
  end: number;
};

export type PatientEvidenceCardModel = {
  id: string;
  kind: PatientEvidenceCardKind;
  subject_key?: string;
  node_name?: string;
  label?: string;
  value?: string | number | boolean | null;
  unit?: string;
  measured_date?: string;
  polarity?: PatientEvidencePolarity | string;
  quotes: string[];
  spans: PatientEvidenceSpan[];
  motivation?: string;
  why_relevant?: string;
  text?: string;
  usage?: PatientEvidenceUsage | string | null;
  document_status?: PatientEvidenceDocumentStatus | string;
};

export type PatientEvidenceDocument = {
  document_id: string;
  document_name: string;
  source?: "patient" | "signal" | string;
  status: PatientEvidenceDocumentStatus | string;
  text?: string;
  cards: PatientEvidenceCardModel[];
  inspector_run_id?: string | null;
};

export {
  formatPatientEvidenceDisplayValue as formatPatientEvidenceValue,
  formatPatientEvidencePolarity,
  shouldShowPatientEvidencePolarity,
} from "../../utils/displayFormat";

function asRecord(value: unknown): Record<string, unknown> | null {
  return value != null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function asString(value: unknown): string {
  return typeof value === "string" ? value : value == null ? "" : String(value);
}

function parseSpan(value: unknown): PatientEvidenceSpan | null {
  const row = asRecord(value);
  if (!row) {
    return null;
  }
  const start = row.start;
  const end = row.end;
  const docId = asString(row.doc_id).trim();
  if (!docId || typeof start !== "number" || typeof end !== "number" || end <= start) {
    return null;
  }
  return { doc_id: docId, start, end };
}

function parseCard(value: unknown): PatientEvidenceCardModel | null {
  const row = asRecord(value);
  if (!row) {
    return null;
  }
  const kind = asString(row.kind) === "note" ? "note" : "value";
  const quotes = Array.isArray(row.quotes)
    ? row.quotes.map((item) => asString(item).trim()).filter(Boolean)
    : [];
  const spans = Array.isArray(row.spans)
    ? row.spans.map(parseSpan).filter((item): item is PatientEvidenceSpan => item != null)
    : [];
  const card: PatientEvidenceCardModel = {
    id: asString(row.id).trim() || `${kind}:${asString(row.subject_key)}:${quotes[0] ?? ""}`,
    kind,
    quotes,
    spans,
  };
  if (row.subject_key != null) card.subject_key = asString(row.subject_key);
  if (row.node_name != null) card.node_name = asString(row.node_name);
  if (row.label != null) card.label = asString(row.label);
  if (row.value !== undefined) {
    card.value = row.value as string | number | boolean | null;
  }
  if (row.unit != null) card.unit = asString(row.unit);
  if (row.measured_date != null) card.measured_date = asString(row.measured_date);
  if (row.polarity != null) card.polarity = asString(row.polarity);
  if (row.motivation != null) card.motivation = asString(row.motivation);
  if (row.why_relevant != null) card.why_relevant = asString(row.why_relevant);
  if (row.text != null) card.text = asString(row.text);
  if (row.usage != null) card.usage = asString(row.usage);
  if (row.document_status != null) card.document_status = asString(row.document_status);
  return card;
}

export function patientEvidenceDocumentsFromUnknown(value: unknown): PatientEvidenceDocument[] {
  if (!Array.isArray(value)) {
    return [];
  }
  const documents: PatientEvidenceDocument[] = [];
  for (const item of value) {
    const row = asRecord(item);
    if (!row) {
      continue;
    }
    const documentId = asString(row.document_id).trim();
    if (!documentId) {
      continue;
    }
    documents.push({
      document_id: documentId,
      document_name: asString(row.document_name).trim() || documentId,
      source: asString(row.source).trim() || undefined,
      status: asString(row.status).trim() || "read",
      text: asString(row.text),
      inspector_run_id: asString(row.inspector_run_id).trim() || null,
      cards: Array.isArray(row.cards)
        ? row.cards.map(parseCard).filter((card): card is PatientEvidenceCardModel => card != null)
        : [],
    });
  }
  return documents;
}
