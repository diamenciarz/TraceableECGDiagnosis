import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { ContextTextPreview } from "../src/components/patient/ContextTextPreview";
import { PatientContextDocuments } from "../src/components/patient/PatientContextDocuments";
import { PatientEvidenceCard } from "../src/components/patient/PatientEvidenceCard";
import {
  PATIENT_EVIDENCE_EMPTY_LINE,
  type PatientEvidenceDocument,
} from "../src/components/patient/patientEvidence";
import { rangesFromStoredSpans } from "../src/utils/patientQuoteSpans";
import { WikiPage } from "../src/components/wiki/WikiPage";

const REPEAT = "token";

function duplicateDocument(): { text: string; first: { start: number; end: number }; second: { start: number; end: number } } {
  const text = `${REPEAT} then later ${REPEAT} again.`;
  const firstStart = text.indexOf(REPEAT);
  const secondStart = text.lastIndexOf(REPEAT);
  return {
    text,
    first: { start: firstStart, end: firstStart + REPEAT.length },
    second: { start: secondStart, end: secondStart + REPEAT.length },
  };
}

afterEach(() => {
  cleanup();
});

describe("PatientEvidenceCard notes", () => {
  it("shows a context note and its quotes", () => {
    render(
      <PatientEvidenceCard
        card={{
          id: "note:clinic:note_u",
          kind: "note",
          text: "STA415_UNSUPPORTED_NOTE",
          why_relevant: "family history",
          quotes: ["STA415_NOTE_QUOTE"],
          spans: [{ doc_id: "clinic", start: 0, end: 18 }],
        }}
      />,
    );
    expect(screen.getByText("Context note")).toBeTruthy();
    expect(screen.getByTestId("patient-evidence-value")).toHaveTextContent("STA415_UNSUPPORTED_NOTE");
    expect(screen.getByTestId("patient-evidence-quote-0")).toHaveTextContent("STA415_NOTE_QUOTE");
  });
});

describe("rangesFromStoredSpans", () => {
  it("uses stored offsets and ignores a quote that appears twice", () => {
    const { text, first, second } = duplicateDocument();
    const ranges = rangesFromStoredSpans([{ start: second.start, end: second.end }], text.length);
    expect(ranges).toEqual([second]);
    expect(text.slice(ranges[0].start, ranges[0].end)).toBe(REPEAT);
    expect(ranges[0].start).not.toBe(first.start);
  });
});

describe("ContextTextPreview stored offsets", () => {
  it("highlights the stored occurrence without re-searching the quote", () => {
    const { text, first, second } = duplicateDocument();
    render(
      <ContextTextPreview
        text={text}
        format="text"
        testId="preview"
        highlights={[second]}
        highlight={{ quote: REPEAT, span: first }}
      />,
    );
    const marks = screen.getAllByTestId("patient-quote-mark");
    expect(marks).toHaveLength(1);
    expect(marks[0]).toHaveTextContent(REPEAT);
    expect(marks[0].textContent).toBe(text.slice(second.start, second.end));
    const pre = screen.getByTestId("preview").querySelector("pre");
    expect(pre?.textContent).toBe(text);
    const before = text.slice(0, second.start);
    expect(pre?.textContent?.startsWith(before)).toBe(true);
    expect(before.includes(REPEAT)).toBe(true);
  });

  it("highlights several stored spans", () => {
    const text = "Alpha line. Beta line.";
    render(
      <ContextTextPreview
        text={text}
        format="text"
        testId="preview"
        highlights={[
          { start: 0, end: 5 },
          { start: 12, end: 16 },
        ]}
      />,
    );
    const marks = screen.getAllByTestId("patient-quote-mark");
    expect(marks.map((mark) => mark.textContent)).toEqual(["Alpha", "Beta"]);
  });
});

describe("PatientContextDocuments", () => {
  const quoteA = "Age is 64 years.";
  const quoteB = "No diabetes.";
  const documents: PatientEvidenceDocument[] = [
    {
      document_id: "admission.txt",
      document_name: "admission.txt",
      source: "patient",
      status: "read",
      text: quoteA,
      cards: [
        {
          id: "value:admission.txt:age:0",
          kind: "value",
          subject_key: "age",
          label: "age",
          value: 64,
          unit: "years",
          polarity: "asserted",
          measured_date: "2020-01-02",
          quotes: [quoteA],
          spans: [{ doc_id: "admission.txt", start: 0, end: quoteA.length }],
          usage: "used",
        },
      ],
    },
    {
      document_id: "context",
      document_name: "context",
      source: "signal",
      status: "read",
      text: quoteB,
      cards: [
        {
          id: "value:context:has_diabetes:0",
          kind: "value",
          subject_key: "has_diabetes",
          label: "Diabetes",
          value: false,
          polarity: "explicitly_negative",
          quotes: [quoteB],
          spans: [{ doc_id: "context", start: 0, end: quoteB.length }],
          usage: "not used / overridden",
        },
      ],
    },
    {
      document_id: "empty.txt",
      document_name: "empty.txt",
      source: "patient",
      status: "read",
      text: "No mapped facts.",
      cards: [],
    },
    {
      document_id: "failed.txt",
      document_name: "failed.txt",
      source: "patient",
      status: "failed",
      text: "Potassium 3.1.",
      cards: [
        {
          id: "value:failed.txt:potassium:0",
          kind: "value",
          subject_key: "potassium",
          label: "potassium",
          value: 3.1,
          unit: "mmol/L",
          polarity: "asserted",
          quotes: ["Potassium 3.1."],
          spans: [{ doc_id: "failed.txt", start: 0, end: "Potassium 3.1.".length }],
          document_status: "failed",
        },
      ],
    },
  ];

  it("groups patient documents first and shows empty and failed states", () => {
    render(<PatientContextDocuments documents={documents} />);
    const sections = screen.getAllByTestId("patient-context-document");
    expect(sections.map((section) => section.getAttribute("data-document-id"))).toEqual([
      "admission.txt",
      "context",
      "empty.txt",
      "failed.txt",
    ]);
    expect(within(sections[2]).getByTestId("patient-context-document-empty")).toHaveTextContent(
      PATIENT_EVIDENCE_EMPTY_LINE,
    );
    expect(within(sections[3]).getByTestId("patient-context-document-status")).toHaveTextContent("failed");
    expect(within(sections[3]).getByTestId("patient-evidence-card-status")).toHaveTextContent("failed");
    expect(screen.getAllByTestId("patient-evidence-usage").map((item) => item.textContent)).toEqual([
      "used",
      "not used / overridden",
    ]);
  });

  it("highlights stored spans when a card is clicked", () => {
    const { text, second } = duplicateDocument();
    render(
      <PatientContextDocuments
        documents={[
          {
            document_id: "dup.txt",
            document_name: "dup.txt",
            status: "read",
            text,
            cards: [
              {
                id: "value:dup.txt:marker:0",
                kind: "value",
                label: "marker",
                value: true,
                polarity: "asserted",
                quotes: [REPEAT],
                spans: [{ doc_id: "dup.txt", start: second.start, end: second.end }],
              },
            ],
          },
        ]}
      />,
    );
    fireEvent.click(screen.getByTestId("patient-evidence-card-select"));
    const mark = screen.getByTestId("patient-quote-mark");
    expect(mark).toHaveTextContent(REPEAT);
    const preview = screen.getByTestId("patient-context-document-preview-dup.txt");
    expect(preview.textContent).toBe(text);
    expect(mark.textContent).toBe(text.slice(second.start, second.end));
  });
});

describe("WikiPage patient evidence block", () => {
  it("renders the shared evidence list from a wiki block", () => {
    render(
      <WikiPage
        pageType="patient_context"
        nodeId="index"
        page={{
          type: "patient_context",
          id: "index",
          title: "Patient context",
          blocks: [
            {
              id: "patient-evidence",
              kind: "patient_evidence",
              documents: [
                {
                  document_id: "note.txt",
                  document_name: "note.txt",
                  status: "read",
                  text: "Age 40 years.",
                  cards: [
                    {
                      id: "value:note.txt:age:0",
                      kind: "value",
                      label: "age",
                      value: 40,
                      unit: "years",
                      polarity: "asserted",
                      quotes: ["Age 40 years."],
                      spans: [{ doc_id: "note.txt", start: 0, end: 13 }],
                    },
                  ],
                },
              ],
            },
          ],
        }}
      />,
    );
    expect(screen.getByTestId("wiki-block-patient_evidence")).toBeInTheDocument();
    expect(screen.getByTestId("patient-context-evidence")).toBeInTheDocument();
    expect(screen.getByTestId("patient-evidence-value")).toHaveTextContent("40 years");
  });
});
