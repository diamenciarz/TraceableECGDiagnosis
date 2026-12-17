import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { WikiIndexPage } from "../src/components/wiki/WikiIndexPage";
import {
  categoryChildren,
  mergeWikiPanelIndexEntries,
  type WikiIndexEntry,
} from "../src/utils/wikiIndex";
import type { WikiPanelKind } from "../src/components/wiki/wikiTabs";

const SERVER_ENTRIES: WikiIndexEntry[] = [
  {
    type: "feature",
    id: "qrs_duration_lead_V1",
    title: "QRS duration V1",
    aliases: [],
    status: "ready",
  },
  {
    type: "patient_context",
    id: "labs",
    title: "Labs",
    aliases: [],
    status: "ready",
  },
  {
    type: "signal_context",
    id: "context",
    title: "Signal context note",
    aliases: [],
    status: "ready",
  },
  {
    type: "patient",
    id: "age",
    title: "age",
    aliases: [],
    status: "pending",
    stage: "mapping",
  },
];

const OFFERED = new Set<WikiPanelKind>(["report", "signal"]);

const DIAGNOSIS_FEATURE_FIXTURE: WikiIndexEntry[] = [
  { type: "diagnosis", id: "stemi", title: "STEMI", aliases: [], status: "ready" },
  { type: "diagnosis", id: "lbbb", title: "LBBB", aliases: [], status: "ready" },
  { type: "feature", id: "f1", title: "Feature one", aliases: [], status: "ready" },
  { type: "feature", id: "f2", title: "Feature two", aliases: [], status: "ready" },
  { type: "feature", id: "f3", title: "Feature three", aliases: [], status: "ready" },
];

describe("WikiIndexPage", () => {
  afterEach(() => {
    cleanup();
  });

  it("groups categories in interface order with fold tree counts", () => {
    const entries = mergeWikiPanelIndexEntries(SERVER_ENTRIES, OFFERED);
    render(<WikiIndexPage entries={entries} onOpenTarget={vi.fn()} />);
    const panelRow = screen.getByTestId("wiki-index-row-panels");
    const patientRow = screen.getByTestId("wiki-index-row-patient-context");
    const signalRow = screen.getByTestId("wiki-index-row-signal-context");
    expect(panelRow.compareDocumentPosition(patientRow)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    expect(patientRow.compareDocumentPosition(signalRow)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    expect(screen.getByTestId("wiki-index-count-panels")).toHaveTextContent("2");
  });

  it("renders diagnosis and feature top nodes with entry children", () => {
    render(<WikiIndexPage entries={DIAGNOSIS_FEATURE_FIXTURE} onOpenTarget={vi.fn()} />);
    expect(screen.getByTestId("wiki-index-count-diagnosis")).toHaveTextContent("2");
    expect(screen.getByTestId("wiki-index-count-feature")).toHaveTextContent("3");
    fireEvent.click(screen.getByTestId("wiki-index-fold-all"));
    expect(screen.queryByTestId("wiki-index-entry-feature-f1")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("wiki-index-fold-feature"));
    expect(screen.getByTestId("wiki-index-entry-feature-f1")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-index-entry-feature-f2")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-index-entry-feature-f3")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-index-entry-diagnosis-stemi")).not.toBeInTheDocument();
  });

  it("filters to one category when its row is selected", () => {
    render(<WikiIndexPage entries={DIAGNOSIS_FEATURE_FIXTURE} onOpenTarget={vi.fn()} />);
    fireEvent.click(screen.getByTestId("wiki-index-row-diagnosis"));
    expect(screen.queryByTestId("wiki-index-node-feature")).not.toBeInTheDocument();
    expect(screen.getByTestId("wiki-index-count-diagnosis")).toHaveTextContent("2");
    expect(screen.getByTestId("wiki-index-status")).toHaveTextContent("2 matches");
    expect(screen.getByTestId("wiki-index-entry-diagnosis-stemi")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-index-entry-diagnosis-lbbb")).toBeInTheDocument();
  });

  it("narrows categories and entries when typing in the filter box", () => {
    render(<WikiIndexPage entries={DIAGNOSIS_FEATURE_FIXTURE} onOpenTarget={vi.fn()} />);
    fireEvent.change(screen.getByTestId("wiki-index-filter"), { target: { value: "feature two" } });
    expect(screen.queryByTestId("wiki-index-node-diagnosis")).not.toBeInTheDocument();
    expect(screen.getByTestId("wiki-index-count-feature")).toHaveTextContent("1");
    expect(screen.getByTestId("wiki-index-entry-feature-f2")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-index-entry-feature-f1")).not.toBeInTheDocument();
  });

  it("does not render edit or upload actions in the fold tree", () => {
    render(<WikiIndexPage entries={DIAGNOSIS_FEATURE_FIXTURE} onOpenTarget={vi.fn()} />);
    const tree = screen.getByTestId("wiki-index-fold-tree");
    expect(within(tree).queryByLabelText(/Rename/i)).not.toBeInTheDocument();
    expect(within(tree).queryByLabelText(/Delete/i)).not.toBeInTheDocument();
    expect(within(tree).queryByLabelText(/Upload/i)).not.toBeInTheDocument();
  });

  it("shift-click on a category fold collapses every category", () => {
    render(<WikiIndexPage entries={DIAGNOSIS_FEATURE_FIXTURE} onOpenTarget={vi.fn()} />);
    fireEvent.click(screen.getByTestId("wiki-index-unfold-all"));
    fireEvent.click(screen.getByTestId("wiki-index-fold-diagnosis"), { shiftKey: true });
    expect(screen.queryByTestId("wiki-index-entry-diagnosis-stemi")).not.toBeInTheDocument();
    expect(screen.queryByTestId("wiki-index-entry-feature-f1")).not.toBeInTheDocument();
  });

  it("disables pending entries and opens ready rows", () => {
    const onOpenTarget = vi.fn();
    render(
      <WikiIndexPage
        entries={SERVER_ENTRIES}
        stages={{ mapping: { state: "queued" } }}
        onOpenTarget={onOpenTarget}
      />,
    );
    expect(screen.getByTestId("wiki-index-entry-patient-age")).toBeDisabled();
    fireEvent.click(screen.getByTestId("wiki-index-entry-feature-qrs_duration_lead_V1"));
    expect(onOpenTarget).toHaveBeenCalledWith({
      type: "feature",
      id: "qrs_duration_lead_V1",
      label: "QRS duration V1",
    });
  });

  it("folds and unfolds categories while keeping header counts", () => {
    const entries = mergeWikiPanelIndexEntries(SERVER_ENTRIES, OFFERED);
    render(<WikiIndexPage entries={entries} onOpenTarget={vi.fn()} />);
    const fold = screen.getByTestId("wiki-index-fold-panels");
    expect(screen.getByTestId("wiki-index-entry-report-report")).toBeInTheDocument();
    fireEvent.click(fold);
    expect(screen.queryByTestId("wiki-index-entry-report-report")).not.toBeInTheDocument();
    expect(screen.getByTestId("wiki-index-count-panels")).toHaveTextContent("2");
    fireEvent.click(fold);
    expect(screen.getByTestId("wiki-index-entry-report-report")).toBeInTheDocument();
  });
});

describe("categoryChildren", () => {
  it("returns sorted entries for one category after the filter box", () => {
    const categories = [
      { type: "diagnosis", label: "Diagnosis", count: 2 },
      { type: "feature", label: "Feature", count: 3 },
    ];
    const feature = categoryChildren(categories[1], DIAGNOSIS_FEATURE_FIXTURE, "");
    expect(feature.map((entry) => entry.id)).toEqual(["f1", "f3", "f2"]);
    const narrowed = categoryChildren(categories[1], DIAGNOSIS_FEATURE_FIXTURE, "three");
    expect(narrowed.map((entry) => entry.id)).toEqual(["f3"]);
  });
});
