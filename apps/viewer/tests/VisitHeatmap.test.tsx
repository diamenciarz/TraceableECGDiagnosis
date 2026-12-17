import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { SourceCoveragePanel } from "../src/components/kb/VisitHeatmap";
import { SectionLinkContext } from "../src/context/SectionLinkContext";
import type { BuilderWorker } from "../src/services/api";

const files = [
  {
    file_name: "Book",
    version: "V1",
    sections: [
      {
        index: 0,
        title: "Intro",
        source_id: "Book/V1/0",
        write_count: 1,
        writes: [{
          event_id: "e1",
          op: "created",
          node_name: "rca_occlusion",
          formula: "inferior_st",
          text: "",
          thoughts: "V1 claim",
          description: "RCA occlusion",
        }],
      },
      {
        index: 1,
        title: "Next",
        source_id: "Book/V1/1",
        write_count: 0,
        writes: [],
      },
    ],
  },
  {
    file_name: "Book",
    version: "V2",
    sections: [
      {
        index: 0,
        title: "Intro revised",
        source_id: "Book/V2/0",
        write_count: 1,
        writes: [{
          event_id: "e2",
          op: "created",
          node_name: "rca_occlusion",
          formula: "",
          text: "revised RCA wording",
          thoughts: "V2 claim",
          description: "RCA occlusion revised",
        }],
      },
    ],
  },
];

describe("SourceCoveragePanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("nests writes as source / version / section folders", () => {
    render(<SourceCoveragePanel files={files} />);

    const heatmap = screen.getByTestId("builder-visit-heatmap-source-Book");
    expect(heatmap).toHaveTextContent("Book");
    expect(heatmap).toHaveTextContent("V1");
    expect(heatmap).toHaveTextContent("V2");

    expect(screen.getByTestId("builder-visit-heatmap")).toHaveTextContent("Write heatmap");
    expect(screen.getByTestId("builder-section-thoughts")).toHaveTextContent("Section writes");
    expect(screen.getByTestId("builder-coverage-source-Book")).toBeInTheDocument();
    expect(screen.getByTestId("builder-coverage-version-Book/V1")).toBeInTheDocument();
    expect(screen.getByTestId("builder-coverage-version-Book/V2")).toBeInTheDocument();
    expect(screen.queryByTestId("builder-section-thought-Book/V1/1")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("builder-section-thought-Book/V1/0"));
    expect(screen.getByTestId("builder-section-path-Book/V1/0")).toHaveTextContent("path:Book/V1/0");
    fireEvent.click(screen.getByTestId("builder-section-write-Book/V1/0-0"));
    expect(screen.getByText("V1 claim")).toBeInTheDocument();
    expect(screen.getByText("inferior_st")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-section-thought-Book/V2/0"));
    expect(screen.getByTestId("builder-section-path-Book/V2/0")).toHaveTextContent("path:Book/V2/0");
    fireEvent.click(screen.getByTestId("builder-section-write-Book/V2/0-0"));
    expect(screen.getByText("V2 claim")).toBeInTheDocument();
  });

  it("tooltips a cell and unfolds only that section", () => {
    render(<SourceCoveragePanel files={[...files, {
      file_name: "Notes",
      version: "V1",
      sections: [{
        index: 0,
        title: "Caveat",
        source_id: "Notes/V1/0",
        write_count: 2,
        writes: [{
          event_id: "e3",
          op: "created",
          node_name: "note",
          formula: "",
          text: "",
          thoughts: "note claim",
          description: "Note",
        }],
      }],
    }]} />);

    const intro = screen.getByTestId("builder-visit-cell-Book/V1/0");
    fireEvent.mouseEnter(intro, { clientX: 40, clientY: 50 });
    const tip = screen.getByTestId("builder-visit-heatmap-tooltip");
    expect(tip).toHaveTextContent("Intro");
    expect(tip).toHaveTextContent("1 write");
    expect(tip).not.toHaveTextContent("Book/V1/0");
    fireEvent.mouseLeave(intro);
    expect(screen.queryByTestId("builder-visit-heatmap-tooltip")).not.toBeInTheDocument();

    fireEvent.click(intro);
    expect(screen.getByTestId("builder-coverage-source-Book")).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("builder-coverage-version-Book/V1")).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("builder-section-thought-Book/V1/0")).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("builder-section-path-Book/V1/0")).toBeInTheDocument();
    expect(screen.queryByText("V1 claim")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-section-write-Book/V1/0-0"));
    expect(screen.getByText("V1 claim")).toBeInTheDocument();
    fireEvent.click(intro);
    expect(screen.getByTestId("builder-section-thought-Book/V1/0")).toHaveAttribute("aria-expanded", "true");
    expect(screen.queryByText("V1 claim")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-coverage-version-Book/V2")).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("builder-section-thought-Book/V2/0")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-coverage-source-Notes")).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("builder-section-thought-Notes/V1/0")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-section-thought-Book/V1/1")).not.toBeInTheDocument();

    const unread = screen.getByTestId("builder-visit-cell-Book/V1/1");
    fireEvent.mouseEnter(unread, { clientX: 48, clientY: 50 });
    expect(screen.getByTestId("builder-visit-heatmap-tooltip")).toHaveTextContent("Next");
    expect(screen.getByTestId("builder-visit-heatmap-tooltip")).toHaveTextContent("0 writes");
    fireEvent.click(unread);
    expect(screen.getByTestId("builder-section-thought-Book/V1/1")).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("No details")).toBeInTheDocument();
    expect(screen.getByTestId("builder-section-thought-Book/V1/0")).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("builder-section-path-Book/V1/0")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("builder-coverage-source-Notes"));
    expect(screen.getByTestId("builder-coverage-source-Notes")).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("builder-coverage-version-Notes/V1")).toHaveAttribute("aria-expanded", "false");
  });

  it("shift-clicks a source to fold descendants and Fold all / Unfold all work", () => {
    render(<SourceCoveragePanel files={files} />);
    fireEvent.click(screen.getByTestId("builder-coverage-unfold-all"));
    expect(screen.getByTestId("builder-section-write-Book/V1/0-0")).toBeInTheDocument();
    expect(screen.getByText("V1 claim")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-coverage-source-Book"), { shiftKey: true });
    expect(screen.queryByText("V1 claim")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-coverage-version-Book/V1")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-coverage-source-Book"), { shiftKey: true });
    expect(screen.getByText("V1 claim")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-coverage-fold-all"));
    expect(screen.queryByTestId("builder-coverage-version-Book/V1")).not.toBeInTheDocument();
  });

  it("puts Read heatmap and Section reads above writes and groups workers by section", () => {
    const workers: BuilderWorker[] = [{
      id: "worker-1",
      turn: 2,
      checkpoint_index: 0,
      status: "finished",
      queue_position: null,
      section_id: "Book/V1/1",
      tool_calls: [],
      prompt_tokens: 0,
      completion_tokens: 0,
      usd: null,
    }];
    render(
      <SourceCoveragePanel
        files={files}
        subagents={{
          queue_count: 0,
          workers,
          cache_hits: [{ section_id: "Book/V1/1", question: "cached", checkpoint_index: 0, turn: 3 }],
        }}
      />,
    );
    const readHeatmap = screen.getByTestId("builder-read-heatmap");
    const writeHeatmap = screen.getByTestId("builder-visit-heatmap");
    const sectionReads = screen.getByTestId("builder-section-reads");
    const sectionWrites = screen.getByTestId("builder-section-thoughts");
    expect(readHeatmap).toHaveTextContent("Read heatmap");
    expect(writeHeatmap).toHaveTextContent("Write heatmap");
    expect(sectionReads).toHaveTextContent("Section reads");
    expect(sectionWrites).toHaveTextContent("Section writes");
    expect(readHeatmap.compareDocumentPosition(sectionReads) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(sectionReads.compareDocumentPosition(writeHeatmap) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(writeHeatmap.compareDocumentPosition(sectionWrites) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    expect(screen.getByTestId("builder-reads-source-Book")).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("builder-reads-version-Book/V1")).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(screen.getByTestId("builder-section-read-Book/V1/1"));
    expect(screen.getByTestId("builder-section-reads").querySelector('[data-worker-id="worker-1"]')).toBeInTheDocument();
    expect(screen.getByTestId("builder-subagent-cache-hit")).toHaveAttribute("data-section-id", "Book/V1/1");
    expect(screen.queryByTestId("builder-subagent-turn")).not.toBeInTheDocument();
  });

  it("lists ledger visits with the lead call id and worker ids", () => {
    render(
      <SourceCoveragePanel
        files={files}
        subagents={{
          queue_count: 0,
          workers: [{
            id: "worker-1",
            turn: 2,
            checkpoint_index: 0,
            status: "finished",
            queue_position: null,
            section_id: "Book/V1/1",
            tool_calls: [],
            prompt_tokens: 0,
            completion_tokens: 0,
            usd: null,
          }],
        }}
        sectionLedger={{
          sections: {
            "Book/V1/1": {
              ask_count: 2,
              revisit_count: 1,
              visits: [
                { id: "v1", kind: "first_ask", call_id: "ask-1", worker_ids: ["worker-1"] },
                { id: "v2", kind: "re_ask", call_id: "ask-2", worker_ids: [] },
              ],
            },
          },
        }}
      />,
    );
    fireEvent.click(screen.getByTestId("builder-section-read-Book/V1/1"));
    expect(screen.getByTestId("builder-section-visit-v1")).toHaveAttribute("data-call-id", "ask-1");
    expect(screen.getByTestId("builder-section-visit-v1").querySelector('[data-worker-id="worker-1"]')).toBeInTheDocument();
    expect(screen.getByTestId("builder-section-visit-v2")).toHaveAttribute("data-visit-kind", "re_ask");
    expect(screen.getByTestId("builder-section-read-Book/V1/1")).toHaveTextContent("2");
  });

  it("opens a section from either heatmap cell", () => {
    const onOpen = vi.fn();
    render(
      <SectionLinkContext.Provider value={onOpen}>
        <SourceCoveragePanel
          files={files}
          subagents={{
            queue_count: 0,
            workers: [{
              id: "worker-1",
              turn: 1,
              checkpoint_index: 0,
              status: "finished",
              queue_position: null,
              section_id: "Book/V1/1",
              tool_calls: [],
              prompt_tokens: 0,
              completion_tokens: 0,
              usd: null,
            }],
          }}
        />
      </SectionLinkContext.Provider>,
    );
    fireEvent.click(screen.getByTestId("builder-read-cell-Book/V1/1"));
    expect(onOpen).toHaveBeenCalledWith("Book/V1/1");
    fireEvent.click(screen.getByTestId("builder-visit-cell-Book/V1/0"));
    expect(onOpen).toHaveBeenCalledWith("Book/V1/0");
  });
});
