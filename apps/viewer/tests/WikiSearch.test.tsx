import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useEffect, useRef, type ReactNode, type RefObject } from "react";

import {
  WikiSearch,
  handleWikiSearchFindShortcut,
  type WikiSearchHandle,
} from "../src/components/wiki/WikiSearch";
import {
  mergeWikiPanelIndexEntries,
  wikiPanelIndexEntry,
  type WikiIndexEntry,
} from "../src/utils/wikiIndex";
import type { WikiPanelKind } from "../src/components/wiki/wikiTabs";

const ENTRIES: WikiIndexEntry[] = [
  {
    type: "feature",
    id: "qrs_duration_lead_V1",
    title: "QRS duration V1",
    aliases: ["ecg feature"],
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

const OFFERED = new Set<WikiPanelKind>(["report", "rule_cards", "sources"]);

function ShortcutHarness({
  searchRef,
  children,
}: {
  searchRef: RefObject<WikiSearchHandle | null>;
  children: ReactNode;
}) {
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      handleWikiSearchFindShortcut(event, () => searchRef.current?.focus());
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [searchRef]);
  return <>{children}</>;
}

function FindShortcutHost({ children }: { children: (ref: RefObject<WikiSearchHandle | null>) => ReactNode }) {
  const searchRef = useRef<WikiSearchHandle | null>(null);
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      handleWikiSearchFindShortcut(event, () => searchRef.current?.focus());
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);
  return <>{children(searchRef)}</>;
}

describe("WikiSearch", () => {
  afterEach(() => {
    cleanup();
  });

  it("finds pages by alias without filter chips under the search bar", () => {
    render(<WikiSearch entries={ENTRIES} onOpenTarget={vi.fn()} />);
    expect(screen.queryByTestId("wiki-search-chips")).not.toBeInTheDocument();
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "ecg feature" } });
    expect(screen.getByTestId("wiki-search-result-feature-qrs_duration_lead_V1")).toBeInTheDocument();
  });

  it("greys pending pages and opens ready results", () => {
    const onOpenTarget = vi.fn();
    render(
      <WikiSearch
        entries={ENTRIES}
        stages={{ mapping: { state: "queued" } }}
        onOpenTarget={onOpenTarget}
      />,
    );
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "age" } });
    const pending = screen.getByTestId("wiki-search-result-patient-age");
    fireEvent.change(input, { target: { value: "qr" } });
    expect(pending).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(screen.getByTestId("wiki-search-result-feature-qrs_duration_lead_V1"));
    expect(onOpenTarget).toHaveBeenCalledWith({
      type: "feature",
      id: "qrs_duration_lead_V1",
      label: "QRS duration V1",
    });
  });

  it("updates pending rows when mapping finishes", () => {
    const { rerender } = render(
      <WikiSearch
        entries={ENTRIES}
        stages={{ mapping: { state: "running" } }}
        onOpenTarget={vi.fn()}
      />,
    );
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "age" } });
    expect(screen.getByTestId("wiki-search-result-patient-age")).toHaveAttribute("aria-disabled", "true");
    rerender(
      <WikiSearch
        entries={ENTRIES}
        stages={{ mapping: { state: "done" } }}
        onOpenTarget={vi.fn()}
      />,
    );
    expect(screen.getByTestId("wiki-search-result-patient-age")).not.toHaveAttribute("aria-disabled");
  });

  it("focuses the input on Ctrl+F and prevents the default", async () => {
    render(
      <FindShortcutHost>
        {(searchRef) => (
          <WikiSearch ref={searchRef} entries={ENTRIES} onOpenTarget={vi.fn()} />
        )}
      </FindShortcutHost>,
    );
    const input = screen.getByTestId("wiki-search-input");
    const event = new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true });
    const prevented = !window.dispatchEvent(event);
    expect(prevented).toBe(true);
    expect(input).toHaveFocus();
    await waitFor(() => {
      expect(screen.getByTestId("wiki-search-dropdown")).toBeInTheDocument();
    });
  });

  it("ignores Ctrl+F while a modal is open", () => {
    const searchRef = { current: null as WikiSearchHandle | null };
    render(
      <ShortcutHarness searchRef={searchRef}>
        <WikiSearch
          ref={(handle) => {
            searchRef.current = handle;
          }}
          entries={ENTRIES}
          onOpenTarget={vi.fn()}
        />
        <div role="dialog" aria-modal="true" data-testid="blocking-modal" />
      </ShortcutHarness>,
    );
    const input = screen.getByTestId("wiki-search-input");
    const event = new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true });
    window.dispatchEvent(event);
    expect(input).not.toHaveFocus();
  });

  it("does not focus on Ctrl+Shift+F", () => {
    render(
      <FindShortcutHost>
        {(searchRef) => (
          <WikiSearch ref={searchRef} entries={ENTRIES} onOpenTarget={vi.fn()} />
        )}
      </FindShortcutHost>,
    );
    const input = screen.getByTestId("wiki-search-input");
    const event = new KeyboardEvent("keydown", {
      key: "f",
      ctrlKey: true,
      shiftKey: true,
      bubbles: true,
      cancelable: true,
    });
    window.dispatchEvent(event);
    expect(input).not.toHaveFocus();
  });

  it("lists recently closed tabs in order when focused with an empty query", () => {
    render(
      <WikiSearch
        entries={ENTRIES}
        recentlyClosed={[
          { type: "report", id: "report", label: "Report" },
          { type: "graph", id: "graph", label: "Graph" },
        ]}
        onOpenTarget={vi.fn()}
      />,
    );
    fireEvent.focus(screen.getByTestId("wiki-search-input"));
    const dropdown = screen.getByTestId("wiki-search-dropdown");
    const recentOptions = within(dropdown).getAllByRole("option");
    expect(recentOptions[0]).toHaveAttribute("data-testid", "wiki-search-recent-report-report");
    expect(recentOptions[1]).toHaveAttribute("data-testid", "wiki-search-recent-graph-graph");
    expect(recentOptions[2]).toHaveAttribute("data-testid", "wiki-search-open-index");
  });

  it("shows only Open index when nothing was closed recently", () => {
    render(<WikiSearch entries={ENTRIES} onOpenTarget={vi.fn()} />);
    fireEvent.focus(screen.getByTestId("wiki-search-input"));
    const dropdown = screen.getByTestId("wiki-search-dropdown");
    expect(within(dropdown).getAllByRole("option")).toHaveLength(1);
    expect(screen.getByTestId("wiki-search-open-index")).toBeInTheDocument();
  });

  it("filters results while typing", () => {
    render(<WikiSearch entries={ENTRIES} onOpenTarget={vi.fn()} />);
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "qrs" } });
    expect(screen.getByTestId("wiki-search-result-feature-qrs_duration_lead_V1")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-search-result-patient-age")).not.toBeInTheDocument();
  });

  it("closes the dropdown on Escape and after opening a tab", () => {
    const onOpenTarget = vi.fn();
    render(<WikiSearch entries={ENTRIES} onOpenTarget={onOpenTarget} />);
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    expect(screen.getByTestId("wiki-search-dropdown")).toBeInTheDocument();
    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByTestId("wiki-search-dropdown")).not.toBeInTheDocument();

    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "qrs" } });
    fireEvent.click(screen.getByTestId("wiki-search-result-feature-qrs_duration_lead_V1"));
    expect(onOpenTarget).toHaveBeenCalled();
    expect(screen.queryByTestId("wiki-search-dropdown")).not.toBeInTheDocument();
  });

  it("hides the results list when the search box loses focus", () => {
    render(<WikiSearch entries={ENTRIES} onOpenTarget={vi.fn()} />);
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    expect(screen.getByTestId("wiki-search-dropdown")).toBeInTheDocument();
    fireEvent.blur(input);
    expect(screen.queryByTestId("wiki-search-dropdown")).not.toBeInTheDocument();
  });

  it("keeps the results list visible while a pointer is down inside it", () => {
    render(<WikiSearch entries={ENTRIES} onOpenTarget={vi.fn()} />);
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    const dropdown = screen.getByTestId("wiki-search-dropdown");
    fireEvent.pointerDown(dropdown);
    fireEvent.blur(input);
    expect(screen.getByTestId("wiki-search-dropdown")).toBeInTheDocument();
  });

  it("tooltips describe search controls and result actions", () => {
    render(<WikiSearch entries={ENTRIES} onOpenTarget={vi.fn()} />);
    expect(screen.getByTestId("wiki-search-input")).toHaveAttribute(
      "title",
      "Search wiki page titles and aliases",
    );
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "qrs" } });
    expect(screen.getByTestId("wiki-search-result-feature-qrs_duration_lead_V1")).toHaveAttribute(
      "title",
      "Open QRS duration V1",
    );
  });

  it("includes panel entries that match common aliases", () => {
    const merged = mergeWikiPanelIndexEntries([], OFFERED);
    render(<WikiSearch entries={merged} onOpenTarget={vi.fn()} />);
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "rule cards" } });
    expect(screen.getByTestId("wiki-search-result-rule_cards-rule_cards")).toBeInTheDocument();
    fireEvent.change(input, { target: { value: "report" } });
    expect(screen.getByTestId("wiki-search-result-report-report")).toBeInTheDocument();
    fireEvent.change(input, { target: { value: "sources" } });
    expect(screen.getByTestId("wiki-search-result-sources-sources")).toBeInTheDocument();
    expect(wikiPanelIndexEntry("report").aliases).toContain("report");
  });
});
