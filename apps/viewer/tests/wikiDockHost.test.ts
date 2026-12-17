import { afterEach, describe, expect, it, vi } from "vitest";

import { createWikiDockHost } from "../src/components/wiki/wikiDockHost";
import { createWikiTabState, wikiOpenTab } from "../src/components/wiki/wikiTabs";

describe("createWikiDockHost", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("adds panels for tabs and shows a report close button", () => {
    const onActiveTabId = vi.fn();
    const onCloseTabId = vi.fn();
    const onLayoutSnapshot = vi.fn();
    const container = document.createElement("div");
    document.body.appendChild(container);

    const host = createWikiDockHost(container, {
      onActiveTabId,
      onCloseTabId,
      onLayoutSnapshot,
      renderPanel: () => () => undefined,
    });

    const state = wikiOpenTab(
      wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" }),
      { type: "diagnosis", id: "STEMI", label: "STEMI" },
    );
    host.restoreLayout(undefined, state);

    expect(host.api.panels.map((panel) => panel.id).sort()).toEqual(
      ["diagnosis:STEMI", "report", "signal"].sort(),
    );

    const reportClose = container.querySelector('[data-testid="wiki-tab-report-close"]') as HTMLButtonElement | null;
    expect(reportClose).toBeTruthy();
    expect(reportClose?.hidden).toBe(false);

    const entityPanel = host.api.getPanel("diagnosis:STEMI");
    entityPanel?.api.close();
    expect(onCloseTabId).toHaveBeenCalledWith("diagnosis:STEMI");

    const sourcesState = wikiOpenTab(state, { type: "sources", id: "sources", label: "Sources" });
    host.syncTabs(sourcesState);
    const sourcesClose = container.querySelector('[data-testid="wiki-tab-sources-close"]') as HTMLButtonElement | null;
    expect(sourcesClose).toBeTruthy();
    sourcesClose?.click();
    expect(onCloseTabId).toHaveBeenCalledWith("sources");

    const reportPanel = host.api.getPanel("report");
    reportPanel?.api.close();
    expect(onCloseTabId).toHaveBeenCalledWith("report");

    host.dispose();
    container.remove();
  });

  it("restores a legacy layout that pinned the report", () => {
    const container = document.createElement("div");
    document.body.appendChild(container);
    const host = createWikiDockHost(container, {
      onActiveTabId: vi.fn(),
      onCloseTabId: vi.fn(),
      onLayoutSnapshot: vi.fn(),
      renderPanel: () => () => undefined,
    });
    const seeded = wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" });
    host.restoreLayout(undefined, seeded);
    const snapshot = host.api.toJSON() as unknown as Record<string, unknown>;
    const panels = snapshot.panels as Record<string, Record<string, unknown>>;
    if (panels.report) {
      panels.report = { ...panels.report, closable: false };
    }
    host.restoreLayout(snapshot, seeded);
    expect(host.api.getPanel("report")).toBeTruthy();
    const reportClose = container.querySelector('[data-testid="wiki-tab-report-close"]') as HTMLButtonElement | null;
    expect(reportClose?.hidden ?? false).toBe(false);
    host.dispose();
    container.remove();
  });

  it("emits layout snapshots after restore", () => {
    const onLayoutSnapshot = vi.fn();
    const container = document.createElement("div");
    document.body.appendChild(container);
    const host = createWikiDockHost(container, {
      onActiveTabId: vi.fn(),
      onCloseTabId: vi.fn(),
      onLayoutSnapshot,
      renderPanel: () => () => undefined,
    });
    host.restoreLayout(undefined, createWikiTabState());
    expect(onLayoutSnapshot).toHaveBeenCalled();
    host.dispose();
    container.remove();
  });

  it("falls back to the default layout when fromJSON throws", () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const container = document.createElement("div");
    document.body.appendChild(container);
    const host = createWikiDockHost(container, {
      onActiveTabId: vi.fn(),
      onCloseTabId: vi.fn(),
      onLayoutSnapshot: vi.fn(),
      renderPanel: () => () => undefined,
    });
    host.restoreLayout(undefined, createWikiTabState());
    const fallback = host.captureLayout();
    const fromJSON = vi.spyOn(host.api, "fromJSON").mockImplementationOnce(() => {
      throw new Error("invalid dock snapshot");
    });
    host.restoreLayout(
      { panels: { report: {} }, grid: { root: { data: { views: ["report"] } } } },
      wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" }),
      fallback,
    );
    expect(error).toHaveBeenCalled();
    expect(host.api.getPanel("signal")).toBeTruthy();
    fromJSON.mockRestore();
    error.mockRestore();
    host.dispose();
    container.remove();
  });
});
