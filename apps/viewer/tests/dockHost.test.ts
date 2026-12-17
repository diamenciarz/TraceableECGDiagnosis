import { afterEach, describe, expect, it, vi } from "vitest";

import { createDockHost } from "../src/components/dock/dockHost";
import { createWikiDockHost } from "../src/components/wiki/wikiDockHost";
import { createWikiTabState, wikiOpenTab } from "../src/components/wiki/wikiTabs";

const OPTIONS = {
  className: "wiki-dockview",
  panelRootClassName: "wiki-dock-panel-root",
  panelShellClassName: "wiki-dock-panel-shell",
  tabChipClassName: "wiki-tab-chip wiki-dock-tab-chip",
  tabLabelClassName: "wiki-tab-chip-label",
  tabCloseClassName: "wiki-tab-chip-close",
  panelComponent: "genericPanel",
  tabComponent: "genericTab",
  tabTestIdPrefix: "dock-tab-",
  isClosable: () => false,
};

describe("createDockHost", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("adds panels from a generic tab state", () => {
    const container = document.createElement("div");
    document.body.appendChild(container);
    const host = createDockHost(
      container,
      {
        onActiveTabId: vi.fn(),
        onCloseTabId: vi.fn(),
        onLayoutSnapshot: vi.fn(),
        renderPanel: () => () => undefined,
      },
      OPTIONS,
    );
    host.restoreLayout(undefined, {
      tabs: [
        { id: "runs", title: "Runs" },
        { id: "tree", title: "Tree" },
      ],
      activeTabId: "runs",
    });
    expect(host.api.panels.map((panel) => panel.id).sort()).toEqual(["runs", "tree"]);
    expect(container.querySelector('[data-testid="dock-tab-runs"]')?.textContent).toBe("Runs");
    host.dispose();
    container.remove();
  });
});

describe("createWikiDockHost still hosts wiki tabs", () => {
  it("keeps the wiki close-button test ids", () => {
    const container = document.createElement("div");
    document.body.appendChild(container);
    const host = createWikiDockHost(container, {
      onActiveTabId: vi.fn(),
      onCloseTabId: vi.fn(),
      onLayoutSnapshot: vi.fn(),
      renderPanel: () => () => undefined,
    });
    const state = wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" });
    host.restoreLayout(undefined, state);
    expect(container.querySelector('[data-testid="wiki-tab-report-close"]')).toBeTruthy();
    host.dispose();
    container.remove();
  });
});
