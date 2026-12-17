import {
  createDockview,
  themeDark,
  type DockviewApi,
  type DockviewPanelRenderer,
} from "dockview";

export type DockLayoutSnapshot = Record<string, unknown>;

export type DockTab = {
  id: string;
  title: string;
};

export type DockTabState = {
  tabs: DockTab[];
  activeTabId: string;
};

export type DockHostCallbacks = {
  onActiveTabId: (tabId: string) => void;
  onCloseTabId: (tabId: string) => void;
  onLayoutSnapshot: (snapshot: DockLayoutSnapshot) => void;
  onLayoutDrop?: (snapshot: DockLayoutSnapshot) => void;
  onWillDrag?: () => void;
  renderPanel: (tabId: string, container: HTMLElement) => () => void;
};

export type DockHost = {
  api: DockviewApi;
  dispose: () => void;
  syncTabs: (state: DockTabState) => void;
  setActiveTabId: (tabId: string) => void;
  restoreLayout: (
    layout: DockLayoutSnapshot | undefined,
    state: DockTabState,
    fallback?: DockLayoutSnapshot,
  ) => void;
  captureLayout: () => DockLayoutSnapshot;
};

export type DockHostOptions = {
  className: string;
  panelRootClassName: string;
  panelShellClassName: string;
  tabChipClassName: string;
  tabLabelClassName: string;
  tabCloseClassName: string;
  panelComponent: string;
  tabComponent: string;
  tabTestIdPrefix: string;
  panelIdDatasetKey?: string;
  isClosable?: (tabId: string) => boolean;
  sanitizeLayout?: (layout: DockLayoutSnapshot) => DockLayoutSnapshot;
  restoreFailedMessage?: string;
};

const PANEL_RENDERER: DockviewPanelRenderer = "always";

function identityLayout(layout: DockLayoutSnapshot): DockLayoutSnapshot {
  return layout;
}

export function createDockHost(
  container: HTMLElement,
  callbacks: DockHostCallbacks,
  options: DockHostOptions,
): DockHost {
  let suppressEvents = false;
  let layoutReady = false;
  const panelDisposers = new Map<string, () => void>();
  const isClosable = options.isClosable ?? (() => true);
  const sanitizeLayout = options.sanitizeLayout ?? identityLayout;
  const datasetKey = options.panelIdDatasetKey ?? "dockTabId";
  const restoreFailedMessage = options.restoreFailedMessage ?? "Dock restore failed; using default layout";

  const tabTestId = (tabId: string): string => {
    return `${options.tabTestIdPrefix}${tabId.replace(/:/g, "-")}`;
  };

  const api = createDockview(container, {
    theme: themeDark,
    className: options.className,
    createComponent: (componentOptions) => {
      const element = document.createElement("div");
      element.className = options.panelRootClassName;
      return {
        element,
        init: (params) => {
          element.classList.add(options.panelShellClassName);
          element.tabIndex = -1;
          element.setAttribute(`data-${datasetKey.replace(/[A-Z]/g, (ch) => `-${ch.toLowerCase()}`)}`, params.api.id);
          const disposeRender = callbacks.renderPanel(params.api.id, element);
          panelDisposers.set(params.api.id, disposeRender);
        },
        dispose: () => {
          const disposeRender = panelDisposers.get(componentOptions.id);
          disposeRender?.();
          panelDisposers.delete(componentOptions.id);
        },
      };
    },
    createTabComponent: (tabOptions) => {
      const element = document.createElement("div");
      element.className = options.tabChipClassName;
      let panelId = tabOptions.id;
      let titleEl: HTMLButtonElement | null = null;
      let closeBtn: HTMLButtonElement | null = null;

      const syncChrome = (params: { api: { id: string; setActive: () => void; close: () => void }; title: string }) => {
        panelId = params.api.id;
        if (titleEl) {
          titleEl.textContent = params.title;
          titleEl.dataset.testid = tabTestId(panelId);
        }
        if (closeBtn) {
          closeBtn.hidden = !isClosable(panelId);
          closeBtn.dataset.testid = `${tabTestId(panelId)}-close`;
        }
      };

      titleEl = document.createElement("button");
      titleEl.type = "button";
      titleEl.className = options.tabLabelClassName;
      element.appendChild(titleEl);

      closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = options.tabCloseClassName;
      closeBtn.setAttribute("aria-label", "Close tab");
      closeBtn.dataset.testid = `${tabTestId(tabOptions.id)}-close`;
      closeBtn.innerHTML = "<span aria-hidden=\"true\">×</span>";
      element.appendChild(closeBtn);

      return {
        element,
        init: (params) => {
          titleEl?.addEventListener("click", () => {
            params.api.setActive();
          });
          closeBtn?.addEventListener("click", (event) => {
            event.stopPropagation();
            callbacks.onCloseTabId(panelId);
          });
          syncChrome(params);
        },
      };
    },
    defaultTabComponent: options.tabComponent,
    getTabContextMenuItems: () => ["close", "closeOthers", "closeAll", "separator", "maximize"],
  });

  const captureLayout = (): DockLayoutSnapshot => {
    return sanitizeLayout(api.toJSON() as unknown as DockLayoutSnapshot);
  };

  let dragging = false;

  const layoutDisposable = api.onDidLayoutChange(() => {
    if (!layoutReady || suppressEvents || dragging) {
      return;
    }
    callbacks.onLayoutSnapshot(captureLayout());
  });

  const finishDrag = () => {
    if (!dragging) {
      return;
    }
    dragging = false;
    if (!layoutReady || suppressEvents) {
      return;
    }
    const snapshot = captureLayout();
    callbacks.onLayoutSnapshot(snapshot);
    callbacks.onLayoutDrop?.(snapshot);
  };

  const beginDrag = () => {
    dragging = true;
    callbacks.onWillDrag?.();
  };

  const apiWithDrag = api as DockviewApi & {
    onDidDrop?: (listener: () => void) => { dispose: () => void };
    onWillDragPanel?: (listener: () => void) => { dispose: () => void };
    onWillDragGroup?: (listener: () => void) => { dispose: () => void };
  };
  const dropDisposable = typeof apiWithDrag.onDidDrop === "function"
    ? apiWithDrag.onDidDrop(() => finishDrag())
    : undefined;
  const willDragPanelDisposable = typeof apiWithDrag.onWillDragPanel === "function"
    ? apiWithDrag.onWillDragPanel(() => beginDrag())
    : undefined;
  const willDragGroupDisposable = typeof apiWithDrag.onWillDragGroup === "function"
    ? apiWithDrag.onWillDragGroup(() => beginDrag())
    : undefined;
  const onWindowDragEnd = () => finishDrag();
  window.addEventListener("dragend", onWindowDragEnd, true);
  window.addEventListener("drop", onWindowDragEnd, true);
  container.addEventListener("dragstart", beginDrag, true);

  const activeDisposable = api.onDidActivePanelChange((event) => {
    if (suppressEvents || dragging || !event.panel) {
      return;
    }
    callbacks.onActiveTabId(event.panel.id);
  });

  const removeDisposable = api.onDidRemovePanel((panel) => {
    if (suppressEvents || dragging) {
      return;
    }
    callbacks.onCloseTabId(panel.id);
  });

  const addPanelForTab = (state: DockTabState, tabId: string, activate: boolean) => {
    const tab = state.tabs.find((entry) => entry.id === tabId);
    if (!tab) {
      return;
    }
    const reference = api.activePanel ?? api.panels[0];
    api.addPanel({
      id: tab.id,
      component: options.panelComponent,
      tabComponent: options.tabComponent,
      title: tab.title,
      renderer: PANEL_RENDERER,
      inactive: !activate,
      position: reference
        ? { referencePanel: reference, direction: "within" }
        : undefined,
    });
  };

  const syncTabs = (state: DockTabState) => {
    suppressEvents = true;
    try {
      const openIds = api.panels.map((panel) => panel.id);
      const desired = new Set(state.tabs.map((tab) => tab.id));
      const open = new Set(openIds);
      const add = [...desired].filter((id) => !open.has(id));
      const remove = [...open].filter((id) => !desired.has(id));
      for (const tabId of remove) {
        const panel = api.getPanel(tabId);
        if (panel) {
          api.removePanel(panel);
        }
      }
      for (const tabId of add) {
        addPanelForTab(state, tabId, tabId === state.activeTabId);
      }
      for (const panel of api.panels) {
        const tab = state.tabs.find((entry) => entry.id === panel.id);
        if (tab) {
          panel.api.setTitle(tab.title);
        }
      }
      const active = api.getPanel(state.activeTabId);
      if (active) {
        active.api.setActive();
      }
    } finally {
      suppressEvents = false;
    }
  };

  const setActiveTabId = (tabId: string) => {
    const panel = api.getPanel(tabId);
    if (!panel) {
      return;
    }
    suppressEvents = true;
    try {
      panel.api.setActive();
    } finally {
      suppressEvents = false;
    }
  };

  const applyFallbackLayout = (fallback: DockLayoutSnapshot | undefined, state: DockTabState) => {
    api.clear();
    if (fallback) {
      api.fromJSON(fallback as unknown as Parameters<DockviewApi["fromJSON"]>[0]);
    }
    if (!api.panels.length) {
      for (const tab of state.tabs) {
        addPanelForTab(state, tab.id, tab.id === state.activeTabId);
      }
    }
  };

  const applyTitles = (state: DockTabState) => {
    for (const panel of api.panels) {
      const tab = state.tabs.find((entry) => entry.id === panel.id);
      if (tab) {
        panel.api.setTitle(tab.title);
      }
    }
    const activeId = state.activeTabId;
    if (activeId) {
      setActiveTabId(activeId);
    }
  };

  const restoreLayout = (
    layout: DockLayoutSnapshot | undefined,
    state: DockTabState,
    fallback?: DockLayoutSnapshot,
  ) => {
    suppressEvents = true;
    try {
      if (layout) {
        try {
          api.fromJSON(layout as unknown as Parameters<DockviewApi["fromJSON"]>[0]);
        } catch (error) {
          console.error(restoreFailedMessage, error);
          applyFallbackLayout(fallback, state);
        }
      } else {
        applyFallbackLayout(fallback, state);
      }
      applyTitles(state);
    } finally {
      suppressEvents = false;
      layoutReady = true;
      callbacks.onLayoutSnapshot(captureLayout());
    }
  };

  return {
    api,
    syncTabs,
    setActiveTabId,
    restoreLayout,
    captureLayout,
    dispose: () => {
      layoutDisposable.dispose();
      dropDisposable?.dispose();
      willDragPanelDisposable?.dispose();
      willDragGroupDisposable?.dispose();
      window.removeEventListener("dragend", onWindowDragEnd, true);
      window.removeEventListener("drop", onWindowDragEnd, true);
      container.removeEventListener("dragstart", beginDrag, true);
      activeDisposable.dispose();
      removeDisposable.dispose();
      for (const disposeRender of panelDisposers.values()) {
        disposeRender();
      }
      panelDisposers.clear();
      api.dispose();
    },
  };
}
