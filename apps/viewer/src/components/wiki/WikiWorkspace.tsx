import {
  cloneElement,
  forwardRef,
  isValidElement,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
} from "react";

import { WikiPage } from "./WikiPage";
import { WikiDock, type WikiDockHandle } from "./WikiDock";
import { WikiSearch, wikiShellModalOpen, type WikiSearchHandle } from "./WikiSearch";
import {
  cycleWikiLandmarkIndex,
  dockGroupLandmarkIndex,
  isHeaderSearchLandmark,
  wikiLandmarkCount,
} from "./wikiFocusCycle";
import { WikiIndexPage } from "./WikiIndexPage";
import { WikiCategoryPage } from "./WikiCategoryPage";
import { WikiTabStrip } from "./WikiTabStrip";
import { fetchWikiIndex } from "../../services/api";
import type { CaseStageRow } from "../../utils/caseSession";
import type { WikiIndexEntry } from "../../utils/wikiIndex";
import { mergeWikiPanelIndexEntries } from "../../utils/wikiIndex";
import type { WikiDockLayoutSnapshot } from "./wikiDockLayout";
import type { WikiTabScroll } from "./wikiTabs";
import { createWikiEventBus, type WikiEventBus } from "./wikiEventBus";
import {
  createWikiTabState,
  isWikiPanelKind,
  PATIENT_CONTEXT_PAGE_TYPE,
  pruneWikiTabState,
  SIGNAL_CONTEXT_PAGE_TYPE,
  wikiActivateTab,
  wikiBackTab,
  wikiCanGoBack,
  wikiCanGoForward,
  wikiCloseTab,
  wikiForwardTab,
  wikiMappingReviewTarget,
  wikiOfferedPanelKinds,
  wikiOpenTab,
  wikiPanelContentReady,
  wikiPanelRequiredStage,
  wikiPanelRootTarget,
  WIKI_CATEGORY_PAGE_TYPE,
  type WikiPanelKind,
  type WikiTabState,
  type WikiTarget,
} from "./wikiTabs";
import { StageWaiting, wikiPanelStageWaitingTestId } from "./StageWaiting";
import { wikiHeaderBreadcrumb } from "./wikiHeaderBreadcrumb";
import { WindowManagerProvider } from "../windows/WindowManager";

export type WikiWorkspaceHandle = {
  openTab: (target: WikiTarget) => void;
};

type WikiPaneInjectedProps = {
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
  onOpenTarget?: (target: WikiTarget) => void;
  sessionId?: string;
  highlightMetrics?: readonly string[];
  wikiTarget?: WikiTarget | null;
};

type WikiWorkspaceProps = {
  state: WikiTabState;
  onStateChange: (next: WikiTabState) => void;
  dockLayout?: WikiDockLayoutSnapshot;
  fallbackDockLayout?: WikiDockLayoutSnapshot;
  onDockLayoutChange?: (layout: WikiDockLayoutSnapshot) => void;
  panes: Partial<Record<WikiPanelKind, ReactNode>>;
  graphPath?: string;
  runPath?: string;
  dockRunKey?: string;
  caseSessionId?: string;
  caseSessionStages?: Record<string, CaseStageRow>;
  highlightMetrics?: readonly string[];
  /** Rendered above the tab strip (case-session StageProgress). */
  header?: ReactNode;
  windowTopInset?: number;
  onOpenHome?: () => void;
  hasDefaultView?: boolean;
  onSaveDefaultView?: () => void;
  onResetDefaultView?: () => void;
  onDockDrop?: (layout: WikiDockLayoutSnapshot) => void;
  onTabScroll?: (tabId: string, scroll: WikiTabScroll) => void;
  layoutEpoch?: number;
  onHasTaskbarChange?: (hasTaskbar: boolean) => void;
};

export function wikiTabStateOrDefault(state: WikiTabState | undefined): WikiTabState {
  return state ?? createWikiTabState();
}

function injectPaneProps(node: ReactNode, props: WikiPaneInjectedProps): ReactNode {
  if (!isValidElement(node) || typeof node.type === "string") {
    return node;
  }
  return cloneElement(node as ReactElement<WikiPaneInjectedProps>, props);
}

function isContextPageType(pageType: string): boolean {
  return pageType === PATIENT_CONTEXT_PAGE_TYPE || pageType === SIGNAL_CONTEXT_PAGE_TYPE;
}

export const WikiWorkspace = forwardRef<WikiWorkspaceHandle, WikiWorkspaceProps>(function WikiWorkspace(
  {
    state,
    onStateChange,
    dockLayout,
    fallbackDockLayout,
    onDockLayoutChange,
    panes,
    graphPath = "",
    runPath = "",
    dockRunKey = "default",
    caseSessionId = "",
    caseSessionStages,
    highlightMetrics,
    header,
    windowTopInset = 0,
    onOpenHome,
    hasDefaultView = false,
    onSaveDefaultView,
    onResetDefaultView,
    onDockDrop,
    onTabScroll,
    layoutEpoch = 0,
    onHasTaskbarChange,
  },
  ref,
) {
  const [wikiIndexEntries, setWikiIndexEntries] = useState<WikiIndexEntry[]>([]);
  const searchRef = useRef<WikiSearchHandle | null>(null);
  const dockRef = useRef<WikiDockHandle | null>(null);
  const busRef = useRef<WikiEventBus | null>(null);
  if (!busRef.current) {
    busRef.current = createWikiEventBus();
  }
  const wikiEventBus = busRef.current;
  const offered = useMemo(() => {
    const kinds = wikiOfferedPanelKinds(panes);
    if (graphPath.trim()) {
      kinds.add("index");
    }
    return kinds;
  }, [graphPath, panes]);
  const mergedIndexEntries = useMemo(
    () => mergeWikiPanelIndexEntries(wikiIndexEntries, offered),
    [offered, wikiIndexEntries],
  );
  const prunedState = useMemo(() => pruneWikiTabState(state, offered), [offered, state]);
  const active = prunedState.tabs.find((tab) => tab.id === prunedState.activeTabId) ?? prunedState.tabs[0];
  const breadcrumbSegments = active ? wikiHeaderBreadcrumb(active) : [];

  const patch = useCallback(
    (updater: (current: WikiTabState) => WikiTabState) => {
      onStateChange(updater(state));
    },
    [onStateChange, state],
  );

  const openOfferedTab = useCallback((target: WikiTarget) => {
    patch((current) => {
      const next = wikiOpenTab(current, target);
      return pruneWikiTabState(next, offered);
    });
  }, [offered, patch]);

  useImperativeHandle(ref, () => ({
    openTab(target: WikiTarget) {
      openOfferedTab(target);
    },
  }), [openOfferedTab]);

  useEffect(() => {
    const graph = graphPath.trim();
    if (!graph) {
      setWikiIndexEntries([]);
      return;
    }
    let cancelled = false;
    void fetchWikiIndex({ graph, session: caseSessionId.trim() || undefined })
      .then((rows) => {
        if (!cancelled) {
          setWikiIndexEntries(rows);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setWikiIndexEntries([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [caseSessionId, graphPath, caseSessionStages?.context]);

  const focusActiveTabContent = useCallback(() => {
    dockRef.current?.focusActivePanel();
  }, []);

  const currentLandmarkIndex = useCallback((): number => {
    const activeEl = document.activeElement;
    const searchInput = document.querySelector<HTMLElement>("[data-testid='wiki-search-input']");
    if (searchInput && activeEl instanceof Node && searchInput.contains(activeEl)) {
      return 0;
    }
    const panel = activeEl instanceof Element
      ? activeEl.closest<HTMLElement>("[data-wiki-tab-id]")
      : null;
    const tabId = panel?.dataset.wikiTabId;
    if (tabId) {
      const groupIndex = dockRef.current?.groupIndexForTab(tabId) ?? -1;
      if (groupIndex >= 0) {
        return dockGroupLandmarkIndex(groupIndex);
      }
    }
    return 0;
  }, []);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (wikiShellModalOpen()) {
        return;
      }
      if (event.key === "F6") {
        event.preventDefault();
        const groupCount = dockRef.current?.groupCount() ?? 0;
        const count = wikiLandmarkCount(groupCount);
        const next = cycleWikiLandmarkIndex(
          currentLandmarkIndex(),
          count,
          event.shiftKey ? -1 : 1,
        );
        if (isHeaderSearchLandmark(next)) {
          searchRef.current?.focus();
          return;
        }
        dockRef.current?.focusGroup(next - 1);
        return;
      }
      if ((event.ctrlKey || event.metaKey) && (event.key === "PageDown" || event.key === "PageUp")) {
        event.preventDefault();
        const delta = event.key === "PageDown" ? 1 : -1;
        dockRef.current?.switchTabInGroup(delta, prunedState.activeTabId);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [currentLandmarkIndex, prunedState.activeTabId]);

  const renderTabBody = useCallback((tabId: string) => {
    const tab = prunedState.tabs.find((entry) => entry.id === tabId);
    if (!tab) {
      return null;
    }
    if (tab.kind === "category") {
      const chipType = tab.history[tab.cursor]?.id ?? tab.id.slice(WIKI_CATEGORY_PAGE_TYPE.length + 1);
      return (
        <WikiCategoryPage
          chipType={chipType}
          entries={mergedIndexEntries}
          stages={caseSessionStages}
          onOpenTarget={openOfferedTab}
        />
      );
    }
    if (isWikiPanelKind(tab.kind)) {
      if (tab.kind === "index") {
        if (caseSessionStages && !wikiPanelContentReady(caseSessionStages, "index")) {
          return (
            <StageWaiting
              panelKind="index"
              requiredStage={wikiPanelRequiredStage("index")}
              stages={caseSessionStages}
              onOpenMappingReview={() => openOfferedTab(wikiMappingReviewTarget())}
              testId={wikiPanelStageWaitingTestId("index")}
            />
          );
        }
        return (
          <WikiIndexPage
            entries={mergedIndexEntries}
            stages={caseSessionStages}
            onOpenTarget={openOfferedTab}
            searchTabId={tab.id}
          />
        );
      }
      const pane = panes[tab.kind];
      if (pane == null) {
        return null;
      }
      return injectPaneProps(pane, {
        wikiEventBus,
        wikiTabId: tab.id,
        onOpenTarget: openOfferedTab,
        sessionId: caseSessionId,
        highlightMetrics,
        wikiTarget: tab.history[tab.cursor] ?? null,
      });
    }
    const current = tab.history[tab.cursor];
    const pageType = current?.type ?? "entity";
    return (
      <WikiPage
        pageType={pageType}
        nodeId={current?.id ?? tab.id}
        graphPath={graphPath}
        runPath={runPath}
        sessionId={caseSessionId}
        wikiTarget={current ?? null}
        showAiMarker
        highlightMetrics={isContextPageType(pageType) ? highlightMetrics : undefined}
        onOpenTarget={openOfferedTab}
      />
    );
  }, [
    caseSessionId,
    caseSessionStages,
    graphPath,
    highlightMetrics,
    mergedIndexEntries,
    openOfferedTab,
    panes,
    prunedState.tabs,
    runPath,
    wikiEventBus,
  ]);

  const stripState = useMemo(() => prunedState, [prunedState]);
  const showGraphSearch = graphPath.trim().length > 0;
  const searchPane = showGraphSearch ? (
    <WikiSearch
      ref={searchRef}
      entries={mergedIndexEntries}
      stages={caseSessionStages}
      recentlyClosed={prunedState.recentlyClosed}
      onOpenTarget={openOfferedTab}
      onRequestContentFocus={focusActiveTabContent}
    />
  ) : null;

  return (
    <WindowManagerProvider
      breadcrumbSegments={breadcrumbSegments}
      topInset={windowTopInset}
      onHasTaskbarChange={onHasTaskbarChange}
    >
      <section className="wiki-workspace-shell" data-testid="wiki-workspace">
        {header || onOpenHome ? (
          <div className="wiki-workspace-header">
            {header ? <div className="wiki-workspace-header-progress">{header}</div> : null}
            {onOpenHome ? (
              <button
                type="button"
                className="wiki-home-entry"
                data-testid="open-home"
                onClick={onOpenHome}
                title="Open the home screen"
                aria-label="Open home"
              >
                Home
              </button>
            ) : null}
          </div>
        ) : null}
        <WikiTabStrip
          state={stripState}
          showTabList={false}
          search={searchPane}
          breadcrumbSegments={breadcrumbSegments}
          onActivate={(tabId) => patch((current) => wikiActivateTab(current, tabId))}
          onClose={(tabId) => patch((current) => wikiCloseTab(current, tabId))}
          canBack={Boolean(active && wikiCanGoBack(prunedState, active.id))}
          canForward={Boolean(active && wikiCanGoForward(prunedState, active.id))}
          onBack={() => {
            if (!active) {
              return;
            }
            patch((current) => wikiBackTab(current, active.id));
          }}
          onForward={() => {
            if (!active) {
              return;
            }
            patch((current) => wikiForwardTab(current, active.id));
          }}
          onBreadcrumbClick={(index) => {
            const segment = breadcrumbSegments[index];
            if (segment?.target) {
              openOfferedTab(segment.target);
            }
          }}
          offeredPanels={[...offered]}
          onOpenPanel={(kind) => openOfferedTab(wikiPanelRootTarget(kind))}
          hasDefaultView={hasDefaultView}
          onSaveDefaultView={onSaveDefaultView}
          onResetDefaultView={onResetDefaultView}
        />
        <div className="wiki-workspace-body">
          <WikiDock
            ref={dockRef}
            key={dockRunKey}
            state={prunedState}
            layout={dockLayout}
            fallbackLayout={fallbackDockLayout}
            onLayoutChange={(next) => onDockLayoutChange?.(next)}
            onLayoutDrop={(next) => onDockDrop?.(next)}
            onActivateTab={(tabId) => patch((current) => wikiActivateTab(current, tabId))}
            onCloseTab={(tabId) => patch((current) => wikiCloseTab(current, tabId))}
            onTabScroll={onTabScroll}
            layoutEpoch={layoutEpoch}
            renderTabBody={renderTabBody}
          />
        </div>
      </section>
    </WindowManagerProvider>
  );
});
