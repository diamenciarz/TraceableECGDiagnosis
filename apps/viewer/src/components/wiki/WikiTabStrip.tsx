import type { ReactNode } from "react";

import { Icon } from "../kit/Icon";
import type { WikiPanelKind, WikiTab, WikiTabState } from "./wikiTabs";
import {
  WIKI_PANEL_REGISTRY,
  isWikiPanelKind,
  wikiTabCanClose,
  wikiTabLabel,
} from "./wikiTabs";
import { WikiBreadcrumb } from "./WikiBreadcrumb";
import type { WikiBreadcrumbSegment } from "./wikiHeaderBreadcrumb";

type WikiTabStripProps = {
  state: WikiTabState;
  /** When false, tabs render in dockview groups instead of this strip. */
  showTabList?: boolean;
  search?: ReactNode;
  breadcrumbSegments?: WikiBreadcrumbSegment[];
  onActivate: (tabId: string) => void;
  onClose: (tabId: string) => void;
  onBack: () => void;
  onForward: () => void;
  canBack?: boolean;
  canForward?: boolean;
  onBreadcrumbClick: (index: number) => void;
  offeredPanels?: readonly WikiPanelKind[];
  onOpenPanel?: (kind: WikiPanelKind) => void;
  onSaveDefaultView?: () => void;
  onResetDefaultView?: () => void;
  hasDefaultView?: boolean;
};

function tabTestId(tab: WikiTab): string {
  return `wiki-tab-${tab.id.replace(/:/g, "-")}`;
}

export function WikiTabStrip({
  state,
  showTabList = true,
  search,
  breadcrumbSegments = [],
  onActivate,
  onClose,
  onBack,
  onForward,
  canBack = false,
  canForward = false,
  onBreadcrumbClick,
  offeredPanels = [],
  onOpenPanel,
  onSaveDefaultView,
  onResetDefaultView,
  hasDefaultView = false,
}: WikiTabStripProps) {
  return (
    <div className={`wiki-tab-strip${showTabList ? "" : " is-dock-mode"}`} data-testid="wiki-tab-strip">
      <div className="wiki-nav-search-row">
        <div className="wiki-tab-nav">
          <button
            type="button"
            className="wiki-tab-nav-btn"
            aria-label="Back"
            title="Go back"
            data-testid="wiki-nav-back"
            disabled={!canBack}
            onClick={onBack}
          >
            <Icon name="back" label="Back" />
          </button>
          <button
            type="button"
            className="wiki-tab-nav-btn"
            aria-label="Forward"
            title="Go forward"
            data-testid="wiki-nav-forward"
            disabled={!canForward}
            onClick={onForward}
          >
            <Icon name="forward" label="Forward" />
          </button>
        </div>
        {search ? <div className="wiki-nav-search-slot">{search}</div> : null}
        <div className="wiki-tab-nav-actions">
          {onOpenPanel && offeredPanels.length > 0 ? (
            <label className="wiki-panel-picker">
              <span className="wiki-panel-picker-label">Open panel</span>
              <select
                data-testid="wiki-open-panel"
                value=""
                aria-label="Open panel"
                title="Open a dock panel (report, graph, patient context, …)"
                onChange={(event) => {
                  const kind = event.target.value;
                  if (isWikiPanelKind(kind)) {
                    onOpenPanel(kind);
                  }
                }}
              >
                <option value="">Open panel…</option>
                {offeredPanels.map((kind) => (
                  <option key={kind} value={kind} data-testid={`wiki-open-panel-${kind}`}>
                    {WIKI_PANEL_REGISTRY[kind].title}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          {onSaveDefaultView ? (
            <button
              type="button"
              className="wiki-tab-nav-btn wiki-default-view-save wiki-tab-nav-btn-labeled"
              data-testid="wiki-save-default-view"
              onClick={onSaveDefaultView}
              title="Save the current dock layout as your default view"
              aria-label="Save as default view"
            >
              <Icon name="upload" label="Save view" showLabel={false} />
              <span className="wiki-tab-nav-btn-text">Save view</span>
            </button>
          ) : null}
          {onResetDefaultView && hasDefaultView ? (
            <button
              type="button"
              className="wiki-tab-nav-btn wiki-default-view-reset wiki-tab-nav-btn-labeled"
              data-testid="wiki-reset-default-view"
              onClick={onResetDefaultView}
              title="Reset the dock layout to your saved default view"
              aria-label="Reset default view"
            >
              <Icon name="reset" label="Reset" showLabel={false} />
              <span className="wiki-tab-nav-btn-text">Reset</span>
            </button>
          ) : null}
        </div>
      </div>
      {showTabList ? (
        <nav className="wiki-tab-list" aria-label="Wiki tabs">
          {state.tabs.map((tab) => {
            const closable = wikiTabCanClose(tab);
            const isActive = tab.id === state.activeTabId;
            return (
              <div key={tab.id} className={`wiki-tab-chip${isActive ? " is-active" : ""}`}>
                <button
                  type="button"
                  className="wiki-tab-chip-label"
                  data-testid={tabTestId(tab)}
                  aria-current={isActive ? "page" : undefined}
                  title={`Switch to ${wikiTabLabel(tab)}`}
                  onClick={() => onActivate(tab.id)}
                >
                  {wikiTabLabel(tab)}
                </button>
                {closable ? (
                  <button
                    type="button"
                    className="wiki-tab-chip-close"
                    aria-label={`Close ${wikiTabLabel(tab)}`}
                    title={`Close ${wikiTabLabel(tab)}`}
                    data-testid={`${tabTestId(tab)}-close`}
                    onClick={() => onClose(tab.id)}
                  >
                    <Icon name="close" label={`Close ${wikiTabLabel(tab)}`} />
                  </button>
                ) : null}
              </div>
            );
          })}
        </nav>
      ) : null}
      <WikiBreadcrumb
        segments={breadcrumbSegments}
        testIdPrefix="wiki"
        onSegmentClick={onBreadcrumbClick}
      />
    </div>
  );
}
