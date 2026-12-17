import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { FloatingWindow } from "../src/components/FloatingWindow";
import { ImpressionBanner } from "../src/components/report/ImpressionBanner";
import { WidgetActions } from "../src/components/widgets/WidgetActions";
import { WindowManagerProvider } from "../src/components/windows/WindowManager";
import { WikiWorkspace } from "../src/components/wiki/WikiWorkspace";
import {
  createWikiTabState,
  wikiNavigateTab,
  wikiOpenTab,
} from "../src/components/wiki/wikiTabs";
import { wikiHeaderBreadcrumb } from "../src/components/wiki/wikiHeaderBreadcrumb";
import { computeFullScreenMaximizedRect } from "../src/utils/windowGeometry";

function renderWithWindows(
  ui: React.ReactNode,
  breadcrumbSegments = [{ label: "Report" }],
) {
  return render(
    <WindowManagerProvider breadcrumbSegments={breadcrumbSegments} topInset={8}>
      {ui}
    </WindowManagerProvider>,
  );
}

describe("WindowManager detach and taskbar", () => {
  afterEach(() => {
    cleanup();
  });

  it("does not report a taskbar when no windows are minimized", () => {
    const onHasTaskbarChange = vi.fn();
    render(
      <WindowManagerProvider
        breadcrumbSegments={[{ label: "Report" }]}
        topInset={8}
        onHasTaskbarChange={onHasTaskbarChange}
      >
        <WidgetActions widgetId="impression-0" title="Impression">
          <ImpressionBanner block={{ type: "impression", diagnosis: "Idle", text: "detail" }} />
        </WidgetActions>
      </WindowManagerProvider>,
    );
    expect(onHasTaskbarChange).toHaveBeenCalledWith(false);
    expect(onHasTaskbarChange).not.toHaveBeenCalledWith(true);
  });

  it("reports a taskbar when a detached window is minimized", () => {
    const onHasTaskbarChange = vi.fn();
    render(
      <WindowManagerProvider breadcrumbSegments={[{ label: "Report" }]} topInset={8} onHasTaskbarChange={onHasTaskbarChange}>
        <WidgetActions widgetId="impression-min" title="Impression">
          <ImpressionBanner block={{ type: "impression", diagnosis: "Min", text: "detail" }} />
        </WidgetActions>
      </WindowManagerProvider>,
    );
    fireEvent.click(screen.getByTestId("widget-detach-impression-min"));
    const managed = screen.getByTestId("managed-window-widget:impression-min");
    fireEvent.click(within(managed).getByRole("button", { name: "Minimize" }));
    expect(onHasTaskbarChange).toHaveBeenCalledWith(true);
  });

  it("opens a detached copy while the tab widget stays in place", () => {
    renderWithWindows(
      <>
        <WidgetActions widgetId="impression-1" title="Impression">
          <ImpressionBanner block={{ type: "impression", diagnosis: "NSTEMI", text: "detail" }} />
        </WidgetActions>
      </>,
    );

    expect(screen.getByTestId("report-impression")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("widget-detach-impression-1"));
    const managed = screen.getByTestId("managed-window-widget:impression-1");
    expect(within(managed).getByTestId("report-impression")).toBeInTheDocument();
    expect(screen.getAllByTestId("report-impression")).toHaveLength(2);
  });

  it("leaves the tab widget unchanged when the detached copy is closed", () => {
    renderWithWindows(
      <WidgetActions widgetId="impression-2" title="Impression">
        <ImpressionBanner block={{ type: "impression", diagnosis: "STEMI", text: "detail" }} />
      </WidgetActions>,
    );

    fireEvent.click(screen.getByTestId("widget-detach-impression-2"));
    const managed = screen.getByTestId("managed-window-widget:impression-2");
    fireEvent.click(within(managed).getByRole("button", { name: "Close" }));
    expect(screen.queryByTestId("managed-window-widget:impression-2")).not.toBeInTheDocument();
    expect(screen.getByTestId("report-impression")).toBeInTheDocument();
    expect(screen.getByText("STEMI")).toBeInTheDocument();
  });

  it("minimises to the taskbar and restores on click", () => {
    renderWithWindows(
      <WidgetActions widgetId="impression-3" title="Impression">
        <ImpressionBanner block={{ type: "impression", diagnosis: "Min test", text: "detail" }} />
      </WidgetActions>,
    );

    fireEvent.click(screen.getByTestId("widget-detach-impression-3"));
    const managed = screen.getByTestId("managed-window-widget:impression-3");
    fireEvent.click(within(managed).getByRole("button", { name: "Minimize" }));
    expect(screen.queryByTestId("managed-window-widget:impression-3")).not.toBeInTheDocument();
    expect(screen.getByTestId("window-taskbar")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("window-taskbar-item-widget:impression-3"));
    expect(screen.getByTestId("managed-window-widget:impression-3")).toBeInTheDocument();
  });

  it("uses the same breadcrumb labels as the active wiki tab", () => {
    const tab = wikiNavigateTab(
      wikiOpenTab(createWikiTabState(), { type: "diagnosis", id: "LCx", label: "LCx occlusion" }),
      "diagnosis:LCx",
      { type: "feature", id: "age", label: "Age" },
    ).tabs.find((entry) => entry.id === "diagnosis:LCx");
    expect(tab).toBeDefined();
    render(
      <WindowManagerProvider breadcrumbSegments={wikiHeaderBreadcrumb(tab!)} topInset={0}>
        <WidgetActions widgetId="impression-4" title="Impression">
          <ImpressionBanner block={{ type: "impression", diagnosis: "Crumb test", text: "detail" }} />
        </WidgetActions>
      </WindowManagerProvider>,
    );
    fireEvent.click(screen.getByTestId("widget-detach-impression-4"));
    expect(screen.getByTestId("floating-window-breadcrumb-0")).toHaveTextContent("Feature");
    expect(screen.getByTestId("floating-window-breadcrumb-1")).toHaveTextContent("Age");
  });

  it("maximises detached windows to the full viewport", () => {
    const originalInnerWidth = window.innerWidth;
    const originalInnerHeight = window.innerHeight;
    Object.defineProperty(window, "innerWidth", { configurable: true, value: 1200 });
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 900 });
    try {
      renderWithWindows(
        <WidgetActions widgetId="impression-5" title="Impression">
          <ImpressionBanner block={{ type: "impression", diagnosis: "Max test", text: "detail" }} />
        </WidgetActions>,
      );
      fireEvent.click(screen.getByTestId("widget-detach-impression-5"));
      const managed = screen.getByTestId("managed-window-widget:impression-5");
      fireEvent.click(within(managed).getByRole("button", { name: "Maximize" }));
      const expected = computeFullScreenMaximizedRect(8);
      expect(managed.style.left).toBe(`${expected.x}px`);
      expect(managed.style.top).toBe(`${expected.y}px`);
      expect(managed.style.width).toBe(`${expected.width}px`);
      expect(managed.style.height).toBe(`${expected.height}px`);
    } finally {
      Object.defineProperty(window, "innerWidth", { configurable: true, value: originalInnerWidth });
      Object.defineProperty(window, "innerHeight", { configurable: true, value: originalInnerHeight });
    }
  });
});

describe("FloatingWindow legacy users", () => {
  it("still renders center-mode controls for developer windows", () => {
    render(
      <FloatingWindow
        open
        title="Legacy"
        topInset={0}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onClose={vi.fn()}
      >
        Body
      </FloatingWindow>,
    );
    expect(screen.getByRole("button", { name: "Minimize" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Maximize" })).toBeInTheDocument();
    expect(screen.getByText("Body")).toBeInTheDocument();
  });
});

describe("WikiWorkspace with WindowManager", () => {
  it("wraps the shell without breaking tab bodies", () => {
    render(
      <WikiWorkspace
        state={createWikiTabState()}
        onStateChange={vi.fn()}
        panes={{
          report: <div data-testid="report-body">report</div>,
          signal: <div data-testid="signal-body">signal</div>,
          graph: <div data-testid="graph-body">graph</div>,
        }}
      />,
    );
    expect(screen.getByTestId("wiki-workspace")).toBeInTheDocument();
    expect(screen.getByTestId("signal-body")).toBeInTheDocument();
  });
});
