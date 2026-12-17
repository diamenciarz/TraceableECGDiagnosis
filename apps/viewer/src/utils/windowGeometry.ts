export type WindowRect = {
  x: number;
  y: number;
  width: number;
  height: number;
};

export function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

export function centerElementInScroller(target: HTMLElement, scroller: HTMLElement): void {
  const targetRect = target.getBoundingClientRect();
  const scrollerRect = scroller.getBoundingClientRect();
  const targetCenter = targetRect.top + targetRect.height / 2;
  const scrollerCenter = scrollerRect.top + scrollerRect.height / 2;
  const maxScroll = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
  const nextTop = clamp(scroller.scrollTop + (targetCenter - scrollerCenter), 0, maxScroll);
  if (typeof scroller.scrollTo === "function") {
    scroller.scrollTo({ top: nextTop, behavior: "smooth" });
    return;
  }
  scroller.scrollTop = nextTop;
}

export function computeInitialRect(
  topInset: number,
  viewportLeftInset: number,
  viewportRightInset: number,
  minWidth: number,
  minHeight: number,
): WindowRect {
  const leftInset = Math.max(0, Math.round(viewportLeftInset));
  const rightInset = Math.max(0, Math.round(viewportRightInset));
  const viewportWidth = Math.max(0, window.innerWidth - leftInset - rightInset);
  const availableHeight = Math.max(minHeight, window.innerHeight - topInset);
  const width = clamp(Math.round(viewportWidth * 0.4), minWidth, viewportWidth);
  const height = availableHeight;
  const x = Math.round(leftInset + (viewportWidth - width) / 2);
  const y = topInset;

  return { x, y, width, height };
}

export const PANE_SPLIT_WIDTH_PX = 6;
export const MAXIMIZED_WINDOW_SPLIT_GAP_PX = 4;

/** Width of a side pane track after the two 6px gutters. */
export function paneTrackWidth(paneRatio: number, viewportWidth: number): number {
  const leftover = Math.max(0, viewportWidth - 2 * PANE_SPLIT_WIDTH_PX);
  return leftover * Math.max(0, Math.min(1, paneRatio));
}

/** Inset past a side pane so a maximized window clears the vertical pane-split. */
export function maximizedInsetBesidePane(paneRatio: number, viewportWidth: number): number {
  const paneWidth = paneTrackWidth(paneRatio, viewportWidth);
  return Math.max(0, Math.round(paneWidth + PANE_SPLIT_WIDTH_PX + MAXIMIZED_WINDOW_SPLIT_GAP_PX));
}

/** Fill the viewport below `topInset` (clinician detached windows). */
export function computeFullScreenMaximizedRect(topInset: number): WindowRect {
  return {
    x: 0,
    y: topInset,
    width: window.innerWidth,
    height: Math.max(0, window.innerHeight - topInset),
  };
}

export function computeMaximizedRect(
  topInset: number,
  maximizedLeftInset: number,
  maximizedRightInset: number,
): WindowRect {
  const leftInset = Math.max(0, Math.round(maximizedLeftInset));
  const rightInset = Math.max(0, Math.round(maximizedRightInset));
  const availableWidth = Math.max(0, window.innerWidth - leftInset - rightInset);

  return {
    x: leftInset,
    y: topInset,
    width: availableWidth,
    height: Math.max(0, window.innerHeight - topInset),
  };
}

/** Fill the left pane, stopping 4px before the vertical split like Source Viewer. */
export function computeLeftPaneMaximizedRect(
  topInset: number,
  leftPaneWidth: number,
): WindowRect {
  const width = Math.max(0, Math.floor(leftPaneWidth - MAXIMIZED_WINDOW_SPLIT_GAP_PX));
  return {
    x: 0,
    y: topInset,
    width,
    height: Math.max(0, window.innerHeight - topInset),
  };
}
