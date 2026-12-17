import { describe, expect, it } from "vitest";

import {
  MAXIMIZED_WINDOW_SPLIT_GAP_PX,
  PANE_SPLIT_WIDTH_PX,
  computeFullScreenMaximizedRect,
  computeLeftPaneMaximizedRect,
  computeMaximizedRect,
  maximizedInsetBesidePane,
  paneTrackWidth,
} from "../src/utils/windowGeometry";

describe("paneTrackWidth", () => {
  it("uses leftover after two 6px gutters and clamps the ratio to [0, 1]", () => {
    expect(paneTrackWidth(0.25, 1000)).toBe((1000 - 2 * PANE_SPLIT_WIDTH_PX) * 0.25);
    expect(paneTrackWidth(-1, 1000)).toBe(0);
    expect(paneTrackWidth(2, 1000)).toBe(1000 - 2 * PANE_SPLIT_WIDTH_PX);
    expect(paneTrackWidth(0.5, 0)).toBe(0);
  });
});

describe("maximizedInsetBesidePane", () => {
  it("clears the 6px vertical split plus a 4px gap", () => {
    const viewportWidth = 1000;
    const leftover = viewportWidth - 2 * PANE_SPLIT_WIDTH_PX;
    const paneWidth = leftover * 0.2;
    const inset = maximizedInsetBesidePane(0.2, viewportWidth);
    expect(inset).toBe(Math.round(paneWidth + PANE_SPLIT_WIDTH_PX + MAXIMIZED_WINDOW_SPLIT_GAP_PX));
    expect(inset).toBeGreaterThan(paneWidth + PANE_SPLIT_WIDTH_PX);
  });
});

describe("computeMaximizedRect", () => {
  it("sits between the side insets so vertical pane-splits stay uncovered", () => {
    const viewportWidth = 1000;
    const originalInnerWidth = window.innerWidth;
    const originalInnerHeight = window.innerHeight;
    Object.defineProperty(window, "innerWidth", { configurable: true, value: viewportWidth });
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 800 });
    try {
      const leftInset = maximizedInsetBesidePane(0.2, viewportWidth);
      const rightInset = maximizedInsetBesidePane(0.2, viewportWidth);
      const leftover = viewportWidth - 2 * PANE_SPLIT_WIDTH_PX;
      const leftPane = leftover * 0.2;
      const rightPane = leftover * 0.2;
      const leftSplitEnd = leftPane + PANE_SPLIT_WIDTH_PX;
      const rightSplitEnd = viewportWidth - rightPane;
      const rightSplitStart = rightSplitEnd - PANE_SPLIT_WIDTH_PX;
      const rect = computeMaximizedRect(8, leftInset, rightInset);
      expect(rect.x).toBe(leftInset);
      expect(rect.y).toBe(8);
      expect(rect.height).toBe(800 - 8);
      expect(rect.x + rect.width).toBe(viewportWidth - rightInset);
      expect(rect.x).toBeGreaterThanOrEqual(leftSplitEnd + MAXIMIZED_WINDOW_SPLIT_GAP_PX);
      expect(rect.x + rect.width).toBeLessThanOrEqual(rightSplitStart - MAXIMIZED_WINDOW_SPLIT_GAP_PX);
    } finally {
      Object.defineProperty(window, "innerWidth", { configurable: true, value: originalInnerWidth });
      Object.defineProperty(window, "innerHeight", { configurable: true, value: originalInnerHeight });
    }
  });
});

describe("computeMaximizedRect left+center", () => {
  it("fills from the left edge and leaves the right pane visible", () => {
    const viewportWidth = 1000;
    const originalInnerWidth = window.innerWidth;
    const originalInnerHeight = window.innerHeight;
    Object.defineProperty(window, "innerWidth", { configurable: true, value: viewportWidth });
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 800 });
    try {
      const rightInset = maximizedInsetBesidePane(0.28, viewportWidth);
      const rect = computeMaximizedRect(48, 0, rightInset);
      expect(rect.x).toBe(0);
      expect(rect.y).toBe(48);
      expect(rect.x + rect.width).toBe(viewportWidth - rightInset);
      expect(rect.width).toBeGreaterThan(viewportWidth * 0.5);
    } finally {
      Object.defineProperty(window, "innerWidth", { configurable: true, value: originalInnerWidth });
      Object.defineProperty(window, "innerHeight", { configurable: true, value: originalInnerHeight });
    }
  });
});

describe("computeFullScreenMaximizedRect", () => {
  it("covers the viewport below topInset", () => {
    const originalInnerWidth = window.innerWidth;
    const originalInnerHeight = window.innerHeight;
    Object.defineProperty(window, "innerWidth", { configurable: true, value: 1024 });
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 768 });
    try {
      expect(computeFullScreenMaximizedRect(12)).toEqual({
        x: 0,
        y: 12,
        width: 1024,
        height: 756,
      });
    } finally {
      Object.defineProperty(window, "innerWidth", { configurable: true, value: originalInnerWidth });
      Object.defineProperty(window, "innerHeight", { configurable: true, value: originalInnerHeight });
    }
  });
});

describe("computeLeftPaneMaximizedRect", () => {
  it("fills the left pane and stops 4px before the vertical split", () => {
    const viewportWidth = 1000;
    const originalInnerHeight = window.innerHeight;
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 800 });
    try {
      const paneWidth = paneTrackWidth(0.2, viewportWidth);
      const rect = computeLeftPaneMaximizedRect(8, paneWidth);
      expect(rect.x).toBe(0);
      expect(rect.y).toBe(8);
      expect(rect.height).toBe(800 - 8);
      expect(rect.width).toBe(Math.floor(paneWidth - MAXIMIZED_WINDOW_SPLIT_GAP_PX));
      expect(rect.x + rect.width).toBeLessThanOrEqual(paneWidth - MAXIMIZED_WINDOW_SPLIT_GAP_PX);
    } finally {
      Object.defineProperty(window, "innerHeight", { configurable: true, value: originalInnerHeight });
    }
  });
});
