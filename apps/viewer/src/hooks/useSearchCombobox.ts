import {
  useCallback,
  useEffect,
  useId,
  useRef,
  type FocusEvent as ReactFocusEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type MutableRefObject,
  type RefObject,
} from "react";

import { ESCAPE_PRIORITY_POPUP, useEscapeToClose } from "./useEscapeToClose";

/**
 * WAI-ARIA APG select-only combobox PageUp/PageDown step
 * (https://www.w3.org/WAI/ARIA/apg/patterns/combobox/examples/combobox-select-only/).
 */
export const COMBOBOX_PAGE_STEP = 10;

export type SearchComboboxMode = "jump" | "filter";
export type SearchComboboxResultsDisplay = "popup" | "inline";

export function searchComboboxOptionId(listId: string, index: number): string {
  return `${listId}-option-${index}`;
}

export function stepSearchComboboxIndex(
  from: number | null,
  delta: number,
  optionCount: number,
): number | null {
  if (optionCount <= 0) {
    return null;
  }
  const last = optionCount - 1;
  if (from == null) {
    if (delta <= 0) {
      return null;
    }
    return Math.min(last, Math.max(0, -1 + delta));
  }
  const next = from + delta;
  if (next < 0) {
    return null;
  }
  return Math.min(last, next);
}

export type UseSearchComboboxOptions = {
  optionCount: number;
  mode: SearchComboboxMode;
  resultsDisplay: SearchComboboxResultsDisplay;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  activeIndex: number | null;
  onActiveIndexChange: (index: number | null) => void;
  onActivate: (index: number) => void;
  inputRef: RefObject<HTMLInputElement | null>;
  containerRef: RefObject<HTMLElement | null>;
  escapeEnabled?: boolean;
  onRequestContentFocus?: () => void;
  listId?: string;
};

export type UseSearchComboboxResult = {
  listId: string;
  activeDescendantId: string | undefined;
  optionId: (index: number) => string;
  onInputKeyDown: (event: ReactKeyboardEvent<HTMLInputElement>) => void;
  onContainerFocusOut: (event: ReactFocusEvent<HTMLElement>) => void;
  onContainerPointerDown: () => void;
  pointerDownInsideRef: MutableRefObject<boolean>;
  close: (blur?: boolean) => void;
};

export function useSearchCombobox({
  optionCount,
  mode,
  resultsDisplay,
  open,
  onOpenChange,
  activeIndex,
  onActiveIndexChange,
  onActivate,
  inputRef,
  containerRef,
  escapeEnabled = true,
  onRequestContentFocus,
  listId: listIdProp,
}: UseSearchComboboxOptions): UseSearchComboboxResult {
  const generatedId = useId();
  const listId = listIdProp || `search-combobox-${generatedId.replace(/:/g, "")}`;
  const pointerDownInsideRef = useRef(false);
  const openRef = useRef(open);
  const activeIndexRef = useRef(activeIndex);
  const optionCountRef = useRef(optionCount);
  const modeRef = useRef(mode);
  openRef.current = open;
  activeIndexRef.current = activeIndex;
  optionCountRef.current = optionCount;
  modeRef.current = mode;

  const close = useCallback((blur = false) => {
    onOpenChange(false);
    onActiveIndexChange(null);
    if (blur) {
      inputRef.current?.blur();
      onRequestContentFocus?.();
    }
  }, [inputRef, onActiveIndexChange, onOpenChange, onRequestContentFocus]);

  const openPopup = useCallback(() => {
    onOpenChange(true);
  }, [onOpenChange]);

  useEffect(() => {
    if (!open) {
      return;
    }
    if (optionCount <= 0) {
      onActiveIndexChange(null);
      return;
    }
    if (mode === "jump") {
      const current = activeIndexRef.current;
      if (current == null || current >= optionCount) {
        onActiveIndexChange(0);
      }
      return;
    }
    const current = activeIndexRef.current;
    if (current != null && current >= optionCount) {
      onActiveIndexChange(optionCount - 1);
    }
  }, [mode, onActiveIndexChange, open, optionCount]);

  useEffect(() => {
    function onPointerUp() {
      pointerDownInsideRef.current = false;
    }
    window.addEventListener("pointerup", onPointerUp, true);
    window.addEventListener("pointercancel", onPointerUp, true);
    return () => {
      window.removeEventListener("pointerup", onPointerUp, true);
      window.removeEventListener("pointercancel", onPointerUp, true);
    };
  }, []);

  const popupOpen = open && resultsDisplay === "popup";
  useEscapeToClose(
    escapeEnabled && popupOpen,
    () => {
      close(true);
    },
    ESCAPE_PRIORITY_POPUP,
  );

  const move = useCallback((delta: number) => {
    const next = stepSearchComboboxIndex(
      activeIndexRef.current,
      delta,
      optionCountRef.current,
    );
    onActiveIndexChange(next);
  }, [onActiveIndexChange]);

  const onInputKeyDown = useCallback((event: ReactKeyboardEvent<HTMLInputElement>) => {
    const alt = event.altKey;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (alt) {
        openPopup();
        return;
      }
      if (!openRef.current) {
        openPopup();
        return;
      }
      move(1);
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      if (alt) {
        if (openRef.current && resultsDisplay === "popup") {
          close();
        }
        return;
      }
      if (!openRef.current) {
        openPopup();
        return;
      }
      move(-1);
      return;
    }
    if (event.key === "PageDown") {
      event.preventDefault();
      if (!openRef.current) {
        openPopup();
      }
      move(COMBOBOX_PAGE_STEP);
      return;
    }
    if (event.key === "PageUp") {
      event.preventDefault();
      if (!openRef.current) {
        openPopup();
        return;
      }
      move(-COMBOBOX_PAGE_STEP);
      return;
    }
    if (event.key === "Enter") {
      if (!openRef.current) {
        return;
      }
      const index = activeIndexRef.current;
      if (index == null) {
        return;
      }
      event.preventDefault();
      onActivate(index);
      return;
    }
    if (event.key === "Tab") {
      if (event.shiftKey) {
        return;
      }
      if (openRef.current && resultsDisplay === "popup") {
        close();
      }
    }
  }, [close, move, onActivate, openPopup, resultsDisplay]);

  const onContainerFocusOut = useCallback((event: ReactFocusEvent<HTMLElement>) => {
    if (resultsDisplay !== "popup") {
      return;
    }
    if (pointerDownInsideRef.current) {
      return;
    }
    const next = event.relatedTarget;
    if (next instanceof Node && containerRef.current?.contains(next)) {
      return;
    }
    close();
  }, [close, containerRef, resultsDisplay]);

  const onContainerPointerDown = useCallback(() => {
    pointerDownInsideRef.current = true;
  }, []);

  const optionId = useCallback(
    (index: number) => searchComboboxOptionId(listId, index),
    [listId],
  );

  const activeDescendantId =
    open && activeIndex != null && activeIndex >= 0 && activeIndex < optionCount
      ? optionId(activeIndex)
      : undefined;

  return {
    listId,
    activeDescendantId,
    optionId,
    onInputKeyDown,
    onContainerFocusOut,
    onContainerPointerDown,
    pointerDownInsideRef,
    close,
  };
}
