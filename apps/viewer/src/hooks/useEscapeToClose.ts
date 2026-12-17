import { useEffect, useRef } from "react";

type EscapeHandler = () => void;

type EscapeEntry = {
  handler: EscapeHandler;
  priority: number;
};

const stack: EscapeEntry[] = [];
let attached = false;

/** Windows, dialogs, and other chrome. */
export const ESCAPE_PRIORITY_WINDOW = 0;
/** Search popups sit above windows so one Esc never closes both. */
export const ESCAPE_PRIORITY_POPUP = 1;

function dispatch(event: KeyboardEvent) {
  if (event.key !== "Escape") {
    return;
  }
  let best: EscapeEntry | undefined;
  for (const entry of stack) {
    if (!best || entry.priority >= best.priority) {
      best = entry;
    }
  }
  if (!best) {
    return;
  }
  event.preventDefault();
  event.stopPropagation();
  event.stopImmediatePropagation();
  best.handler();
}

/** Close the topmost popup on Escape, even when focus is in an input. */
export function useEscapeToClose(
  enabled: boolean,
  onClose: () => void,
  priority: number = ESCAPE_PRIORITY_WINDOW,
) {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!enabled) {
      return;
    }
    const entry: EscapeEntry = {
      handler: () => onCloseRef.current(),
      priority,
    };
    stack.push(entry);
    if (!attached) {
      window.addEventListener("keydown", dispatch, true);
      attached = true;
    }
    return () => {
      const index = stack.lastIndexOf(entry);
      if (index >= 0) {
        stack.splice(index, 1);
      }
      if (stack.length === 0 && attached) {
        window.removeEventListener("keydown", dispatch, true);
        attached = false;
      }
    };
  }, [enabled, priority]);
}
