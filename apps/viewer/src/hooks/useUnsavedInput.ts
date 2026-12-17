import { useEffect, useRef } from "react";

import { registerUnsavedReporter } from "../unsavedInput";

/** Register this panel's dirty flag with the app-wide unsaved-input check. */
export function useUnsavedInput(dirty: boolean): void {
  const dirtyRef = useRef(dirty);
  dirtyRef.current = dirty;
  useEffect(() => {
    return registerUnsavedReporter(() => dirtyRef.current);
  }, []);
}
