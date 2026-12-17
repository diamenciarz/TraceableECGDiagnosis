/** Panels report unsaved input here. Navigate and popstate ask once, with no per-panel cases. */

const reporters = new Set<() => boolean>();

export const DISCARD_UNSAVED_PROMPT = "Discard unsaved input?";

export function registerUnsavedReporter(isDirty: () => boolean): () => void {
  reporters.add(isDirty);
  return () => {
    reporters.delete(isDirty);
  };
}

export function hasUnsavedInput(): boolean {
  for (const reporter of reporters) {
    if (reporter()) {
      return true;
    }
  }
  return false;
}

export function confirmDiscardUnsaved(ask?: () => boolean): boolean {
  if (!hasUnsavedInput()) {
    return true;
  }
  const prompt = ask ?? (() => window.confirm(DISCARD_UNSAVED_PROMPT));
  return prompt();
}

export function resetUnsavedInputForTests(): void {
  reporters.clear();
}
