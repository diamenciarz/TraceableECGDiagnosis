/** App registers the history opener. The link only knows a run id. */

type InspectorOpener = (runId: string) => void;

let opener: InspectorOpener = () => {};

export function setInspectorOpener(next: InspectorOpener): void {
  opener = next;
}

export function openInspector(runId: string): void {
  const id = String(runId || "").trim();
  if (!id) {
    return;
  }
  opener(id);
}
