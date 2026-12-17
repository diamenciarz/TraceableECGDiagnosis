import { openInspector } from "./inspectorNavigation";

/** Run id in, link out. Renders nothing when there is no run. */
export function OpenInInspectorLink({ runId }: { runId: string | null | undefined }) {
  const id = String(runId || "").trim();
  if (!id) {
    return null;
  }
  return (
    <button
      type="button"
      className="signal-open-button open-in-inspector"
      data-testid="open-in-inspector"
      onClick={() => openInspector(id)}
    >
      Open in inspector
    </button>
  );
}
