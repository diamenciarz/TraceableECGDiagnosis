type PaneLoadingBarProps = {
  label: string;
  testId?: string;
  compact?: boolean;
};

export function PaneLoadingBar({
  label,
  testId = "pane-loading-bar",
  compact = false,
}: PaneLoadingBarProps) {
  return (
    <div
      className={`pane-loading ${compact ? "is-compact" : ""}`}
      data-testid={testId}
      role="status"
      aria-live="polite"
      aria-busy="true"
    >
      <p className="pane-loading-label">{label}</p>
      <div className="pane-loading-track" aria-hidden="true">
        <span className="pane-loading-fill" />
      </div>
    </div>
  );
}
