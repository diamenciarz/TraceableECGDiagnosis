import {
  contextFillColor,
  contextFillRatio,
  formatContextFill,
} from "../../utils/turnContext";

export function RetentionBar({
  kept,
  total,
  testId = "builder-retention",
}: {
  kept: number;
  total: number;
  testId?: string;
}) {
  if (total <= 0) {
    return null;
  }
  const title = `${kept} / ${total} in context`;
  return (
    <span className="builder-retention" title={title} data-testid={testId} aria-label={title}>
      <span className="builder-context-fill" aria-hidden="true">
        <span
          className="builder-context-fill-bar"
          style={{
            width: `${Math.round((kept / total) * 100)}%`,
            background: "#5ec8ff",
          }}
        />
      </span>
      <span className="builder-retention-count">{kept}/{total}</span>
    </span>
  );
}

export function ContextFillBar({
  promptTokens,
  contextLength,
  testId = "builder-context-fill",
}: {
  promptTokens: number;
  contextLength: number | null | undefined;
  testId?: string;
}) {
  const fill = contextFillRatio(promptTokens, contextLength);
  const title = formatContextFill(promptTokens, contextLength);
  return (
    <span
      className="builder-context-fill"
      title={title}
      data-testid={testId}
      aria-label={title}
    >
      <span
        className="builder-context-fill-bar"
        style={{
          width: `${Math.round((fill ?? 0) * 100)}%`,
          background: contextFillColor(fill),
        }}
      />
    </span>
  );
}