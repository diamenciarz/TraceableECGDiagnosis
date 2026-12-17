import type { ReactNode } from "react";

type AiTextProps = {
  children: ReactNode;
  /** Clinician mode shows the yellow border and AI label; developer mode does not. */
  marked?: boolean;
};

export function AiText({ children, marked = true }: AiTextProps) {
  if (!marked) {
    return <>{children}</>;
  }
  return (
    <div className="ai-text" data-testid="ai-text">
      <span
        className="ai-text-label"
        title="Written by the model; numbers checked against the record"
      >
        AI
      </span>
      <div className="ai-text-body">{children}</div>
    </div>
  );
}
