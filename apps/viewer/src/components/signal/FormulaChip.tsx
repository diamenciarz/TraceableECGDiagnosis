import type { ReactNode } from "react";

import type { FormulaEnv } from "../../utils/formulaHighlight";
import { formulaHighlightSpans } from "../../utils/formulaHighlight";

type FormulaChipProps = {
  formula: string;
  values: FormulaEnv;
};

export function FormulaChip({ formula, values }: FormulaChipProps) {
  const spans = formulaHighlightSpans(formula, values);
  return (
    <span className="signal-trace-chip signal-trace-chip-formula">
      formula:{" "}
      {spans && spans.length > 0 ? renderHighlightedFormula(formula, spans) : formula}
    </span>
  );
}

function renderHighlightedFormula(
  formula: string,
  spans: NonNullable<ReturnType<typeof formulaHighlightSpans>>,
) {
  const parts: ReactNode[] = [];
  let cursor = 0;
  spans.forEach((span, index) => {
    const start = Math.max(span.start, cursor);
    const end = Math.max(start, span.end);
    if (start > cursor) {
      parts.push(<span key={`plain-${cursor}`}>{formula.slice(cursor, start)}</span>);
    }
    if (end > start) {
      const state = span.missing ? "missing" : span.truth ? "true" : "false";
      parts.push(
        <span
          key={`truth-${index}-${start}`}
          className={
            state === "true"
              ? "signal-formula-true"
              : state === "missing"
                ? "signal-formula-missing"
                : "signal-formula-false"
          }
          data-formula-truth={state}
          data-formula-kind={span.kind}
        >
          {formula.slice(start, end)}
        </span>,
      );
    }
    cursor = Math.max(cursor, end);
  });
  if (cursor < formula.length) {
    parts.push(<span key={`plain-${cursor}`}>{formula.slice(cursor)}</span>);
  }
  return parts;
}
