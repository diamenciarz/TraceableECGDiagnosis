import type { ReactNode } from "react";

type QuoteChipProps = {
  children: ReactNode;
  className?: string;
  clickable?: boolean;
  title?: string;
  "aria-expanded"?: boolean;
  "data-testid"?: string;
  onClick?: () => void;
};

export function QuoteChip({
  children,
  className,
  clickable = true,
  title,
  "aria-expanded": ariaExpanded,
  "data-testid": testId,
  onClick,
}: QuoteChipProps) {
  const classes = ["node-history-quote-chip", className].filter(Boolean).join(" ");
  if (!clickable) {
    return (
      <span className={classes} title={title} data-testid={testId}>
        {children}
      </span>
    );
  }
  return (
    <button
      type="button"
      className={classes}
      title={title}
      aria-expanded={ariaExpanded}
      data-testid={testId}
      onClick={onClick}
    >
      {children}
    </button>
  );
}
