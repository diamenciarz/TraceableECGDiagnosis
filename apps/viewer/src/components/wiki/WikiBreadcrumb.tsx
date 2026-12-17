import type { WikiBreadcrumbSegment } from "./wikiHeaderBreadcrumb";

type WikiBreadcrumbProps = {
  segments: WikiBreadcrumbSegment[];
  testIdPrefix: "wiki" | "floating-window";
  onSegmentClick?: (index: number) => void;
};

export function WikiBreadcrumb({ segments, testIdPrefix, onSegmentClick }: WikiBreadcrumbProps) {
  if (!segments.length) {
    return null;
  }
  const navClass = testIdPrefix === "wiki" ? "wiki-breadcrumb" : "floating-window-breadcrumb";
  const itemClass = testIdPrefix === "wiki" ? "wiki-breadcrumb-item" : "floating-window-breadcrumb-item";
  const sepClass = testIdPrefix === "wiki" ? "wiki-breadcrumb-sep" : "floating-window-breadcrumb-sep";
  const linkClass = testIdPrefix === "wiki" ? "wiki-breadcrumb-link" : undefined;
  return (
    <nav
      className={navClass}
      aria-label={testIdPrefix === "wiki" ? "Wiki breadcrumb" : "Window breadcrumb"}
      data-testid={`${testIdPrefix}-breadcrumb`}
    >
      {segments.map((segment, index) => (
        <span key={`${segment.label}:${index}`} className={itemClass}>
          {index > 0 ? (
            <span className={sepClass} aria-hidden="true">
              ›
            </span>
          ) : null}
          {segment.target && onSegmentClick ? (
            <button
              type="button"
              className={linkClass}
              data-testid={`${testIdPrefix}-breadcrumb-${index}`}
              title={`Open ${segment.label}`}
              aria-label={`Open ${segment.label}`}
              onClick={() => onSegmentClick(index)}
            >
              {segment.label}
            </button>
          ) : (
            <span data-testid={`${testIdPrefix}-breadcrumb-${index}`}>{segment.label}</span>
          )}
        </span>
      ))}
    </nav>
  );
}
