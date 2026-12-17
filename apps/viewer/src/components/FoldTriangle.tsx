type FoldTriangleProps = {
  expanded: boolean;
};

export function FoldTriangle({ expanded }: FoldTriangleProps) {
  return (
    <svg className="fold-triangle" viewBox="0 0 10 10" aria-hidden="true" focusable="false">
      {expanded ? (
        <polygon points="1.5,2.5 8.5,2.5 5,8" />
      ) : (
        <polygon points="2.5,1.5 8,5 2.5,8.5" />
      )}
    </svg>
  );
}
