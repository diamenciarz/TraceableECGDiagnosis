import type { MouseEvent, ReactNode } from "react";

import { useOpenSection } from "../context/SectionLinkContext";
import { parseSourceId } from "../utils/sourceId";

export function SectionIdLink({
  sectionId,
  children,
  className,
  testId,
}: {
  sectionId: string;
  children?: ReactNode;
  className?: string;
  testId?: string;
}) {
  const onOpen = useOpenSection();
  const id = String(sectionId || "").trim();
  const clickable = Boolean(onOpen && id && parseSourceId(id));
  if (!clickable) {
    return <>{children ?? id}</>;
  }
  return (
    <a
      href={`#section/${id}`}
      className={className ?? "builder-section-id-link"}
      data-testid={testId ?? `builder-section-id-link-${id}`}
      onClick={(event: MouseEvent<HTMLAnchorElement>) => {
        event.preventDefault();
        event.stopPropagation();
        onOpen?.(id);
      }}
    >
      {children ?? id}
    </a>
  );
}
