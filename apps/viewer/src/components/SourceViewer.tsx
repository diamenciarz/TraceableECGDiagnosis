import { LiteratureTree, type LiteratureTreeProps } from "./literature/LiteratureTree";

export type { ComparePair } from "./literature/LiteratureTree";

export type SourceViewerProps = LiteratureTreeProps;

export function SourceViewer(props: SourceViewerProps) {
  return <LiteratureTree {...props} />;
}
