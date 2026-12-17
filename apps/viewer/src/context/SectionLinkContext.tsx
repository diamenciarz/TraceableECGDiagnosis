import { createContext, useContext } from "react";

export type OpenSectionHandler = (sectionId: string) => void;

export const SectionLinkContext = createContext<OpenSectionHandler | null>(null);

export function useOpenSection(): OpenSectionHandler | null {
  return useContext(SectionLinkContext);
}
