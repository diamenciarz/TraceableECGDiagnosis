import { forwardRef, type ReactNode } from "react";

import { SearchCombobox, type SearchComboboxOption } from "./kit/SearchCombobox";

type SearchCandidate = { id: string; label: string; color: string };

type SearchPanelProps = {
  value: string;
  onChange: (value: string) => void;
  onClear: () => void;
  status: string;
  toolbar?: ReactNode;
  options?: SearchComboboxOption[];
  onRequestContentFocus?: () => void;
};

type SearchCandidateListProps = {
  candidates: SearchCandidate[];
  onCandidateClick: (nodeId: string) => void;
  onCandidateDoubleClick?: (nodeId: string) => void;
  onCandidateMiddleClick?: (nodeId: string) => void;
};

export function searchCandidatesToOptions(
  candidates: SearchCandidate[],
  onCandidateClick: (nodeId: string) => void,
  onCandidateDoubleClick?: (nodeId: string) => void,
  onCandidateMiddleClick?: (nodeId: string) => void,
): SearchComboboxOption[] {
  return candidates.map((candidate) => ({
    id: candidate.id,
    className: "search-candidate-chip",
    style: { backgroundColor: candidate.color },
    title: candidate.label,
    content: candidate.label,
    onActivate: () => onCandidateClick(candidate.id),
    onDoubleClick: onCandidateDoubleClick
      ? () => onCandidateDoubleClick(candidate.id)
      : undefined,
    onMiddleClick: onCandidateMiddleClick
      ? () => onCandidateMiddleClick(candidate.id)
      : undefined,
  }));
}

export function SearchCandidateList({
  candidates,
  onCandidateClick,
  onCandidateDoubleClick,
  onCandidateMiddleClick,
}: SearchCandidateListProps) {
  return (
    <SearchCombobox
      value=""
      onChange={() => undefined}
      inputLabel="Search graph nodes"
      status=""
      mode="jump"
      resultsDisplay="inline"
      options={searchCandidatesToOptions(
        candidates,
        onCandidateClick,
        onCandidateDoubleClick,
        onCandidateMiddleClick,
      )}
      listLabel="Graph search results"
      listTestId="search-candidate-list"
      listClassName="search-candidate-list"
      autoOpenOnFocus={false}
      escapeEnabled={false}
      closeOnActivate={false}
    />
  );
}

export const SearchPanel = forwardRef<HTMLInputElement, SearchPanelProps>(
  function SearchPanel(
    {
      value,
      onChange,
      onClear,
      status,
      toolbar,
      options = [],
      onRequestContentFocus,
    },
    inputRef,
  ) {
    return (
      <SearchCombobox
        ref={inputRef}
        className="graph-search-bar"
        value={value}
        onChange={onChange}
        onClear={onClear}
        placeholder="Search by id, label, type..."
        inputLabel="Search graph nodes"
        status={status}
        statusTestId="search-status"
        mode="jump"
        resultsDisplay="inline"
        toolbar={toolbar}
        toolbarLabel="Graph search filters"
        options={options}
        emptyContent={<></>}
        listLabel="Graph search results"
        listTestId="search-candidate-list"
        listClassName="search-candidate-list"
        onRequestContentFocus={onRequestContentFocus}
        autoOpenOnFocus={false}
        escapeEnabled={false}
        closeOnActivate={false}
      />
    );
  },
);
