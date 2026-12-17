import { useMemo, useRef, useState } from "react";

import { SearchCombobox, type SearchComboboxOption } from "../kit/SearchCombobox";
import { StarIcon } from "./StarIcon";

export type ModelChoice = {
  id: string;
  name: string;
  favorite: boolean;
  /** Optional extra line, e.g. pricing. */
  meta?: string;
};

type ModelComboboxProps = {
  label: string;
  value: string;
  options: ModelChoice[];
  onChange: (id: string) => void;
};

export function ModelCombobox({ label, value, options, onChange }: ModelComboboxProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) {
      return options;
    }
    return options.filter((item) => {
      const hay = `${item.name} ${item.id} ${item.meta ?? ""}`.toLowerCase();
      return hay.includes(needle);
    });
  }, [options, query]);

  const favorites = filtered.filter((item) => item.favorite);
  const rest = filtered.filter((item) => !item.favorite);
  const ordered = [...favorites, ...rest];
  const selected = options.find((item) => item.id === value);
  const display = selected?.name || value || "Select a model";

  function pick(id: string) {
    onChange(id);
    setOpen(false);
    setQuery("");
  }

  const comboboxOptions = useMemo<SearchComboboxOption[]>(() => {
    return ordered.map((item) => ({
      id: item.id,
      className: `home-combobox-option${item.favorite ? " is-favorite" : ""}`,
      ariaLabel: item.name,
      content: (
        <>
          <StarIcon filled={item.favorite} />
          <span className="home-combobox-option-copy">
            <span className="home-model-name">{item.name}</span>
            <span className="home-model-id">{item.id}</span>
            {item.meta ? <span className="home-model-meta">{item.meta}</span> : null}
          </span>
        </>
      ),
      onActivate: () => pick(item.id),
    }));
  }, [ordered]);

  return (
    <SearchCombobox
      ref={inputRef}
      className="home-combobox"
      value={open ? query : display}
      onChange={(next) => {
        setQuery(next);
        setOpen(true);
      }}
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (!next) {
          setQuery("");
        }
      }}
      placeholder={display}
      inputLabel={label}
      mode="filter"
      resultsDisplay="popup"
      options={comboboxOptions}
      emptyContent={<p className="home-llm-note">No models match.</p>}
      listLabel={label}
      listClassName="home-combobox-menu home-combobox-options"
      closeOnActivate
      autoOpenOnFocus
      showClear={false}
    />
  );
}
