import { useEffect, useMemo, useState } from "react";

import {
  fetchDatasetSplits,
  proposeDatasetSplit,
  saveDatasetSplit,
} from "../../services/evaluationApi";
import type { SplitColumnOption, SplitSummary } from "../../types";
import { formatApiError } from "../../utils/apiError";
import { useEvaluation } from "./state";

export const SPLIT_REMINDER = "Choose the held-out records before looking at their results.";

type SplitSelectorProps = {
  dataset: string;
};

function defaultColumn(
  summary: { split_field?: string | null; patient_id_column?: string | null } | undefined,
  listed: string,
): string {
  return summary?.split_field || summary?.patient_id_column || listed || "record_id";
}

export function SplitSelector({ dataset }: SplitSelectorProps) {
  const { state, actions } = useEvaluation();
  const summary = state.datasets.find((row) => row.name === dataset);
  const selected = state.evaluationSplits[dataset] ?? "";
  const warnings = state.splitSets.warnings.filter((row) => !row.dataset || row.dataset === dataset);
  const [versions, setVersions] = useState<SplitSummary[]>([]);
  const [columns, setColumns] = useState<SplitColumnOption[]>([]);
  const [listedDefault, setListedDefault] = useState("record_id");
  const [listingLoaded, setListingLoaded] = useState(false);
  const [editorOpen, setEditorOpen] = useState(false);
  const [column, setColumn] = useState("record_id");
  const [heldOutValues, setHeldOutValues] = useState<string[]>([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setListingLoaded(false);
    void fetchDatasetSplits(dataset)
      .then((payload) => {
        if (cancelled) {
          return;
        }
        setVersions(payload.splits ?? []);
        setColumns(payload.columns ?? []);
        setListedDefault(payload.default_column || "record_id");
        setListingLoaded(true);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(formatApiError(err));
          setListingLoaded(true);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [dataset]);

  useEffect(() => {
    if (!editorOpen) {
      return;
    }
    setColumn(defaultColumn(summary, listedDefault));
    setHeldOutValues([]);
  }, [editorOpen, listedDefault, summary]);

  const columnOptions = useMemo(() => {
    const names = columns.map((item) => item.name);
    const extras: string[] = [];
    const candidates: Array<string | null | undefined> = [
      summary?.split_field,
      summary?.patient_id_column,
      "record_id",
    ];
    for (const candidate of candidates) {
      if (candidate == null || candidate === "") {
        continue;
      }
      if (names.includes(candidate) || extras.includes(candidate)) {
        continue;
      }
      extras.push(candidate);
    }
    return [...columns, ...extras.map((name) => ({ name, values: [] as SplitColumnOption["values"] }))];
  }, [columns, summary]);

  const activeColumn = columnOptions.find((item) => item.name === column) ?? columnOptions[0];
  const selectedVersion = versions.find((row) => row.version === selected);
  const countsLabel = selectedVersion
    ? `tune ${selectedVersion.counts.tune} · held-out ${selectedVersion.counts.held_out}`
    : "no held-out records";

  async function handleSave() {
    setSaving(true);
    setError(null);
    try {
      const proposed = await proposeDatasetSplit(dataset, column, heldOutValues);
      const saved = await saveDatasetSplit(dataset, {
        tune: proposed.tune,
        held_out: proposed.held_out,
        made_from: proposed.made_from ?? { column, held_out_values: heldOutValues },
      });
      const listing = await fetchDatasetSplits(dataset);
      setVersions(listing.splits ?? []);
      setColumns(listing.columns ?? []);
      actions.selectSplit(dataset, saved.version);
      setEditorOpen(false);
    } catch (err: unknown) {
      setError(formatApiError(err));
    } finally {
      setSaving(false);
    }
  }

  function toggleValue(value: string) {
    setHeldOutValues((current) => (
      current.includes(value) ? current.filter((item) => item !== value) : [...current, value]
    ));
  }

  return (
    <div
      className="evaluation-split-slot"
      data-testid="evaluation-split-selector"
      data-dataset={dataset}
    >
      <label className="evaluation-split-select">
        Split
        {listingLoaded ? (
          <select
            data-testid="evaluation-split-version"
            aria-label={`Split for ${dataset}`}
            value={selected}
            onChange={(event) => {
              const value = event.target.value;
              if (
                value
                && value !== selected
                && !versions.some((row) => row.version === value)
              ) {
                return;
              }
              actions.selectSplit(dataset, value ? value : null);
            }}
          >
            <option value="">no held-out records</option>
            {versions.map((row) => (
              <option key={row.version} value={row.version}>
                {row.version}
                {row.note ? ` — ${row.note}` : ""}
                {` (${row.counts.tune}/${row.counts.held_out})`}
              </option>
            ))}
            {selected && !versions.some((row) => row.version === selected) ? (
              <option value={selected}>{selected}</option>
            ) : null}
          </select>
        ) : (
          <span aria-label={`Split for ${dataset}`}>{selected || "no held-out records"}</span>
        )}
      </label>
      <span className="evaluation-split-counts">{countsLabel}</span>
      <button
        type="button"
        className="signal-open-button"
        data-testid="evaluation-split-new"
        onClick={() => setEditorOpen((open) => !open)}
      >
        New split…
      </button>
      {warnings.map((warning) => (
        <p key={`${warning.code ?? "w"}-${warning.message}`} className="evaluation-split-warning">
          {warning.message}
        </p>
      ))}
      {editorOpen ? (
        <div className="evaluation-split-editor" data-testid="evaluation-split-editor">
          <p data-testid="evaluation-split-reminder">{SPLIT_REMINDER}</p>
          <label className="home-llm-field">
            Column
            <select
              data-testid="evaluation-split-column"
              value={column}
              onChange={(event) => {
                setColumn(event.target.value);
                setHeldOutValues([]);
              }}
            >
              {columnOptions.map((item) => (
                <option key={item.name} value={item.name}>{item.name}</option>
              ))}
            </select>
          </label>
          <div className="evaluation-split-chips" data-testid="evaluation-split-chips">
            {(activeColumn?.values ?? []).map((item) => (
              <label key={item.value} className="evaluation-split-chip">
                <input
                  type="checkbox"
                  checked={heldOutValues.includes(item.value)}
                  onChange={() => toggleValue(item.value)}
                  data-testid={`evaluation-split-chip-${item.value}`}
                />
                {item.value} ({item.count})
              </label>
            ))}
          </div>
          <button
            type="button"
            className="signal-open-button"
            data-testid="evaluation-split-save"
            disabled={saving}
            onClick={() => void handleSave()}
          >
            Save
          </button>
          {error ? <p className="evaluation-error">{error}</p> : null}
        </div>
      ) : null}
    </div>
  );
}
