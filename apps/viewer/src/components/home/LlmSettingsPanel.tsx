import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  fetchLlmModels,
  fetchLlmSettings,
  saveLlmSettings,
  type LlmCatalogModel,
  type LlmSettings,
  type LlmUseCase,
} from "../../services/api";
import { formatApiError, formatLlmCatalogError, type LlmCatalogNotice } from "../../utils/apiError";
import { SearchCombobox, type SearchComboboxOption } from "../kit/SearchCombobox";
import { ModelCombobox, type ModelChoice } from "./ModelCombobox";
import { ModelCatalogDescription, OpenRouterCatalogLink } from "./ModelCatalogDescription";
import { SOURCE_VISION_ID, SourceVisionUseCase } from "./SourceVisionUseCase";
import { StarIcon } from "./StarIcon";

type Provider = "openrouter" | "local";
type SortKey = "name" | "context" | "price";

function formatContext(value: number | null): string {
  if (!value) {
    return "—";
  }
  if (value >= 1000) {
    return `${Math.round(value / 1000)}k`;
  }
  return String(value);
}

function formatPrice(value: number | null): string {
  if (value == null) {
    return "—";
  }
  if (value === 0) {
    return "free";
  }
  if (value < 0.01) {
    return `$${value.toFixed(4)}/M`;
  }
  return `$${value.toFixed(2)}/M`;
}

function orderedChoices(
  models: LlmCatalogModel[],
  favorites: string[],
  current: string,
): ModelChoice[] {
  const byId = new Map(models.map((item) => [item.id, item]));
  const seen = new Set<string>();
  const out: ModelChoice[] = [];
  for (const id of favorites) {
    if (seen.has(id)) {
      continue;
    }
    const row = byId.get(id);
    out.push({ id, name: row?.name || id, favorite: true });
    seen.add(id);
  }
  if (current && !seen.has(current)) {
    const row = byId.get(current);
    out.push({ id: current, name: row?.name || current, favorite: false });
    seen.add(current);
  }
  for (const item of models) {
    if (seen.has(item.id)) {
      continue;
    }
    out.push({ id: item.id, name: item.name || item.id, favorite: false });
    seen.add(item.id);
  }
  return out;
}

function ModelCatalogRow({
  item,
  favorited,
  selected,
  onToggleFavorite,
  onSelect,
}: {
  item: LlmCatalogModel;
  favorited: boolean;
  selected: boolean;
  onToggleFavorite: () => void;
  onSelect: () => void;
}) {
  return (
    <div
      className={`home-model-row ${selected ? "is-active" : ""}`}
    >
      <button
        type="button"
        className={`home-model-star ${favorited ? "is-on" : ""}`}
        aria-pressed={favorited}
        aria-label={favorited ? `Remove ${item.name} from favorites` : `Add ${item.name} to favorites`}
        data-testid={`llm-favorite-${item.id}`}
        onClick={onToggleFavorite}
      >
        <StarIcon filled={favorited} />
      </button>
      <button
        type="button"
        className="home-model-pick"
        onClick={onSelect}
      >
        <span className="home-model-name">{item.name}</span>
        <span className="home-model-id">{item.id}</span>
        <span className="home-model-meta">
          {formatContext(item.context_length)}
          {" · "}
          in {formatPrice(item.pricing_prompt_per_million)}
          {" · "}
          out {formatPrice(item.pricing_completion_per_million)}
        </span>
      </button>
    </div>
  );
}

function isVisionUse(useCase: LlmUseCase | undefined, id: string): boolean {
  return useCase?.catalog === "vision" || id === SOURCE_VISION_ID;
}

function persistPayload(next: LlmSettings) {
  const visionIds = new Set(
    next.use_cases.filter((item) => isVisionUse(item, item.id)).map((item) => item.id),
  );
  return {
    provider: next.provider,
    local_base: next.local_base,
    local_api_key: next.local_api_key,
    default_model:
      next.default_model
      || Object.entries(next.models).find(([key, value]) => key !== SOURCE_VISION_ID && !visionIds.has(key) && value)?.[1]
      || "",
    models: next.models,
    favorites: next.favorites ?? [],
    embedding_model: next.embedding_model ?? "",
  };
}

export function LlmSettingsPanel() {
  const [settings, setSettings] = useState<LlmSettings | null>(null);
  const [models, setModels] = useState<LlmCatalogModel[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState<SortKey>("name");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [catalogError, setCatalogError] = useState<LlmCatalogNotice | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [visionReload, setVisionReload] = useState(0);
  const persistSeq = useRef(0);

  const persist = useCallback(async (next: LlmSettings): Promise<boolean> => {
    const seq = ++persistSeq.current;
    setSettings(next);
    setSaveError(null);
    try {
      const saved = await saveLlmSettings(persistPayload(next));
      if (seq !== persistSeq.current) {
        return false;
      }
      setSettings({ ...saved, favorites: saved.favorites ?? next.favorites ?? [] });
      return true;
    } catch (error: unknown) {
      if (seq !== persistSeq.current) {
        return false;
      }
      setSaveError(formatApiError(error));
      return false;
    }
  }, []);

  async function loadCatalog(next: LlmSettings) {
    setCatalogLoading(true);
    setCatalogError(null);
    try {
      const catalog = await fetchLlmModels({
        provider: next.provider,
        base_url: next.provider === "local" ? next.local_base : next.openrouter_base,
        api_key: next.provider === "local" ? next.local_api_key : undefined,
      });
      setModels(catalog.models);
      setSelectedId((current) => (
        current && catalog.models.some((item) => item.id === current)
          ? current
          : catalog.models[0]?.id ?? ""
      ));
    } catch (error: unknown) {
      setModels([]);
      setCatalogError(formatLlmCatalogError(error));
    } finally {
      setCatalogLoading(false);
    }
  }

  useEffect(() => {
    let cancelled = false;
    void fetchLlmSettings()
      .then(async (payload) => {
        if (cancelled) {
          return;
        }
        const next = { ...payload, favorites: payload.favorites ?? [] };
        setSettings(next);
        setVisionReload(1);
        await loadCatalog(next);
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setLoadError(formatApiError(error));
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const selected = models.find((item) => item.id === selectedId) ?? null;
  const filtered = useMemo(() => {
    const needle = search.trim().toLowerCase();
    const rows = needle
      ? models.filter((item) => {
        const hay = `${item.name} ${item.id} ${item.description}`.toLowerCase();
        return hay.includes(needle);
      })
      : models;
    const copy = [...rows];
    copy.sort((left, right) => {
      if (sort === "context") {
        return (right.context_length ?? 0) - (left.context_length ?? 0);
      }
      if (sort === "price") {
        const leftPrice = left.pricing_prompt_per_million ?? Number.POSITIVE_INFINITY;
        const rightPrice = right.pricing_prompt_per_million ?? Number.POSITIVE_INFINITY;
        return leftPrice - rightPrice;
      }
      return left.name.localeCompare(right.name);
    });
    const favoriteSet = new Set(settings?.favorites ?? []);
    return {
      favorites: copy.filter((item) => favoriteSet.has(item.id)),
      rest: copy.filter((item) => !favoriteSet.has(item.id)),
    };
  }, [models, search, sort, settings?.favorites]);

  if (loadError) {
    return <p className="home-llm-error">{loadError}</p>;
  }
  if (!settings) {
    return <p className="home-llm-note">Loading LLM settings…</p>;
  }
  const activeSettings = settings;

  const favoriteIds = activeSettings.favorites ?? [];

  async function setProvider(provider: Provider) {
    const next: LlmSettings = { ...activeSettings, provider };
    await persist(next);
    setVisionReload((value) => value + 1);
    void loadCatalog(next);
  }

  function toggleFavorite(modelId: string) {
    if (!modelId) {
      return;
    }
    const currentFavs = activeSettings.favorites ?? [];
    const favorites = currentFavs.includes(modelId)
      ? currentFavs.filter((id) => id !== modelId)
      : [...currentFavs, modelId];
    void persist({ ...activeSettings, favorites });
  }

  function setUseCaseModel(useCase: string, model: string) {
    const row = activeSettings.use_cases.find((item) => item.id === useCase);
    void persist({
      ...activeSettings,
      models: { ...activeSettings.models, [useCase]: model },
      default_model: activeSettings.default_model || (isVisionUse(row, useCase) ? "" : model),
    });
  }

  return (
    <div className="home-llm" data-testid="home-llm-settings">
      <section className="home-llm-card">
        <h3>LLM provider</h3>
        <p className="home-llm-note">
          Pick OpenRouter or a local OpenAI-compatible server, then assign a model to each
          job. The list below is every independent LLM use in the app. OpenRouter keys stay
          in <code>.env</code>.
        </p>
        <div className="home-provider-row" role="group" aria-label="LLM provider">
          <button
            type="button"
            className={`signal-open-button ${settings.provider === "openrouter" ? "is-active" : ""}`}
            aria-pressed={settings.provider === "openrouter"}
            data-testid="llm-provider-openrouter"
            onClick={() => { void setProvider("openrouter"); }}
          >
            OpenRouter
          </button>
          <button
            type="button"
            className={`signal-open-button ${settings.provider === "local" ? "is-active" : ""}`}
            aria-pressed={settings.provider === "local"}
            data-testid="llm-provider-local"
            onClick={() => { void setProvider("local"); }}
          >
            Local GPU
          </button>
        </div>
        {settings.provider === "openrouter" ? (
          <p className="home-llm-note" data-testid="llm-openrouter-status">
            Base {settings.openrouter_base}. API key {settings.openrouter_key_set ? "is set in .env" : "is missing from .env (API_KEY)"}.
          </p>
        ) : (
          <div className="home-local-fields">
            <label className="home-llm-field">
              Base URL
              <input
                value={settings.local_base}
                onChange={(event) => {
                  void persist({ ...settings, local_base: event.target.value });
                }}
                spellCheck={false}
                data-testid="llm-local-base"
              />
            </label>
            <label className="home-llm-field">
              API key
              <input
                value={settings.local_api_key}
                onChange={(event) => {
                  void persist({ ...settings, local_api_key: event.target.value });
                }}
                spellCheck={false}
                data-testid="llm-local-key"
              />
            </label>
            <p className="home-llm-note">
              OpenAI-compatible servers: Ollama <code>http://127.0.0.1:11434/v1</code> (key can be
              <code>ollama</code>), LM Studio <code>http://127.0.0.1:1234/v1</code>, llama.cpp
              <code>http://127.0.0.1:8080/v1</code>, vLLM <code>http://127.0.0.1:8000/v1</code>
              (pick a port other than this viewer API). The client sends a key even when the
              server ignores it.
            </p>
            <button
              type="button"
              className="signal-open-button"
              data-testid="llm-fetch-models"
              onClick={() => void loadCatalog(settings)}
              disabled={catalogLoading}
            >
              Fetch models
            </button>
          </div>
        )}
        <label className="home-llm-field">
          Embedding model
          <input
            value={settings.embedding_model ?? ""}
            onChange={(event) => {
              void persist({ ...settings, embedding_model: event.target.value });
            }}
            spellCheck={false}
            placeholder={settings.provider === "openrouter" ? "openai/text-embedding-3-small" : "required for topic search"}
            data-testid="llm-embedding-model"
          />
        </label>
        <p className="home-llm-note">
          Used by literature topic search. OpenRouter can leave this empty and uses
          openai/text-embedding-3-small. A local server with an empty field falls back to
          keyword-only BM25.
        </p>
      </section>

      <section className="home-llm-card">
        <div className="home-llm-catalog-head">
          <h3>Available models</h3>
        </div>
        {catalogLoading ? <p className="home-llm-note">Loading models…</p> : null}
        {catalogError ? (
          <aside className="home-llm-notice" role="alert" data-testid="llm-catalog-error">
            <h4>{catalogError.title}</h4>
            {catalogError.message ? <p>{catalogError.message}</p> : null}
            {catalogError.steps.length > 0 ? (
              <ol>
                {catalogError.steps.map((step) => (
                  <li key={step}>{step}</li>
                ))}
              </ol>
            ) : null}
          </aside>
        ) : null}
        <div className="home-llm-catalog">
          <SearchCombobox
            className="home-llm-search"
            value={search}
            onChange={setSearch}
            inputLabel="Search"
            inputTestId="llm-model-search"
            status={`${filtered.favorites.length + filtered.rest.length} models`}
            mode="filter"
            resultsDisplay="inline"
            toolbar={
              <label className="home-llm-field">
                Sort
                <select
                  value={sort}
                  onChange={(event) => setSort(event.target.value as SortKey)}
                  data-testid="llm-model-sort"
                >
                  <option value="name">Name</option>
                  <option value="context">Context</option>
                  <option value="price">Input price</option>
                </select>
              </label>
            }
            toolbarLabel="Model catalog filters"
            options={((): SearchComboboxOption[] => {
              const rows: SearchComboboxOption[] = filtered.favorites.map((item) => ({
                id: item.id,
                content: (
                  <ModelCatalogRow
                    item={item}
                    favorited
                    selected={item.id === selectedId}
                    onToggleFavorite={() => toggleFavorite(item.id)}
                    onSelect={() => setSelectedId(item.id)}
                  />
                ),
                onActivate: () => setSelectedId(item.id),
              }));
              if (filtered.favorites.length > 0 && filtered.rest.length > 0) {
                rows.push({
                  id: "favorites-divider",
                  separator: true,
                  testId: "llm-favorites-divider",
                  className: "home-model-divider",
                });
              }
              for (const item of filtered.rest) {
                rows.push({
                  id: item.id,
                  content: (
                    <ModelCatalogRow
                      item={item}
                      favorited={false}
                      selected={item.id === selectedId}
                      onToggleFavorite={() => toggleFavorite(item.id)}
                      onSelect={() => setSelectedId(item.id)}
                    />
                  ),
                  onActivate: () => setSelectedId(item.id),
                });
              }
              return rows;
            })()}
            emptyContent={!catalogLoading ? <p className="home-llm-note">No models match.</p> : undefined}
            listLabel="Model catalog"
            listTestId="llm-model-list"
            listClassName="home-model-list"
            autoOpenOnFocus={false}
            escapeEnabled={false}
            closeOnActivate={false}
            showClear={false}
          />
          <div className="home-model-detail" data-testid="llm-model-detail">
            {selected ? (
              <>
                <h4>{selected.name}</h4>
                <p className="home-model-id">{selected.id}</p>
                <OpenRouterCatalogLink modelId={selected.id} provider={settings.provider} />
                {selected.description ? (
                  <ModelCatalogDescription source={selected.description} />
                ) : null}
                <dl className="home-model-props">
                  <div><dt>Context</dt><dd>{formatContext(selected.context_length)}</dd></div>
                  <div><dt>Max completion</dt><dd>{formatContext(selected.max_completion_tokens)}</dd></div>
                  <div><dt>Input</dt><dd>{formatPrice(selected.pricing_prompt_per_million)}</dd></div>
                  <div><dt>Output</dt><dd>{formatPrice(selected.pricing_completion_per_million)}</dd></div>
                  <div><dt>Modalities</dt><dd>{[...selected.input_modalities, ...selected.output_modalities].join(" / ") || "text"}</dd></div>
                  <div><dt>Tokenizer</dt><dd>{selected.tokenizer || "—"}</dd></div>
                  <div><dt>Reasoning</dt><dd>{selected.reasoning ? "yes" : "no"}</dd></div>
                </dl>
              </>
            ) : (
              <p className="home-llm-note">Select a model to see its properties.</p>
            )}
          </div>
        </div>
      </section>

      <section className="home-llm-card">
        <h3>Use cases</h3>
        <div className="home-use-cases">
          {settings.use_cases.map((useCase) => {
            const current = settings.models[useCase.id] || "";
            if (isVisionUse(useCase, useCase.id)) {
              return (
                <SourceVisionUseCase
                  key={useCase.id}
                  useCase={useCase}
                  current={current}
                  defaultModel={settings.default_model}
                  favorites={favoriteIds}
                  provider={settings.provider}
                  visionReload={visionReload}
                  onChange={(id) => setUseCaseModel(useCase.id, id)}
                />
              );
            }
            const options = orderedChoices(models, favoriteIds, current);
            return (
              <article
                key={useCase.id}
                className="home-use-case"
                data-testid={`llm-use-case-${useCase.id}`}
              >
                <h4>{useCase.label}</h4>
                <p>{useCase.description}</p>
                <div className="home-llm-field">
                  Model
                  <ModelCombobox
                    label={`${useCase.label} model`}
                    value={current}
                    options={options}
                    onChange={(id) => setUseCaseModel(useCase.id, id)}
                  />
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {saveError ? <p className="home-llm-error">{saveError}</p> : null}
    </div>
  );
}
