import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from "react";

import {
  editExtractorPrompt,
  extractorFileUrl,
  fetchExtractorDocuments,
  fetchExtractorRaw,
  fetchExtractorRun,
  fetchExtractorSources,
  fetchExtractorVersionCost,
  rebuildExtractorDocuments,
  startExtractorRun,
  stopExtractorRun,
  uploadExtractorSource,
  type ExtractorRunStatus,
  type ExtractorSource,
} from "../../services/api";
import { formatApiError } from "../../utils/apiError";
import { LlmUsageSummary } from "../LlmUsageSummary";
import type { BookFile } from "../../types";
import {
  clampUnitRatio,
  snapUnitRatio,
  splitTrackTemplate,
} from "../../utils/uiPreferences";
import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { PaneSplit } from "../PaneSplit";
import { AgentPromptPane } from "./AgentPromptPane";
import { GeneratedDocumentsPane } from "./GeneratedDocumentsPane";
import { RawSourcePane } from "./RawSourcePane";
import { SourceExtractorList } from "./SourceExtractorList";
import { Icon } from "../kit/Icon";

type ExtractorLayout = {
  left: number;
  pdf: number;
  raw: number;
  prompt: number;
  chat: number;
};

type ExtractorDrag = "left" | "pdf" | "raw" | "prompt" | "chat";

type ExtractSourcesWindowProps = {
  open: boolean;
  leftRatio: number;
  pdfRatio: number;
  rawRatio: number;
  promptRatio: number;
  chatRatio: number;
  selectedSource?: string;
  selectedVersions?: Record<string, string>;
  onLayoutChange: (next: ExtractorLayout) => void;
  onLayoutCommit?: (next: ExtractorLayout) => void;
  onSelectionChange?: (source: string, versions: Record<string, string>) => void;
  onClose: () => void;
};

type CenterView = "literature" | "run";

const EMPTY_VERSIONS: Record<string, string> = {};

const EMPTY_COST: ExtractorRunStatus["cost"] = {
  points: [],
  cost_known: false,
  total_usd: null,
  prompt_tokens: 0,
  completion_tokens: 0,
};

export function ExtractSourcesWindow({
  open,
  leftRatio,
  pdfRatio,
  rawRatio,
  promptRatio,
  chatRatio,
  selectedSource: savedSource = "",
  selectedVersions: savedVersions = EMPTY_VERSIONS,
  onLayoutChange,
  onLayoutCommit,
  onSelectionChange,
  onClose,
}: ExtractSourcesWindowProps) {

  const [sources, setSources] = useState<ExtractorSource[]>([]);
  const [selected, setSelected] = useState<string>(savedSource);
  const [selectedVersionByPackage, setSelectedVersionByPackage] = useState<Record<string, string>>(
    savedVersions,
  );
  const selectedRef = useRef(selected);
  const persistedVersionsRef = useRef<Record<string, string>>({ ...savedVersions });
  const onSelectionChangeRef = useRef(onSelectionChange);
  const savedSourceRef = useRef(savedSource);
  const savedVersionsRef = useRef(savedVersions);
  selectedRef.current = selected;
  onSelectionChangeRef.current = onSelectionChange;
  savedSourceRef.current = savedSource;
  savedVersionsRef.current = savedVersions;
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [promptEpoch, setPromptEpoch] = useState(0);
  const [promptPath, setPromptPath] = useState("prompts/transcribe.md");
  const [missingRawMessage, setMissingRawMessage] = useState<string | null>(null);
  const [missingTocMessage, setMissingTocMessage] = useState<string | null>(null);
  const [docsEpoch, setDocsEpoch] = useState(0);
  const completedRunIdRef = useRef<string | null>(null);
  useEscapeToClose(open, onClose);
  useEscapeToClose(open && missingRawMessage !== null, () => setMissingRawMessage(null));
  useEscapeToClose(open && missingTocMessage !== null, () => setMissingTocMessage(null));
  const [bookFiles, setBookFiles] = useState<BookFile[]>([]);
  const [bookError, setBookError] = useState<string | null>(null);
  const [centerView, setCenterView] = useState<CenterView>("literature");
  const [run, setRun] = useState<ExtractorRunStatus | null>(null);
  const [versionCost, setVersionCost] = useState<ExtractorRunStatus["cost"]>(EMPTY_COST);
  const [docSearchFocusToken, setDocSearchFocusToken] = useState(0);
  const [rawSearchFocusToken, setRawSearchFocusToken] = useState(0);
  const [drag, setDrag] = useState<ExtractorDrag | null>(null);
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const dualRef = useRef<HTMLDivElement | null>(null);
  const restRef = useRef<HTMLDivElement | null>(null);
  const promptRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<ExtractorDrag | null>(null);
  const layoutRef = useRef<ExtractorLayout>({
    left: leftRatio,
    pdf: pdfRatio,
    raw: rawRatio,
    prompt: promptRatio,
    chat: chatRatio,
  });
  layoutRef.current = {
    left: leftRatio,
    pdf: pdfRatio,
    raw: rawRatio,
    prompt: promptRatio,
    chat: chatRatio,
  };

  const selectedSource = sources.find((item) => item.name === selected) ?? null;
  const selectedVersion = useMemo(() => {
    if (!selectedSource) {
      return null;
    }
    const chosen = selectedVersionByPackage[selectedSource.name];
    if (chosen && selectedSource.versions.includes(chosen)) {
      return chosen;
    }
    return selectedSource.latest_version;
  }, [selectedSource, selectedVersionByPackage]);
  const selectedFiles = useMemo(
    () => bookFiles.filter((file) => file.file_name === selected),
    [bookFiles, selected],
  );

  const persistSelection = useCallback((source: string, versions: Record<string, string>) => {
    persistedVersionsRef.current = versions;
    onSelectionChangeRef.current?.(source, versions);
  }, []);

  const rememberVersion = useCallback((packageName: string, version: string, sourceName?: string) => {
    const nextVersions = { ...persistedVersionsRef.current };
    if (version) {
      nextVersions[packageName] = version;
    } else {
      delete nextVersions[packageName];
    }
    persistSelection(sourceName ?? selectedRef.current, nextVersions);
  }, [persistSelection]);

  const applyPackage = useCallback((source: ExtractorSource, nextVersion?: string) => {
    const currentChosen = selectedVersionByPackage[source.name];
    const chosen = nextVersion
      || (currentChosen && source.versions.includes(currentChosen)
        ? currentChosen
        : source.latest_version || "");
    setSources((current) => current.map((item) => (item.name === source.name ? source : item)));
    setSelected(source.name);
    setSelectedVersionByPackage((current) => ({ ...current, [source.name]: chosen }));
    rememberVersion(source.name, chosen, source.name);
  }, [rememberVersion, selectedVersionByPackage]);

  const reloadSources = useCallback(async () => {
    const next = await fetchExtractorSources();
    setSources(next);
    setSelected((current) => {
      if (current && next.some((item) => item.name === current)) {
        return current;
      }
      const saved = savedSourceRef.current;
      if (saved && next.some((item) => item.name === saved)) {
        return saved;
      }
      return next[0]?.name || "";
    });
    setSelectedVersionByPackage((current) => {
      const updated = { ...savedVersionsRef.current, ...current };
      for (const item of next) {
        if (!item.versions.includes(updated[item.name] || "")) {
          updated[item.name] = item.latest_version || "";
        }
      }
      return updated;
    });
  }, []);

  useEffect(() => {
    persistedVersionsRef.current = { ...savedVersions };
  }, [savedVersions]);

  useEffect(() => {
    if (!open) {
      return;
    }
    void reloadSources();
  }, [open, reloadSources]);

  useEffect(() => {
    if (!open || !selected) {
      return;
    }
    void fetchExtractorDocuments(selected, selectedVersion ?? undefined).then((payload) => {
      setBookFiles(payload.documents ?? []);
      setBookError(null);
    }).catch((error: unknown) => {
      setBookError(formatApiError(error));
    });
  }, [open, selected, selectedVersion]);

  useEffect(() => {
    if (!run?.id || (run.status !== "running" && run.status !== "cancelling")) {
      return;
    }
    const timer = window.setInterval(() => {
      void fetchExtractorRun(run.id).then(setRun).catch(() => undefined);
    }, 800);
    return () => window.clearInterval(timer);
  }, [run]);

  useEffect(() => {
    if (!open || !selected || !selectedVersion) {
      setVersionCost(EMPTY_COST);
      return;
    }
    const liveForVersion = run?.package === selected
      && run.version === selectedVersion
      && (run.status === "running" || run.status === "cancelling");
    if (liveForVersion) {
      return;
    }
    let cancelled = false;
    void fetchExtractorVersionCost(selected, selectedVersion)
      .then((cost) => {
        if (!cancelled) {
          setVersionCost(cost);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setVersionCost(EMPTY_COST);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, selected, selectedVersion, run?.package, run?.status, run?.version]);

  useEffect(() => {
    if (!open || !selected || !run?.id) {
      return;
    }
    if (run.status !== "completed" && run.status !== "cancelled") {
      return;
    }
    if (completedRunIdRef.current === run.id) {
      return;
    }
    completedRunIdRef.current = run.id;
    const version = selectedVersion;
    void (async () => {
      try {
        await rebuildExtractorDocuments(selected, version ?? undefined);
      } catch (error) {
        if (run.status === "completed") {
          setBookError(formatApiError(error));
        }
      }
      try {
        const payload = await fetchExtractorDocuments(selected, version ?? undefined);
        setBookFiles(payload.documents ?? []);
        if (run.status === "completed") {
          setBookError(null);
        }
      } catch (error) {
        setBookError(formatApiError(error));
      }
      setDocsEpoch((value) => value + 1);
    })();
  }, [open, run, selected, selectedVersion]);

  const progressPct = useMemo(() => {
    const done = run?.progress.pages_done ?? 0;
    const total = run?.progress.pages_total ?? 0;
    if (!total) {
      return run?.status === "completed" ? 100 : 0;
    }
    return Math.min(100, Math.round((done / total) * 100));
  }, [run]);

  const applyDrag = useCallback((clientX: number, clientY: number) => {
    const kind = dragRef.current;
    const current = layoutRef.current;
    let next = current;
    if (kind === "left" && bodyRef.current) {
      const rect = bodyRef.current.getBoundingClientRect();
      if (rect.width <= 0) {
        return;
      }
      next = {
        ...current,
        left: clampUnitRatio((clientX - rect.left) / rect.width),
      };
    } else if (kind === "pdf" && dualRef.current) {
      const rect = dualRef.current.getBoundingClientRect();
      if (rect.width <= 0) {
        return;
      }
      next = {
        ...current,
        pdf: clampUnitRatio((clientX - rect.left) / rect.width),
      };
    } else if (kind === "raw" && restRef.current) {
      const rect = restRef.current.getBoundingClientRect();
      if (rect.width <= 0) {
        return;
      }
      next = {
        ...current,
        raw: clampUnitRatio((clientX - rect.left) / rect.width),
      };
    } else if (kind === "prompt" && promptRef.current) {
      const rect = promptRef.current.getBoundingClientRect();
      if (rect.width <= 0) {
        return;
      }
      next = {
        ...current,
        prompt: clampUnitRatio((clientX - rect.left) / rect.width),
      };
    } else if (kind === "chat" && bodyRef.current) {
      const rect = bodyRef.current.getBoundingClientRect();
      if (rect.height <= 0) {
        return;
      }
      next = {
        ...current,
        chat: clampUnitRatio(1 - (clientY - rect.top) / rect.height),
      };
    } else {
      return;
    }
    layoutRef.current = next;
    onLayoutChange(next);
  }, [onLayoutChange]);

  const endDrag = useCallback(() => {
    if (!dragRef.current) {
      return;
    }
    dragRef.current = null;
    setDrag(null);
    const current = layoutRef.current;
    const snapped = {
      left: snapUnitRatio(current.left),
      pdf: snapUnitRatio(current.pdf),
      raw: snapUnitRatio(current.raw),
      prompt: snapUnitRatio(current.prompt),
      chat: snapUnitRatio(current.chat),
    };
    layoutRef.current = snapped;
    onLayoutChange(snapped);
    onLayoutCommit?.(snapped);
  }, [onLayoutChange, onLayoutCommit]);

  const beginDrag = useCallback((
    kind: ExtractorDrag,
    event: PointerEvent<HTMLButtonElement>,
  ) => {
    event.preventDefault();
    event.stopPropagation();
    dragRef.current = kind;
    setDrag(kind);
    applyDrag(event.clientX, event.clientY);
    if (typeof event.currentTarget.setPointerCapture === "function") {
      event.currentTarget.setPointerCapture(event.pointerId);
    }
  }, [applyDrag]);

  useEffect(() => {
    if (!open) {
      return;
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (!((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "f")) {
        return;
      }
      event.preventDefault();
      setCenterView("literature");
      const current = layoutRef.current;
      if (event.shiftKey) {
        const next = {
          ...current,
          pdf: current.pdf >= 1 ? 0.5 : current.pdf,
          raw: current.raw <= 0 ? 0.5 : current.raw,
        };
        layoutRef.current = next;
        onLayoutChange(next);
        setRawSearchFocusToken((token) => token + 1);
        return;
      }
      const next = {
        ...current,
        pdf: current.pdf >= 1 ? 0.5 : current.pdf,
        raw: current.raw >= 1 ? 0.5 : current.raw,
        prompt: current.prompt >= 1 ? 0.5 : current.prompt,
      };
      layoutRef.current = next;
      onLayoutChange(next);
      setDocSearchFocusToken((token) => token + 1);
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onLayoutChange, open]);

  useEffect(() => {
    if (!drag) {
      return;
    }
    function handleMove(event: globalThis.PointerEvent) {
      if (!dragRef.current) {
        return;
      }
      event.preventDefault();
      applyDrag(event.clientX, event.clientY);
    }
    function handleUp() {
      endDrag();
    }
    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [applyDrag, drag, endDrag]);

  async function onUpload(fileList: FileList | null) {
    const file = fileList?.[0];
    if (!file) {
      return;
    }
    const created = await uploadExtractorSource(file);
    await reloadSources();
    setSelected(created.name);
    persistSelection(created.name, persistedVersionsRef.current);
  }

  async function onSend() {
    if (!selected || !draft.trim() || sending) {
      return;
    }
    setSending(true);
    setChatError(null);
    try {
      await editExtractorPrompt(selected, draft.trim(), selectedVersion ?? undefined, promptPath);
      setDraft("");
      setPromptEpoch((token) => token + 1);
    } catch (error) {
      setChatError(formatApiError(error));
    } finally {
      setSending(false);
    }
  }

  async function onStartMode(mode: "toc" | "extract") {
    if (!selected || !selectedVersion) {
      return;
    }
    try {
      const raw = await fetchExtractorRaw(selected, selectedVersion);
      if (!raw.exists) {
        setMissingRawMessage(
          "raw_source.docx is missing or empty. Generate or add it in the Raw Source panel before starting extraction. You can edit that dump first (for example delete chapters) so the agent only reads what is left.",
        );
        return;
      }
    } catch {
      setMissingRawMessage(
        "raw_source.docx is missing or empty. Generate or add it in the Raw Source panel before starting extraction.",
      );
      return;
    }
    try {
      const started = await startExtractorRun(selected, selectedVersion, mode);
      setRun({
        id: started.id,
        package: selected,
        version: started.version,
        status: "running",
        mode: started.mode || mode,
        progress: {},
        cost: EMPTY_COST,
      });
    } catch (error) {
      const message = formatApiError(error);
      if (mode === "extract" && /heading|table of contents/i.test(message)) {
        setMissingTocMessage(message);
        return;
      }
      setMissingRawMessage(message);
    }
  }

  async function onStart() {
    await onStartMode("extract");
  }

  async function onToc() {
    await onStartMode("toc");
  }

  async function onStop() {
    if (!run?.id) {
      return;
    }
    const stopped = await stopExtractorRun(run.id);
    setRun((current) => current ? { ...current, status: stopped.status } : current);
  }

  if (!open) {
    return null;
  }

  const leftCollapsed = leftRatio <= 0;
  const chatCollapsed = chatRatio <= 0;
  const pdfCollapsed = pdfRatio <= 0;
  const restCollapsed = pdfRatio >= 1;
  const rawCollapsed = restCollapsed || rawRatio <= 0;
  const afterRawCollapsed = restCollapsed || rawRatio >= 1;
  const promptCollapsed = afterRawCollapsed || promptRatio <= 0;
  const docsCollapsed = afterRawCollapsed || promptRatio >= 1;
  const centerCollapsed = leftRatio >= 1 || chatRatio >= 1;

  const liveHasUsage = Boolean(
    run
    && selected
    && run.package === selected
    && run.version === selectedVersion
    && (
      run.cost.cost_known
      || (run.cost.prompt_tokens || 0) > 0
      || (run.cost.completion_tokens || 0) > 0
    ),
  );
  const displayCost = liveHasUsage && run ? run.cost : versionCost;
  const costKnown = Boolean(displayCost.cost_known) && displayCost.total_usd != null;
  const costPoints = (displayCost.points ?? []).filter((point) => point.usd_cumulative != null);
  const maxUsd = Math.max(0.01, ...costPoints.map((point) => Number(point.usd_cumulative || 0)));
  const poly = costPoints.map((point, index) => {
    const x = costPoints.length <= 1 ? 0 : (index / (costPoints.length - 1)) * 300;
    const y = 140 - (Number(point.usd_cumulative || 0) / maxUsd) * 120;
    return `${x},${y}`;
  }).join(" ");

  return (
    <div className={`source-extractor${drag ? " is-dragging" : ""}`} data-testid="source-extractor">
      <header className="source-extractor-header">
        <h2>Extract Sources</h2>
        <button type="button" onClick={onClose}>Close</button>
      </header>
      <div
        className="source-extractor-body"
        ref={bodyRef}
        style={{
          gridTemplateColumns: splitTrackTemplate(leftRatio),
          gridTemplateRows: splitTrackTemplate(1 - chatRatio),
        }}
      >
        <aside
          className={`source-extractor-left ${leftCollapsed ? "is-collapsed" : ""}`}
          style={{ gridRow: "1 / -1" }}
        >
          {!leftCollapsed && (
            <>
              <label className={`signal-open-button${sending ? " is-disabled" : ""}`}>
                Upload PDF or text
                <input
                  type="file"
                  accept=".pdf,.txt,.md"
                  hidden
                  disabled={sending}
                  onChange={(event) => {
                    void onUpload(event.target.files);
                    event.target.value = "";
                  }}
                />
              </label>
              <SourceExtractorList
                sources={sources}
                selected={selected}
                selectedVersionByPackage={selectedVersionByPackage}
                locked={sending}
                onSelectSource={(name) => {
                  setSelected(name);
                  persistSelection(name, persistedVersionsRef.current);
                }}
                onSelectVersion={(packageName, version) => {
                  setSelected(packageName);
                  setSelectedVersionByPackage((current) => ({ ...current, [packageName]: version }));
                  rememberVersion(packageName, version, packageName);
                }}
                onPackageUpdated={applyPackage}
              />
            </>
          )}
        </aside>
        <PaneSplit
          axis="vertical"
          label="Resize source list"
          valueNow={Math.round(leftRatio * 100)}
          testId="extractor-left-split"
          dragging={drag === "left"}
          onPointerDown={(event) => beginDrag("left", event)}
          onPointerMove={(event) => applyDrag(event.clientX, event.clientY)}
          onPointerUp={endDrag}
        />
        <section
          className={`source-extractor-center ${centerCollapsed ? "is-collapsed" : ""}`}
          style={{ gridColumn: 3, gridRow: 1 }}
        >
          {!centerCollapsed && (
          <>
          <div className="source-extractor-center-toolbar">
            <button
              type="button"
              className={centerView === "literature" ? "is-active" : ""}
              onClick={() => setCenterView("literature")}
            >
              Literature
            </button>
            <button
              type="button"
              className={centerView === "run" ? "is-active" : ""}
              onClick={() => setCenterView("run")}
              data-testid="extractor-run-view"
            >
              Run progress
            </button>
          </div>
          {centerView === "run" ? (
            <div className="source-extractor-run" data-testid="extractor-run-panel">
              <p>{run ? `${run.status} · ${run.version}` : "No extraction run yet."}</p>
              <p>
                {run?.progress.phase || ""} {run?.progress.pages_done || 0}/{run?.progress.pages_total || 0}
              </p>
              <div className="source-extractor-progress" data-testid="extractor-progress">
                <span style={{ width: `${progressPct}%` }} />
              </div>
              <div data-testid="extractor-cost">
                <LlmUsageSummary
                  totalUsd={costKnown ? displayCost.total_usd : null}
                  promptTokens={displayCost.prompt_tokens || 0}
                  completionTokens={displayCost.completion_tokens || 0}
                />
                {costKnown ? (
                  <svg className="source-extractor-cost" viewBox="0 0 300 160">
                    <polyline fill="none" stroke="#5ec8ff" strokeWidth="2" points={poly || "0,140"} />
                  </svg>
                ) : null}
              </div>
              {run?.error ? <p className="source-viewer-state error">{run.error}</p> : null}
            </div>
          ) : (
            <div
              className="source-extractor-dual"
              ref={dualRef}
              style={{ gridTemplateColumns: splitTrackTemplate(pdfRatio) }}
            >
              <div className={`source-extractor-pdf ${pdfCollapsed ? "is-collapsed" : ""}`}>
                {!pdfCollapsed && (
                  selectedSource?.original_kind === "pdf" ? (
                    <object
                      title="Original PDF"
                      data={extractorFileUrl(selected)}
                      type="application/pdf"
                      data-testid="extractor-pdf"
                    >
                      <iframe title="Original PDF" src={extractorFileUrl(selected)} />
                    </object>
                  ) : selected ? (
                    <iframe title="Original text" src={extractorFileUrl(selected)} />
                  ) : (
                    <p className="source-viewer-state">Select a source</p>
                  )
                )}
              </div>
              <PaneSplit
                axis="vertical"
                label="Resize PDF pane"
                valueNow={Math.round(pdfRatio * 100)}
                testId="extractor-pdf-split"
                dragging={drag === "pdf"}
                onPointerDown={(event) => beginDrag("pdf", event)}
                onPointerMove={(event) => applyDrag(event.clientX, event.clientY)}
                onPointerUp={endDrag}
              />
              <div
                className="source-extractor-rest"
                ref={restRef}
                style={{ gridTemplateColumns: splitTrackTemplate(rawRatio) }}
              >
              <div className={`source-extractor-raw ${rawCollapsed ? "is-collapsed" : ""}`}>
                {!rawCollapsed && selected && (
                  <RawSourcePane
                    packageName={selected}
                    version={selectedVersion}
                    searchFocusToken={rawSearchFocusToken}
                  />
                )}
              </div>
              <PaneSplit
                axis="vertical"
                label="Resize raw source pane"
                valueNow={Math.round(rawRatio * 100)}
                testId="extractor-raw-split"
                dragging={drag === "raw"}
                onPointerDown={(event) => beginDrag("raw", event)}
                onPointerMove={(event) => applyDrag(event.clientX, event.clientY)}
                onPointerUp={endDrag}
              />
              <div
                className={`source-extractor-after-raw ${afterRawCollapsed ? "is-collapsed" : ""}`}
                ref={promptRef}
                style={{ gridTemplateColumns: splitTrackTemplate(promptRatio) }}
              >
              <div className={`source-extractor-prompt ${promptCollapsed ? "is-collapsed" : ""}`}>
                {!promptCollapsed && selected && (
                  <AgentPromptPane
                    packageName={selected}
                    version={selectedVersion}
                    extracting={run?.status === "running" || run?.status === "cancelling"}
                    runMode={run?.mode}
                    promptBusy={sending}
                    reloadToken={promptEpoch}
                    onToc={() => void onToc()}
                    onStart={() => void onStart()}
                    onStop={() => void onStop()}
                    onSelectedPathChange={setPromptPath}
                  />
                )}
              </div>
              <PaneSplit
                axis="vertical"
                label="Resize agent prompt pane"
                valueNow={Math.round(promptRatio * 100)}
                testId="extractor-prompt-split"
                dragging={drag === "prompt"}
                onPointerDown={(event) => beginDrag("prompt", event)}
                onPointerMove={(event) => applyDrag(event.clientX, event.clientY)}
                onPointerUp={endDrag}
              />
              <div className={`source-extractor-docs ${docsCollapsed ? "is-collapsed" : ""}`}>
                {!docsCollapsed && selected && (
                  <GeneratedDocumentsPane
                    packageName={selected}
                    version={selectedVersion}
                    bookFiles={selectedFiles}
                    bookError={bookError}
                    searchFocusToken={docSearchFocusToken}
                    reloadToken={docsEpoch}
                    onDocumentsRebuilt={async () => {
                      const payload = await fetchExtractorDocuments(selected, selectedVersion ?? undefined);
                      setBookFiles(payload.documents ?? []);
                    }}
                  />
                )}
              </div>
              </div>
              </div>
            </div>
          )}
          </>
          )}
        </section>
        <PaneSplit
          axis="horizontal"
          label="Resize chat"
          valueNow={Math.round(chatRatio * 100)}
          testId="extractor-chat-split"
          dragging={drag === "chat"}
          onPointerDown={(event) => beginDrag("chat", event)}
          onPointerMove={(event) => applyDrag(event.clientX, event.clientY)}
          onPointerUp={endDrag}
        />
        <section
          className={`source-extractor-chat ${chatCollapsed ? "is-collapsed" : ""}`}
          style={{ gridColumn: 3, gridRow: 3 }}
        >
          {!chatCollapsed && (
            <div className="source-extractor-compose" data-testid="extractor-chat">
              {chatError ? <p className="source-extractor-chat-error">{chatError}</p> : null}
              <textarea
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void onSend();
                  }
                }}
                placeholder="Tell the prompt editor how to change any file in agents/"
                aria-label="Edit agent prompt"
                disabled={sending || !selected}
              />
              <button
                type="button"
                className={`source-extractor-send${sending ? " is-busy" : ""}`}
                aria-label="Send"
                title="Send"
                disabled={sending || !selected || !draft.trim()}
                onClick={() => void onSend()}
              >
                <Icon name="send" label="Send" showLabel={false} />
              </button>
            </div>
          )}
        </section>
      </div>
      {missingRawMessage ? (
        <div className="extractor-modal is-global" role="dialog" aria-modal="true" data-testid="extractor-missing-raw">
          <div className="extractor-modal-card">
            <h3>Raw source required</h3>
            <p>{missingRawMessage}</p>
            <div className="extractor-modal-actions">
              <button type="button" onClick={() => setMissingRawMessage(null)}>OK</button>
            </div>
          </div>
        </div>
      ) : null}
      {missingTocMessage ? (
        <div className="extractor-modal is-global" role="dialog" aria-modal="true" data-testid="extractor-missing-toc">
          <div className="extractor-modal-card">
            <h3>Table of contents required</h3>
            <p>{missingTocMessage}</p>
            <div className="extractor-modal-actions">
              <button type="button" onClick={() => setMissingTocMessage(null)}>OK</button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}