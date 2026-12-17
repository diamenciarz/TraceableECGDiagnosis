import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import { SearchCombobox, type SearchComboboxOption } from "../kit/SearchCombobox";
import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { useUnsavedInput } from "../../hooks/useUnsavedInput";
import { clamp } from "../../utils/windowGeometry";

const SEARCH_MIN_WIDTH = 150;
const SEARCH_MAX_WIDTH = 340;
const SEARCH_RESERVED = 180;
const SEARCH_MIN_QUERY = 3;

type RawMatch = { start: number; snippet: string };

export type DocxTextEditorHandle = {
  isDirty: () => boolean;
  saveIfDirty: () => Promise<boolean>;
};

type LoadResult = { text: string; version: string; exists: boolean };

type DocxTextEditorProps = {
  title: string;
  headerLeading?: ReactNode;
  headerTrailing?: ReactNode;
  packageName: string;
  searchFocusToken?: number;
  searchAriaLabel: string;
  editorAriaLabel: string;
  testId: string;
  extraLocked?: boolean;
  load: () => Promise<LoadResult>;
  save: (text: string, version?: string) => Promise<void>;
  onSaved?: () => void;
  seed?: { token: number; text: string; version: string } | null;
  reloadToken?: number;
};

export const DocxTextEditor = forwardRef<DocxTextEditorHandle, DocxTextEditorProps>(
  function DocxTextEditor(
    {
      title,
      headerLeading,
      headerTrailing,
      packageName,
      searchFocusToken = 0,
      searchAriaLabel,
      editorAriaLabel,
      testId,
      extraLocked = false,
      load,
      save,
      onSaved,
      seed = null,
      reloadToken = 0,
    },
    ref,
  ) {
    const [savedText, setSavedText] = useState("");
    const [text, setText] = useState("");
    const [loadedVersion, setLoadedVersion] = useState<string | null>(null);
    const [searchQuery, setSearchQuery] = useState("");
    const [searchOpen, setSearchOpen] = useState(false);
    const [headerWidth, setHeaderWidth] = useState(0);
    const [saveError, setSaveError] = useState<string | null>(null);
    const [loadError, setLoadError] = useState<string | null>(null);
    const [loading, setLoading] = useState(true);
    const headerRef = useRef<HTMLDivElement | null>(null);
    const paneRef = useRef<HTMLDivElement | null>(null);
    const searchRef = useRef<HTMLInputElement | null>(null);
    const editorRef = useRef<HTMLTextAreaElement | null>(null);
    const lastSearchToken = useRef(0);
    const lastSeedToken = useRef(0);
    const dirty = text !== savedText;
    useUnsavedInput(dirty);
    const locked = loading || extraLocked;
    useEscapeToClose(saveError !== null, () => setSaveError(null));

    const reload = useCallback(async () => {
      if (!packageName) {
        setText("");
        setSavedText("");
        setLoading(false);
        return;
      }
      setLoading(true);
      try {
        const payload = await load();
        setText(payload.text);
        setSavedText(payload.text);
        setLoadedVersion(payload.version);
        setLoadError(payload.exists ? null : "File is empty. Save or refresh to create it.");
      } catch (error) {
        setText("");
        setSavedText("");
        const detail = (error as { response?: { data?: { detail?: string } }; message?: string })
          .response?.data?.detail
          || (error instanceof Error ? error.message : "Failed to load file.");
        setLoadError(String(detail));
      } finally {
        setLoading(false);
      }
    }, [load, packageName]);

    useEffect(() => {
      void reload();
    }, [reload]);

    useEffect(() => {
      if (!reloadToken) {
        return;
      }
      if (text !== savedText) {
        return;
      }
      void reload();
    }, [reloadToken]);

    useEffect(() => {
      if (!seed || seed.token === lastSeedToken.current) {
        return;
      }
      lastSeedToken.current = seed.token;
      setText(seed.text);
      setSavedText(seed.text);
      setLoadedVersion(seed.version);
      setLoadError(seed.text ? null : "File is empty. Save or refresh to create it.");
      setLoading(false);
    }, [seed]);

    const persist = useCallback(async (): Promise<boolean> => {
      if (locked) {
        return false;
      }
      try {
        await save(text, loadedVersion ?? undefined);
        setSavedText(text);
        setSaveError(null);
        onSaved?.();
        return true;
      } catch (error) {
        const detail = (error as { response?: { data?: { detail?: string } }; message?: string })
          .response?.data?.detail
          || (error instanceof Error ? error.message : "Could not save the file.");
        setSaveError(String(detail));
        return false;
      }
    }, [loadedVersion, locked, onSaved, save, text]);

    useImperativeHandle(ref, () => ({
      isDirty: () => text !== savedText,
      saveIfDirty: async () => {
        if (text === savedText) {
          return true;
        }
        return persist();
      },
    }), [persist, savedText, text]);

    useEffect(() => {
      const node = headerRef.current;
      if (!node) {
        return;
      }
      const update = () => {
        const width = node.getBoundingClientRect().width;
        if (width > 0) {
          setHeaderWidth(width);
        }
      };
      update();
      if (typeof ResizeObserver === "undefined") {
        return;
      }
      const observer = new ResizeObserver(update);
      observer.observe(node);
      return () => observer.disconnect();
    }, []);

    useEffect(() => {
      if (searchFocusToken === lastSearchToken.current) {
        return;
      }
      lastSearchToken.current = searchFocusToken;
      searchRef.current?.focus();
      searchRef.current?.select();
      setSearchOpen(true);
    }, [searchFocusToken]);

    useEffect(() => {
      function handleKeyDown(event: KeyboardEvent) {
        if (!((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s")) {
          return;
        }
        const root = paneRef.current;
        if (!root?.contains(document.activeElement)) {
          return;
        }
        event.preventDefault();
        void persist();
      }
      window.addEventListener("keydown", handleKeyDown);
      return () => window.removeEventListener("keydown", handleKeyDown);
    }, [persist]);

    const availableSearchWidth = headerWidth > 0
      ? Math.max(0, headerWidth - SEARCH_RESERVED)
      : SEARCH_MAX_WIDTH;
    const showSearch = availableSearchWidth >= SEARCH_MIN_WIDTH;
    const searchWidth = clamp(availableSearchWidth, SEARCH_MIN_WIDTH, SEARCH_MAX_WIDTH);
    const normalizedQuery = searchQuery.trim().toLowerCase();
    const matches = useMemo<RawMatch[]>(() => {
      if (normalizedQuery.length < SEARCH_MIN_QUERY) {
        return [];
      }
      const haystack = text.toLowerCase();
      const found: RawMatch[] = [];
      let from = 0;
      while (from < haystack.length && found.length < 80) {
        const at = haystack.indexOf(normalizedQuery, from);
        if (at < 0) {
          break;
        }
        const snippetStart = Math.max(0, at - 24);
        const snippetEnd = Math.min(text.length, at + normalizedQuery.length + 40);
        found.push({
          start: at,
          snippet: text.slice(snippetStart, snippetEnd).replace(/\s+/g, " "),
        });
        from = at + normalizedQuery.length;
      }
      return found;
    }, [normalizedQuery, text]);

    function jumpTo(start: number) {
      const editor = editorRef.current;
      if (!editor) {
        return;
      }
      editor.focus();
      editor.setSelectionRange(start, start + Math.max(normalizedQuery.length, 1));
      const line = editor.value.slice(0, start).split("\n").length;
      editor.scrollTop = Math.max(0, (line - 4) * 18);
    }

    return (
      <div className="raw-source-pane" data-testid={testId} ref={paneRef}>
        <div className="raw-source-header" ref={headerRef}>
          {headerLeading}
          <h3>{title}</h3>
          {headerTrailing}
          <span
            className={`raw-source-dirty${dirty ? " is-visible" : ""}`}
            aria-label={dirty ? "Unsaved changes" : undefined}
          />
          {showSearch && (
            <SearchCombobox
              ref={searchRef}
              className="source-viewer-search raw-source-search"
              style={{ width: `${searchWidth}px` }}
              value={searchQuery}
              onChange={(next) => {
                setSearchQuery(next);
                setSearchOpen(true);
              }}
              open={searchOpen && normalizedQuery.length >= SEARCH_MIN_QUERY}
              onOpenChange={setSearchOpen}
              placeholder={searchAriaLabel}
              inputLabel={searchAriaLabel}
              inputClassName="source-viewer-search-input"
              mode="jump"
              resultsDisplay="popup"
              options={matches.map((match): SearchComboboxOption => ({
                id: `${match.start}-${match.snippet}`,
                className: "source-viewer-search-result",
                content: match.snippet,
                onActivate: () => jumpTo(match.start),
              }))}
              emptyContent={<div className="source-viewer-search-empty">No matches found.</div>}
              extra={
                searchQuery.trim().length > 0 && searchQuery.trim().length < SEARCH_MIN_QUERY
                  ? <div className="source-viewer-search-warning">Min 3 letters needed</div>
                  : null
              }
              listLabel={`${searchAriaLabel} results`}
              listClassName="source-viewer-search-popover source-viewer-search-results"
              closeOnActivate
              autoOpenOnFocus
              showClear={false}
              onRequestContentFocus={() => {
                editorRef.current?.focus();
              }}
            />
          )}
        </div>
        <textarea
          ref={editorRef}
          className="raw-source-editor"
          value={text}
          readOnly={locked}
          spellCheck={false}
          aria-label={editorAriaLabel}
          placeholder={loadError || ""}
          onChange={(event) => setText(event.target.value)}
        />
        {saveError && (
          <div className="extractor-modal" role="alertdialog">
            <div className="extractor-modal-card">
              <h3>Could not save</h3>
              <p>{saveError}</p>
              <button type="button" onClick={() => setSaveError(null)}>OK</button>
            </div>
          </div>
        )}
      </div>
    );
  },
);
