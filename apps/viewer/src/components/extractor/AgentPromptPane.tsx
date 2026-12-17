import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  fetchExtractorPrompt,
  resetExtractorPrompt,
  saveExtractorPrompt,
  type ExtractorPrompt,
  type ExtractorPromptFile,
} from "../../services/api";
import { FoldTriangle } from "../FoldTriangle";
import { Icon } from "../kit/Icon";
import { MarkdownView } from "../MarkdownView";
import { DocxTextEditor, type DocxTextEditorHandle } from "./DocxTextEditor";

type AgentPromptPaneProps = {
  packageName: string;
  version: string | null;
  extracting: boolean;
  runMode?: "toc" | "extract" | string | null;
  promptBusy?: boolean;
  reloadToken?: number;
  onToc: () => void;
  onStart: () => void;
  onStop: () => void;
  onSelectedPathChange?: (path: string) => void;
};

function ResetIcon() {
  return <Icon name="reset" label="Reset" showLabel={false} />;
}

function groupFiles(tree: ExtractorPromptFile[]) {
  const readme = tree.filter((file) => file.group === "readme");
  const prompts = tree.filter((file) => file.group === "prompts");
  const skills = tree.filter((file) => file.group === "skills");
  const other = tree.filter((file) => file.group === "other");
  return { readme, prompts, skills, other };
}

export function AgentPromptPane({
  packageName,
  version,
  extracting,
  runMode = null,
  promptBusy = false,
  reloadToken = 0,
  onToc,
  onStart,
  onStop,
  onSelectedPathChange,
}: AgentPromptPaneProps) {
  const [mode, setMode] = useState<"markdown" | "text">("markdown");
  const [filename, setFilename] = useState("prompts/transcribe.md");
  const [tree, setTree] = useState<ExtractorPromptFile[]>([]);
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set(["prompts", "skills"]));
  const [markdownText, setMarkdownText] = useState("");
  const [seed, setSeed] = useState<{ token: number; text: string; version: string } | null>(null);
  const editorRef = useRef<DocxTextEditorHandle>(null);

  const applyPayload = useCallback((payload: ExtractorPrompt) => {
    const treeFiles = payload.tree?.length
      ? payload.tree
      : (payload.files || []).map((name) => ({
          path: name,
          title: name.replace(/\.[^.]+$/, ""),
          group: name.startsWith("skills/")
            ? "skills"
            : name.startsWith("prompts/")
              ? "prompts"
              : name.toLowerCase() === "readme.md"
                ? "readme"
                : "other",
        }));
    const paths = treeFiles.map((file) => file.path);
    const path = paths.includes(payload.path || payload.filename)
      ? (payload.path || payload.filename)
      : (paths[0] || payload.path || payload.filename);
    setFilename(path);
    setTree(treeFiles);
    setExpanded((current) => {
      const next = new Set(current);
      for (const file of treeFiles) {
        if (file.group) {
          next.add(file.group);
        }
      }
      return next;
    });
    setMarkdownText(payload.text);
    setSeed((current) => ({
      token: (current?.token ?? 0) + 1,
      text: payload.text,
      version: path,
    }));
    onSelectedPathChange?.(path);
  }, [onSelectedPathChange]);

  const load = useCallback(
    async () => {
      const payload = await fetchExtractorPrompt(packageName, version ?? undefined, filename);
      return { text: payload.text, version: payload.path || payload.filename, exists: payload.exists };
    },
    [filename, packageName, version],
  );

  const save = useCallback(
    async (text: string, loadedFile?: string) => {
      const payload = await saveExtractorPrompt(
        packageName,
        text,
        version ?? undefined,
        loadedFile ?? filename,
      );
      applyPayload(payload);
    },
    [applyPayload, filename, packageName, version],
  );

  useEffect(() => {
    if (!packageName || !version) {
      return;
    }
    void fetchExtractorPrompt(packageName, version, filename).then(applyPayload);
  }, [applyPayload, filename, packageName, reloadToken, version]);

  useEffect(() => {
    if (!promptBusy) {
      return;
    }
    void (async () => {
      await editorRef.current?.saveIfDirty();
      setMode("markdown");
    })();
  }, [promptBusy]);

  const toggle = useCallback(async () => {
    if (mode === "markdown") {
      setMode("text");
      return;
    }
    const saved = await editorRef.current?.saveIfDirty() ?? true;
    if (!saved) {
      return;
    }
    const payload = await fetchExtractorPrompt(packageName, version ?? undefined, filename);
    applyPayload(payload);
    setMode("markdown");
  }, [applyPayload, filename, mode, packageName, version]);

  const onReset = useCallback(async () => {
    const payload = await resetExtractorPrompt(packageName, version ?? undefined);
    applyPayload(payload);
  }, [applyPayload, packageName, version]);

  const onPickFile = useCallback(async (nextFile: string) => {
    if (nextFile === filename) {
      return;
    }
    const saved = await editorRef.current?.saveIfDirty() ?? true;
    if (!saved) {
      return;
    }
    const payload = await fetchExtractorPrompt(packageName, version ?? undefined, nextFile);
    applyPayload(payload);
  }, [applyPayload, filename, packageName, version]);

  const groups = useMemo(() => groupFiles(tree), [tree]);

  function isOpen(key: string): boolean {
    return expanded.has(key);
  }

  function toggleFolder(key: string) {
    setExpanded((current) => {
      const next = new Set(current);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  }

  const controls = (
    <>
      <button
        type="button"
        role="switch"
        className={`docs-mode-toggle ${mode === "text" ? "is-left" : "is-right"}`}
        data-testid="agent-prompt-mode-toggle"
        aria-checked={mode === "text"}
        disabled={promptBusy}
        aria-label={mode === "markdown" ? "Show raw prompt text" : "Show markdown"}
        title={mode === "markdown" ? "Edit prompt text" : "Show markdown"}
        onClick={() => void toggle()}
      >
        <span className="docs-mode-toggle-knob" aria-hidden="true" />
      </button>
      <button
        type="button"
        className="raw-source-refresh"
        data-testid="agent-prompt-reset"
        disabled={promptBusy}
        aria-label="Reset prompt to default"
        title="Reset to default prompt"
        onClick={() => void onReset()}
      >
        <ResetIcon />
      </button>
    </>
  );

  const tocRunning = extracting && runMode === "toc";
  const extractRunning = extracting && runMode !== "toc";
  const runButton = (
    <div className="extractor-run-buttons">
      <button
        type="button"
        className={`extractor-run-toggle${tocRunning ? " is-stop" : ""}`}
        data-testid="extractor-toc"
        disabled={!version || extractRunning}
        onClick={() => {
          if (tocRunning) {
            onStop();
            return;
          }
          onToc();
        }}
      >
        {tocRunning ? (
          <Icon name="stop" label="Stop" />
        ) : (
          <Icon name="run" label="Table of Contents" />
        )}
      </button>
      <button
        type="button"
        className={`extractor-run-toggle${extractRunning ? " is-stop" : ""}`}
        data-testid="extractor-start"
        disabled={!version || tocRunning}
        onClick={() => {
          if (extractRunning) {
            onStop();
            return;
          }
          onStart();
        }}
      >
        {extractRunning ? (
          <Icon name="stop" label="Stop extraction" />
        ) : (
          <Icon name="run" label="Start extraction" />
        )}
      </button>
    </div>
  );

  function renderGroup(id: string, title: string, files: ExtractorPromptFile[]) {
    if (!files.length && id === "other") {
      return null;
    }
    return (
      <div className={`book-tree-node ${isOpen(id) ? "active" : ""}`}>
        <div className="book-tree-header-row">
          <button
            type="button"
            className="book-tree-toggle"
            data-testid={`agent-docs-toggle-${id}`}
            aria-expanded={isOpen(id)}
            aria-label={isOpen(id) ? `Collapse ${title}` : `Expand ${title}`}
            onClick={() => toggleFolder(id)}
          >
            <FoldTriangle expanded={isOpen(id)} />
          </button>
          <button
            type="button"
            className="book-section-title heading-level-1"
            onClick={() => toggleFolder(id)}
          >
            <span className="book-section-title-main">{title}</span>
          </button>
        </div>
        {isOpen(id) ? (
          <div className="book-tree-children">
            {files.length === 0 ? (
              <p className="kb-builder-progress-note">No files.</p>
            ) : (
              files.map((file) => (
                <button
                  key={file.path}
                  type="button"
                  className={`agent-prompt-file-btn ${file.path === filename ? "is-active" : ""}`}
                  data-testid={`agent-prompt-file-${file.path}`}
                  onClick={() => void onPickFile(file.path)}
                >
                  {file.title}
                </button>
              ))
            )}
          </div>
        ) : null}
      </div>
    );
  }

  const treePanel = (
    <div className="agent-prompt-tree" data-testid="agent-prompt-tree">
      {renderGroup("readme", "README", groups.readme)}
      {renderGroup("prompts", "Prompts", groups.prompts)}
      {renderGroup("skills", "Skills", groups.skills)}
      {renderGroup("other", "Other", groups.other)}
    </div>
  );

  return (
    <div className={`agent-prompt-pane${promptBusy ? " is-working" : ""}`} data-testid="agent-prompt-pane">
      <div className="raw-source-header">
        {controls}
        <h3>Agent Prompt</h3>
        {runButton}
      </div>
      <div className="agent-prompt-body">
        {treePanel}
        <div className="agent-prompt-editor">
          {mode === "text" ? (
            <DocxTextEditor
              ref={editorRef}
              title={filename}
              testId="agent-prompt-editor"
              packageName={packageName}
              searchAriaLabel="Search agent prompt"
              editorAriaLabel="Agent prompt editor"
              load={load}
              save={save}
              seed={seed}
            />
          ) : (
            <div className="agent-prompt-markdown">
              <MarkdownView source={markdownText} testId="agent-prompt-markdown" />
            </div>
          )}
          {promptBusy ? (
            <div className="agent-prompt-working" data-testid="agent-prompt-working" aria-live="polite">
              <div className="agent-prompt-working-bar"><span /></div>
              <p>Updating prompts…</p>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
