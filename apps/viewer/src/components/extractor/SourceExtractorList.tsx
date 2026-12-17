import { useState } from "react";

import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { useFoldState } from "../../hooks/useFoldState";
import { FoldAllButtons } from "../FoldAllButtons";
import { FoldTriangle } from "../FoldTriangle";
import { Icon } from "../kit/Icon";
import {
  createExtractorVersion,
  deleteExtractorVersion,
  fetchExtractorVersionUsage,
  renameExtractorVersion,
  type ExtractorSource,
  type ExtractorVersionGraph,
} from "../../services/api";
import { formatApiError } from "../../utils/apiError";

type SourceExtractorListProps = {
  sources: ExtractorSource[];
  selected: string;
  selectedVersionByPackage: Record<string, string>;
  onSelectSource: (name: string) => void;
  onSelectVersion: (packageName: string, version: string) => void;
  onPackageUpdated?: (source: ExtractorSource, nextVersion?: string) => void;
  locked?: boolean;
  readOnly?: boolean;
  enabledNames?: ReadonlySet<string>;
  onToggleEnabled?: (name: string, enabled: boolean) => void;
  listTestId?: string;
};

type Dialog =
  | { kind: "rename"; packageName: string; version: string; label: string }
  | { kind: "delete"; packageName: string; version: string }
  | {
      kind: "locked";
      packageName: string;
      version: string;
      action: "edit" | "delete";
      message: string;
      graphs: ExtractorVersionGraph[];
    }
  | { kind: "add"; packageName: string }
  | { kind: "error"; message: string }
  | null;

function labeledVersionName(version: string, label: string): string {
  const match = version.match(/^V\d+/i);
  const prefix = match ? match[0] : version;
  const slug = label.trim().replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "");
  return slug ? `${prefix}_${slug}` : prefix;
}

function nextVersionName(versions: string[]): string {
  let highest = 0;
  for (const version of versions) {
    const match = version.match(/^V(\d+)/i);
    if (match) {
      highest = Math.max(highest, Number(match[1]));
    }
  }
  return `V${highest + 1}`;
}

function canonicalVersionName(raw: string): string | null {
  const match = raw.trim().match(/^V(\d+)(?:[_\s]+(.*))?$/i);
  if (!match) {
    return null;
  }
  const prefix = `V${Number(match[1])}`;
  const slug = (match[2] || "").trim().replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "");
  return slug ? `${prefix}_${slug}` : prefix;
}

function AddVersionDialog({
  versions,
  defaultCopyFrom,
  busy,
  onCancel,
  onEmpty,
  onCopy,
}: {
  versions: string[];
  defaultCopyFrom: string;
  busy: boolean;
  onCancel: () => void;
  onEmpty: () => void;
  onCopy: (copyFrom: string, destName: string) => void;
}) {
  const [mode, setMode] = useState<"empty" | "copy">(versions.length ? "copy" : "empty");
  const [copyFrom, setCopyFrom] = useState(defaultCopyFrom || versions[0] || "");
  const [destName, setDestName] = useState(() => nextVersionName(versions));
  const canonical = canonicalVersionName(destName);
  const canCopy = versions.length > 0 && Boolean(copyFrom) && canonical != null
    && canonical !== copyFrom && !versions.includes(canonical);

  function submitCopy() {
    if (!canonical || !canCopy) {
      return;
    }
    onCopy(copyFrom, canonical);
  }

  return (
    <>
      <h3>Add a version</h3>
      <div className="extractor-add-choices">
        <label className="extractor-add-choice">
          <input
            type="radio"
            name="extractor-add-mode"
            checked={mode === "empty"}
            disabled={busy}
            onChange={() => setMode("empty")}
          />
          Fresh empty version
        </label>
        <label className="extractor-add-choice">
          <input
            type="radio"
            name="extractor-add-mode"
            checked={mode === "copy"}
            disabled={busy || !versions.length}
            onChange={() => setMode("copy")}
          />
          Copy existing version
        </label>
      </div>
      {mode === "copy" ? (
        <>
          <label>
            Version to copy
            <select
              aria-label="Version to copy"
              data-testid="extractor-add-copy-from"
              value={copyFrom}
              disabled={busy || !versions.length}
              onChange={(event) => setCopyFrom(event.target.value)}
            >
              {versions.map((version) => (
                <option key={version} value={version}>{version}</option>
              ))}
            </select>
          </label>
          <label>
            New version name
            <input
              aria-label="New version name"
              data-testid="extractor-add-name"
              value={destName}
              disabled={busy}
              autoFocus
              onChange={(event) => setDestName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  submitCopy();
                }
              }}
            />
          </label>
          {canonical && canonical !== destName.trim() ? (
            <p className="extractor-modal-preview">{canonical}</p>
          ) : null}
        </>
      ) : null}
      <div className="extractor-modal-actions">
        <button type="button" onClick={onCancel} disabled={busy}>Cancel</button>
        <button
          type="button"
          data-testid="extractor-add-confirm"
          disabled={busy || (mode === "copy" && !canCopy)}
          onClick={() => {
            if (mode === "copy") {
              submitCopy();
              return;
            }
            onEmpty();
          }}
        >
          Create
        </button>
      </div>
    </>
  );
}

export function SourceExtractorList({
  sources,
  selected,
  selectedVersionByPackage,
  onSelectSource,
  onSelectVersion,
  onPackageUpdated,
  locked = false,
  readOnly = false,
  enabledNames,
  onToggleEnabled,
  listTestId = "extractor-source-list",
}: SourceExtractorListProps) {
  const { isOpen, toggle, foldAll, unfoldAll, setOpenIds } = useFoldState();
  const [dialog, setDialog] = useState<Dialog>(null);
  const [busy, setBusy] = useState(false);
  useEscapeToClose(dialog !== null, () => setDialog(null));

  function chosenVersion(item: ExtractorSource): string {
    const current = selectedVersionByPackage[item.name];
    if (current && item.versions.includes(current)) {
      return current;
    }
    return item.latest_version || "";
  }

  async function withUsage(
    packageName: string,
    version: string,
    action: "edit" | "delete",
    onFree: () => void,
  ) {
    try {
      const usage = await fetchExtractorVersionUsage(packageName, version);
      if (usage.used) {
        setDialog({
          kind: "locked",
          packageName,
          version,
          action,
          message: `Source's version is used by ${usage.graphs?.length || 0} graphs. Rename or delete those graphs first, or copy this version instead.`,
          graphs: usage.graphs || [],
        });
        return;
      }
      onFree();
    } catch (error) {
      setDialog({ kind: "error", message: formatApiError(error) });
    }
  }

  async function onRename() {
    if (!dialog || dialog.kind !== "rename" || busy) {
      return;
    }
    const { packageName, version, label } = dialog;
    if (!label.trim()) {
      return;
    }
    setBusy(true);
    try {
      const updated = await renameExtractorVersion(packageName, version, label);
      onPackageUpdated?.(updated, updated.version);
      setDialog(null);
    } catch (error) {
      setDialog({ kind: "error", message: formatApiError(error) });
    } finally {
      setBusy(false);
    }
  }

  async function onDelete() {
    if (!dialog || dialog.kind !== "delete" || busy) {
      return;
    }
    const { packageName, version } = dialog;
    setBusy(true);
    try {
      const updated = await deleteExtractorVersion(packageName, version);
      const fallback = updated.versions.includes(selectedVersionByPackage[packageName] || "")
        ? selectedVersionByPackage[packageName]
        : updated.latest_version || undefined;
      onPackageUpdated?.(updated, fallback);
      setDialog(null);
    } catch (error) {
      setDialog({ kind: "error", message: formatApiError(error) });
    } finally {
      setBusy(false);
    }
  }

  const addItem = dialog?.kind === "add"
    ? sources.find((source) => source.name === dialog.packageName)
    : undefined;

  async function onCreate(mode: "empty" | "copy", copyFrom?: string, destName?: string) {
    if (!dialog || dialog.kind !== "add" || busy) {
      return;
    }
    const { packageName } = dialog;
    if (mode === "copy" && !copyFrom) {
      setDialog({ kind: "error", message: "No version to copy." });
      return;
    }
    setBusy(true);
    try {
      const updated = await createExtractorVersion(packageName, mode, copyFrom, destName);
      onSelectSource(packageName);
      onPackageUpdated?.(updated, updated.created_version);
      setOpenIds((current) => new Set(current).add(packageName));
      setDialog(null);
    } catch (error) {
      setDialog({ kind: "error", message: formatApiError(error) });
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div
        className={`source-extractor-list${locked ? " is-locked" : ""}`}
        data-testid={listTestId}
        aria-busy={locked}
      >
        {sources.length > 0 ? (
          <FoldAllButtons
            onFoldAll={foldAll}
            onUnfoldAll={() => unfoldAll(sources.map((item) => item.name))}
            foldTestId="extractor-list-fold-all"
            unfoldTestId="extractor-list-unfold-all"
            disabled={locked}
          />
        ) : null}
        {sources.map((item) => {
          const open = isOpen(item.name);
          const activeVersion = chosenVersion(item);
          const enabled = enabledNames ? enabledNames.has(item.name) : true;
          return (
            <div
              key={item.name}
              className={`source-extractor-package${enabled ? "" : " is-source-off"}`}
            >
              <div className={`source-extractor-item ${item.name === selected ? "is-active" : ""}`}>
                <button
                  type="button"
                  className="fold-toggle source-extractor-fold"
                  data-testid={`extractor-fold-${item.name}`}
                  aria-expanded={open}
                  disabled={locked}
                  title="Shift+click to fold or unfold all nested children"
                  aria-label={open ? `Hide versions of ${item.name}` : `Show versions of ${item.name}`}
                  onClick={(event) => {
                    event.stopPropagation();
                    toggle(item.name, { recursive: event.shiftKey });
                  }}
                >
                  <FoldTriangle expanded={open} />
                </button>
                {onToggleEnabled ? (
                  <button
                    type="button"
                    role="checkbox"
                    className="source-enable-toggle"
                    data-testid={`builder-source-enable-${item.name}`}
                    aria-checked={enabled}
                    aria-label={enabled ? `Disable ${item.name}` : `Enable ${item.name}`}
                    disabled={locked}
                    onClick={(event) => {
                      event.stopPropagation();
                      onToggleEnabled(item.name, !enabled);
                    }}
                  >
                    {enabled ? "✓" : ""}
                  </button>
                ) : null}
                <button
                  type="button"
                  className="source-extractor-item-main"
                  disabled={locked}
                  onClick={() => onSelectSource(item.name)}
                >
                  <strong>{item.name}</strong>
                  <div>{activeVersion || "no versions yet"}</div>
                </button>
              </div>
              {open && (
                <div className="source-extractor-versions" data-testid={`extractor-versions-${item.name}`}>
                  {item.versions.map((version) => (
                    <div
                      key={version}
                      className={`source-extractor-version-row ${version === activeVersion ? "is-chosen" : ""}`}
                    >
                      <button
                        type="button"
                        className="source-extractor-version"
                        data-testid={`extractor-version-${item.name}-${version}`}
                        disabled={locked}
                        onClick={() => onSelectVersion(item.name, version)}
                      >
                        {version}
                      </button>
                      {readOnly ? null : (
                        <div className="source-extractor-version-actions">
                          <button
                            type="button"
                            className="source-extractor-icon-btn"
                            data-testid={`extractor-version-edit-${item.name}-${version}`}
                            disabled={locked}
                            aria-label={`Rename ${version}`}
                            title="Rename version"
                            onClick={() => {
                              void withUsage(item.name, version, "edit", () => {
                                setDialog({ kind: "rename", packageName: item.name, version, label: "" });
                              });
                            }}
                          >
                            <Icon name="edit" label="Edit" showLabel={false} />
                          </button>
                          <button
                            type="button"
                            className="source-extractor-icon-btn is-danger"
                            data-testid={`extractor-version-delete-${item.name}-${version}`}
                            disabled={locked}
                            aria-label={`Delete ${version}`}
                            title="Delete version"
                            onClick={() => {
                              void withUsage(item.name, version, "delete", () => {
                                setDialog({ kind: "delete", packageName: item.name, version });
                              });
                            }}
                          >
                            <Icon name="delete" label="Delete" showLabel={false} />
                          </button>
                        </div>
                      )}
                    </div>
                  ))}
                  {readOnly ? null : (
                    <button
                      type="button"
                      className="source-extractor-add-version"
                      data-testid={`extractor-add-version-${item.name}`}
                      disabled={locked}
                      onClick={() => setDialog({ kind: "add", packageName: item.name })}
                    >
                      <Icon name="add" label="Add version" showLabel={false} />
                      <span>Add version</span>
                    </button>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
      {!readOnly && dialog && (
        <div className="extractor-modal is-global" role="dialog" aria-modal="true" data-testid="extractor-version-dialog">
          <div className={`extractor-modal-card${dialog.kind === "locked" ? " is-wide" : ""}${dialog.kind === "add" ? " is-add" : ""}`}>
            {dialog.kind === "rename" && (
              <>
                <h3>Rename {dialog.version}</h3>
                <p>The typed name is appended after the version number so sorting stays `V2_name`.</p>
                <label>
                  Name
                  <input
                    value={dialog.label}
                    autoFocus
                    aria-label="Version name"
                    onChange={(event) => setDialog({ ...dialog, label: event.target.value })}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        event.preventDefault();
                        void onRename();
                      }
                    }}
                  />
                </label>
                <p className="extractor-modal-preview">{labeledVersionName(dialog.version, dialog.label)}</p>
                <div className="extractor-modal-actions">
                  <button type="button" onClick={() => setDialog(null)} disabled={busy}>Cancel</button>
                  <button type="button" onClick={() => void onRename()} disabled={busy || !dialog.label.trim()}>
                    Save
                  </button>
                </div>
              </>
            )}
            {dialog.kind === "delete" && (
              <>
                <h3>Delete {dialog.version}?</h3>
                <p>
                  This removes `{dialog.packageName}/{dialog.version}` from disk. This cannot be undone.
                </p>
                <div className="extractor-modal-actions">
                  <button type="button" onClick={() => setDialog(null)} disabled={busy}>Cancel</button>
                  <button type="button" className="is-danger" onClick={() => void onDelete()} disabled={busy}>
                    Delete
                  </button>
                </div>
              </>
            )}
            {dialog.kind === "locked" && (
              <>
                <h3>Cannot {dialog.action} {dialog.version}</h3>
                <p>{dialog.message}</p>
                {dialog.graphs.length > 0 && (
                  <ul className="extractor-version-graphs">
                    {dialog.graphs.map((graph) => (
                      <li key={graph.run_id}>
                        {graph.run_id}
                        {graph.agent_name ? ` (${graph.agent_name})` : ""}
                        {graph.graph_path ? ` — ${graph.graph_path}` : ""}
                      </li>
                    ))}
                  </ul>
                )}
                <div className="extractor-modal-actions">
                  <button type="button" onClick={() => setDialog(null)}>OK</button>
                </div>
              </>
            )}
            {dialog.kind === "add" && (
              <AddVersionDialog
                versions={addItem?.versions ?? []}
                defaultCopyFrom={addItem ? chosenVersion(addItem) : ""}
                busy={busy}
                onCancel={() => setDialog(null)}
                onEmpty={() => void onCreate("empty")}
                onCopy={(version, destName) => void onCreate("copy", version, destName)}
              />
            )}
            {dialog.kind === "error" && (
              <>
                <h3>Could not update version</h3>
                <p>{dialog.message}</p>
                <div className="extractor-modal-actions">
                  <button type="button" onClick={() => setDialog(null)}>OK</button>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </>
  );
}
