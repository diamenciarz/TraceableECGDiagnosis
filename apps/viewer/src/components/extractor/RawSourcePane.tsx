import { useCallback, useEffect, useRef, useState } from "react";

import {
  cancelExtractorRawRegenerate,
  fetchExtractorRaw,
  fetchExtractorRawJob,
  saveExtractorRaw,
  startExtractorRawRegenerate,
} from "../../services/api";
import { DocxTextEditor } from "./DocxTextEditor";
import { Icon } from "../kit/Icon";

type RawSourcePaneProps = {
  packageName: string;
  version: string | null;
  searchFocusToken: number;
};

export function RawSourcePane({ packageName, version, searchFocusToken }: RawSourcePaneProps) {
  const [busy, setBusy] = useState(false);
  const jobIdRef = useRef<string | null>(null);
  const busyRef = useRef(false);
  const [seed, setSeed] = useState<{ token: number; text: string; version: string } | null>(null);

  const save = useCallback(
    (text: string, loadedVersion?: string) =>
      saveExtractorRaw(packageName, text, loadedVersion ?? version ?? undefined),
    [packageName, version],
  );

  const cancelRegenerate = useCallback(async () => {
    const jobId = jobIdRef.current;
    if (!jobId) {
      return;
    }
    try {
      await cancelExtractorRawRegenerate(jobId);
    } catch {
      jobIdRef.current = null;
      busyRef.current = false;
      setBusy(false);
    }
  }, []);

  const startRegenerate = useCallback(async () => {
    if (busyRef.current) {
      return;
    }
    busyRef.current = true;
    setBusy(true);
    try {
      const started = await startExtractorRawRegenerate(packageName, version ?? undefined);
      jobIdRef.current = started.id;
      while (jobIdRef.current === started.id) {
        const job = await fetchExtractorRawJob(started.id);
        if (job.status === "completed") {
          setSeed((current) => ({
            token: (current?.token ?? 0) + 1,
            text: job.text || "",
            version: job.version,
          }));
          break;
        }
        if (job.status === "cancelled" || job.status === "failed") {
          break;
        }
        await new Promise((resolve) => window.setTimeout(resolve, 300));
      }
    } finally {
      jobIdRef.current = null;
      busyRef.current = false;
      setBusy(false);
    }
  }, [packageName, version]);

  const load = useCallback(async () => {
    const payload = await fetchExtractorRaw(packageName, version ?? undefined);
    if (!payload.exists) {
      void startRegenerate();
    }
    return payload;
  }, [packageName, startRegenerate, version]);

  useEffect(() => {
    return () => {
      const jobId = jobIdRef.current;
      jobIdRef.current = null;
      busyRef.current = false;
      if (jobId) {
        void cancelExtractorRawRegenerate(jobId);
      }
    };
  }, [packageName, version]);

  const regenerate = useCallback(async () => {
    if (busyRef.current) {
      await cancelRegenerate();
      return;
    }
    await startRegenerate();
  }, [cancelRegenerate, startRegenerate]);

  return (
    <DocxTextEditor
      title="Raw Source"
      testId="raw-source-pane"
      packageName={packageName}
      searchFocusToken={searchFocusToken}
      searchAriaLabel="Search raw source"
      editorAriaLabel="Raw source editor"
      extraLocked={busy}
      load={load}
      save={save}
      seed={seed}
      headerLeading={(
        <button
          type="button"
          className={`raw-source-refresh${busy ? " is-busy" : ""}`}
          aria-label={busy ? "Cancel regenerating raw source" : "Regenerate raw source from PDF"}
          title={busy ? "Cancel" : "Regenerate from PDF"}
          disabled={!packageName}
          onClick={() => void regenerate()}
        >
          <Icon name="reset" label="Regenerate raw source from PDF" showLabel={false} />
        </button>
      )}
    />
  );
}
