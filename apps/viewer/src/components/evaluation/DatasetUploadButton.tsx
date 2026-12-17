import { useRef, useState, type ChangeEvent } from "react";

import type { DatasetImportResult } from "../../types";

type DatasetUploadButtonProps = {
  onUpload: (file: File) => Promise<DatasetImportResult>;
  busy?: boolean;
  disabled?: boolean;
};

export function DatasetUploadButton({ onUpload, busy = false, disabled = false }: DatasetUploadButtonProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [picked, setPicked] = useState<string>("");
  const waiting = busy;

  async function onChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) {
      return;
    }
    setPicked(file.name);
    await onUpload(file);
  }

  return (
    <div className="evaluation-dataset-upload">
      <input
        ref={inputRef}
        type="file"
        accept=".zip,application/zip"
        hidden
        data-testid="evaluation-dataset-upload-input"
        disabled={waiting || disabled}
        onChange={onChange}
      />
      <button
        type="button"
        className="signal-open-button"
        data-testid="evaluation-dataset-upload"
        disabled={waiting || disabled}
        onClick={() => inputRef.current?.click()}
      >
        {waiting ? "Uploading…" : "Upload dataset"}
      </button>
      {picked ? <span data-testid="evaluation-dataset-upload-name">{picked}</span> : null}
    </div>
  );
}
