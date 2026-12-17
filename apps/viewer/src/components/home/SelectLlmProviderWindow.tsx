import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { LlmSettingsPanel } from "./LlmSettingsPanel";

type SelectLlmProviderWindowProps = {
  open: boolean;
  onClose: () => void;
};

export function SelectLlmProviderWindow({ open, onClose }: SelectLlmProviderWindowProps) {
  useEscapeToClose(open, onClose);
  if (!open) {
    return null;
  }

  return (
    <div
      className="home-screen"
      role="dialog"
      aria-modal="true"
      aria-labelledby="select-llm-provider-title"
      data-testid="select-llm-provider-window"
    >
      <header className="home-screen-header">
        <h2 id="select-llm-provider-title">Select LLM Provider</h2>
        <button type="button" onClick={onClose}>Close</button>
      </header>
      <div className="home-screen-body">
        <LlmSettingsPanel />
      </div>
    </div>
  );
}
