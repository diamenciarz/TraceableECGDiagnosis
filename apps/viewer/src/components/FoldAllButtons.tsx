import { Icon } from "./kit/Icon";

type FoldAllButtonsProps = {
  onFoldAll: () => void;
  onUnfoldAll: () => void;
  foldTestId: string;
  unfoldTestId: string;
  disabled?: boolean;
};

/** Shared Fold all / Unfold all chrome used by nested trees. */
export function FoldAllButtons({
  onFoldAll,
  onUnfoldAll,
  foldTestId,
  unfoldTestId,
  disabled = false,
}: FoldAllButtonsProps) {
  return (
    <div className="builder-fold-actions">
      <button
        type="button"
        className="builder-fold-action"
        onClick={onFoldAll}
        disabled={disabled}
        data-testid={foldTestId}
      >
        <Icon name="fold" label="Fold all" />
      </button>
      <button
        type="button"
        className="builder-fold-action"
        onClick={onUnfoldAll}
        disabled={disabled}
        data-testid={unfoldTestId}
      >
        <Icon name="unfold" label="Unfold all" />
      </button>
    </div>
  );
}
