import type { PointerEvent } from "react";

type PaneSplitProps = {
  axis: "horizontal" | "vertical";
  label: string;
  valueNow: number;
  testId: string;
  dragging?: boolean;
  onPointerDown: (event: PointerEvent<HTMLButtonElement>) => void;
  onPointerMove?: (event: PointerEvent<HTMLButtonElement>) => void;
  onPointerUp: () => void;
  onClick?: () => void;
};

export function PaneSplit({
  axis,
  label,
  valueNow,
  testId,
  dragging = false,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  onClick,
}: PaneSplitProps) {
  return (
    <button
      type="button"
      className={`pane-split pane-split-${axis} ${dragging ? "is-dragging" : ""}`}
      aria-label={label}
      title={label}
      role="separator"
      aria-orientation={axis}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={valueNow}
      data-testid={testId}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onClick={onClick}
    />
  );
}
