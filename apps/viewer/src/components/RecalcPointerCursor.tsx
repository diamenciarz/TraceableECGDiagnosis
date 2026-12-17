import { useEffect, useState } from "react";

const lastPointer = { x: 0, y: 0 };

type RecalcPointerCursorProps = {
  active: boolean;
};

export function RecalcPointerCursor({ active }: RecalcPointerCursorProps) {
  const [pos, setPos] = useState(lastPointer);

  useEffect(() => {
    function onMove(event: PointerEvent) {
      const x = Number.isFinite(event.clientX) ? event.clientX : lastPointer.x;
      const y = Number.isFinite(event.clientY) ? event.clientY : lastPointer.y;
      lastPointer.x = x;
      lastPointer.y = y;
      if (active) {
        setPos({ x, y });
      }
    }

    window.addEventListener("pointermove", onMove);
    return () => {
      window.removeEventListener("pointermove", onMove);
    };
  }, [active]);

  useEffect(() => {
    const root = document.documentElement;
    if (!active) {
      root.classList.remove("is-window-recalc");
      return;
    }

    root.classList.add("is-window-recalc");
    setPos({ x: lastPointer.x, y: lastPointer.y });
    return () => {
      root.classList.remove("is-window-recalc");
    };
  }, [active]);

  if (!active) {
    return null;
  }

  return (
    <div
      className="recalc-pointer-spinner"
      data-testid="window-recalc-cursor"
      role="status"
      aria-label="Recalculating graph"
      style={{ transform: `translate(${pos.x + 14}px, ${pos.y + 14}px)` }}
    >
      <span className="recalc-pointer-spinner-disc" />
    </div>
  );
}
