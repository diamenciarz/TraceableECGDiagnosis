import { useEffect, useRef, useState, type MouseEvent as ReactMouseEvent } from "react";

import type { DiagnosisMotivation, DiagnosisRankingEntry } from "../types";
import { parseMotivationLinks, type MotivationCitation } from "../utils/motivationLinks";
import { useEscapeToClose } from "../hooks/useEscapeToClose";
import { clamp, computeInitialRect, computeMaximizedRect, type WindowRect } from "../utils/windowGeometry";

type MotivationWindowProps = {
  open: boolean;
  entry: DiagnosisRankingEntry | null;
  topInset: number;
  maximizedLeftInset: number;
  maximizedRightInset: number;
  onCitationClick: (citation: MotivationCitation) => void;
  onClose: () => void;
};

const MIN_WIDTH = 380;
const MIN_HEIGHT = 280;

export function MotivationWindow({
  open,
  entry,
  topInset,
  maximizedLeftInset,
  maximizedRightInset,
  onCitationClick,
  onClose,
}: MotivationWindowProps) {
  useEscapeToClose(open && Boolean(entry), onClose);
  const [windowRect, setWindowRect] = useState<WindowRect>(() => (
    computeInitialRect(topInset, maximizedLeftInset, maximizedRightInset, MIN_WIDTH, MIN_HEIGHT)
  ));
  const [isMinimized, setIsMinimized] = useState(false);
  const [isMaximized, setIsMaximized] = useState(false);
  const previousRectRef = useRef<WindowRect>(windowRect);
  const dragStateRef = useRef<{ startX: number; startY: number; originX: number; originY: number } | null>(null);
  const resizeStateRef = useRef<{
    startX: number;
    startY: number;
    originWidth: number;
    originHeight: number;
  } | null>(null);

  useEffect(() => {
    if (!open) {
      return;
    }
    function onMove(event: MouseEvent) {
      if (dragStateRef.current) {
        const dx = event.clientX - dragStateRef.current.startX;
        const dy = event.clientY - dragStateRef.current.startY;
        setWindowRect((current) => ({
          ...current,
          x: dragStateRef.current!.originX + dx,
          y: clamp(dragStateRef.current!.originY + dy, topInset, window.innerHeight - 40),
        }));
      }
      if (resizeStateRef.current) {
        const dx = event.clientX - resizeStateRef.current.startX;
        const dy = event.clientY - resizeStateRef.current.startY;
        setWindowRect((current) => ({
          ...current,
          width: Math.max(MIN_WIDTH, resizeStateRef.current!.originWidth + dx),
          height: Math.max(MIN_HEIGHT, resizeStateRef.current!.originHeight + dy),
        }));
      }
    }
    function onUp() {
      dragStateRef.current = null;
      resizeStateRef.current = null;
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [open, topInset]);

  if (!open || !entry) {
    return null;
  }

  const motivations: DiagnosisMotivation[] = entry.motivations?.length
    ? entry.motivations
    : entry.rationale
      ? [{ text: entry.rationale, citations: entry.citations ?? [] }]
      : [];

  return (
    <section
      className={`source-viewer ${isMinimized ? "is-minimized" : ""}`}
      data-testid="motivation-window"
      style={{
        left: windowRect.x,
        top: windowRect.y,
        width: isMinimized ? 380 : windowRect.width,
        height: isMinimized ? 60 : windowRect.height,
      }}
    >
      <div className="source-viewer-header">
        <div
          className="source-viewer-drag-handle"
          onMouseDown={(event: ReactMouseEvent<HTMLDivElement>) => {
            event.preventDefault();
            if (isMaximized) {
              setIsMaximized(false);
              setWindowRect(previousRectRef.current);
            }
            dragStateRef.current = {
              startX: event.clientX,
              startY: event.clientY,
              originX: windowRect.x,
              originY: windowRect.y,
            };
          }}
        >
          <h3>Motivation</h3>
          {!isMinimized && <p>{entry.name}</p>}
        </div>
        <div className="source-viewer-actions">
          <button type="button" onClick={() => setIsMinimized((value) => !value)}>
            {isMinimized ? "Expand" : "Minimize"}
          </button>
          <button
            type="button"
            onClick={() => {
              if (isMaximized) {
                setIsMaximized(false);
                setWindowRect(previousRectRef.current);
                return;
              }
              previousRectRef.current = windowRect;
              setIsMaximized(true);
              setIsMinimized(false);
              setWindowRect(computeMaximizedRect(topInset, maximizedLeftInset, maximizedRightInset));
            }}
          >
            {isMaximized ? "Restore" : "Maximize"}
          </button>
          <button type="button" onClick={onClose}>Close</button>
        </div>
      </div>
      {!isMinimized && (
        <div className="source-viewer-body motivation-window-body">
          {motivations.length === 0 ? (
            <p>No motivation recorded.</p>
          ) : motivations.map((item, index) => (
            <article key={`${entry.name}-${index}`} className="motivation-block">
              <p>
                {parseMotivationLinks(item.text, item.citations).map((part, partIndex) => (
                  part.kind === "text" ? (
                    <span key={partIndex}>{part.text}</span>
                  ) : (
                    <button
                      key={partIndex}
                      type="button"
                      className="motivation-link"
                      onClick={() => onCitationClick(part.citation)}
                    >
                      {part.text}
                    </button>
                  )
                ))}
              </p>
            </article>
          ))}
        </div>
      )}
      {!isMinimized && (
        <div
          className="source-viewer-resize-handle"
          onMouseDown={(event: ReactMouseEvent<HTMLDivElement>) => {
            event.preventDefault();
            setIsMaximized(false);
            resizeStateRef.current = {
              startX: event.clientX,
              startY: event.clientY,
              originWidth: windowRect.width,
              originHeight: windowRect.height,
            };
          }}
        />
      )}
    </section>
  );
}
