import { useEffect, useRef, useState } from "react";

export function isEndedRunStatus(status: string | undefined): boolean {
  return status === "completed" || status === "stopped" || status === "failed";
}

export function formatRuntime(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  return `${hours}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function RunTimer({
  elapsedS,
  running,
  testId,
}: {
  elapsedS: number;
  running: boolean;
  testId: string;
}) {
  const [now, setNow] = useState(() => Date.now());
  const anchor = useRef({ elapsedS, at: Date.now() });
  if (anchor.current.elapsedS !== elapsedS) {
    anchor.current = { elapsedS, at: Date.now() };
  }
  useEffect(() => {
    if (!running) {
      return;
    }
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [running]);
  const shown = running
    ? anchor.current.elapsedS + (now - anchor.current.at) / 1000
    : elapsedS;
  return (
    <span className="builder-run-timer" data-testid={testId}>
      {formatRuntime(shown)}
    </span>
  );
}
