import { useState, type ReactNode } from "react";

type GraphSideDrawerProps = {
  label: string;
  testId: string;
  children: ReactNode;
};

export function GraphSideDrawer({ label, testId, children }: GraphSideDrawerProps) {
  const [open, setOpen] = useState(true);

  return (
    <div
      className={`graph-side-drawer ${open ? "" : "is-stowed"}`}
      data-testid={testId}
      data-open={open ? "true" : "false"}
    >
      <button
        type="button"
        className="graph-side-drawer-toggle"
        aria-label={open ? `Hide ${label}` : `Show ${label}`}
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
      >
        {open ? ">" : "<"}
      </button>
      <div className="graph-side-drawer-body">{children}</div>
    </div>
  );
}
