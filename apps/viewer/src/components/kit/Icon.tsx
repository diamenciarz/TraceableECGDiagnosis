import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Brush,
  ChevronsDownUp,
  ChevronsUpDown,
  CirclePlus,
  ExternalLink,
  FileText,
  Maximize2,
  Minimize2,
  Minus,
  Pencil,
  Play,
  RotateCcw,
  Search,
  Send,
  Square,
  Trash2,
  Upload,
  X,
  type LucideIcon,
} from "lucide-react";

export type IconName =
  | "close"
  | "minimise"
  | "maximise"
  | "restore"
  | "detach"
  | "open-page"
  | "open-in-signal"
  | "search"
  | "back"
  | "forward"
  | "run"
  | "stop"
  | "fold"
  | "unfold"
  | "edit"
  | "delete"
  | "upload"
  | "add"
  | "broom"
  | "send"
  | "reset";

const ICON_COMPONENTS: Record<IconName, LucideIcon> = {
  close: X,
  minimise: Minus,
  maximise: Maximize2,
  restore: Minimize2,
  detach: ExternalLink,
  "open-page": FileText,
  "open-in-signal": Activity,
  search: Search,
  back: ArrowLeft,
  forward: ArrowRight,
  run: Play,
  stop: Square,
  fold: ChevronsDownUp,
  unfold: ChevronsUpDown,
  edit: Pencil,
  delete: Trash2,
  upload: Upload,
  add: CirclePlus,
  broom: Brush,
  send: Send,
  reset: RotateCcw,
};

/** Actions that stay icon-only in the UI (tooltip + aria-label on the control). */
export const ICON_ONLY_NAMES: ReadonlySet<IconName> = new Set([
  "close",
  "search",
  "back",
  "forward",
  "minimise",
  "maximise",
  "restore",
]);

export function isIconOnlyName(name: IconName): boolean {
  return ICON_ONLY_NAMES.has(name);
}

export type IconProps = {
  name: IconName;
  /** Human label; used for visible text when `showLabel` is true. */
  label: string;
  showLabel?: boolean;
  className?: string;
};

export function Icon({ name, label, showLabel, className }: IconProps) {
  const Glyph = ICON_COMPONENTS[name];
  const visibleLabel = showLabel ?? !isIconOnlyName(name);
  const rootClass = visibleLabel ? "app-icon-labeled" : "app-icon-solo";
  const iconClass = ["app-icon", className].filter(Boolean).join(" ");

  return (
    <span className={rootClass}>
      <Glyph className={iconClass} aria-hidden="true" focusable="false" strokeWidth={1.75} />
      {visibleLabel ? <span className="app-icon-label">{label}</span> : null}
    </span>
  );
}

export function iconNameForTreeAction(icon: string): IconName | null {
  if (icon === "edit" || icon === "delete" || icon === "broom" || icon === "add") {
    return icon;
  }
  return null;
}
