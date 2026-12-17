import { Icon, type IconName } from "../kit/Icon";

export type TaskbarEntry = {
  id: string;
  title: string;
  icon?: IconName;
};

type TaskbarProps = {
  entries: TaskbarEntry[];
  onRestore: (id: string) => void;
};

export function Taskbar({ entries, onRestore }: TaskbarProps) {
  if (!entries.length) {
    return null;
  }
  return (
    <footer className="window-taskbar" data-testid="window-taskbar">
      {entries.map((entry) => (
        <button
          key={entry.id}
          type="button"
          className="window-taskbar-item"
          data-testid={`window-taskbar-item-${entry.id}`}
          title={entry.title}
          onClick={() => onRestore(entry.id)}
        >
          {entry.icon ? <Icon name={entry.icon} label={entry.title} showLabel={false} /> : null}
          <span className="window-taskbar-label">{entry.title}</span>
        </button>
      ))}
    </footer>
  );
}
