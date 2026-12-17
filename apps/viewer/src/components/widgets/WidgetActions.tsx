import { useLayoutEffect, type ReactNode } from "react";

import { Icon } from "../kit/Icon";
import { useWindowManagerOptional } from "../windows/WindowManager";

type WidgetActionsProps = {
  widgetId: string;
  title: string;
  children: ReactNode;
  showOpenPage?: boolean;
  showOpenInSignal?: boolean;
  onOpenPage?: () => void;
  onOpenInSignal?: () => void;
};

export function WidgetActions({
  widgetId,
  title,
  children,
  showOpenPage = false,
  showOpenInSignal = false,
  onOpenPage,
  onOpenInSignal,
}: WidgetActionsProps) {
  const manager = useWindowManagerOptional();

  useLayoutEffect(() => {
    if (!manager) {
      return;
    }
    manager.registerWidgetRenderer(widgetId, () => children);
  });

  const actionButtons = (
    <>
      {showOpenPage ? (
        <button
          type="button"
          className="widget-action-detach"
          data-testid={`widget-open-page-${widgetId}`}
          aria-label="Open page"
          title="Open page"
          onClick={() => onOpenPage?.()}
        >
          <Icon name="open-page" label="Open page" />
        </button>
      ) : null}
      {showOpenInSignal ? (
        <button
          type="button"
          className="widget-action-detach"
          data-testid={`widget-open-signal-${widgetId}`}
          aria-label="Open in signal"
          title="Open in signal"
          onClick={() => onOpenInSignal?.()}
        >
          <Icon name="open-in-signal" label="Open in signal" />
        </button>
      ) : null}
      {manager ? (
        <button
          type="button"
          className="widget-action-detach"
          data-testid={`widget-detach-${widgetId}`}
          aria-label={`Detach ${title}`}
          title={`Detach ${title}`}
          onClick={() => manager.detachWidget({ widgetId, title })}
        >
          <Icon name="detach" label="Detach" />
        </button>
      ) : null}
    </>
  );

  if (!manager && !showOpenPage && !showOpenInSignal) {
    return <>{children}</>;
  }

  return (
    <div className="widget-with-actions" data-testid={`widget-${widgetId}`}>
      {showOpenPage || showOpenInSignal || manager ? (
        <div className="widget-actions" data-testid={`widget-actions-${widgetId}`}>
          {actionButtons}
        </div>
      ) : null}
      {children}
    </div>
  );
}
