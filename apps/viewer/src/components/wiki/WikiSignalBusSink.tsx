import {
  cloneElement,
  isValidElement,
  useEffect,
  useState,
  type ReactElement,
  type ReactNode,
} from "react";

import type { SignalFocusRequest, SignalLeadOverlay, SignalScrollLeadRequest } from "../../types";
import type { WikiEventBus } from "./wikiEventBus";
import { WIKI_SIGNAL_TAB_ID, type WikiTarget } from "./wikiTabs";

type SignalBusSinkProps = {
  hoverTraceOverlays?: SignalLeadOverlay[];
  pinnedTraceOverlays?: SignalLeadOverlay[];
  focusRequest?: SignalFocusRequest | null;
  scrollLeadRequest?: SignalScrollLeadRequest | null;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
  onOpenTarget?: (target: WikiTarget) => void;
};

const EMPTY_OVERLAYS: SignalLeadOverlay[] = [];

function latestByToken<T extends { token: number }>(bus: T | null, app: T | null): T | null {
  if (!bus) {
    return app;
  }
  if (!app) {
    return bus;
  }
  return bus.token >= app.token ? bus : app;
}

export function WikiSignalBusSink({
  children,
  wikiEventBus,
  wikiTabId = WIKI_SIGNAL_TAB_ID,
  focusRequest = null,
  scrollLeadRequest = null,
}: SignalBusSinkProps & { children: ReactNode }) {
  const [hoverTraceOverlays, setHoverTraceOverlays] = useState<SignalLeadOverlay[]>(EMPTY_OVERLAYS);
  const [pinnedTraceOverlays, setPinnedTraceOverlays] = useState<SignalLeadOverlay[]>(EMPTY_OVERLAYS);
  const [busScrollLead, setBusScrollLead] = useState<SignalScrollLeadRequest | null>(null);
  const [busFocus, setBusFocus] = useState<SignalFocusRequest | null>(null);

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    const unsubscribers = [
      wikiEventBus.subscribe("card-hover", wikiTabId, (event) => {
        setHoverTraceOverlays(event.overlays);
      }),
      wikiEventBus.subscribe("card-pin", wikiTabId, (event) => {
        setPinnedTraceOverlays(event.overlays);
      }),
      wikiEventBus.subscribe("scroll-lead", wikiTabId, (event) => {
        setBusScrollLead(event.request);
      }),
      wikiEventBus.subscribe("signal-focus", wikiTabId, (event) => {
        setBusFocus(event.request);
      }),
    ];
    return () => {
      for (const unsubscribe of unsubscribers) {
        unsubscribe();
      }
      wikiEventBus.closePublisher(wikiTabId);
    };
  }, [wikiEventBus, wikiTabId]);

  if (!isValidElement(children)) {
    return children;
  }
  const injected: SignalBusSinkProps = {
    hoverTraceOverlays,
    pinnedTraceOverlays,
    focusRequest: latestByToken(busFocus, focusRequest),
    scrollLeadRequest: latestByToken(busScrollLead, scrollLeadRequest),
    wikiEventBus,
    wikiTabId,
  };
  return cloneElement(children as ReactElement<SignalBusSinkProps>, injected);
}
