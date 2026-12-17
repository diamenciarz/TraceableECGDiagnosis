import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { DiagnosisTimeline } from "../signal/DiagnosisTimeline";
import type { DiagnosisTimelinePayload } from "../../types";
import { WIKI_TIMELINE_TAB_ID } from "./wikiTabs";
import type { WikiEventBus, WikiXDomain } from "./wikiEventBus";

type Domain = WikiXDomain;

type WikiTimelinePaneProps = {
  payload: DiagnosisTimelinePayload | null;
  samplingRate: number;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
};

function clampDomain(domain: Domain, full: Domain): Domain {
  const span = Math.max(1e-6, domain[1] - domain[0]);
  const fullSpan = Math.max(1e-6, full[1] - full[0]);
  const nextSpan = Math.min(span, fullSpan);
  let start = domain[0];
  let end = start + nextSpan;
  if (start < full[0]) {
    start = full[0];
    end = start + nextSpan;
  }
  if (end > full[1]) {
    end = full[1];
    start = end - nextSpan;
  }
  return [start, Math.max(start + 1e-6, end)];
}

function domainsEqual(left: Domain, right: Domain): boolean {
  return Math.abs(left[0] - right[0]) < 1e-6 && Math.abs(left[1] - right[1]) < 1e-6;
}

export function WikiTimelinePane({
  payload,
  samplingRate,
  wikiEventBus,
  wikiTabId = WIKI_TIMELINE_TAB_ID,
}: WikiTimelinePaneProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [height, setHeight] = useState(240);
  const nSamples = Math.max(0, payload?.n_samples ?? 0);
  const recordingDomain: Domain = [0, Math.max(1, nSamples - 1)];
  const [xLocked, setXLocked] = useState(true);
  const [domain, setDomain] = useState<Domain>(recordingDomain);
  const xLockedRef = useRef(xLocked);
  xLockedRef.current = xLocked;

  useLayoutEffect(() => {
    const host = hostRef.current;
    if (!host) {
      return;
    }
    const read = () => {
      const next = Math.max(80, Math.round(host.getBoundingClientRect().height));
      setHeight((current) => (current === next ? current : next));
    };
    const observer = new ResizeObserver(read);
    observer.observe(host);
    read();
    return () => observer.disconnect();
  }, []);

  const recordingDomainRef = useRef(recordingDomain);
  recordingDomainRef.current = recordingDomain;

  useEffect(() => {
    setDomain((current) => {
      const next = clampDomain(current, recordingDomain);
      return domainsEqual(current, next) ? current : next;
    });
  }, [nSamples]);

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    const unsubscribe = wikiEventBus.subscribe("x-domain", wikiTabId, (event) => {
      if (!xLockedRef.current) {
        return;
      }
      setDomain((current) => {
        const next = clampDomain(event.domain, recordingDomainRef.current);
        return domainsEqual(current, next) ? current : next;
      });
    });
    return () => {
      unsubscribe();
      wikiEventBus.closePublisher(wikiTabId);
    };
  }, [wikiEventBus, wikiTabId]);

  function onToggleXLock() {
    setXLocked((current) => !current);
  }

  function onXDomainChange(next: Domain) {
    const clamped = clampDomain(next, recordingDomain);
    setDomain(clamped);
    if (xLocked) {
      wikiEventBus?.publish({ topic: "x-domain", tabId: wikiTabId, domain: clamped });
    }
  }

  function onXReset() {
    setDomain(recordingDomain);
    if (xLocked) {
      wikiEventBus?.publish({ topic: "x-domain", tabId: wikiTabId, domain: recordingDomain });
    }
  }

  return (
    <div className="wiki-timeline-pane" data-testid="wiki-timeline-pane" ref={hostRef}>
      <DiagnosisTimeline
        payload={payload}
        samplingRate={samplingRate}
        height={height}
        fill
        xLocked={xLocked}
        onToggleXLock={onToggleXLock}
        xDomain={domain}
        onXDomainChange={onXDomainChange}
        onXReset={onXReset}
      />
    </div>
  );
}
