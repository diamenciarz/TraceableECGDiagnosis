import type {
  DetailEntity,
  GraphNodeFocusRequest,
  PinnedCardSelection,
  SignalFocusRequest,
  SignalLeadOverlay,
  SignalScrollLeadRequest,
} from "../../types";

export type WikiXDomain = [number, number];

export type WikiEventTopic =
  | "x-domain"
  | "card-hover"
  | "card-pin"
  | "node-selection"
  | "graph-focus"
  | "scroll-lead"
  | "signal-focus"
  | "source-focus";

export type WikiXDomainEvent = {
  topic: "x-domain";
  tabId: string;
  domain: WikiXDomain;
};

export type WikiCardHoverEvent = {
  topic: "card-hover";
  tabId: string;
  overlays: SignalLeadOverlay[];
  highlightedNodeIds: string[];
};

export type WikiCardPinEvent = {
  topic: "card-pin";
  tabId: string;
  overlays: SignalLeadOverlay[];
  selection: PinnedCardSelection | null;
  highlightedNodeIds: string[];
};

export type WikiNodeSelectionEvent = {
  topic: "node-selection";
  tabId: string;
  entity: DetailEntity;
};

export type WikiGraphFocusEvent = {
  topic: "graph-focus";
  tabId: string;
  request: GraphNodeFocusRequest;
};

export type WikiScrollLeadEvent = {
  topic: "scroll-lead";
  tabId: string;
  request: SignalScrollLeadRequest | null;
};

export type WikiSignalFocusEvent = {
  topic: "signal-focus";
  tabId: string;
  request: SignalFocusRequest | null;
};

export type WikiSourceFocusEvent = {
  topic: "source-focus";
  tabId: string;
  targetSourceId: string | null;
  targetSectionIndex: number | null;
  targetArticleId: string | null;
  focusRequestToken: number;
  searchFocusRequestToken: number;
};

export type WikiEvent =
  | WikiXDomainEvent
  | WikiCardHoverEvent
  | WikiCardPinEvent
  | WikiNodeSelectionEvent
  | WikiGraphFocusEvent
  | WikiScrollLeadEvent
  | WikiSignalFocusEvent
  | WikiSourceFocusEvent;

export type WikiEventHandler<T extends WikiEvent = WikiEvent> = (event: T) => void;

type TopicListener = {
  tabId: string;
  handler: WikiEventHandler;
};

export type WikiEventBus = {
  publish: (event: WikiEvent) => void;
  subscribe: <T extends WikiEventTopic>(
    topic: T,
    tabId: string,
    handler: WikiEventHandler<Extract<WikiEvent, { topic: T }>>,
  ) => () => void;
  closePublisher: (tabId: string) => void;
  subscriberCount: (topic: WikiEventTopic) => number;
};

const STICKY_TOPICS: ReadonlySet<WikiEventTopic> = new Set([
  "x-domain",
  "card-hover",
  "card-pin",
  "node-selection",
]);

export function wikiEventTopicIsSticky(topic: WikiEventTopic): boolean {
  return STICKY_TOPICS.has(topic);
}

export function createWikiEventBus(): WikiEventBus {
  const listeners = new Map<WikiEventTopic, Set<TopicListener>>();
  const lastByTopic = new Map<WikiEventTopic, Map<string, WikiEvent>>();

  function topicListeners(topic: WikiEventTopic): Set<TopicListener> {
    const existing = listeners.get(topic);
    if (existing) {
      return existing;
    }
    const created = new Set<TopicListener>();
    listeners.set(topic, created);
    return created;
  }

  function topicLast(topic: WikiEventTopic): Map<string, WikiEvent> {
    const existing = lastByTopic.get(topic);
    if (existing) {
      return existing;
    }
    const created = new Map<string, WikiEvent>();
    lastByTopic.set(topic, created);
    return created;
  }

  return {
    publish(event) {
      if (wikiEventTopicIsSticky(event.topic)) {
        topicLast(event.topic).set(event.tabId, event);
      }
      for (const listener of topicListeners(event.topic)) {
        if (listener.tabId === event.tabId) {
          continue;
        }
        listener.handler(event);
      }
    },
    subscribe(topic, tabId, handler) {
      const listener: TopicListener = {
        tabId,
        handler: handler as WikiEventHandler,
      };
      const bucket = topicListeners(topic);
      bucket.add(listener);
      if (wikiEventTopicIsSticky(topic)) {
        for (const [publisherId, event] of topicLast(topic)) {
          if (publisherId === tabId) {
            continue;
          }
          listener.handler(event);
        }
      }
      return () => {
        bucket.delete(listener);
      };
    },
    closePublisher(tabId) {
      for (const last of lastByTopic.values()) {
        last.delete(tabId);
      }
    },
    subscriberCount(topic) {
      return topicListeners(topic).size;
    },
  };
}
