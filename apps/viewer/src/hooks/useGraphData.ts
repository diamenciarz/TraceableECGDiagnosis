import { useEffect, useRef, useState } from "react";

import { fetchGraph } from "../services/api";
import { formatApiError } from "../utils/apiError";
import type { GraphResponse } from "../types";

const graphCache = new Map<string, GraphResponse>();

export function useGraphData(graphPath: string | null) {
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const requestId = useRef(0);

  useEffect(() => {
    if (!graphPath) {
      setGraph(null);
      setError(null);
      setLoading(false);
      return;
    }

    const cached = graphCache.get(graphPath);
    if (cached) {
      setGraph(cached);
      setError(null);
      setLoading(false);
    } else {
      setGraph(null);
      setLoading(true);
      setError(null);
    }

    const current = ++requestId.current;
    fetchGraph(graphPath)
      .then((result) => {
        if (requestId.current !== current) return;
        graphCache.set(graphPath, result);
        setGraph(result);
      })
      .catch((err: unknown) => {
        if (requestId.current !== current) return;
        setError(formatApiError(err));
      })
      .finally(() => {
        if (requestId.current === current) {
          setLoading(false);
        }
      });
  }, [graphPath]);

  return { graph, loading, error };
}
