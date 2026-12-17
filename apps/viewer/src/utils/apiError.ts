import axios from "axios";

const MAX_DETAIL_LENGTH = 600;

function sanitizeDetail(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) {
    return "";
  }
  if (trimmed.startsWith("<")) {
    return "";
  }
  if (trimmed.length > MAX_DETAIL_LENGTH) {
    return `${trimmed.slice(0, MAX_DETAIL_LENGTH)}…`;
  }
  return trimmed;
}

function formatValidationItem(item: unknown): string {
  if (typeof item === "string") {
    return sanitizeDetail(item);
  }
  if (!item || typeof item !== "object") {
    return "";
  }
  const record = item as { loc?: unknown; msg?: unknown };
  const msg = typeof record.msg === "string" ? sanitizeDetail(record.msg) : "";
  const loc = Array.isArray(record.loc)
    ? record.loc.filter((part) => part !== "body" && part !== "query").join(".")
    : "";
  if (msg && loc) {
    return `${loc}: ${msg}`;
  }
  return msg || loc;
}

export type LlmCatalogNotice = {
  title: string;
  message: string;
  steps: string[];
};

export function formatLlmCatalogError(error: unknown): LlmCatalogNotice {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (detail && typeof detail === "object") {
      const record = detail as {
        code?: string;
        title?: unknown;
        message?: unknown;
        steps?: unknown;
      };
      const steps = Array.isArray(record.steps)
        ? record.steps.map((item) => String(item).trim()).filter(Boolean)
        : [];
      const title = typeof record.title === "string" ? record.title.trim() : "";
      const message = typeof record.message === "string" ? record.message.trim() : "";
      if (record.code === "llm_catalog_unreachable" || title || steps.length) {
        return {
          title: title || "Could not list models",
          message,
          steps,
        };
      }
    }
  }
  return {
    title: "Could not list models",
    message: formatApiError(error),
    steps: [],
  };
}

function refusalText(record: Record<string, unknown>): string {
  const reason = typeof record.reason === "string" ? sanitizeDetail(record.reason) : "";
  if (!reason) {
    return "";
  }
  const statusName = typeof record.status === "string" ? record.status.trim() : "";
  return statusName ? `${statusName}: ${reason}` : reason;
}

function extractDetail(data: unknown): string {
  if (data == null) {
    return "";
  }
  if (typeof data === "string") {
    return sanitizeDetail(data);
  }
  if (typeof data !== "object") {
    return "";
  }
  const record = data as Record<string, unknown>;
  const direct = refusalText(record);
  if (direct) {
    return direct;
  }
  const detail = record.detail ?? record.message ?? record.error;
  if (typeof detail === "string") {
    return sanitizeDetail(detail);
  }
  if (Array.isArray(detail)) {
    return detail.map(formatValidationItem).filter(Boolean).join("; ");
  }
  if (detail && typeof detail === "object") {
    const nested = detail as Record<string, unknown>;
    const nestedRefusal = refusalText(nested);
    if (nestedRefusal) {
      return nestedRefusal;
    }
    if (typeof nested.message === "string") {
      return sanitizeDetail(nested.message);
    }
    if (typeof nested.msg === "string") {
      return sanitizeDetail(nested.msg);
    }
  }
  return "";
}

function statusLabel(status: number): string {
  if (status === 400) {
    return "Bad request";
  }
  if (status === 404) {
    return "Not found";
  }
  if (status === 408 || status === 504) {
    return "Timed out";
  }
  if (status === 422) {
    return "Invalid request";
  }
  if (status >= 500) {
    return `Server error (${status})`;
  }
  return `HTTP ${status}`;
}

export function httpStatus(error: unknown): number | undefined {
  if (axios.isAxiosError(error)) {
    return error.response?.status;
  }
  return undefined;
}

/** Turn an Axios/backend failure into a message the left panel can show. */
export function formatApiError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const payload = error.response?.data;
    if (payload && typeof payload === "object") {
      const record = payload as { status?: unknown; message?: unknown; detail?: unknown };
      if (record.status === "model_unreachable") {
        const text = typeof record.message === "string"
          ? record.message
          : typeof record.detail === "string"
            ? record.detail
            : "";
        if (text.trim()) {
          return sanitizeDetail(text);
        }
      }
    }
    const status = error.response?.status;
    const detail = extractDetail(error.response?.data);
    if (detail) {
      return status && status >= 500 ? `${statusLabel(status)}: ${detail}` : detail;
    }
    if (error.code === "ECONNABORTED" || /timeout/i.test(error.message)) {
      return "The request timed out. The backend may still be working; try again.";
    }
    if (!error.response) {
      return "Could not reach the backend. Is it running?";
    }
    return status ? statusLabel(status) : sanitizeDetail(error.message) || "Request failed";
  }
  if (error instanceof Error) {
    return sanitizeDetail(error.message) || "Request failed";
  }
  const text = sanitizeDetail(String(error));
  return text || "Request failed";
}
