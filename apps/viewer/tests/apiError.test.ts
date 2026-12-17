import axios from "axios";
import { describe, expect, it } from "vitest";

import { formatApiError, formatLlmCatalogError, httpStatus } from "../src/utils/apiError";

describe("formatApiError", () => {
  it("uses FastAPI detail instead of the Axios status-code message", () => {
    const error = new axios.AxiosError(
      "Request failed with status code 500",
      "ERR_BAD_RESPONSE",
      undefined,
      undefined,
      {
        status: 500,
        statusText: "Internal Server Error",
        headers: {},
        config: { headers: new axios.AxiosHeaders() },
        data: { detail: "Unexpected evaluation error: KeyError: 'lead'" },
      },
    );
    expect(formatApiError(error)).toBe(
      "Server error (500): Unexpected evaluation error: KeyError: 'lead'",
    );
  });

  it("joins FastAPI validation errors", () => {
    const error = new axios.AxiosError(
      "Request failed with status code 422",
      "ERR_BAD_REQUEST",
      undefined,
      undefined,
      {
        status: 422,
        statusText: "Unprocessable Entity",
        headers: {},
        config: { headers: new axios.AxiosHeaders() },
        data: {
          detail: [
            { loc: ["body", "signal_id"], msg: "Field required", type: "missing" },
            { loc: ["body", "graph_path"], msg: "Input should be a valid string", type: "string_type" },
          ],
        },
      },
    );
    expect(formatApiError(error)).toBe(
      "signal_id: Field required; graph_path: Input should be a valid string",
    );
  });

  it("explains timeouts and missing backend", () => {
    const timeout = new axios.AxiosError("timeout of 20000ms exceeded", "ECONNABORTED");
    expect(formatApiError(timeout)).toMatch(/timed out/i);

    const offline = new axios.AxiosError("Network Error", "ERR_NETWORK");
    expect(formatApiError(offline)).toMatch(/could not reach the backend/i);
  });

  it("falls back to Error.message", () => {
    expect(formatApiError(new Error("disk full"))).toBe("disk full");
  });

  it("reads a delineator refusal reason from both 409 shapes", () => {
    const reason = "OpenECG pin does not match the loaded model";
    const flat = new axios.AxiosError(
      "Request failed with status code 409",
      "ERR_BAD_REQUEST",
      undefined,
      undefined,
      {
        status: 409,
        statusText: "Conflict",
        headers: {},
        config: { headers: new axios.AxiosHeaders() },
        data: { strategy: "OpenEcg", status: "unverified", reason },
      },
    );
    const nested = new axios.AxiosError(
      "Request failed with status code 409",
      "ERR_BAD_REQUEST",
      undefined,
      undefined,
      {
        status: 409,
        statusText: "Conflict",
        headers: {},
        config: { headers: new axios.AxiosHeaders() },
        data: { detail: { strategy: "OpenEcg", status: "unverified", reason } },
      },
    );
    expect(formatApiError(flat)).toBe(`unverified: ${reason}`);
    expect(formatApiError(nested)).toBe(`unverified: ${reason}`);
  });

  it("shows a model-unreachable cause without a 503 prefix", () => {
    const error = new axios.AxiosError(
      "Request failed with status code 503",
      "ERR_BAD_RESPONSE",
      undefined,
      undefined,
      {
        status: 503,
        statusText: "Service Unavailable",
        headers: {},
        config: { headers: new axios.AxiosHeaders() },
        data: {
          status: "model_unreachable",
          cause: "bad_key",
          detail: "The model API key is missing or invalid. Set it in settings.",
          message: "The model API key is missing or invalid. Set it in settings.",
          user_fixable: true,
          wait: false,
        },
      },
    );
    expect(formatApiError(error)).toBe("The model API key is missing or invalid. Set it in settings.");
  });

  it("turns a local catalog 502 into a notice without WinError text", () => {
    const error = new axios.AxiosError(
      "Request failed with status code 502",
      "ERR_BAD_RESPONSE",
      undefined,
      undefined,
      {
        status: 502,
        statusText: "Bad Gateway",
        headers: {},
        config: { headers: new axios.AxiosHeaders() },
        data: {
          detail: {
            code: "llm_catalog_unreachable",
            title: "Local GPU is not connected",
            message: "Nothing is listening at http://127.0.0.1:11434/v1.",
            steps: [
              "Start it with ollama serve (the tray app also starts the server).",
              "Keep Base URL at http://127.0.0.1:11434/v1, then click Fetch models.",
            ],
          },
        },
      },
    );
    expect(formatLlmCatalogError(error)).toEqual({
      title: "Local GPU is not connected",
      message: "Nothing is listening at http://127.0.0.1:11434/v1.",
      steps: [
        "Start it with ollama serve (the tray app also starts the server).",
        "Keep Base URL at http://127.0.0.1:11434/v1, then click Fetch models.",
      ],
    });
  });

  it("reads the HTTP status from Axios errors", () => {
    const missing = new axios.AxiosError(
      "Request failed with status code 404",
      "ERR_BAD_REQUEST",
      undefined,
      undefined,
      {
        status: 404,
        statusText: "Not Found",
        headers: {},
        config: { headers: new axios.AxiosHeaders() },
        data: { detail: "Unknown reasoning job" },
      },
    );
    expect(httpStatus(missing)).toBe(404);
    expect(httpStatus(new Error("nope"))).toBeUndefined();
  });
});
