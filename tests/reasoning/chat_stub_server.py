"""Local OpenAI-compatible chat server for lead-request tests (no network).

It records the raw bytes of every request, answers from a script, and reports
``cached_tokens`` the way a provider with an exact-prefix cache does: the
longest common prefix of the prompt content (tool schemas, then each message)
with an earlier request that carried the same ``prompt_cache_key``. A request
without a key shares one anonymous bucket. Cache breakpoint annotations mark
where to cache; they are not prompt content and are left out of the prefix.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

BYTES_PER_TOKEN = 4
ANNOTATION_KEYS = ("prompt_cache_breakpoint", "cache_control", "extras")

Reply = dict[str, Any]
Responder = Callable[["RecordedRequest"], "Reply | HttpFailure"]


@dataclass
class RecordedRequest:
    index: int
    raw: bytes
    path: str
    headers: dict[str, str]
    body: dict[str, Any]
    cached_tokens: int = 0
    prompt_tokens: int = 0

    @property
    def messages(self) -> list[dict[str, Any]]:
        return list(self.body.get("messages") or [])

    @property
    def tool_names(self) -> list[str]:
        names: list[str] = []
        for item in self.body.get("tools") or []:
            fn = item.get("function") if isinstance(item, dict) else None
            if isinstance(fn, dict):
                names.append(str(fn.get("name") or ""))
        return names

    @property
    def system_text(self) -> str:
        for message in self.messages:
            if message.get("role") == "system":
                content = message.get("content")
                return content if isinstance(content, str) else json.dumps(content)
        return ""

    def message_bytes(self) -> list[bytes]:
        """Each message serialized the way it went on the wire (sorted keys off)."""
        return [json.dumps(item, ensure_ascii=False).encode("utf-8") for item in self.messages]


@dataclass
class HttpFailure:
    """Answer the request with this status instead of a completion."""

    status: int = 500


def tool_call_reply(name: str, args: dict[str, Any], *, call_id: str) -> Reply:
    return {
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        },
        "finish_reason": "tool_calls",
    }


def stop_reply(text: str = "done") -> Reply:
    return {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}


@dataclass
class ChatStubServer:
    """Serve ``/v1/chat/completions``. ``responder`` sees each request."""

    responder: Responder
    requests: list[RecordedRequest] = field(default_factory=list)
    _seen: dict[str, list[list[bytes]]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def do_POST(self) -> None:  # noqa: N802 - http.server API
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                status, reply = outer._answer(self.path, dict(self.headers.items()), raw)
                payload = json.dumps(reply).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: Any) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def _answer(
        self, path: str, headers: dict[str, str], raw: bytes
    ) -> tuple[int, dict[str, Any]]:
        body = json.loads(raw.decode("utf-8"))
        bucket = str(body.get("prompt_cache_key") or "")
        with self._lock:
            earlier = list(self._seen.get(bucket) or [])
            record = RecordedRequest(
                index=len(self.requests), raw=raw, path=path, headers=headers, body=body
            )
            record.prompt_tokens = max(1, len(raw) // BYTES_PER_TOKEN)
            units = prompt_units(body)
            record.cached_tokens = max(
                (_common_units_size(units, item) for item in earlier), default=0
            ) // BYTES_PER_TOKEN
            self.requests.append(record)
        reply = self.responder(record)
        if isinstance(reply, HttpFailure):
            return reply.status, {"error": {"message": "stub failure", "type": "server_error"}}
        with self._lock:
            self._seen.setdefault(bucket, []).append(units)
        return 200, {
            "id": f"chatcmpl-{record.index}",
            "object": "chat.completion",
            "created": 1,
            "model": str(body.get("model") or "stub"),
            "choices": [
                {
                    "index": 0,
                    "message": reply["message"],
                    "finish_reason": reply.get("finish_reason", "stop"),
                }
            ],
            "usage": {
                "prompt_tokens": record.prompt_tokens,
                "completion_tokens": 8,
                "total_tokens": record.prompt_tokens + 8,
                "prompt_tokens_details": {"cached_tokens": record.cached_tokens},
            },
        }

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(5)


def prompt_units(body: dict[str, Any]) -> list[bytes]:
    """The prompt as the cache sees it: tool schemas, then each message."""
    units = [json.dumps(body.get("tools"), ensure_ascii=False, sort_keys=True).encode("utf-8")]
    for message in body.get("messages") or []:
        units.append(strip_annotations(message))
    return units


def strip_annotations(message: dict[str, Any]) -> bytes:
    """One message without cache annotations, its content as one string."""
    copy = dict(message)
    content = copy.get("content")
    if isinstance(content, list):
        copy["content"] = "".join(
            str(block.get("text") or "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return json.dumps(copy, ensure_ascii=False, sort_keys=True).encode("utf-8")


def _common_units_size(left: list[bytes], right: list[bytes]) -> int:
    size = 0
    for one, two in zip(left, right):
        if one != two:
            break
        size += len(one)
    return size
