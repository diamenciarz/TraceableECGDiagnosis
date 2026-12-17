"""One per-attempt seam for reservation and recording.

Observers see each provider attempt after the final payload is built and
before it is sent. This module imports nothing from ``app`` or
``graph_building``.
"""

from __future__ import annotations

import atexit
import contextvars
import json
import threading
import time
import uuid
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal, Protocol

_OBSERVERS: contextvars.ContextVar[tuple["AttemptObserver", ...]] = contextvars.ContextVar(
    "paid_attempt_observers",
    default=(),
)
_CURRENT: contextvars.ContextVar["AttemptInfo | None"] = contextvars.ContextVar(
    "paid_attempt_current",
    default=None,
)
_ACCEPTED: contextvars.ContextVar["AttemptInfo | None"] = contextvars.ContextVar(
    "paid_attempt_accepted",
    default=None,
)
_SENT_REQUEST: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "paid_attempt_sent_request",
    default=None,
)
_GATE: contextvars.ContextVar[int] = contextvars.ContextVar("paid_attempt_gate", default=0)
_REFUSER: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar(
    "paid_attempt_price_refuser",
    default=None,
)
_SNAPSHOT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "paid_attempt_price_snapshot",
    default=None,
)
_METERED_LEDGERS: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "paid_attempt_metered_ledgers",
    default=None,
)
_INVOKE: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "paid_attempt_invoke",
    default=(),
)
_CALLBACK_FLIGHT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "paid_attempt_callback_flight",
    default=False,
)
_CALLBACKS: contextvars.ContextVar[tuple[Any, ...]] = contextvars.ContextVar(
    "paid_attempt_client_callbacks",
    default=(),
)
_TRANSPORT: contextvars.ContextVar[Callable[[bool], Any] | None] = contextvars.ContextVar(
    "paid_attempt_transport_override",
    default=None,
)

_CLIENT_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}
_CLIENT_LOCK = threading.Lock()
_CLOSED = False


class StreamingNotSupported(RuntimeError):
    """A budget is installed and the payload asks to stream."""

    def __init__(self) -> None:
        super().__init__("streaming not supported under a budget")


class AttemptObserver(Protocol):
    def on_request(self, info: "AttemptInfo") -> None: ...

    def on_sent(self, info: "AttemptInfo") -> None: ...

    def on_result(self, info: "AttemptInfo", response: Any, usage: dict[str, Any]) -> None: ...

    def on_error(self, info: "AttemptInfo", exc: BaseException) -> None: ...


@dataclass(frozen=True)
class AttemptInfo:
    attempt_id: str
    invoke_id: str | None
    attempt_index: int
    use_case: str
    model: str
    payload: dict[str, Any]
    payload_bytes: int
    max_tokens: int | None
    worker_id: str
    kind: Literal["chat", "embedding"] = "chat"


def observers() -> tuple[AttemptObserver, ...]:
    return tuple(_OBSERVERS.get() or ())


def gate_installed() -> bool:
    return _GATE.get() > 0


def current_attempt() -> AttemptInfo | None:
    return _CURRENT.get()


def callback_holds_flight() -> bool:
    """True when the cost callback already counted this call as in flight."""
    return bool(_CALLBACK_FLIGHT.get())


def hold_callback_flight() -> contextvars.Token:
    return _CALLBACK_FLIGHT.set(True)


def release_callback_flight(token: contextvars.Token) -> None:
    _CALLBACK_FLIGHT.reset(token)


@contextmanager
def isolate_invoke_stack() -> Iterator[None]:
    """A budget starts with no inherited invoke scope and cannot leak one out."""
    token = _INVOKE.set(())
    try:
        yield
    finally:
        _INVOKE.reset(token)


def current_invoke_id() -> str | None:
    stack = _INVOKE.get()
    return stack[-1] if stack else None


def invoke_open() -> bool:
    return bool(_INVOKE.get())


def current_sent_request() -> Any:
    return _SENT_REQUEST.get()


def current_price_snapshot() -> dict[str, Any] | None:
    return _SNAPSHOT.get()


def installed_client_callbacks() -> tuple[Any, ...]:
    return tuple(_CALLBACKS.get() or ())


@contextmanager
def observe_attempts(observer: AttemptObserver) -> Iterator[None]:
    token = _OBSERVERS.set(tuple(_OBSERVERS.get() or ()) + (observer,))
    try:
        yield
    finally:
        _OBSERVERS.reset(token)


@contextmanager
def paid_gate(refuser: Callable[[str], None], snapshot: dict[str, Any] | None) -> Iterator[None]:
    """Mark a cost gate as installed and publish its price snapshot."""
    gate_token = _GATE.set(_GATE.get() + 1)
    refuse_token = _REFUSER.set(refuser)
    snap_token = _SNAPSHOT.set(snapshot)
    try:
        yield
    finally:
        _SNAPSHOT.reset(snap_token)
        _REFUSER.reset(refuse_token)
        _GATE.reset(gate_token)


@contextmanager
def price_snapshot(snapshot: dict[str, Any] | None) -> Iterator[None]:
    """Publish a frozen price table when no budget snapshot is already active."""
    if _SNAPSHOT.get() is not None:
        yield
        return
    token = _SNAPSHOT.set(snapshot)
    try:
        yield
    finally:
        _SNAPSHOT.reset(token)


def note_attempt_metered(attempt_id: str, ledger: Path) -> None:
    """Remember which cost.jsonl the gate wrote for this attempt."""
    attempt = str(attempt_id or "").strip()
    if not attempt:
        return
    current = dict(_METERED_LEDGERS.get() or {})
    current[attempt] = str(Path(ledger).resolve())
    _METERED_LEDGERS.set(current)


def metered_ledger(attempt_id: str) -> str | None:
    return dict(_METERED_LEDGERS.get() or {}).get(str(attempt_id or ""))


@contextmanager
def client_callbacks(handlers: Any) -> Iterator[None]:
    """Attach these handlers to chat clients built inside the scope.

    Only the earlier-matcher wrappers set this. An AST test pins the callers.
    """
    token = _CALLBACKS.set(tuple(handlers or ()))
    try:
        yield
    finally:
        _CALLBACKS.reset(token)


@contextmanager
def invoke_scope(invoke_id: str | None = None) -> Iterator[str]:
    iid = str(invoke_id or uuid.uuid4().hex)
    token = _INVOKE.set(tuple(_INVOKE.get() or ()) + (iid,))
    try:
        yield iid
    finally:
        _INVOKE.reset(token)
        _notify_invoke_closed(iid)


def push_invoke_scope(invoke_id: str | None = None) -> str:
    iid = str(invoke_id or uuid.uuid4().hex)
    _INVOKE.set(tuple(_INVOKE.get() or ()) + (iid,))
    return iid


def pop_invoke_scope() -> None:
    stack = tuple(_INVOKE.get() or ())
    if not stack:
        return
    iid = stack[-1]
    _INVOKE.set(stack[:-1])
    _notify_invoke_closed(iid)


def _notify_invoke_closed(invoke_id: str) -> None:
    for observer in observers():
        closer = getattr(observer, "on_invoke_closed", None)
        if closer is None:
            continue
        try:
            closer(invoke_id)
        except Exception:
            continue


@contextmanager
def override_transport(factory: Callable[[bool], Any]) -> Iterator[None]:
    """Tests replace the HTTP transport under the real SDK client."""
    token = _TRANSPORT.set(factory)
    try:
        yield
    finally:
        _TRANSPORT.reset(token)
        _drop_clients_for(factory)


def refuse_price(message: str) -> None:
    """The installed gate turns this into ``PriceUnknown``. Nothing is sent."""
    refuser = _REFUSER.get()
    if refuser is not None:
        refuser(message)
    raise RuntimeError(message)


def prompt_ceiling_bytes(payload: dict[str, Any]) -> int:
    """UTF-8 length of the JSON-serialised messages and tools."""
    chunks: list[str] = []
    messages = payload.get("messages")
    tools = payload.get("tools")
    if messages is not None:
        chunks.append(json.dumps(messages, ensure_ascii=False, separators=(",", ":"), default=str))
    if tools is not None:
        chunks.append(json.dumps(tools, ensure_ascii=False, separators=(",", ":"), default=str))
    return len("".join(chunks).encode("utf-8"))


def text_byte_length(texts: list[str]) -> int:
    return len("".join(texts).encode("utf-8"))


def worker_id_for_attempt() -> str:
    try:
        from run_records.context import current_agent

        agent = current_agent()
        agent_id = str(getattr(agent, "agent_id", "") or "").strip() if agent is not None else ""
        if agent_id:
            return agent_id
    except Exception:
        pass
    return threading.current_thread().name


def _index_for(invoke_id: str | None) -> int:
    # Sequential retries share a thread. A small lock covers async overlap.
    key = invoke_id or ""
    with _INDEX_LOCK:
        bucket = _INDEXES.setdefault(key, 0) + 1
        _INDEXES[key] = bucket
        return bucket


_INDEX_LOCK = threading.Lock()
_INDEXES: dict[str, int] = {}


def new_attempt(
    *,
    use_case: str,
    model: str,
    payload: dict[str, Any],
    payload_bytes: int,
    max_tokens: int | None,
    kind: Literal["chat", "embedding"] = "chat",
) -> AttemptInfo:
    invoke_id = current_invoke_id()
    return AttemptInfo(
        attempt_id=uuid.uuid4().hex,
        invoke_id=invoke_id,
        attempt_index=_index_for(invoke_id),
        use_case=use_case,
        model=model,
        payload=payload,
        payload_bytes=int(payload_bytes),
        max_tokens=max_tokens,
        worker_id=worker_id_for_attempt(),
        kind=kind,
    )


def begin_attempt(info: AttemptInfo) -> None:
    """Call every observer. A raise here means nothing was sent."""
    _CURRENT.set(info)
    try:
        for observer in observers():
            observer.on_request(info)
    except BaseException:
        _CURRENT.set(None)
        _ACCEPTED.set(None)
        raise
    _ACCEPTED.set(info)


def finish_result(response: Any, usage: dict[str, Any]) -> None:
    info = _ACCEPTED.get()
    if info is None:
        return
    try:
        for observer in observers():
            try:
                observer.on_result(info, response, usage)
            except Exception:
                continue
    finally:
        _ACCEPTED.set(None)
        _CURRENT.set(None)


def finish_error(exc: BaseException) -> None:
    info = _ACCEPTED.get()
    if info is None:
        return
    try:
        for observer in observers():
            try:
                observer.on_error(info, exc)
            except Exception:
                continue
    finally:
        _ACCEPTED.set(None)
        _CURRENT.set(None)


def _dispatch_sent(request: Any) -> None:
    info = _CURRENT.get()
    if info is None:
        return
    token = _SENT_REQUEST.set(request)
    try:
        for observer in observers():
            try:
                observer.on_sent(info)
            except Exception:
                continue
    finally:
        _SENT_REQUEST.reset(token)


def _on_sync_request(request: Any) -> None:
    _dispatch_sent(request)


async def _on_async_request(request: Any) -> None:
    _dispatch_sent(request)


def _connect_types() -> tuple[type[BaseException], ...]:
    found: list[type[BaseException]] = []
    for module_name in ("httpx", "httpx2"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        for name in ("ConnectError", "ConnectTimeout", "PoolTimeout"):
            cls = getattr(module, name, None)
            if isinstance(cls, type):
                found.append(cls)
    return tuple(found)


def attempt_not_sent(exc: BaseException) -> bool:
    """True when no request byte left the machine.

    ``APIConnectionError`` (including ``APITimeoutError``) whose ``__cause__``
    is ``ConnectError``, ``ConnectTimeout`` or ``PoolTimeout`` from httpx or
    httpx2. Anything else after the hook counts as sent.
    """
    import openai

    classes = _connect_types()
    if not classes:
        return False
    saw_connection = False
    saw_connect = False
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, openai.APIConnectionError):
            saw_connection = True
        if isinstance(current, classes):
            saw_connect = True
        current = current.__cause__ or current.__context__
    return saw_connection and saw_connect


def _cache_key(
    base_url: str | None, timeout: Any, deadline: float | None, socket_options: tuple[Any, ...], factory: Any
) -> tuple[Any, ...]:
    try:
        hash(timeout)
        timeout_key: Any = timeout
    except TypeError:
        timeout_key = ("unhashable", id(timeout))
    return (str(base_url or ""), timeout_key, deadline, socket_options, id(factory) if factory is not None else None)


DEADLINE_MESSAGE_PREFIX = "Model call exceeded the hard deadline"


def is_deadline_error(exc: BaseException) -> bool:
    """True when ``exc`` or anything it was raised from is the hard-deadline timeout."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = f"{current} {getattr(current, 'message', '')}"
        if DEADLINE_MESSAGE_PREFIX in text:
            return True
        current = current.__cause__ or current.__context__
    return False


def _request_deadline(base: float | None) -> float | None:
    """The client's deadline, narrowed by the role of the agent making the call."""
    from ecgpipeline.llm_settings import call_role, effective_deadline
    from run_records.context import current_agent

    return effective_deadline(base, call_role(current_agent()))


WALL_CLOCK_MESSAGE_PREFIX = "Worker wall-clock limit reached"


def is_wall_clock_error(exc: BaseException) -> bool:
    """True when ``exc`` or anything it was raised from is the worker wall-clock abort."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if WALL_CLOCK_MESSAGE_PREFIX in f"{current} {getattr(current, 'message', '')}":
            return True
        current = current.__cause__ or current.__context__
    return False


def _request_limit(base: float | None) -> tuple[float | None, bool, float]:
    """``(seconds this request may take, True when the worker wall clock binds, configured wall s)``."""
    from run_records.context import wall_deadline

    limit = _request_deadline(base)
    wall = wall_deadline()
    if wall is None:
        return limit, False, 0.0
    remaining = max(0.0, wall[0] - time.monotonic())
    if limit is None or remaining < limit:
        return remaining, True, wall[1]
    return limit, False, wall[1]


def _limit_error(request: Any, limit: float, by_wall: bool, wall_seconds: float) -> Exception:
    if not by_wall:
        return _deadline_error(request, limit)
    import openai

    message = f"{WALL_CLOCK_MESSAGE_PREFIX} ({wall_seconds:g} s); the in-flight model call was aborted"
    error = openai.APITimeoutError(request=request)
    error.message = message
    error.args = (message,)
    return error


def _deadline_error(request: Any, deadline: float) -> Exception:
    """The retryable timeout raised when a whole request outlives its deadline."""
    import openai

    message = f"{DEADLINE_MESSAGE_PREFIX} of {deadline:g} s (whole request, headers and body)"
    error = openai.APITimeoutError(request=request)
    error.message = message
    error.args = (message,)
    return error


def _cap_timeouts(request: Any, seconds: float) -> None:
    """No single connect, write, read or pool wait may outlast what is left of the deadline."""
    current = request.extensions.get("timeout") or {}
    request.extensions["timeout"] = {
        key: seconds if current.get(key) is None else min(float(current[key]), seconds)
        for key in ("connect", "read", "write", "pool")
    }


def _socket_options() -> tuple[tuple[int, int, int], ...]:
    from langchain_openai.chat_models._client_utils import (
        _resolve_socket_options,
        _should_bypass_socket_options_for_proxy_env,
    )

    if _should_bypass_socket_options_for_proxy_env(
        http_socket_options=None,
        http_client=None,
        http_async_client=None,
        openai_proxy=None,
    ):
        return ()
    return tuple(_resolve_socket_options(None))


def _build_pair(
    base_url: str | None, timeout: Any, deadline: float | None, factory: Callable[[bool], Any] | None
) -> tuple[Any, Any]:
    import asyncio
    import socket
    import time

    import openai
    from langchain_openai._compat import httpx as compat_httpx
    from langchain_openai.chat_models._client_utils import _DEFAULT_CONNECTION_LIMITS

    socket_options = _socket_options()

    class _HookedSync(openai.DefaultHttpxClient):
        def send(self, request, *, stream=False, **kwargs):
            limit, by_wall, wall_s = _request_limit(deadline)
            if stream or limit is None:
                return super().send(request, stream=stream, **kwargs)
            if by_wall and limit <= 0:
                raise _limit_error(request, limit, by_wall, wall_s)
            # A read timeout is per read, and a provider can keep a slow request alive with
            # keep-alive bytes, in the headers as well as the body. The request runs on a helper
            # thread and THIS thread waits at most ``limit`` seconds, so the caller always gets the
            # deadline error on time. The socket is captured as soon as it exists (httpcore trace),
            # and shut down at the deadline, which also ends the helper's blocked read.
            expired = threading.Event()
            finished = threading.Event()
            live: dict[str, Any] = {}
            outcome: dict[str, Any] = {}
            previous_trace = request.extensions.get("trace")

            def abort() -> None:
                expired.set()
                sock = live.get("socket")
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

            def trace(event_name: str, info: dict[str, Any]) -> None:
                if previous_trace is not None:
                    previous_trace(event_name, info)
                if event_name.endswith(".complete"):
                    getter = getattr(info.get("return_value"), "get_extra_info", None)
                    sock = getter("socket") if getter is not None else None
                    if sock is not None:
                        live["socket"] = sock
                        if expired.is_set():
                            abort()

            request.extensions["trace"] = trace
            _cap_timeouts(request, limit)
            send = super().send

            def work() -> None:
                response = None
                try:
                    response = send(request, stream=True, **kwargs)
                    outcome["response"] = response
                    if expired.is_set():
                        raise TimeoutError("deadline reached before the response arrived")
                    response.read()
                    if expired.is_set():
                        raise TimeoutError("deadline reached while reading the body")
                except BaseException as exc:  # noqa: BLE001 - handed to the caller thread
                    outcome["exc"] = exc
                    if response is not None:
                        try:
                            response.close()
                        except Exception:
                            pass
                finally:
                    finished.set()

            helper = threading.Thread(
                target=contextvars.copy_context().run, args=(work,), name="llm-request", daemon=True
            )
            started = time.monotonic()
            helper.start()
            if not finished.wait(limit):
                abort()
                finished.wait(1.0)  # the shutdown ends the helper's read; do not depend on it
                raise _limit_error(request, limit, by_wall, wall_s) from outcome.get("exc")
            exc = outcome.get("exc")
            if exc is not None:
                if expired.is_set() or time.monotonic() - started >= limit:
                    raise _limit_error(request, limit, by_wall, wall_s) from exc
                raise exc
            return outcome["response"]

        def close(self) -> None:
            if not self.is_closed:
                super().close()

        def __del__(self) -> None:
            try:
                self.close()
            except Exception:
                pass

    class _HookedAsync(openai.DefaultAsyncHttpxClient):
        async def send(self, request, *, stream=False, **kwargs):
            limit, by_wall, wall_s = _request_limit(deadline)
            if stream or limit is None:
                return await super().send(request, stream=stream, **kwargs)
            if by_wall and limit <= 0:
                raise _limit_error(request, limit, by_wall, wall_s)
            response = None
            try:
                _cap_timeouts(request, limit)
                async with asyncio.timeout(limit):
                    response = await super().send(request, stream=True, **kwargs)
                    await response.aread()
                return response
            except TimeoutError as exc:
                if response is not None:
                    await response.aclose()
                raise _limit_error(request, limit, by_wall, wall_s) from exc
            except BaseException:
                if response is not None:
                    await response.aclose()
                raise

        async def aclose(self) -> None:
            if not self.is_closed:
                await super().aclose()

        def __del__(self) -> None:
            try:
                if self.is_closed:
                    return
                import asyncio

                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(self.aclose())
            except Exception:
                pass

    def _kwargs(sync: bool) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "base_url": base_url,
            "timeout": timeout,
            "event_hooks": {"request": [_on_sync_request if sync else _on_async_request]},
        }
        if factory is not None:
            kwargs["transport"] = factory(sync)
            return kwargs
        if socket_options:
            transport_cls = compat_httpx.HTTPTransport if sync else compat_httpx.AsyncHTTPTransport
            kwargs["transport"] = transport_cls(
                socket_options=list(socket_options),
                limits=_DEFAULT_CONNECTION_LIMITS,
            )
        return kwargs

    return _HookedSync(**_kwargs(True)), _HookedAsync(**_kwargs(False))


def hooked_http_clients(*, base_url: str | None, timeout: Any, deadline: float | None) -> tuple[Any, Any]:
    """One hooked sync/async pair per (base URL, timeout, deadline, socket options).

    ``deadline`` is the wall-clock limit for one whole non-streaming request.

    The pair is cached and closed on process exit. A new pair is not built
    per ``chat_openai`` call, because ``DefaultHttpxClient`` does not close
    itself when it is garbage-collected.
    """
    factory = _TRANSPORT.get()
    key = _cache_key(base_url, timeout, deadline, _socket_options(), factory)
    with _CLIENT_LOCK:
        cached = _CLIENT_CACHE.get(key)
        if cached is not None:
            sync, async_client = cached
            if not getattr(sync, "is_closed", False):
                return cached
        pair = _build_pair(base_url, timeout, deadline, factory)
        _CLIENT_CACHE[key] = pair
        return pair


def _drop_clients_for(factory: Callable[[bool], Any]) -> None:
    marker = id(factory)
    with _CLIENT_LOCK:
        keys = [key for key in _CLIENT_CACHE if key[-1] == marker]
        pairs = [_CLIENT_CACHE.pop(key) for key in keys]
    _close_pairs(pairs)


def close_hooked_clients() -> None:
    """Close every cached hooked client. Safe to call more than once."""
    global _CLOSED
    with _CLIENT_LOCK:
        pairs = list(_CLIENT_CACHE.values())
        _CLIENT_CACHE.clear()
        _CLOSED = True
    _close_pairs(pairs)


def _close_pairs(pairs: list[tuple[Any, Any]]) -> None:
    import asyncio

    for sync, async_client in pairs:
        try:
            if sync is not None and not getattr(sync, "is_closed", False):
                sync.close()
        except Exception:
            pass
        try:
            if async_client is None or getattr(async_client, "is_closed", False):
                continue
            closer = getattr(async_client, "aclose", None)
            if closer is None:
                continue
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(closer())
            else:
                loop.create_task(closer())
        except Exception:
            pass


atexit.register(close_hooked_clients)


def _charge_open_scope(response: Any) -> None:
    """Ask the gate to ledger a scoped chat call before the invoke scope closes."""
    for observer in observers():
        charger = getattr(observer, "charge_scoped_call", None)
        if charger is None:
            continue
        charger(response)


def _client_has_cost_callback(llm: Any) -> bool:
    """True when this client already ledgers the call from ``RunCostCallback``.

    ``ecgpipeline`` cannot import ``graph_building``. The class name is enough:
    ``chat_openai`` stores the handlers on ``callbacks``.
    """
    callbacks = getattr(llm, "callbacks", None)
    handlers: list[Any] = []
    if isinstance(callbacks, (list, tuple)):
        handlers.extend(callbacks)
    elif callbacks is not None:
        for name in ("handlers", "inheritable_handlers"):
            found = getattr(callbacks, name, None)
            if isinstance(found, (list, tuple)):
                handlers.extend(found)
    return any(type(handler).__name__ == "RunCostCallback" for handler in handlers)


def scope_each_call(llm: Any) -> Any:
    """Open an invoke scope around each call when a gate is installed and none is open.

    Context-tab clients and the kb_matching V1 workers are built outside
    ``bind_paid_llm``. This wrapper is their invoke scope, and it asks the
    gate to charge the call before the scope closes. ``bind_paid_llm`` is not
    used here: this module cannot import ``app``.
    """
    if llm is None or getattr(llm, "_paid_scope_wrapped", False):
        return llm
    # A RunCostCallback on the client writes the row. Charging here as well
    # would double the ledger (the kb_matching V1 compare path).
    callback_writes = _client_has_cost_callback(llm)

    def _wrap(name: str, orig: Callable[..., Any]) -> Callable[..., Any]:
        if _is_async(orig):

            async def wrapped_async(*args: Any, **kwargs: Any) -> Any:
                if not gate_installed() or invoke_open():
                    return await orig(*args, **kwargs)
                with invoke_scope():
                    result = await orig(*args, **kwargs)
                    if not callback_writes:
                        _charge_open_scope(result)
                    return result

            return wrapped_async

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not gate_installed() or invoke_open():
                return orig(*args, **kwargs)
            with invoke_scope():
                result = orig(*args, **kwargs)
                if not callback_writes:
                    _charge_open_scope(result)
                return result

        return wrapped

    try:
        for name in ("invoke", "ainvoke", "generate", "agenerate", "stream", "astream", "batch", "abatch"):
            orig = getattr(llm, name, None)
            if callable(orig):
                object.__setattr__(llm, name, _wrap(name, orig))
        object.__setattr__(llm, "_paid_scope_wrapped", True)
        return llm
    except Exception:
        return _ScopedProxy(llm)


def _is_async(fn: Callable[..., Any]) -> bool:
    import inspect

    return inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn)


class _ScopedProxy:
    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_callback_writes", _client_has_cost_callback(inner))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        if not gate_installed() or invoke_open():
            return self._inner.invoke(*args, **kwargs)
        with invoke_scope():
            result = self._inner.invoke(*args, **kwargs)
            if not self._callback_writes:
                _charge_open_scope(result)
            return result


__all__ = [
    "AttemptInfo",
    "AttemptObserver",
    "StreamingNotSupported",
    "attempt_not_sent",
    "begin_attempt",
    "client_callbacks",
    "close_hooked_clients",
    "current_attempt",
    "current_invoke_id",
    "current_price_snapshot",
    "current_sent_request",
    "finish_error",
    "finish_result",
    "gate_installed",
    "hooked_http_clients",
    "installed_client_callbacks",
    "invoke_open",
    "invoke_scope",
    "new_attempt",
    "observe_attempts",
    "override_transport",
    "paid_gate",
    "pop_invoke_scope",
    "prompt_ceiling_bytes",
    "push_invoke_scope",
    "refuse_price",
    "scope_each_call",
    "text_byte_length",
    "worker_id_for_attempt",
]
