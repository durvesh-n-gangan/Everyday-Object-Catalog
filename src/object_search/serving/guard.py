"""What every API request passes through: host, key, rate and size checks, errors and logging."""

from __future__ import annotations

import asyncio
import hmac
import logging
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LOG = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 5_000_000
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 64_000  # room for the form around the photo
BODY_SECONDS = 20.0
MAX_CLIENTS = 10_000
LOCAL_NAMES = frozenset({"127.0.0.1", "localhost", "[::1]"})
OPEN_PATHS = frozenset({"/", "/ui", "/v1/health"})  # no data, so no key: page, health check
COSTLY_PATHS = frozenset({"/v1/predict", "/v1/search"})
STATUS = {
    "unauthorized": 401,
    "forbidden": 403,
    "not_found": 404,
    "method_not_allowed": 405,
    "timeout": 408,
    "too_large": 413,
    "unsupported_media": 415,
    "invalid_request": 422,
    "rate_limited": 429,
    "internal": 500,
    "unavailable": 503,
}


class ApiError(Exception):
    """An answer other than success; `code` is one of STATUS."""

    def __init__(self, code: str, message: str, fields: Mapping[str, str] | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.fields = code, message, dict(fields or {})


def error_response(error: ApiError, request_id: str) -> JSONResponse:
    body = {
        "code": error.code,
        "message": error.message,
        "request_id": request_id,
        "fields": error.fields,
    }
    headers = {"Retry-After": "60"} if error.code == "rate_limited" else None
    return JSONResponse({"error": body}, STATUS[error.code], headers)


@dataclass
class RateLimiter:
    """A token bucket per client: `per_minute` requests at once, refilled evenly. 0 = no limit."""

    per_minute: int = 30
    clock: Callable[[], float] = time.monotonic
    _buckets: dict[str, tuple[float, float]] = field(default_factory=dict)

    def allow(self, client: str) -> bool:
        if self.per_minute <= 0:
            return True
        now, rate = self.clock(), self.per_minute / 60
        if client not in self._buckets and len(self._buckets) >= MAX_CLIENTS:
            # A bucket that is full again carries no information. If none is, forget the oldest.
            full = [
                known
                for known, (left, before) in self._buckets.items()
                if left + (now - before) * rate >= self.per_minute
            ]
            for known in full or [min(self._buckets, key=lambda c: self._buckets[c][1])]:
                del self._buckets[known]
        left, before = self._buckets.get(client, (float(self.per_minute), now))
        left = min(float(self.per_minute), left + (now - before) * rate)
        self._buckets[client] = (max(left - 1, 0.0) if left >= 1 else left, now)
        return left >= 1


class Slots:
    """At most `running` jobs at once and `waiting` in line; others are told to come back."""

    def __init__(self, running: int = 2, waiting: int = 32, seconds: float = 2.0) -> None:
        self._free = threading.Semaphore(running)
        self._places = threading.Semaphore(running + waiting)
        self._seconds = seconds

    def __enter__(self) -> None:
        if not self._places.acquire(blocking=False):
            raise ApiError("unavailable", "too many requests are waiting; try again soon")
        if not self._free.acquire(timeout=self._seconds):
            self._places.release()
            raise ApiError("unavailable", "the server is busy; try again soon")

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._free.release()
        self._places.release()


class Guard:
    """ASGI middleware. Without an API key the server answers only this computer."""

    def __init__(self, app: ASGIApp, limiter: RateLimiter, api_key: str | None = None) -> None:
        self._app = app
        self._limiter = limiter
        self._key = None if api_key is None else api_key.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        request_id, started, status = uuid.uuid4().hex, time.perf_counter(), 0
        scope.setdefault("state", {})["request_id"] = request_id

        async def reply(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Content-Type-Options"] = "nosniff"
                headers.setdefault("Cache-Control", "no-store")
            await send(message)

        try:
            self._check(scope)
            body = await _read_body(receive)
            if body is not None:
                await self._app(scope, _replay(body, receive), reply)
        except ApiError as error:
            await error_response(error, request_id)(scope, receive, reply)
        except Exception as error:
            # The message could repeat what the user sent, so only its type and place are logged.
            place = "".join(traceback.format_tb(error.__traceback__))
            LOG.error("%s failed with %s\n%s", request_id, type(error).__name__, place)
            if status == 0:
                failure = ApiError("internal", "something went wrong on the server")
                await error_response(failure, request_id)(scope, receive, reply)
        finally:
            taken = (time.perf_counter() - started) * 1000
            LOG.info(
                "%s %s %r %d %.0f ms", request_id, scope["method"], scope["path"], status, taken
            )

    def _check(self, scope: Scope) -> None:
        headers = Headers(scope=scope)
        if self._key is None:
            # Another website could reach this server through a name that points here.
            if headers.get("host", "").rsplit(":", 1)[0] not in LOCAL_NAMES:
                raise ApiError("forbidden", "open this page as http://127.0.0.1")
        elif scope["path"] not in OPEN_PATHS and not hmac.compare_digest(
            headers.get("x-api-key", "").encode(), self._key
        ):
            raise ApiError("unauthorized", "send the API key in the X-API-Key header")
        client = scope["client"][0] if scope.get("client") else "unknown"
        if scope["path"] in COSTLY_PATHS and not self._limiter.allow(client):
            raise ApiError("rate_limited", "too many requests; wait a minute")


async def _read_body(receive: Receive) -> bytes | None:
    """The whole body, refused as soon as it is too large; None when the client has gone."""
    chunks, size = [], 0
    try:
        async with asyncio.timeout(BODY_SECONDS):
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return None
                chunks.append(message.get("body", b""))
                size += len(chunks[-1])
                if size > MAX_BODY_BYTES:
                    limit = MAX_UPLOAD_BYTES // 1_000_000
                    raise ApiError("too_large", f"photos can be at most {limit} MB")
                if not message.get("more_body", False):
                    return b"".join(chunks)
    except TimeoutError:
        raise ApiError("timeout", "the request took too long to arrive") from None


def _replay(body: bytes, receive: Receive) -> Receive:
    waiting: list[dict[str, Any]] = [{"type": "http.request", "body": body, "more_body": False}]

    async def next_message() -> Message:
        return waiting.pop() if waiting else await receive()

    return next_message
