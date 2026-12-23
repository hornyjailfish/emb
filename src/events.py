"""In-memory task event fan-out and SSE encoding.

The HTTP layer owns ``StreamingResponse`` and its no-buffering headers; this
module owns subscriber lifecycle and the wire-format strings yielded to it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping

_HEARTBEAT_SECONDS = 1.0
_SHUTDOWN = object()


def _sse(data: Mapping[str, object]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


class EventBus:
    """Fan task events out to SSE streams and wake them on shutdown."""

    _subscribers: set[asyncio.Queue[object]]
    _closed: bool

    def __init__(self) -> None:
        self._subscribers = set()
        self._closed = False

    def publish(self, data: Mapping[str, object]) -> None:
        """Queue a task payload for every current subscriber."""
        if self._closed:
            return
        for subscriber in tuple(self._subscribers):
            subscriber.put_nowait(data)

    async def stream(
        self,
        snapshot: Mapping[str, object],
        is_disconnected: Callable[[], Awaitable[bool]],
    ) -> AsyncGenerator[str, None]:
        """Yield a snapshot, task events, heartbeats, and a terminal shutdown.

        ``is_disconnected`` is normally ``Request.is_disconnected``. Keeping it
        as a callback avoids coupling this module to FastAPI or Starlette.
        """
        if self._closed:
            yield _sse({"type": "shutdown"})
            return

        subscriber: asyncio.Queue[object] = asyncio.Queue()
        self._subscribers.add(subscriber)
        try:
            yield _sse({"type": "snapshot", "data": snapshot})
            while True:
                # A timed wait notices shutdown/disconnect even if the peer does
                # not close first (for example, during a uvicorn reload).
                if self._closed or await is_disconnected():
                    yield _sse({"type": "shutdown"})
                    break
                try:
                    message = await asyncio.wait_for(
                        subscriber.get(), timeout=_HEARTBEAT_SECONDS
                    )
                except asyncio.TimeoutError:
                    # SSE comments keep proxies from buffering and give the loop
                    # another chance to observe shutdown or client disconnect.
                    yield ":\n\n"
                    continue
                if message is _SHUTDOWN:
                    yield _sse({"type": "shutdown"})
                    break
                yield _sse({"type": "task", "data": message})
        finally:
            self._subscribers.discard(subscriber)

    def close(self) -> None:
        """Wake every subscriber with a terminal shutdown notification."""
        self._closed = True
        for subscriber in tuple(self._subscribers):
            subscriber.put_nowait(_SHUTDOWN)
        self._subscribers.clear()

    def reset(self) -> None:
        """Allow subscribers for a new lifespan after the previous close."""
        self._closed = False
        self._subscribers.clear()
