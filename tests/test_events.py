"""Synthetic EventBus tests: no HTTP server, database, or model required."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncGenerator, Awaitable, Callable

from src.events import EventBus

_SNAPSHOT_SSE = (
    'data: {"type": "snapshot", "data": {"queue_size": 0, "label": "台"}}\n\n'
)
_SHUTDOWN_SSE = 'data: {"type": "shutdown"}\n\n'


async def _connected() -> bool:
    return False


class EventBusTests(unittest.IsolatedAsyncioTestCase):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        self.bus: EventBus = EventBus()
        self.streams: list[AsyncGenerator[str, None]] = []
        self.snapshot: dict[str, object] = {"queue_size": 0, "label": "台"}

    async def asyncTearDown(self) -> None:
        self.bus.close()
        for stream in self.streams:
            await stream.aclose()

    def _stream(
        self,
        is_disconnected: Callable[[], Awaitable[bool]] = _connected,
    ) -> AsyncGenerator[str, None]:
        stream = self.bus.stream(self.snapshot, is_disconnected)
        self.streams.append(stream)
        return stream

    async def test_snapshot_and_task_payloads_match_existing_sse(self) -> None:
        stream = self._stream()
        self.assertEqual(await anext(stream), _SNAPSHOT_SSE)

        payload = {
            "record_id": "marker_views:1",
            "status": "queued",
            "kind": "vpr",
        }
        self.bus.publish(payload)
        expected = 'data: {"type": "task", "data": {"record_id": "marker_views:1", "status": "queued", "kind": "vpr"}}\n\n'
        self.assertEqual(await asyncio.wait_for(anext(stream), timeout=0.2), expected)

        await stream.aclose()

    async def test_publish_fans_out_to_every_current_stream(self) -> None:
        first = self._stream()
        second = self._stream()
        self.assertEqual(await anext(first), _SNAPSHOT_SSE)
        self.assertEqual(await anext(second), _SNAPSHOT_SSE)

        payload = {"record_id": "free-1", "status": "processing", "kind": "vpr"}
        self.bus.publish(payload)
        expected = 'data: {"type": "task", "data": {"record_id": "free-1", "status": "processing", "kind": "vpr"}}\n\n'
        self.assertEqual(await asyncio.wait_for(anext(first), timeout=0.2), expected)
        self.assertEqual(await asyncio.wait_for(anext(second), timeout=0.2), expected)

    async def test_closed_bus_emits_only_shutdown(self) -> None:
        self.bus.close()
        self.bus.publish({"record_id": "ignored"})

        stream = self._stream()
        self.assertEqual(await anext(stream), _SHUTDOWN_SSE)
        with self.assertRaises(StopAsyncIteration):
            _ = await anext(stream)

    async def test_close_wakes_a_subscriber_waiting_for_an_event(self) -> None:
        stream = self._stream()
        self.assertEqual(await anext(stream), _SNAPSHOT_SSE)

        waiting = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        self.bus.close()

        self.assertEqual(await asyncio.wait_for(waiting, timeout=0.2), _SHUTDOWN_SSE)
        with self.assertRaises(StopAsyncIteration):
            _ = await anext(stream)

    async def test_idle_heartbeat_then_disconnect_shutdown(self) -> None:
        disconnected = False

        async def is_disconnected() -> bool:
            return disconnected

        stream = self._stream(is_disconnected)
        self.assertEqual(await anext(stream), _SNAPSHOT_SSE)

        heartbeat = await asyncio.wait_for(anext(stream), timeout=1.5)
        self.assertEqual(heartbeat, ":\n\n")

        disconnected = True
        self.assertEqual(
            await asyncio.wait_for(anext(stream), timeout=0.2), _SHUTDOWN_SSE
        )
        with self.assertRaises(StopAsyncIteration):
            _ = await anext(stream)

    async def test_close_reset_supports_sequential_lifespans(self) -> None:
        old_stream = self._stream()
        self.assertEqual(await anext(old_stream), _SNAPSHOT_SSE)
        old_waiting = asyncio.create_task(anext(old_stream))
        await asyncio.sleep(0)

        # Reset immediately after close, before the old generator is scheduled.
        # Its queued sentinel must still terminate only the old stream.
        self.bus.close()
        self.bus.reset()
        new_stream = self._stream()
        self.assertEqual(await anext(new_stream), _SNAPSHOT_SSE)

        self.bus.publish({"record_id": "new", "status": "done", "kind": "vpr"})
        self.assertEqual(
            await asyncio.wait_for(old_waiting, timeout=0.2), _SHUTDOWN_SSE
        )
        expected = 'data: {"type": "task", "data": {"record_id": "new", "status": "done", "kind": "vpr"}}\n\n'
        self.assertEqual(
            await asyncio.wait_for(anext(new_stream), timeout=0.2), expected
        )

        self.bus.close()
        self.assertEqual(
            await asyncio.wait_for(anext(new_stream), timeout=0.2), _SHUTDOWN_SSE
        )

    async def test_cancelling_a_wait_allows_a_clean_new_lifespan(self) -> None:
        stream = self._stream()
        self.assertEqual(await anext(stream), _SNAPSHOT_SSE)

        waiting = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        _ = waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting

        self.bus.close()
        self.bus.reset()
        replacement = self._stream()
        self.assertEqual(await anext(replacement), _SNAPSHOT_SSE)
        self.bus.publish({"record_id": "after-cancel"})
        event = await asyncio.wait_for(anext(replacement), timeout=0.2)
        self.assertIn('"record_id": "after-cancel"', event)


if __name__ == "__main__":
    _ = unittest.main()
