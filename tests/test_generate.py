"""POST /generate batch accept + per-item SSE queued events."""

from __future__ import annotations

import asyncio
import queue
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx
from fastapi.testclient import TestClient

from src.app import Runtime, create_app
from src.embedding_store import EmbeddingStore
from src.events import EventBus
from src.images import ImageLoader
from src.state import ServiceState
from src.vpr_service import VprService


class GenerateBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = SimpleNamespace(
            queue_capacity=100,
            queue_poll_interval=0,
            query_timeout=0,
            vpr_transform="squash",
            vpr_image_size=322,
        )
        self.state = ServiceState()
        self.event_bus = EventBus()
        self.connection = SimpleNamespace()
        self.store = EmbeddingStore(self.connection)
        self.image_loader = ImageLoader(self.connection)
        self.vpr = VprService(
            self.settings,
            self.state,
            SimpleNamespace(),
            self.connection,
            self.image_loader,
            self.store,
            self.event_bus,
        )
        runtime = Runtime(
            settings=self.settings,
            state=self.state,
            worker=SimpleNamespace(),
            connection=self.connection,
            image_loader=self.image_loader,
            event_bus=self.event_bus,
            store=self.store,
            vpr=self.vpr,
            search=SimpleNamespace(),
        )
        # No lifespan, DB, or model worker is needed for queue acceptance.
        self.app = create_app(runtime)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.event_bus.close()

    def test_accepts_array_and_queues_each(self) -> None:
        items = ["marker_views:a", "marker_views:b", "marker_views:c"]
        events_queue = asyncio.Queue()
        self.event_bus._subscribers.add(events_queue)

        resp = self.client.post("/generate", json={"items": items})
        self.assertEqual(resp.status_code, 202)
        body = resp.json()
        self.assertEqual(body["count"], 3)
        self.assertEqual(body["accepted"], items)
        self.assertEqual(body["backend"], "megaloc")

        queued = []
        while not self.vpr._queue.empty():
            queued.append(self.vpr._queue.get_nowait())
        self.assertEqual([item.task_id for item in queued], items)

        events = [events_queue.get_nowait() for _ in items]
        self.assertEqual(
            events,
            [{"record_id": rid, "status": "queued", "kind": "vpr"} for rid in items],
        )
        for rid in items:
            self.assertEqual(self.state.get_task(rid)["status"], "queued")
        self.event_bus._subscribers.discard(events_queue)

    def test_vpr_alias_queues(self) -> None:
        resp = self.client.post(
            "/vpr/generate",
            json={
                "items": [{"id": "free-1", "image_url": "data:image/png;base64,AAAA"}]
            },
        )
        self.assertEqual(resp.status_code, 202)
        self.assertEqual(resp.json()["backend"], "megaloc")
        item = self.vpr._queue.get_nowait()
        self.assertEqual(item.task_id, "free-1")
        self.assertTrue(item.image_url)

    def test_freeform_requires_image_url(self) -> None:
        for item in (
            "not_a_view:1",
            {"id": "free-missing"},
            {"id": "free-none", "image_url": None},
            {"id": "free-empty", "image_url": ""},
            {"id": "free-blank", "image_url": " \t"},
        ):
            with self.subTest(item=item):
                resp = self.client.post("/generate", json={"items": [item]})
                self.assertEqual(resp.status_code, 422)
        self.assertTrue(self.vpr._queue.empty())

    def test_generate_override_reaches_read_file_unchanged(self) -> None:
        asyncio.run(self._assert_generate_override_reaches_read_file_unchanged())

    async def _assert_generate_override_reaches_read_file_unchanged(self) -> None:
        trailing = "marker_images:/image "
        repeated_slashes = "marker_images://image"
        self.connection.read_file = mock.AsyncMock(return_value=b"image")
        self.vpr.worker.jobs = queue.Queue()

        async def begin(_task_id, *, image_override):
            return SimpleNamespace(image_url=image_override, image_hash="hash")

        self.store.begin = mock.AsyncMock(side_effect=begin)
        dispatch = asyncio.create_task(self.vpr._dispatch())
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app), base_url="http://test"
            ) as client:
                response = await client.post(
                    "/generate",
                    json={
                        "items": [
                            {"id": "marker_views:trailing", "image_url": trailing},
                            {
                                "id": "marker_views:slashes",
                                "image_url": repeated_slashes,
                            },
                        ]
                    },
                )
            self.assertEqual(response.status_code, 202)
            self.assertEqual(
                response.json()["accepted"],
                ["marker_views:trailing", "marker_views:slashes"],
            )

            for _ in range(200):
                if self.vpr.worker.jobs.qsize() == 2:
                    break
                await asyncio.sleep(0.005)
            self.assertEqual(self.vpr.worker.jobs.qsize(), 2)
            self.assertEqual(
                self.store.begin.await_args_list,
                [
                    mock.call("marker_views:trailing", image_override=trailing),
                    mock.call("marker_views:slashes", image_override=repeated_slashes),
                ],
            )
            self.assertEqual(
                self.connection.read_file.await_args_list,
                [
                    mock.call("marker_images", "/image "),
                    mock.call("marker_images", "//image"),
                ],
            )
        finally:
            dispatch.cancel()
            await asyncio.gather(dispatch, return_exceptions=True)

    def test_rejects_empty_items(self) -> None:
        resp = self.client.post("/generate", json={"items": []})
        self.assertEqual(resp.status_code, 400)

    def test_rejects_invalid_marker_views_id_before_queueing(self) -> None:
        resp = self.client.post("/generate", json={"items": ["marker_views:"]})
        self.assertEqual(resp.status_code, 422)
        self.assertTrue(self.vpr._queue.empty())


if __name__ == "__main__":
    unittest.main()
