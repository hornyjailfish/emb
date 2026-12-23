"""Isolated VprService pipeline tests; no HTTP app, database, or real model."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from src.contracts import EncodedQuery, GenerateItem, GenerateRequest
from src.ids import parse_record_id
from src.images import (
    ImageBackendUnavailable,
    ImageFetchError,
    ImageNotFound,
    InvalidImageReference,
)
from src.state import ServiceState
from src.vpr_service import (
    VprBadRequestError,
    VprService,
    VprUnprocessableEntityError,
)
from src.worker import ModelJob, ModelNotReadyError, ModelResult, QueryError


class RecordingEventBus:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def publish(self, data) -> None:
        self.events.append(dict(data))


class FakeStore:
    def __init__(self) -> None:
        self.begin = mock.AsyncMock(
            return_value=SimpleNamespace(
                image_url="bucket:/marker.jpg", image_hash="hash-1"
            )
        )
        self.succeed = mock.AsyncMock()
        self.fail = mock.AsyncMock()
        self.pending = mock.AsyncMock(return_value=[])

    @staticmethod
    def is_marker_view(task_id: str) -> bool:
        try:
            return parse_record_id(task_id).table_name == "marker_views"
        except Exception:
            return False


class FakeWorker:
    """Bridge the service's thread-safe queues without loading torch models."""

    def __init__(self) -> None:
        self.jobs: queue.Queue[ModelJob | None] = queue.Queue()
        self.results: queue.Queue[ModelResult] = queue.Queue()
        self.encode_vpr = mock.Mock(return_value=[0.25, 0.75])
        self.seen: list[ModelJob] = []
        self.handler = self._success
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def _success(job: ModelJob) -> ModelResult:
        return ModelResult(
            record_id=job.record_id,
            embedding=[0.25, 0.75],
            image_hash=job.image_hash,
        )

    def _run(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            self.seen.append(job)
            try:
                result = self.handler(job)
            except Exception as exc:
                result = ModelResult(
                    record_id=job.record_id,
                    embedding=None,
                    error=str(exc),
                    image_hash=job.image_hash,
                )
            self.results.put(result)

    def close(self) -> None:
        self.jobs.put(None)
        self._thread.join(timeout=1)
        if self._thread.is_alive():
            raise AssertionError("fake worker thread did not stop")


class VprServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.settings = SimpleNamespace(
            queue_capacity=100,
            queue_poll_interval=0.0,
            query_timeout=0.0,
            megaloc_model_label="test-model",
            vpr_transform="squash",
            vpr_image_size=322,
        )
        self.state = ServiceState()
        self.worker = FakeWorker()
        ready = asyncio.Event()
        ready.set()
        self.connection = SimpleNamespace(ready=ready)
        self.image_loader = SimpleNamespace(
            load=mock.AsyncMock(return_value=b"loaded-image")
        )
        self.store = FakeStore()
        self.event_bus = RecordingEventBus()
        self.service = VprService(
            self.settings,
            self.state,
            self.worker,
            self.connection,
            self.image_loader,
            self.store,
            self.event_bus,
        )

    async def asyncTearDown(self) -> None:
        await self.service.stop()
        self.worker.close()

    async def _wait_for(self, predicate, *, timeout: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail(
                    f"condition not met; tasks={self.state.all_tasks()!r} "
                    f"events={self.event_bus.events!r}"
                )
            await asyncio.sleep(0.005)

    def _queue_done_events(self) -> list[dict]:
        return [
            event
            for event in self.event_bus.events
            if event.get("status") == "queue_done"
        ]

    async def test_marker_view_success_persists_and_retains_redacted_descriptor(self):
        await self.service.start()
        response = await self.service.generate(
            GenerateRequest(items=["marker_views:abc"], transform=" LETTERBOX ")
        )

        self.assertEqual(
            response,
            {
                "accepted": ["marker_views:abc"],
                "count": 1,
                "backend": "megaloc",
                "transform": "letterbox",
                "image_size": 322,
            },
        )
        await self._wait_for(
            lambda: (
                self.state.get_task(
                    "marker_views:abc",
                )["status"]
                == "done"
            )
        )

        self.store.begin.assert_awaited_once_with(
            "marker_views:abc", image_override=None
        )
        self.image_loader.load.assert_awaited_once_with("bucket:/marker.jpg")
        self.store.succeed.assert_awaited_once_with(
            "marker_views:abc", [0.25, 0.75], "hash-1", "test-model"
        )
        self.store.fail.assert_not_awaited()
        self.assertEqual(len(self.worker.seen), 1)
        self.assertEqual(self.worker.seen[0].image, b"loaded-image")
        self.assertEqual(self.worker.seen[0].image_hash, "hash-1")
        self.assertEqual(self.worker.seen[0].transform, "letterbox")

        task = self.state.get_task("marker_views:abc")
        self.assertEqual(task["embedding"], [0.25, 0.75])
        listed = self.state.all_tasks()["marker_views:abc"]
        self.assertNotIn("embedding", listed)
        self.assertEqual(listed["dim"], 2)
        self.assertTrue(listed["has_embedding"])
        self.assertEqual(
            self.event_bus.events,
            [
                {
                    "record_id": "marker_views:abc",
                    "status": "queued",
                    "kind": "vpr",
                },
                {
                    "record_id": "marker_views:abc",
                    "status": "processing",
                    "kind": "vpr",
                },
                {
                    "record_id": "marker_views:abc",
                    "status": "done",
                    "kind": "vpr",
                    "dim": 2,
                },
                {"status": "queue_done", "ok": 1, "failed": 0},
            ],
        )

    async def test_free_form_success_never_touches_store(self):
        await self.service.start()
        await self.service.generate(
            GenerateRequest(
                items=[
                    GenerateItem(id="free-1", image_url="data:image/png;base64,AA==")
                ]
            )
        )
        await self._wait_for(lambda: self.state.get_task("free-1")["status"] == "done")

        self.store.begin.assert_not_awaited()
        self.store.succeed.assert_not_awaited()
        self.store.fail.assert_not_awaited()
        self.store.pending.assert_not_awaited()
        self.image_loader.load.assert_awaited_once_with("data:image/png;base64,AA==")
        self.assertEqual(self.state.get_task("free-1")["embedding"], [0.25, 0.75])

    async def test_generate_normalization_preserves_exact_image_references(self):
        request = GenerateRequest(
            items=[
                GenerateItem(id="trailing", image_url="marker_images:/image "),
                GenerateItem(id="slashes", image_url="marker_images://image"),
                GenerateItem(id="blank", image_url=" \t"),
            ]
        )
        self.assertEqual(
            self.service._normalize_generate_items(request),
            [
                ("trailing", "marker_images:/image "),
                ("slashes", "marker_images://image"),
                ("blank", None),
            ],
        )

    async def test_marker_select_failure_marks_task_and_queue_failed(self):
        self.store.begin.side_effect = RuntimeError("SELECT failed")
        await self.service.start()
        await self.service.generate(GenerateRequest(items=["marker_views:abc"]))

        await self._wait_for(lambda: bool(self._queue_done_events()))
        self.assertEqual(
            self.state.get_task("marker_views:abc")["error"], "SELECT failed"
        )
        self.store.fail.assert_awaited_once_with("marker_views:abc", "SELECT failed")
        self.assertEqual(self.worker.seen, [])
        self.assertEqual(
            self._queue_done_events(), [{"status": "queue_done", "ok": 0, "failed": 1}]
        )

    async def test_marker_missing_image_does_not_reach_worker(self):
        self.store.begin.return_value = SimpleNamespace(
            image_url=None, image_hash="hash-1"
        )
        await self.service.start()
        await self.service.generate(GenerateRequest(items=["marker_views:abc"]))

        await self._wait_for(lambda: bool(self._queue_done_events()))
        self.assertEqual(
            self.state.get_task("marker_views:abc")["error"], "no image to encode"
        )
        self.store.fail.assert_awaited_once_with(
            "marker_views:abc", "no image to encode"
        )
        self.image_loader.load.assert_not_awaited()
        self.assertEqual(self.worker.seen, [])

    async def test_worker_error_marks_marker_failed_without_upsert(self):
        self.worker.handler = lambda job: ModelResult(
            record_id=job.record_id,
            embedding=None,
            error="worker failed",
            image_hash=job.image_hash,
        )
        await self.service.start()
        await self.service.generate(GenerateRequest(items=["marker_views:abc"]))

        await self._wait_for(lambda: bool(self._queue_done_events()))
        self.assertEqual(
            self.state.get_task("marker_views:abc")["error"], "worker failed"
        )
        self.store.succeed.assert_not_awaited()
        self.store.fail.assert_awaited_once_with("marker_views:abc", "worker failed")

    async def test_upsert_error_marks_marker_failed(self):
        self.store.succeed.side_effect = RuntimeError("UPSERT failed")
        await self.service.start()
        await self.service.generate(GenerateRequest(items=["marker_views:abc"]))

        await self._wait_for(lambda: bool(self._queue_done_events()))
        task = self.state.get_task("marker_views:abc")
        self.assertEqual(task["status"], "error")
        self.assertEqual(task["error"], "UPSERT failed")
        self.assertNotIn("embedding", task)
        self.store.fail.assert_awaited_once_with("marker_views:abc", "UPSERT failed")
        self.assertEqual(
            self._queue_done_events(), [{"status": "queue_done", "ok": 0, "failed": 1}]
        )

    async def test_queued_image_errors_are_stable_and_do_not_leak_urls(self):
        secret_url = "https://user:secret@example.test/a.jpg?token=secret#secret"
        errors = [
            InvalidImageReference("invalid image reference"),
            ImageNotFound("image not found"),
            ImageBackendUnavailable("image backend unavailable"),
            ImageFetchError("remote image fetch failed", upstream=True),
            RuntimeError(f"unexpected adapter leaked {secret_url}"),
        ]
        expected = [
            "invalid image reference",
            "image not found",
            "image backend unavailable",
            "remote image fetch failed",
            "image load failed",
        ]
        self.image_loader.load.side_effect = errors
        items = [
            GenerateItem(id=f"free-{index}", image_url=secret_url)
            for index in range(len(errors))
        ]
        await self.service.start()
        await self.service.generate(GenerateRequest(items=items))

        await self._wait_for(lambda: bool(self._queue_done_events()))
        for index, message in enumerate(expected):
            task = self.state.get_task(f"free-{index}")
            self.assertEqual(task["status"], "error")
            self.assertEqual(task["error"], message)
        self.assertNotIn(secret_url, repr(self.event_bus.events))
        self.assertNotIn("secret", repr(self.event_bus.events))
        self.assertEqual(
            self._queue_done_events(), [{"status": "queue_done", "ok": 0, "failed": 5}]
        )

    async def test_duplicate_inflight_items_are_accepted_but_enqueued_once(self):
        request = GenerateRequest(
            items=[
                GenerateItem(id="free-1", image_url="data:first"),
                GenerateItem(id=" free-1 ", image_url="data:second"),
            ]
        )
        response = await self.service.generate(request)

        self.assertEqual(response["accepted"], ["free-1", "free-1"])
        self.assertEqual(response["count"], 2)
        self.assertEqual(
            self.service.queue_info(), {"queue_capacity": 100, "queue_size": 1}
        )
        self.assertEqual(self.state.get_task("free-1")["status"], "queued")
        self.assertEqual(len(self.event_bus.events), 1)

    async def test_validation_distinguishes_bad_requests_from_invalid_marker_ids(self):
        with self.assertRaises(VprUnprocessableEntityError) as free_form:
            await self.service.generate(GenerateRequest(items=["free-without-image"]))
        self.assertEqual(free_form.exception.status_code, 422)

        with self.assertRaises(VprUnprocessableEntityError) as malformed:
            await self.service.generate(
                GenerateRequest(
                    items=[GenerateItem(id="marker_views:", image_url="data:image")]
                )
            )
        self.assertEqual(malformed.exception.status_code, 422)
        self.assertEqual(self.service.queue_info()["queue_size"], 0)

    async def test_pending_poll_deduplicates_and_zero_interval_disables(self):
        self.store.pending.return_value = [
            "marker_views:a",
            "marker_views:a",
            "marker_views:b",
            "marker_views:a",
        ]
        accepted = await self.service._poll_pending_once()
        self.assertEqual(accepted, 2)
        self.assertEqual(self.service.queue_info()["queue_size"], 2)
        self.store.pending.assert_awaited_once_with()

        other = FakeStore()
        service = VprService(
            self.settings,
            ServiceState(),
            self.worker,
            self.connection,
            self.image_loader,
            other,
            RecordingEventBus(),
        )
        await service.start()
        await asyncio.sleep(0)
        other.pending.assert_not_awaited()
        await service.stop()

    async def test_start_runs_enabled_pending_poll(self):
        self.settings.queue_poll_interval = 0.01
        poll_count = 0

        async def pending():
            nonlocal poll_count
            poll_count += 1
            return ["marker_views:polled"] if poll_count == 1 else []

        self.store.pending.side_effect = pending
        await self.service.start()
        await self._wait_for(lambda: self.store.succeed.await_count == 1)
        await asyncio.sleep(0.03)

        self.assertGreaterEqual(poll_count, 2)
        self.store.begin.assert_awaited_once_with(
            "marker_views:polled", image_override=None
        )
        self.store.succeed.assert_awaited_once_with(
            "marker_views:polled", [0.25, 0.75], "hash-1", "test-model"
        )

    async def test_encode_returns_loaded_bytes_and_runs_worker_off_event_loop(self):
        payload = b"query-image-bytes"
        self.image_loader.load.return_value = payload
        self.settings.query_timeout = 2.5
        worker_threads: list[int] = []

        def encode(image, timeout, *, transform):
            worker_threads.append(threading.get_ident())
            self.assertIs(image, payload)
            return [1.0, 0.0]

        self.worker.encode_vpr.side_effect = encode
        result = await self.service.encode("data:query", transform=" CENTER_CROP ")

        self.assertIsInstance(result, EncodedQuery)
        self.assertIs(result.image, payload)
        self.assertEqual(result.embedding, [1.0, 0.0])
        self.image_loader.load.assert_awaited_once_with("data:query")
        self.worker.encode_vpr.assert_called_once_with(
            payload, 2.5, transform="center_crop"
        )
        self.assertEqual(worker_threads, [worker_threads[0]])
        self.assertNotEqual(worker_threads[0], threading.get_ident())

    async def test_encode_propagates_image_and_worker_errors(self):
        invalid = InvalidImageReference("invalid image reference")
        self.image_loader.load.side_effect = invalid
        with self.assertRaises(InvalidImageReference) as image_error:
            await self.service.encode("data:invalid")
        self.assertIs(image_error.exception, invalid)

        self.image_loader.load.side_effect = None
        not_ready = ModelNotReadyError("model not ready")
        self.worker.encode_vpr.side_effect = not_ready
        with self.assertRaises(ModelNotReadyError) as worker_error:
            await self.service.encode("data:query")
        self.assertIs(worker_error.exception, not_ready)

        self.worker.encode_vpr.side_effect = None
        self.worker.encode_vpr.return_value = []
        with self.assertRaisesRegex(QueryError, "model returned an empty descriptor"):
            await self.service.encode("data:query")

    async def test_queue_done_counts_reset_between_busy_waves(self):
        await self.service.start()
        request = GenerateRequest(
            items=[GenerateItem(id="free-1", image_url="data:image")]
        )
        await self.service.generate(request)
        await self._wait_for(lambda: len(self._queue_done_events()) == 1)
        await self.service.generate(request)
        await self._wait_for(lambda: len(self._queue_done_events()) == 2)

        self.assertEqual(
            self._queue_done_events(),
            [
                {"status": "queue_done", "ok": 1, "failed": 0},
                {"status": "queue_done", "ok": 1, "failed": 0},
            ],
        )


if __name__ == "__main__":
    unittest.main()
