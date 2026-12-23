"""Composition-root and lifespan tests with no real model or database."""

from __future__ import annotations

import asyncio
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

from src.app import Runtime, create_app
from src.events import EventBus
from src.images import ImageLoader
from src.state import ServiceState
from src.worker import ModelWorker, WorkerShutdownError


class FakeConnection:
    def __init__(self, events: list[str], *, connect_error=None) -> None:
        self.events = events
        self.connect_error = connect_error
        self.connect_calls = 0
        self.close_calls = 0
        self.reconnect_start_calls = 0
        self.reconnect_cancel_calls = 0

    async def connect(self):
        self.connect_calls += 1
        self.events.append("db:connect")
        if self.connect_error is not None:
            raise self.connect_error
        return True

    async def reconnect_loop(self):
        self.reconnect_start_calls += 1
        self.events.append("db:reconnect")
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            self.reconnect_cancel_calls += 1
            self.events.append("db:cancelled")
            raise

    async def close(self):
        self.close_calls += 1
        self.events.append("db:close")


class FakeVpr:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.start_calls = 0
        self.stop_calls = 0
        self.cancel_calls = 0
        self._tasks: list[asyncio.Task] = []

    async def start(self):
        self.start_calls += 1
        self.events.append("vpr:start")
        self._tasks = [
            asyncio.create_task(self._run(), name=f"vpr-test-{index}")
            for index in range(2)
        ]

    async def _run(self):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            self.cancel_calls += 1
            self.events.append("vpr:cancelled")
            raise

    async def stop(self):
        self.stop_calls += 1
        self.events.append("vpr:stop")
        tasks, self._tasks = self._tasks, []
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def queue_info(self):
        return {"queue_capacity": 0, "queue_size": 0}


class FakeWorker:
    def __init__(self, events: list[str], event_bus: EventBus) -> None:
        self.events = events
        self.event_bus = event_bus
        self.start_calls = 0
        self.stop_calls = 0

    def start(self):
        self.start_calls += 1
        self.events.append("worker:start")

    def stop(self):
        self.stop_calls += 1
        self.events.append("worker:stop")
        assert self.event_bus._closed


class ControllableMegaLoc:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.inference_thread_id = None
        self.calls = 0

    def __call__(self, tensor):
        self.calls += 1
        self.inference_thread_id = threading.get_ident()
        self.started.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("test MegaLoc inference was not released")
        return tensor.new_tensor([[1.0, 0.0]])


class BlockingStopWorker(FakeWorker):
    def __init__(self, events: list[str], event_bus: EventBus) -> None:
        super().__init__(events, event_bus)
        self.release = threading.Event()
        self.started = threading.Event()
        self._thread = None

    def start(self):
        super().start()
        self.release.clear()
        self.started.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        assert self.started.wait(2)

    def _run(self):
        self.started.set()
        self.release.wait(10)

    def stop(self):
        super().stop()
        if self._thread is not None and self._thread.is_alive():
            raise WorkerShutdownError("model worker thread is still alive")


def _run_captured(call):
    outcome = {}

    def run():
        try:
            outcome["result"] = call()
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def _wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    return predicate()


def make_runtime(
    *,
    worker_class=FakeWorker,
    connect_error=None,
    settings=None,
    state=None,
    worker=None,
):
    events: list[str] = []
    settings = settings or SimpleNamespace(device="cpu", hf_home="D:/models/")
    state = state or ServiceState()
    event_bus = EventBus()
    connection = FakeConnection(events, connect_error=connect_error)
    image_loader = ImageLoader(connection)
    worker = worker if worker is not None else worker_class(events, event_bus)
    vpr = FakeVpr(events)
    runtime = Runtime(
        settings=settings,
        state=state,
        worker=worker,
        connection=connection,
        image_loader=image_loader,
        event_bus=event_bus,
        store=SimpleNamespace(),
        vpr=vpr,
        search=SimpleNamespace(),
    )
    return runtime, events


def make_native_runtime(model, *, shutdown_timeout=0.05):
    settings = SimpleNamespace(
        device="cpu",
        hf_home="D:/models/",
        xfeat_enabled=False,
        worker_shutdown_timeout=shutdown_timeout,
        vpr_image_size=8,
        vpr_transform="squash",
    )
    state = ServiceState()
    with mock.patch("src.worker.get_settings", return_value=settings):
        worker = ModelWorker(state)
    worker._load_megaloc = lambda: model
    return make_runtime(settings=settings, state=state, worker=worker)


class LifespanTests(unittest.TestCase):
    def test_two_clean_lifespans_restart_without_duplicate_subscribers(self):
        runtime, events = make_runtime()
        app = create_app(runtime)
        self.assertIs(app.state.conn, runtime.connection)

        for iteration in range(2):
            with self.subTest(iteration=iteration):
                with TestClient(app):
                    self.assertFalse(runtime.event_bus._closed)
                    self.assertEqual(len(runtime.event_bus._subscribers), 0)
                    subscriber = asyncio.Queue()
                    runtime.event_bus._subscribers.add(subscriber)
                self.assertTrue(runtime.event_bus._closed)
                self.assertEqual(len(runtime.event_bus._subscribers), 0)

        self.assertEqual(runtime.worker.start_calls, 2)
        self.assertEqual(runtime.worker.stop_calls, 2)
        self.assertEqual(runtime.vpr.start_calls, 2)
        self.assertEqual(runtime.vpr.stop_calls, 2)
        self.assertEqual(runtime.connection.connect_calls, 2)
        self.assertEqual(runtime.connection.reconnect_start_calls, 2)
        self.assertEqual(runtime.connection.reconnect_cancel_calls, 2)
        self.assertEqual(runtime.connection.close_calls, 2)
        self.assertEqual(
            events[:4], ["db:connect", "worker:start", "vpr:start", "db:reconnect"]
        )
        self.assertLess(events.index("worker:stop"), events.index("vpr:stop"))
        self.assertLess(events.index("vpr:stop"), events.index("db:close"))

    def test_initial_connection_error_does_not_abort_startup(self):
        runtime, _ = make_runtime(connect_error=RuntimeError("DB offline"))
        with TestClient(create_app(runtime)):
            self.assertEqual(runtime.worker.start_calls, 1)
            self.assertEqual(runtime.vpr.start_calls, 1)
        self.assertEqual(runtime.connection.close_calls, 1)
        self.assertEqual(runtime.worker.stop_calls, 1)

    def test_real_worker_blocked_inference_cleans_up_before_failed_shutdown(self):
        old_model = ControllableMegaLoc()
        new_model = ControllableMegaLoc()
        new_model.release.set()
        old_runtime, old_events = make_native_runtime(old_model)
        new_runtime, _ = make_native_runtime(new_model)
        old_worker = old_runtime.worker
        new_worker = new_runtime.worker
        old_app = create_app(old_runtime)
        new_app = create_app(new_runtime)
        old_lifespan_ready = threading.Event()
        allow_old_shutdown = threading.Event()
        query_thread = None
        vpr_tasks = ()
        subscriber = None

        def run_old_lifespan():
            with TestClient(old_app):
                old_lifespan_ready.set()
                if not allow_old_shutdown.wait(timeout=20):
                    raise TimeoutError("test did not request old app shutdown")

        old_app_thread, old_app_outcome = _run_captured(run_old_lifespan)
        try:
            self.assertTrue(
                old_lifespan_ready.wait(timeout=2),
                f"old app did not start: {old_app_outcome!r}",
            )
            old_thread = old_worker._thread
            self.assertIsNotNone(old_thread)
            self.assertTrue(
                _wait_for(old_runtime.state.model_ready),
                f"real worker did not become ready: {old_runtime.state.model_error}",
            )
            query_thread, query_outcome = _run_captured(
                lambda: old_worker.encode_vpr(Image.new("RGB", (8, 8)), timeout=0.0)
            )
            # Cold torchvision imports can take several seconds on Windows.
            self.assertTrue(old_model.started.wait(timeout=15))
            self.assertTrue(query_thread.is_alive())
            self.assertTrue(old_thread.is_alive())
            self.assertEqual(old_model.inference_thread_id, old_thread.ident)
            self.assertNotEqual(old_model.inference_thread_id, threading.get_ident())
            with old_worker._active_query_lock:
                self.assertIsNotNone(old_worker._active_query)

            subscriber = asyncio.Queue()
            old_runtime.event_bus._subscribers.add(subscriber)
            vpr_tasks = tuple(old_runtime.vpr._tasks)
            self.assertEqual(len(vpr_tasks), 2)

            shutdown_started = time.monotonic()
            allow_old_shutdown.set()
            old_app_thread.join(timeout=2)
            shutdown_elapsed = time.monotonic() - shutdown_started
            self.assertFalse(old_app_thread.is_alive(), "old app shutdown hung")
            self.assertIsInstance(
                old_app_outcome.get("error"), WorkerShutdownError, old_app_outcome
            )
            grace = old_runtime.settings.worker_shutdown_timeout
            self.assertGreaterEqual(shutdown_elapsed, grace * 0.8)
            self.assertIn(f"{grace}s shutdown grace", str(old_app_outcome["error"]))
            self.assertTrue(old_thread.is_alive())

            query_thread.join(timeout=1)
            self.assertFalse(query_thread.is_alive())
            self.assertIsInstance(query_outcome.get("error"), WorkerShutdownError)
            self.assertTrue(old_runtime.event_bus._closed)
            self.assertEqual(len(old_runtime.event_bus._subscribers), 0)
            self.assertEqual(subscriber.qsize(), 1)
            self.assertIsNotNone(subscriber.get_nowait())
            self.assertEqual(old_runtime.vpr.stop_calls, 1)
            self.assertTrue(all(task.done() for task in vpr_tasks))
            self.assertTrue(all(task.cancelled() for task in vpr_tasks))
            self.assertEqual(old_runtime.connection.reconnect_cancel_calls, 1)
            self.assertEqual(old_runtime.connection.close_calls, 1)
            self.assertLess(old_events.index("vpr:stop"), old_events.index("db:close"))
            self.assertLess(
                old_events.index("db:cancelled"), old_events.index("db:close")
            )
            self.assertEqual(old_events[-1], "db:close")

            with self.assertRaises(WorkerShutdownError):
                create_app(new_runtime)
            with self.assertRaises(WorkerShutdownError):
                with TestClient(new_app):
                    pass
            self.assertIsNone(new_worker._thread)
            self.assertEqual(new_runtime.connection.connect_calls, 0)
            self.assertEqual(new_runtime.vpr.start_calls, 0)

            old_model.release.set()
            old_thread.join(timeout=2)
            self.assertFalse(old_thread.is_alive())
            old_worker.stop()

            with TestClient(new_app):
                self.assertTrue(
                    _wait_for(new_runtime.state.model_ready),
                    f"replacement worker did not become ready: "
                    f"{new_runtime.state.model_error}",
                )
                self.assertEqual(
                    new_worker.encode_vpr(Image.new("RGB", (8, 8)), timeout=1),
                    [1.0, 0.0],
                )
            self.assertFalse(new_worker._thread.is_alive())
            self.assertEqual(new_runtime.connection.close_calls, 1)
        finally:
            allow_old_shutdown.set()
            old_model.release.set()
            new_model.release.set()
            if query_thread is not None:
                query_thread.join(timeout=2)
            old_app_thread.join(timeout=2)
            for worker in (old_worker, new_worker):
                try:
                    worker.stop()
                except WorkerShutdownError:
                    pass
            for thread in (old_worker._thread, new_worker._thread):
                if thread is not None:
                    thread.join(timeout=2)

    def test_failed_worker_blocks_replacement_until_thread_exits(self):
        old_runtime, _ = make_runtime(worker_class=BlockingStopWorker)
        old_app = create_app(old_runtime)
        new_runtime, _ = make_runtime()
        new_app = create_app(new_runtime)
        old_thread = None
        try:
            with self.assertRaises(WorkerShutdownError):
                with TestClient(old_app):
                    pass
            old_thread = old_runtime.worker._thread
            self.assertTrue(old_thread.is_alive())
            self.assertEqual(old_runtime.worker.stop_calls, 1)
            self.assertEqual(old_runtime.vpr.stop_calls, 1)
            self.assertEqual(old_runtime.connection.reconnect_cancel_calls, 1)
            self.assertEqual(old_runtime.connection.close_calls, 1)

            with self.assertRaises(WorkerShutdownError):
                create_app(new_runtime)

            # Neither a replacement nor the same failed app can start more work.
            for app in (new_app, old_app):
                with self.subTest(app=app):
                    with self.assertRaises(WorkerShutdownError):
                        with TestClient(app):
                            pass
            self.assertEqual(new_runtime.worker.start_calls, 0)
            self.assertEqual(new_runtime.connection.connect_calls, 0)
            self.assertEqual(old_runtime.worker.start_calls, 1)

            old_runtime.worker.release.set()
            old_thread.join(timeout=2)
            self.assertFalse(old_thread.is_alive())
            # This is the eventual clean stop of the previously failed runtime.
            old_runtime.worker.stop()

            with TestClient(new_app):
                self.assertEqual(new_runtime.worker.start_calls, 1)
                self.assertEqual(new_runtime.vpr.start_calls, 1)
            self.assertEqual(new_runtime.worker.stop_calls, 1)
            self.assertEqual(new_runtime.vpr.stop_calls, 1)
            self.assertEqual(new_runtime.connection.close_calls, 1)
        finally:
            old_runtime.worker.release.set()
            if old_thread is not None:
                old_thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
