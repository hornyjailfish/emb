"""Synthetic tests for the model worker's query path and the /encode endpoint.

No DB and no real model: the worker's `_load_megaloc` is stubbed with a fake
model, and `get_settings` is patched so instantiating `ModelWorker` needs no
`.env` / SurrealDB config.
"""

import os
import sys
import threading
import time
import unittest
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

from src.app import Runtime, create_app
from src.config import Settings
from src.embedding_store import EmbeddingStore
from src.events import EventBus
from src.images import ImageLoader
from src.state import ServiceState
from src.vpr_service import VprService
from src.worker import (
    ModelJob,
    ModelNotReadyError,
    ModelWorker,
    QueryError,
    WorkerShutdownError,
    XFeatNotReadyError,
    XFeatRerankError,
    XFeatTimeoutError,
    _to_list,
)


def _settings(**overrides):
    base = dict(
        megaloc_repo="gmberton/MegaLoc",
        megaloc_entry="get_trained_model",
        megaloc_model_label="gmberton/MegaLoc",
        device="cpu",
        vpr_image_size=322,
        vpr_transform="squash",
        query_timeout=0.0,
        xfeat_enabled=False,
        xfeat_repo="verlab/accelerated_features",
        xfeat_ref=None,
        xfeat_timeout=20.0,
        worker_shutdown_timeout=1.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@dataclass
class XFeatCandidate:
    id: str
    image: bytes | None


@dataclass
class XFeatCandidateResult:
    id: str
    status: str
    matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0


class FakeXFeatError(RuntimeError):
    pass


class FakeXFeatTimeout(RuntimeError):
    pass


class FakeXFeatAdapter:
    def __init__(self, handler=None):
        self.handler = handler
        self.calls = []

    def rerank_batch(self, query_image, candidates, *, cancelled, deadline):
        self.calls.append(
            {
                "query_image": query_image,
                "candidates": list(candidates),
                "cancelled": cancelled,
                "deadline": deadline,
            }
        )
        if self.handler is not None:
            return self.handler(query_image, candidates, cancelled, deadline)
        return [XFeatCandidateResult(c.id, "verified") for c in candidates]


class FakeMegaLoc:
    """Stand-in nn.Module-like: callable on a batch tensor → descriptor."""

    def __init__(self, emb=None, error=None):
        self.emb = emb if emb is not None else [0.0] * 8
        self.emb[0] = 1.0
        self.error = error
        self.calls = 0

    def __call__(self, tensor):
        self.calls += 1
        if self.error:
            raise RuntimeError(self.error)
        import torch

        return torch.tensor([self.emb], dtype=torch.float32)

    def eval(self):
        return self

    def to(self, device):
        return self


class BlockingMegaLoc(FakeMegaLoc):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, tensor):
        self.started.set()
        if not self.release.wait(timeout=5.0):
            raise RuntimeError("test model was not released")
        return super().__call__(tensor)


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


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    return predicate()


def _make_worker(model, *, settings=None):
    settings = settings or _settings()
    with mock.patch("src.worker.get_settings", return_value=settings):
        state = ServiceState()
        worker = ModelWorker(state)
    worker._load_megaloc = lambda: model
    worker.start()
    _wait_ready(state)
    return worker, state


def _wait_ready(state, timeout=5.0):
    deadline = time.time() + timeout
    while not state.model_ready() and time.time() < deadline:
        time.sleep(0.01)
    assert state.model_ready(), f"worker model never became ready: {state.model_error}"


def _make_xfeat_worker(adapter, *, settings=None):
    settings = settings or _settings(xfeat_enabled=True, xfeat_ref="deadbeef")
    module = ModuleType("src.xfeat")
    module.XFeatCandidate = XFeatCandidate
    module.XFeatCandidateResult = XFeatCandidateResult
    module.XFeatError = FakeXFeatError
    module.XFeatTimeout = FakeXFeatTimeout
    module.load_xfeat = mock.Mock(return_value=adapter)
    with (
        mock.patch.dict(sys.modules, {"src.xfeat": module}),
        mock.patch("src.worker.get_settings", return_value=settings),
    ):
        state = ServiceState()
        worker = ModelWorker(state)
        worker._load_megaloc = lambda: FakeMegaLoc()
        worker.start()
        _wait_ready(state)
        _wait_xfeat(state, "ready")
    module.load_xfeat.assert_called_once_with(settings, "cpu")
    return worker, state


def _wait_xfeat(state, expected, timeout=5.0):
    deadline = time.monotonic() + timeout
    while state.xfeat_state != expected and time.monotonic() < deadline:
        time.sleep(0.01)
    assert state.xfeat_state == expected, (
        f"xfeat state never became {expected}: {state.xfeat_state} / {state.xfeat_error}"
    )


def _service_settings(**overrides):
    values = dict(
        fastapi_port=8000,
        surrealdb_host="http://localhost:8000",
        surrealdb_user="root",
        surrealdb_password="root",
        surrealdb_namespace="main",
        surrealdb_name="vision",
    )
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_env_file=None, **values)


class SettingsTests(unittest.TestCase):
    def test_xfeat_and_shutdown_defaults(self):
        settings = _service_settings()
        self.assertEqual(settings.db_ready_timeout, 10.0)
        self.assertFalse(settings.xfeat_enabled)
        self.assertEqual(settings.xfeat_repo, "verlab/accelerated_features")
        self.assertIsNone(settings.xfeat_ref)
        self.assertEqual(settings.xfeat_candidate_k, 40)
        self.assertEqual(settings.xfeat_max_keypoints, 4096)
        self.assertEqual(settings.xfeat_max_image_side, 1024)
        self.assertEqual(settings.xfeat_min_inliers, 8)
        self.assertEqual(settings.xfeat_inlier_scale, 32)
        self.assertEqual(settings.xfeat_fusion_weight, 0.25)
        self.assertEqual(settings.xfeat_ransac_threshold, 3.0)
        self.assertEqual(settings.xfeat_timeout, 20.0)
        self.assertEqual(settings.worker_shutdown_timeout, 30.0)

    def test_xfeat_ref_is_required_only_when_enabled(self):
        reviewed_ref = "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
        settings = _service_settings(xfeat_enabled=True, xfeat_ref=reviewed_ref)
        self.assertEqual(settings.xfeat_ref, reviewed_ref)
        another_reviewed_ref = "0123456789abcdef0123456789abcdef01234567"
        self.assertEqual(
            _service_settings(
                xfeat_enabled=True,
                xfeat_ref=another_reviewed_ref,
            ).xfeat_ref,
            another_reviewed_ref,
        )
        self.assertIsNone(_service_settings().xfeat_ref)
        self.assertEqual(
            _service_settings(xfeat_ref="main").xfeat_ref,
            "main",
        )

    def test_enabled_xfeat_rejects_mutable_or_malformed_refs(self):
        reviewed_ref = "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
        invalid_refs = (
            None,
            "",
            "main",
            "master",
            "v0.1",
            "deadbeef",
            reviewed_ref[:-1],
            reviewed_ref + "0",
            "g" * 40,
        )
        for ref in invalid_refs:
            with self.subTest(ref=ref), self.assertRaises(ValueError) as raised:
                _service_settings(xfeat_enabled=True, xfeat_ref=ref)
            self.assertIn("40-hex", str(raised.exception))

    def test_xfeat_candidate_k_is_bounded(self):
        for value in (0, 101):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _service_settings(xfeat_candidate_k=value)
        for value in (1, 100):
            with self.subTest(value=value):
                self.assertEqual(
                    _service_settings(xfeat_candidate_k=value).xfeat_candidate_k, value
                )


class XFeatLifecycleTests(unittest.TestCase):
    def test_disabled_xfeat_is_inert(self):
        model = FakeMegaLoc()
        settings = _settings(xfeat_enabled=False)
        with mock.patch("src.worker.get_settings", return_value=settings):
            state = ServiceState()
            worker = ModelWorker(state)
        worker._load_megaloc = lambda: model
        worker._load_xfeat = mock.Mock(side_effect=AssertionError("must not load"))
        try:
            worker.start()
            _wait_ready(state)
            worker.encode_vpr(Image.new("RGB", (8, 8)), timeout=5.0)
            worker._load_xfeat.assert_not_called()
            self.assertEqual(state.xfeat_state, "disabled")
            self.assertIsNone(state.xfeat_error)
            self.assertEqual(state.snapshot()["xfeat"], "disabled")
        finally:
            worker.stop()

    def test_xfeat_load_failure_leaves_megaloc_ready(self):
        model = FakeMegaLoc(emb=[1.0, 0.0])
        settings = _settings(xfeat_enabled=True, xfeat_ref="deadbeef")
        with mock.patch("src.worker.get_settings", return_value=settings):
            state = ServiceState()
            worker = ModelWorker(state)
        worker._load_megaloc = lambda: model
        worker._load_xfeat = mock.Mock(side_effect=RuntimeError("xfeat load failed"))
        try:
            worker.start()
            _wait_ready(state)
            _wait_xfeat(state, "error")
            self.assertTrue(state.model_ready())
            self.assertFalse(state.xfeat_ready())
            self.assertIn("xfeat load failed", state.xfeat_error)
            self.assertEqual(state.snapshot()["xfeat"], "error")
            self.assertEqual(
                len(worker.encode_vpr(Image.new("RGB", (8, 8)), timeout=5.0)),
                2,
            )
        finally:
            worker.stop()


class XFeatQueryTests(unittest.TestCase):
    def test_batch_results_follow_input_order(self):
        def reversed_results(query_image, candidates, cancelled, deadline):
            return [
                XFeatCandidateResult(c.id, "verified") for c in reversed(candidates)
            ]

        adapter = FakeXFeatAdapter(reversed_results)
        worker, _ = _make_xfeat_worker(adapter)
        candidates = [
            XFeatCandidate(key, f"image-{key}".encode()) for key in ("a", "b", "c")
        ]
        try:
            results = worker.rerank_xfeat(b"query", candidates, timeout=5.0)
            self.assertEqual([r.id for r in results], ["a", "b", "c"])
            self.assertEqual(len(adapter.calls), 1)
            self.assertEqual(adapter.calls[0]["query_image"], b"query")
            self.assertEqual(adapter.calls[0]["candidates"], candidates)
            self.assertGreater(adapter.calls[0]["deadline"], time.monotonic())
        finally:
            worker.stop()

    def test_rerank_requires_ready_xfeat(self):
        with mock.patch("src.worker.get_settings", return_value=_settings()):
            state = ServiceState()
            state.set_model_state("ready")
            worker = ModelWorker(state)
            worker.model = FakeMegaLoc()
        with self.assertRaises(XFeatNotReadyError):
            worker.rerank_xfeat(b"query", [], timeout=1.0)

    def test_adapter_global_error_is_distinct(self):
        def fail(*args):
            raise FakeXFeatError("query extraction failed")

        worker, _ = _make_xfeat_worker(FakeXFeatAdapter(fail))
        try:
            with self.assertRaisesRegex(
                XFeatRerankError, "query extraction failed"
            ) as ctx:
                worker.rerank_xfeat(b"query", [], timeout=1.0)
            self.assertNotIsInstance(ctx.exception, XFeatTimeoutError)
        finally:
            worker.stop()

    def test_adapter_timeout_is_distinct(self):
        def fail(*args):
            raise FakeXFeatTimeout("adapter deadline")

        worker, _ = _make_xfeat_worker(FakeXFeatAdapter(fail))
        try:
            with self.assertRaisesRegex(XFeatTimeoutError, "adapter deadline"):
                worker.rerank_xfeat(b"query", [], timeout=1.0)
        finally:
            worker.stop()

    def test_queue_wait_deadline_cancels_unstarted_batch(self):
        adapter = FakeXFeatAdapter()
        worker, _ = _make_xfeat_worker(adapter)
        model = BlockingMegaLoc()
        worker.model = model
        image = Image.new("RGB", (8, 8))
        thread, outcome = _run_captured(lambda: worker.encode_vpr(image, timeout=5.0))
        try:
            self.assertTrue(model.started.wait(timeout=5.0))
            with self.assertRaises(XFeatTimeoutError):
                worker.rerank_xfeat(
                    b"query", [XFeatCandidate("a", b"image")], timeout=0.05
                )
        finally:
            model.release.set()
            thread.join(timeout=5.0)
            worker.stop()
        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        self.assertEqual(adapter.calls, [])

    def test_running_deadline_cancels_and_discards_late_results(self):
        entered = threading.Event()
        cancellation_observed = threading.Event()
        release_adapter = threading.Event()
        observed = []

        def slow_results(query_image, candidates, cancelled, deadline):
            entered.set()
            while time.monotonic() < deadline + 2.0 and not cancelled():
                time.sleep(0.005)
            observed.append(cancelled())
            cancellation_observed.set()
            release_adapter.wait(timeout=2.0)
            return [XFeatCandidateResult(c.id, "late") for c in candidates]

        worker, _ = _make_xfeat_worker(FakeXFeatAdapter(slow_results))
        thread, outcome = _run_captured(
            lambda: worker.rerank_xfeat(
                b"query", [XFeatCandidate("a", b"image")], timeout=1.0
            )
        )
        try:
            # Wait until the adapter owns the job so this cannot degenerate
            # into a queue-wait timeout on a slow test runner.
            self.assertTrue(entered.wait(timeout=5.0))
            thread.join(timeout=3.0)
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(outcome.get("error"), XFeatTimeoutError)
            self.assertTrue(cancellation_observed.wait(timeout=1.0))
            self.assertEqual(observed, [True])
            self.assertTrue(worker._thread.is_alive())
            release_adapter.set()
            embedding = worker.encode_vpr(Image.new("RGB", (8, 8)), timeout=5.0)
            self.assertEqual(len(embedding), 8)
        finally:
            release_adapter.set()
            worker.stop()

    def test_queries_keep_fifo_priority_over_background_jobs(self):
        events = []

        def tracked_xfeat(query_image, candidates, cancelled, deadline):
            events.append("xfeat")
            return [XFeatCandidateResult(c.id, "verified") for c in candidates]

        adapter = FakeXFeatAdapter(tracked_xfeat)
        worker, _ = _make_xfeat_worker(adapter)
        model = BlockingMegaLoc()
        worker.model = model
        handle_query = worker._handle_query
        handle_job = worker._handle_job

        def tracked_query(job):
            events.append("query")
            return handle_query(job)

        def tracked_background(job):
            events.append("background")
            return handle_job(job)

        worker._handle_query = tracked_query
        worker._handle_job = tracked_background
        image = Image.new("RGB", (8, 8))
        first, first_outcome = _run_captured(
            lambda: worker.encode_vpr(image, timeout=5.0)
        )
        second = third = None
        try:
            self.assertTrue(model.started.wait(timeout=5.0))
            events.clear()
            worker.jobs.put(
                ModelJob(record_id="marker_views:1", image=image, image_hash="hash")
            )
            second, second_outcome = _run_captured(
                lambda: worker.encode_vpr(image, timeout=5.0)
            )
            third, third_outcome = _run_captured(
                lambda: worker.rerank_xfeat(
                    b"query", [XFeatCandidate("a", b"image")], timeout=5.0
                )
            )
            self.assertTrue(_wait_for(lambda: worker._query_jobs.qsize() == 2))
            model.release.set()
            for thread in (first, second, third):
                thread.join(timeout=5.0)
                self.assertFalse(thread.is_alive())
            for outcome in (first_outcome, second_outcome, third_outcome):
                self.assertNotIn("error", outcome)
            background = worker.results.get(timeout=5.0)
            self.assertEqual(background.record_id, "marker_views:1")
            self.assertIsNone(background.error)
            self.assertEqual(events, ["query", "xfeat", "background"])
        finally:
            model.release.set()
            worker.stop()
            for thread in (first, second, third):
                if thread is not None:
                    thread.join(timeout=1.0)


class WorkerShutdownTests(unittest.TestCase):
    def test_stop_wakes_waiters_and_retries_after_blocked_inference(self):
        settings = _settings(
            xfeat_enabled=True,
            xfeat_ref="deadbeef",
            worker_shutdown_timeout=0.05,
        )
        worker, _ = _make_xfeat_worker(FakeXFeatAdapter(), settings=settings)
        model = BlockingMegaLoc()
        worker.model = model
        image = Image.new("RGB", (8, 8))
        running, running_outcome = _run_captured(
            lambda: worker.encode_vpr(image, timeout=0.0)
        )
        queued = rerank = stop_thread = None
        try:
            self.assertTrue(model.started.wait(timeout=5.0))
            worker.jobs.put(
                ModelJob(record_id="marker_views:1", image=image, image_hash="hash")
            )
            queued, queued_outcome = _run_captured(
                lambda: worker.encode_vpr(image, timeout=0.0)
            )
            rerank, rerank_outcome = _run_captured(
                lambda: worker.rerank_xfeat(
                    b"query", [XFeatCandidate("a", b"image")], timeout=1.0
                )
            )
            self.assertTrue(_wait_for(lambda: worker._query_jobs.qsize() == 2))

            stop_thread, stop_outcome = _run_captured(worker.stop)
            stop_thread.join(timeout=2.0)
            self.assertFalse(stop_thread.is_alive())
            self.assertIsInstance(stop_outcome.get("error"), WorkerShutdownError)
            for thread, outcome in (
                (running, running_outcome),
                (queued, queued_outcome),
                (rerank, rerank_outcome),
            ):
                thread.join(timeout=1.0)
                self.assertFalse(thread.is_alive())
                self.assertIsInstance(outcome.get("error"), WorkerShutdownError)
            cancelled = worker.results.get(timeout=1.0)
            self.assertEqual(cancelled.record_id, "marker_views:1")
            self.assertIsNotNone(cancelled.error)
            self.assertIsNone(cancelled.embedding)
            self.assertTrue(worker._thread.is_alive())

            model.release.set()
            worker.stop()
            self.assertFalse(worker._thread.is_alive())
        finally:
            model.release.set()
            try:
                worker.stop()
            except WorkerShutdownError:
                pass
            for thread in (running, queued, rerank, stop_thread):
                if thread is not None:
                    thread.join(timeout=2.0)


class ToListTests(unittest.TestCase):
    def test_tensor_row(self):
        import torch

        self.assertEqual(_to_list(torch.tensor([[1.0, 2.0]])), [1.0, 2.0])

    def test_nested_list(self):
        class Arr:
            def tolist(self):
                return [[1.5, 2.5]]

        self.assertEqual(_to_list(Arr()), [1.5, 2.5])

    def test_none_is_empty(self):
        self.assertEqual(_to_list(None), [])


class VprWorkerTests(unittest.TestCase):
    def test_encode_vpr_image(self):
        model = FakeMegaLoc(emb=[1.0, 0.0, 0.0, 0.0])
        worker, _ = _make_worker(model)
        try:
            img = Image.new("RGB", (64, 48), (10, 20, 30))
            emb = worker.encode_vpr(img, timeout=5.0, transform="squash")
            self.assertEqual(len(emb), 4)
            self.assertEqual(model.calls, 1)
        finally:
            worker.stop()

    def test_vpr_job_requires_image_bytes_or_pil(self):
        worker, _ = _make_worker(FakeMegaLoc())
        try:
            # ModelJob.image is required at type level; pass empty bytes and
            # ensure encode still runs (empty bytes fail open_image).
            worker.jobs.put(ModelJob(record_id="t1", image=b"", image_hash="abc"))
            result = worker.results.get(timeout=2.0)
            self.assertIsNotNone(result.error)
        finally:
            worker.stop()

    def test_job_success_keeps_image_hash(self):
        model = FakeMegaLoc(emb=[1.0, 0.0])
        worker, _ = _make_worker(model)
        try:
            img = Image.new("RGB", (32, 32), (1, 2, 3))
            worker.jobs.put(
                ModelJob(record_id="marker_views:1", image=img, image_hash="deadbeef")
            )
            result = worker.results.get(timeout=5.0)
            self.assertIsNone(result.error)
            self.assertEqual(result.image_hash, "deadbeef")
            self.assertEqual(len(result.embedding or []), 2)
        finally:
            worker.stop()

    def test_model_not_ready(self):
        with mock.patch("src.worker.get_settings", return_value=_settings()):
            state = ServiceState()
            state.set_model_state("loading")
            worker = ModelWorker(state)
        img = Image.new("RGB", (8, 8), (0, 0, 0))
        with self.assertRaises(ModelNotReadyError):
            worker.encode_vpr(img, timeout=1.0)

    def test_timeout_when_no_worker(self):
        with mock.patch("src.worker.get_settings", return_value=_settings()):
            state = ServiceState()
            state.set_model_state("ready")
            worker = ModelWorker(state)
            worker.model = FakeMegaLoc()
        img = Image.new("RGB", (8, 8), (0, 0, 0))
        with self.assertRaises(TimeoutError):
            worker.encode_vpr(img, timeout=0.05)

    def test_encode_error(self):
        worker, _ = _make_worker(FakeMegaLoc(error="boom"))
        try:
            img = Image.new("RGB", (16, 16), (5, 5, 5))
            # First encode pays torchvision/preprocess import cost; keep headroom.
            with self.assertRaises(QueryError):
                worker.encode_vpr(img, timeout=30.0)
        finally:
            worker.stop()

    def test_stop_terminates_thread(self):
        worker, _ = _make_worker(FakeMegaLoc())
        thread = worker._thread
        self.assertTrue(thread.is_alive())
        worker.stop()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())


class EncodeEndpointTests(unittest.TestCase):
    def _client(self, fake_emb, image_bytes):
        settings = _settings()
        settings.queue_capacity = 100
        settings.queue_poll_interval = 0
        state = ServiceState()
        worker = SimpleNamespace()
        worker.encode_vpr = mock.Mock(return_value=fake_emb)
        connection = SimpleNamespace()
        image_loader = ImageLoader(connection)
        image_loader.load = mock.AsyncMock(return_value=image_bytes)
        event_bus = EventBus()
        store = EmbeddingStore(connection)
        vpr = VprService(
            settings, state, worker, connection, image_loader, store, event_bus
        )
        runtime = Runtime(
            settings=settings,
            state=state,
            worker=worker,
            connection=connection,
            image_loader=image_loader,
            event_bus=event_bus,
            store=store,
            vpr=vpr,
            search=SimpleNamespace(),
        )
        return TestClient(create_app(runtime), raise_server_exceptions=False)

    def test_root_encode_requires_image(self):
        client = self._client([], b"unused")
        resp = client.post("/encode", json={})
        self.assertEqual(resp.status_code, 400)

    def test_vpr_encode_alias_requires_image(self):
        client = self._client([], b"unused")
        resp = client.post("/vpr/encode", json={"image_url": ""})
        self.assertEqual(resp.status_code, 400)

    def test_encode_with_mocked_worker(self):
        fake_emb = [0.1, 0.2, 0.3]
        png = Image.new("RGB", (4, 4), (1, 2, 3))
        import base64
        import io

        buf = io.BytesIO()
        png.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_url = f"data:image/png;base64,{b64}"

        client = self._client(fake_emb, buf.getvalue())
        resp = client.post("/encode", json={"image_url": data_url})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["embedding"], fake_emb)
        self.assertEqual(body["dim"], 3)
        self.assertEqual(body["backend"], "megaloc")


if __name__ == "__main__":
    unittest.main()
