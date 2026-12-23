"""Application composition root and worker-safe lifespan management."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI

from src.config import Settings, get_settings
from src.db import Connection
from src.embedding_store import EmbeddingStore
from src.events import EventBus
from src.http import register_routes
from src.images import ImageLoader
from src.search_service import SearchService
from src.state import ServiceState
from src.utils import check_deps, setup_logging, setup_process_prio
from src.vpr_service import VprService
from src.worker import ModelWorker, WorkerShutdownError

logger = logging.getLogger("vpr_service.app")


@dataclass
class Runtime:
    settings: Settings
    state: ServiceState
    worker: ModelWorker
    connection: Connection
    image_loader: ImageLoader
    event_bus: EventBus
    store: EmbeddingStore
    vpr: VprService
    search: SearchService


def _setup_runtime(settings: Settings) -> None:
    os.environ.setdefault("HF_HOME", settings.hf_home)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "warning")
    if settings.device == "cpu":
        os.environ.setdefault("OMP_NUM_THREADS", "4")
        os.environ.setdefault("MKL_NUM_THREADS", "4")
        if sys.platform == "win32":
            setup_process_prio()


def _build_runtime() -> Runtime:
    settings = get_settings()
    state = ServiceState()
    worker = ModelWorker(state)
    connection = Connection(settings, state)
    image_loader = ImageLoader(connection)
    event_bus = EventBus()
    store = EmbeddingStore(connection)
    vpr = VprService(
        settings, state, worker, connection, image_loader, store, event_bus
    )
    search = SearchService(settings, connection, image_loader, vpr, worker)
    return Runtime(
        settings=settings,
        state=state,
        worker=worker,
        connection=connection,
        image_loader=image_loader,
        event_bus=event_bus,
        store=store,
        vpr=vpr,
        search=search,
    )


# A failed stop leaves a native thread outside asyncio's control. Keep its
# runtime registered until that thread exits so no replacement can start model
# work concurrently. Entries for cleanly stopped workers are pruned on startup.
_failed_workers: list[ModelWorker] = []
_failed_workers_lock = threading.Lock()


def _worker_thread(worker: ModelWorker):
    return getattr(worker, "_thread", None)


def _ensure_no_lingering_worker() -> None:
    with _failed_workers_lock:
        lingering = [
            worker
            for worker in _failed_workers
            if (thread := _worker_thread(worker)) is not None and thread.is_alive()
        ]
        if lingering:
            raise WorkerShutdownError(
                "a previous model worker thread is still alive; "
                "finish stopping it before starting another runtime"
            )
        _failed_workers.clear()


def _remember_failed_worker(worker: ModelWorker) -> None:
    with _failed_workers_lock:
        if worker not in _failed_workers:
            _failed_workers.append(worker)


def _forget_failed_worker(worker: ModelWorker) -> None:
    with _failed_workers_lock:
        if worker in _failed_workers:
            _failed_workers.remove(worker)


async def _cancel_background_tasks(runtime: Runtime, reconnect_task) -> None:
    if reconnect_task is not None:
        reconnect_task.cancel()
    try:
        # VprService owns and joins its dispatch/collect/poll tasks.
        await runtime.vpr.stop()
    finally:
        if reconnect_task is not None:
            await asyncio.gather(reconnect_task, return_exceptions=True)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    _ensure_no_lingering_worker()
    runtime: Runtime = app.state.runtime
    app.state.conn = runtime.connection
    _setup_runtime(runtime.settings)
    runtime.event_bus.reset()

    reconnect_task = None
    worker_started = False
    try:
        try:
            await runtime.connection.connect()
        except Exception:
            # Connection.connect already retries and degrades gracefully; this
            # also keeps an unexpected implementation failure out of startup.
            logger.exception("Initial database connection failed; continuing")

        runtime.worker.start()
        worker_started = True
        reconnect_task = asyncio.create_task(runtime.connection.reconnect_loop())
        await runtime.vpr.start()
        logger.info(
            "Service ready device=%s vpr=%s", runtime.settings.device, "MegaLoc"
        )
        yield
    finally:
        runtime.event_bus.close()
        # Let subscribers observe shutdown before model/DB teardown.
        await asyncio.sleep(0)

        worker_error: WorkerShutdownError | None = None
        if worker_started:
            try:
                runtime.worker.stop()
            except WorkerShutdownError as exc:
                worker_error = exc
                _remember_failed_worker(runtime.worker)
            else:
                _forget_failed_worker(runtime.worker)

        try:
            await _cancel_background_tasks(runtime, reconnect_task)
        finally:
            await runtime.connection.close()
            logger.info("Service stopped")

        # Cleanup is complete before exposing a failed native-thread stop to
        # TestClient/uvicorn. The composition guard remains until thread exit.
        if worker_error is not None:
            raise worker_error


def create_app(runtime: Runtime | None = None) -> FastAPI:
    """Build an isolated application around one explicit service runtime."""
    _ensure_no_lingering_worker()
    app = FastAPI(title="VPR Embedding Service", lifespan=_lifespan)
    selected = runtime if runtime is not None else _build_runtime()
    app.state.runtime = selected
    # Compatibility for integrations that only need the current DB wrapper.
    app.state.conn = selected.connection
    register_routes(app)
    return app


setup_logging(os.getenv("LOG_LEVEL", "INFO"))
check_deps()
app = create_app()
