"""MegaLoc encoding and asynchronous VPR task orchestration.

HTTP handlers map the validation exceptions and propagated image/worker errors to
responses. This module deliberately has no FastAPI or SurrealDB query logic.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from queue import Empty
from typing import TYPE_CHECKING, Any

from src.contracts import EncodedQuery, GenerateRequest
from src.ids import parse_record_id, record_key
from src.images import ImageError, ImageLoader, InvalidImageReference
from src.preprocess import TransformMode
from src.worker import ModelJob, ModelNotReadyError, ModelResult, QueryError

if TYPE_CHECKING:
    from src.config import Settings
    from src.db import Connection
    from src.embedding_store import EmbeddingStore
    from src.events import EventBus
    from src.state import ServiceState
    from src.worker import ModelWorker

__all__ = [
    "VprBadRequestError",
    "VprService",
    "VprServiceError",
    "VprUnprocessableEntityError",
    "VprValidationError",
]

logger = logging.getLogger(__name__)


class VprServiceError(Exception):
    """Base class for service-originated failures."""


class VprValidationError(VprServiceError, ValueError):
    """Validation failure with enough metadata for a thin HTTP mapping."""

    status_code = 422

    @property
    def detail(self) -> str:
        return str(self)


class VprBadRequestError(VprValidationError):
    """A request-level validation failure (HTTP 400)."""

    status_code = 400


class VprUnprocessableEntityError(VprValidationError):
    """A syntactically valid request with invalid fields (HTTP 422)."""

    status_code = 422


@dataclass
class VprQueueItem:
    task_id: str
    # None means a marker-view job loads its image through EmbeddingStore.begin.
    image_url: Any = None
    transform: str | None = None


class VprService:
    """Own the local VPR queue, worker hand-off, and task result lifecycle."""

    def __init__(
        self,
        settings: Settings,
        state: ServiceState,
        worker: ModelWorker,
        connection: Connection,
        image_loader: ImageLoader,
        store: EmbeddingStore,
        event_bus: EventBus,
    ) -> None:
        self.settings = settings
        self.state = state
        self.worker = worker
        self.connection = connection
        self.image_loader = image_loader
        self.store = store
        self.event_bus = event_bus
        self._queue: asyncio.Queue[VprQueueItem] = asyncio.Queue(
            maxsize=settings.queue_capacity
        )
        self._tasks: list[asyncio.Task[None]] = []
        self._batch_ok = 0
        self._batch_err = 0

    async def start(self) -> None:
        """Start dispatch, result collection, and (unless disabled) DB polling."""
        if any(not task.done() for task in self._tasks):
            return
        self._tasks = [
            asyncio.create_task(self._dispatch(), name="vpr-dispatch"),
            asyncio.create_task(self._collect(), name="vpr-collect"),
            asyncio.create_task(self._poll_pending_queue(), name="vpr-pending-poll"),
        ]

    async def stop(self) -> None:
        """Cancel and gather only the tasks owned by this service."""
        tasks, self._tasks = self._tasks, []
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def queue_info(self) -> dict[str, int]:
        return {
            "queue_capacity": self.settings.queue_capacity,
            "queue_size": self._queue.qsize(),
        }

    async def encode(self, raw: Any, transform: str | None = None) -> EncodedQuery:
        """Load one image and encode it on the worker's prioritized query path.

        The returned bytes are retained for search/rerank consumers so they do
        not need to fetch or decode the query a second time.
        """
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raise VprBadRequestError("image_url is required")
        tfm = self._parse_transform(transform)
        image = await self._load_image(raw)

        timeout = self.settings.query_timeout
        timeout_label = "none" if timeout is None or timeout <= 0 else f"{timeout}s"
        logger.info(
            "VPR encode start image=%s transform=%s size=%d timeout=%s",
            ImageLoader.describe(raw),
            tfm or self.settings.vpr_transform,
            self.settings.vpr_image_size,
            timeout_label,
        )
        started = time.perf_counter()
        try:
            embedding = await asyncio.to_thread(
                self.worker.encode_vpr,
                image,
                timeout,
                transform=tfm,
            )
        except (TimeoutError, ModelNotReadyError) as exc:
            logger.warning(
                "VPR encode failed after %.0fms: %s",
                (time.perf_counter() - started) * 1000,
                type(exc).__name__,
            )
            raise
        except QueryError as exc:
            logger.warning(
                "VPR encode error after %.0fms: %s",
                (time.perf_counter() - started) * 1000,
                exc,
            )
            raise

        if not embedding:
            raise QueryError("model returned an empty descriptor")
        logger.info(
            "VPR encode done dim=%d (%.0fms)",
            len(embedding),
            (time.perf_counter() - started) * 1000,
        )
        return EncodedQuery(image=image, embedding=embedding)

    async def generate(self, request: GenerateRequest) -> dict[str, Any]:
        """Normalize and accept a generate batch (the HTTP response is 202)."""
        if not request.items:
            raise VprBadRequestError("items must not be empty")

        pairs = self._normalize_generate_items(request)
        tfm = self._parse_transform(request.transform)
        accepted: list[str] = []
        for original_tid, url in pairs:
            tid = self._canonical_task_id(original_tid)
            if not url and not self.store.is_marker_view(tid):
                raise VprUnprocessableEntityError(
                    f"item {original_tid!r} needs image_url "
                    "(or a marker_views:… id to load the record image)"
                )
            # Duplicates are accepted in the response even when already in flight.
            await self._enqueue_vpr(tid, image_url=url, transform=tfm)
            accepted.append(tid)

        return {
            "accepted": accepted,
            "count": len(accepted),
            "backend": "megaloc",
            "transform": tfm or self.settings.vpr_transform,
            "image_size": self.settings.vpr_image_size,
        }

    @staticmethod
    def _parse_transform(raw: str | None) -> str | None:
        if raw is None or not str(raw).strip():
            return None
        try:
            return TransformMode(str(raw).strip().lower()).value
        except ValueError as exc:
            raise VprUnprocessableEntityError(
                f"invalid transform {raw!r}; expected "
                f"{', '.join(mode.value for mode in TransformMode)}"
            ) from exc

    @staticmethod
    def _normalize_generate_items(
        request: GenerateRequest,
    ) -> list[tuple[str, str | None]]:
        pairs: list[tuple[str, str | None]] = []
        for raw in request.items:
            if isinstance(raw, str):
                task_id = raw.strip()
                image_url = None
            else:
                task_id = (raw.id or "").strip()
                image_url = raw.image_url
                if image_url is not None and not image_url.strip():
                    image_url = None
            if not task_id:
                raise VprUnprocessableEntityError("each item needs a non-empty id")
            pairs.append((task_id, image_url))
        return pairs

    def _canonical_task_id(self, task_id: str) -> str:
        """Canonicalize marker IDs and reject malformed marker-like IDs as 422."""
        marker_like = task_id.startswith("marker_views:")
        if not marker_like and not self.store.is_marker_view(task_id):
            return task_id
        try:
            rid = parse_record_id(task_id)
            if rid.table_name != "marker_views":
                raise ValueError("not a marker_views record")
            return record_key(rid)
        except Exception as exc:
            raise VprUnprocessableEntityError(f"invalid record id: {task_id}") from exc

    async def _load_image(self, raw: Any) -> bytes:
        ref = ImageLoader.describe(raw)
        started = time.perf_counter()
        image = await self.image_loader.load(raw)
        if not image:
            logger.info(
                "VPR image skip %s: no bytes (%.0fms)",
                ref,
                (time.perf_counter() - started) * 1000,
            )
            raise InvalidImageReference("invalid image reference")
        logger.info(
            "VPR image loaded %s bytes=%d (%.0fms)",
            ref,
            len(image),
            (time.perf_counter() - started) * 1000,
        )
        return image

    def _task_in_flight(self, task_id: str) -> bool:
        task = self.state.get_task(task_id)
        return bool(task and task.get("status") in ("queued", "processing"))

    async def _enqueue_vpr(
        self,
        task_id: str,
        *,
        image_url: Any = None,
        transform: str | None = None,
    ) -> bool:
        if self._task_in_flight(task_id):
            return False
        self.state.set_task(task_id, "queued", kind="vpr", clear_embedding=True)
        await self._queue.put(
            VprQueueItem(task_id=task_id, image_url=image_url, transform=transform)
        )
        self.event_bus.publish(
            {"record_id": task_id, "status": "queued", "kind": "vpr"}
        )
        return True

    def _queue_idle(self) -> bool:
        if not self._queue.empty() or self.worker.jobs.qsize() > 0:
            return False
        return not any(
            task["status"] in ("queued", "processing")
            for task in self.state.all_tasks().values()
        )

    def _note_finished(self, *, ok: bool) -> None:
        if ok:
            self._batch_ok += 1
        else:
            self._batch_err += 1
        if not self._queue_idle():
            return
        logger.info("Queue done: %d ok, %d failed", self._batch_ok, self._batch_err)
        self.event_bus.publish(
            {
                "status": "queue_done",
                "ok": self._batch_ok,
                "failed": self._batch_err,
            }
        )
        self._batch_ok = 0
        self._batch_err = 0

    async def _fail_task(self, task_id: str, persist: bool, error: str) -> None:
        self.state.set_task(task_id, "error", error, kind="vpr")
        if persist:
            try:
                await self.store.fail(task_id, error)
            except Exception as exc:
                # Store implementations normally swallow queue-write failures;
                # keep the dispatch/collect loops alive if an adapter does not.
                logger.error("Failed to mirror VPR failure %s: %s", task_id, exc)
        self.state.bump(ok=False)
        self.event_bus.publish(
            {
                "record_id": task_id,
                "status": "error",
                "error": error,
                "kind": "vpr",
            }
        )
        self._note_finished(ok=False)

    async def _dispatch(self) -> None:
        while True:
            item = await self._queue.get()
            task_id = item.task_id
            persist = self.store.is_marker_view(task_id)
            self.state.set_task(task_id, "processing", kind="vpr")
            self.event_bus.publish(
                {"record_id": task_id, "status": "processing", "kind": "vpr"}
            )
            logger.info("VPR processing %s persist=%s", task_id, persist)

            image_hash: str | None = None
            image_source = item.image_url
            if persist:
                try:
                    prepared = await self.store.begin(
                        task_id, image_override=item.image_url
                    )
                    image_source = prepared.image_url
                    image_hash = prepared.image_hash
                except Exception as exc:
                    logger.warning("VPR preparation failed %s: %s", task_id, exc)
                    await self._fail_task(task_id, True, str(exc))
                    continue

            if image_source is None:
                await self._fail_task(task_id, persist, "no image to encode")
                continue

            try:
                image = await self._load_image(image_source)
            except ImageError as exc:
                # ImageLoader messages are stable and contain no raw URLs/bodies.
                logger.warning(
                    "VPR image load failed %s: %s", task_id, type(exc).__name__
                )
                await self._fail_task(task_id, persist, str(exc))
                continue
            except Exception as exc:
                # Unexpected adapters must not leak a signed URL into task state.
                logger.warning(
                    "VPR image load failed %s: %s", task_id, type(exc).__name__
                )
                await self._fail_task(task_id, persist, "image load failed")
                continue

            self.worker.jobs.put(
                ModelJob(
                    record_id=task_id,
                    image=image,
                    image_hash=image_hash,
                    transform=item.transform,
                )
            )

    async def _collect(self) -> None:
        while True:
            try:
                result = await asyncio.to_thread(self.worker.results.get, timeout=0.5)
            except Empty:
                continue
            await self._collect_result(result)

    async def _collect_result(self, result: ModelResult) -> None:
        task_id = result.record_id
        persist = self.store.is_marker_view(task_id)
        if result.error:
            await self._fail_task(task_id, persist, result.error)
            return

        embedding = result.embedding or []
        if persist:
            try:
                await self.store.succeed(
                    task_id,
                    embedding,
                    result.image_hash,
                    self.settings.megaloc_model_label,
                )
            except Exception as exc:
                logger.warning("Failed to persist VPR %s: %s", task_id, exc)
                await self._fail_task(task_id, True, str(exc))
                return

        self.state.set_task(task_id, "done", kind="vpr", embedding=embedding)
        self.state.bump(ok=True)
        self.event_bus.publish(
            {
                "record_id": task_id,
                "status": "done",
                "kind": "vpr",
                "dim": len(embedding),
            }
        )
        logger.info(
            "VPR done %s dim=%d persist=%s hash=%s",
            task_id,
            len(embedding),
            persist,
            (result.image_hash or "")[:12] or "-",
        )
        self._note_finished(ok=True)

    async def _poll_pending_once(self) -> int:
        await self.connection.ready.wait()
        accepted = 0
        for task_id in await self.store.pending():
            if await self._enqueue_vpr(task_id):
                accepted += 1
        return accepted

    async def _poll_pending_queue(self) -> None:
        interval = float(self.settings.queue_poll_interval or 0.0)
        if interval <= 0:
            logger.info("Queue poll disabled (QUEUE_POLL_INTERVAL<=0)")
            return

        logger.info(
            "Queue poll every %.1fs for embedding_queue status=pending", interval
        )
        while True:
            try:
                accepted = await self._poll_pending_once()
                if accepted:
                    logger.info("Queue poll enqueued %d pending job(s)", accepted)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Queue poll failed: %s", exc)
            await asyncio.sleep(interval)
