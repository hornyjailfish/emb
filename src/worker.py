"""Single-thread MegaLoc (VPR) model worker.

One backend only — raw torch via torch.hub. Jobs and queries share the thread.

  - image-only descriptors, L2-normalized, dim 8448
  - geometry via ``src.preprocess`` (squash / letterbox / center_crop)
  - ImageNet normalize + torch tensor on the configured device
"""

from __future__ import annotations

import importlib
import logging
import queue
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image

from src.config import get_settings
from src.preprocess import TransformMode, open_image, transform_image

logger = logging.getLogger(__name__)

# ImageNet stats used by MegaLoc eval preprocessing.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Shared job / result types
# ---------------------------------------------------------------------------


@dataclass
class ModelJob:
    """Queued VPR embed (image-only)."""

    record_id: str
    image: Image.Image | bytes
    # marker_views.image_hash sampled at dispatch; written back as
    # embedding_queue.hash_snapshot on successful persist (marker_views jobs).
    image_hash: str | None = None
    # Optional per-job VPR geometry override (else settings.vpr_transform).
    transform: str | None = None


@dataclass
class ModelResult:
    record_id: str
    embedding: list[float] | None
    error: str | None = None
    image_hash: str | None = None


@dataclass
class QueryJob:
    """Synchronous on-demand encode (encode_vpr)."""

    image: Image.Image | bytes
    # VPR geometry override for this call.
    transform: str | None = None
    # Filled under Condition once the worker finishes this job.
    result: list[float] | None = None
    error: str | BaseException | None = None
    done: threading.Condition | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    finished: bool = False


class ModelNotReadyError(RuntimeError):
    pass


class QueryError(RuntimeError):
    pass


class XFeatNotReadyError(ModelNotReadyError):
    """XFeat is disabled, still loading, or failed to load."""


class XFeatRerankError(QueryError):
    """A whole-batch XFeat rerank failed; MegaLoc may still be ready."""


class XFeatTimeoutError(TimeoutError):
    """The absolute XFeat queue/rerank deadline expired."""


class WorkerShutdownError(QueryError):
    """The worker is stopping or did not exit within its shutdown grace."""


@dataclass
class XFeatQueryJob:
    """One prioritized, ordered batch rerank on the existing query queue."""

    query_image: bytes
    candidates: Sequence[Any]
    deadline: float
    result: list[Any] | None = None
    error: str | BaseException | None = None
    done: threading.Condition | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    finished: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_list(emb: Any) -> list[float]:
    """Coerce a model output row into a plain Python float list."""
    if emb is None:
        return []
    if isinstance(emb, torch.Tensor):
        emb = emb.detach().float().cpu().reshape(-1)
        return emb.tolist()
    if hasattr(emb, "tolist"):
        out = emb.tolist()
        # Nested row from batch dim.
        if out and isinstance(out[0], list):
            return list(out[0])
        return list(out)
    return list(emb)


def image_to_megaloc_tensor(
    image: Image.Image | bytes,
    *,
    size: int = 322,
    mode: TransformMode | str = TransformMode.SQUASH,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """PIL/bytes → ``[1, 3, size, size]`` ImageNet-normalized float tensor.

    Geometry is applied first (``src.preprocess``), then ToTensor + Normalize
    matching the MegaLoc evaluation recipe.
    """
    import torchvision.transforms.functional as TF

    img = open_image(image)
    img = transform_image(img, size, mode)
    t = TF.to_tensor(img)  # [3,H,W] float 0..1
    t = TF.normalize(t, mean=list(_IMAGENET_MEAN), std=list(_IMAGENET_STD))
    return t.unsqueeze(0).to(device)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


class ModelWorker:
    """Background thread that owns MegaLoc and runs one job at a time."""

    def __init__(self, state):
        self.state = state
        self.settings = get_settings()
        self.jobs: queue.Queue[ModelJob] = queue.Queue()
        self.results: queue.Queue[ModelResult] = queue.Queue()
        self._query_jobs: queue.Queue[QueryJob | XFeatQueryJob] = queue.Queue()
        self._query_condition = threading.Condition()
        self._active_query_lock = threading.Lock()
        self._active_query: QueryJob | XFeatQueryJob | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.model = None
        self.xfeat = None
        self._xfeat_error_type: type[BaseException] | None = None
        self._xfeat_timeout_type: type[BaseException] | None = None
        self.device = self.settings.device
        self.state.set_xfeat_state(
            "loading" if self.settings.xfeat_enabled else "disabled"
        )

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="model-worker", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop accepting work, cancel waiters, and enforce the shutdown grace."""
        with self._query_condition:
            self._stop.set()
            self._query_condition.notify_all()

        with self._active_query_lock:
            active = self._active_query
        if active is not None:
            self._finish_query(active, error=WorkerShutdownError("worker stopped"))

        while True:
            try:
                pending = self._query_jobs.get_nowait()
            except queue.Empty:
                break
            self._finish_query(
                pending, error=WorkerShutdownError("worker stopped before query start")
            )

        while True:
            try:
                pending_job = self.jobs.get_nowait()
            except queue.Empty:
                break
            if pending_job.record_id == "__stop__":
                continue
            self.results.put(
                ModelResult(
                    record_id=pending_job.record_id,
                    embedding=None,
                    error="worker stopped before job start",
                    image_hash=pending_job.image_hash,
                )
            )

        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        # Wake a worker blocked on the background queue. The stop flag also
        # makes a stale sentinel harmless if the worker is restarted later.
        self.jobs.put_nowait(ModelJob(record_id="__stop__", image=b""))
        if thread is threading.current_thread():
            raise WorkerShutdownError("worker cannot join its own OS thread")
        thread.join(timeout=max(0.0, self.settings.worker_shutdown_timeout))
        if thread.is_alive():
            raise WorkerShutdownError(
                "worker OS thread is still alive after "
                f"{self.settings.worker_shutdown_timeout}s shutdown grace"
            )

    def _finish_query(
        self,
        job: QueryJob | XFeatQueryJob,
        *,
        result: Any = None,
        error: str | BaseException | None = None,
    ) -> bool:
        """Publish completion once; late native results are discarded."""
        cond = job.done or self._query_condition
        with cond:
            if job.finished:
                cond.notify_all()
                return False
            if error is not None:
                job.error = error
                if isinstance(error, (TimeoutError, WorkerShutdownError)):
                    job.cancelled.set()
            else:
                job.result = result
            job.finished = True
            cond.notify_all()
            return True

    def _execute_query(self, job: QueryJob | XFeatQueryJob) -> None:
        with self._active_query_lock:
            self._active_query = job
        try:
            if isinstance(job, XFeatQueryJob):
                self._handle_xfeat_query(job)
            else:
                self._handle_query(job)
        finally:
            with self._active_query_lock:
                if self._active_query is job:
                    self._active_query = None

    def _run(self) -> None:
        try:
            self.model = self._load_megaloc()
            self.state.set_model_state("ready")
            logger.info("Model ready backend=megaloc device=%s", self.device)
        except Exception as e:
            logger.exception("Model load failed")
            self.state.set_model_state("error", str(e))
            return

        if self.settings.xfeat_enabled and not self._stop.is_set():
            self.state.set_xfeat_state("loading")
            try:
                self.xfeat = self._load_xfeat()
            except Exception as e:
                logger.exception("XFeat load failed; MegaLoc remains ready")
                self.state.set_xfeat_state("error", str(e))
            else:
                self.state.set_xfeat_state("ready")
                logger.info("XFeat ready device=%s", self.device)

        while not self._stop.is_set():
            # Prefer synchronous query jobs (latency-sensitive encode endpoints).
            try:
                qj = self._query_jobs.get_nowait()
            except queue.Empty:
                qj = None
            if qj is not None:
                self._execute_query(qj)
                continue

            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if job.record_id == "__stop__":
                if self._stop.is_set():
                    break
                continue
            if self._stop.is_set():
                self.results.put(
                    ModelResult(
                        record_id=job.record_id,
                        embedding=None,
                        error="worker stopped before job start",
                        image_hash=job.image_hash,
                    )
                )
                break
            self._handle_job(job)

    # -- loading -------------------------------------------------------------

    def _load_megaloc(self):
        """Load MegaLoc via torch.hub (raw torch)."""
        s = self.settings
        device = s.device
        logger.info(
            "Loading MegaLoc repo=%s entry=%s device=%s transform=%s size=%d",
            s.megaloc_repo,
            s.megaloc_entry,
            device,
            s.vpr_transform,
            s.vpr_image_size,
        )
        t0 = time.perf_counter()
        # trust_repo / skip_validation keep torch.hub quiet on recent torch.
        try:
            model = torch.hub.load(
                s.megaloc_repo,
                s.megaloc_entry,
                trust_repo=True,
                skip_validation=True,
            )
        except TypeError:
            # Older torch.hub without trust_repo.
            model = torch.hub.load(s.megaloc_repo, s.megaloc_entry)
        model = model.to(device)
        model.eval()
        logger.info(
            "MegaLoc loaded on %s (%.1fs)",
            device,
            time.perf_counter() - t0,
        )
        return model

    def _load_xfeat(self):
        """Import and load XFeat only when explicitly enabled."""
        # importlib resolves the current sys.modules entry. ``from src import
        # xfeat`` can instead return a stale package attribute after a runtime
        # module replacement, which also makes isolated adapter tests unreliable.
        xfeat_module = importlib.import_module("src.xfeat")

        self._xfeat_error_type = xfeat_module.XFeatError
        self._xfeat_timeout_type = xfeat_module.XFeatTimeout
        return xfeat_module.load_xfeat(self.settings, self.device)

    # -- encode helpers ------------------------------------------------------

    def _require_ready(self) -> None:
        if self._stop.is_set():
            raise WorkerShutdownError("worker is stopping or stopped")
        if not self.state.model_ready() or self.model is None:
            err = self.state.model_error or "model not ready"
            raise ModelNotReadyError(err)

    def _require_xfeat_ready(self) -> None:
        if self._stop.is_set():
            raise WorkerShutdownError("worker is stopping or stopped")
        if not self.state.xfeat_ready() or self.xfeat is None:
            err = self.state.xfeat_error or f"xfeat {self.state.xfeat_state}"
            raise XFeatNotReadyError(err)

    def _vpr_encode_image(
        self,
        image: Image.Image | bytes,
        *,
        transform: str | None = None,
    ) -> list[float]:
        """Forward one image through MegaLoc → L2-normalized float list."""
        s = self.settings
        mode = transform or s.vpr_transform
        tensor = image_to_megaloc_tensor(
            image,
            size=s.vpr_image_size,
            mode=mode,
            device=self.device,
        )
        with torch.inference_mode():
            desc = self.model(tensor)
        return _to_list(desc)

    # -- job handlers --------------------------------------------------------

    def _handle_job(self, job: ModelJob) -> None:
        rid = job.record_id
        t0 = time.perf_counter()
        try:
            if job.image is None:
                raise QueryError("VPR job requires an image")
            if isinstance(job.image, str):
                raise QueryError(
                    "VPR job image must be PIL or bytes (got path/url string)"
                )
            emb = self._vpr_encode_image(job.image, transform=job.transform)
            self.results.put(
                ModelResult(
                    record_id=rid,
                    embedding=emb,
                    image_hash=job.image_hash,
                )
            )
            logger.info(
                "Job done %s dim=%d (%.0fms)",
                rid,
                len(emb),
                (time.perf_counter() - t0) * 1000,
            )
        except Exception as e:
            logger.warning("Job failed %s: %s", rid, e)
            self.results.put(
                ModelResult(
                    record_id=rid,
                    embedding=None,
                    error=str(e),
                    image_hash=job.image_hash,
                )
            )

    def _handle_query(self, job: QueryJob) -> None:
        t0 = time.perf_counter()
        result: list[float] | None = None
        error: str | BaseException | None = None
        try:
            if job.cancelled.is_set() or job.finished:
                return
            if self._stop.is_set():
                raise WorkerShutdownError("worker stopped before query start")
            if job.image is None:
                raise QueryError("VPR encode requires an image")
            if isinstance(job.image, str):
                raise QueryError(
                    "VPR encode image must be PIL or bytes (got path/url string)"
                )
            result = self._vpr_encode_image(job.image, transform=job.transform)
        except WorkerShutdownError as e:
            error = e
        except Exception as e:
            error = str(e)
            logger.warning("Query failed: %s", e)
        finally:
            completed = self._finish_query(job, result=result, error=error)
            if completed and error is None:
                logger.info(
                    "Query done dim=%d (%.0fms)",
                    len(result or []),
                    (time.perf_counter() - t0) * 1000,
                )

    # -- XFeat query handling ------------------------------------------------

    def _coerce_xfeat_error(self, error: Exception) -> BaseException:
        if isinstance(
            error,
            (
                WorkerShutdownError,
                XFeatNotReadyError,
                XFeatRerankError,
                XFeatTimeoutError,
            ),
        ):
            return error
        if self._xfeat_timeout_type is not None and isinstance(
            error, self._xfeat_timeout_type
        ):
            converted: BaseException = XFeatTimeoutError(str(error))
        else:
            converted = XFeatRerankError(str(error))
        converted.__cause__ = error
        return converted

    @staticmethod
    def _align_xfeat_results(
        candidates: Sequence[Any], results: Sequence[Any]
    ) -> list[Any]:
        """Restore candidate order without assuming IDs are unique."""
        if len(results) != len(candidates):
            raise XFeatRerankError(
                f"xfeat returned {len(results)} results for {len(candidates)} candidates"
            )
        remaining: dict[str, list[Any]] = {}
        for result in results:
            remaining.setdefault(result.id, []).append(result)
        ordered: list[Any] = []
        for candidate in candidates:
            matches = remaining.get(candidate.id)
            if not matches:
                raise XFeatRerankError(
                    f"xfeat result missing candidate {candidate.id!r}"
                )
            ordered.append(matches.pop(0))
        if any(matches for matches in remaining.values()):
            raise XFeatRerankError("xfeat returned results for unknown candidates")
        return ordered

    def _handle_xfeat_query(self, job: XFeatQueryJob) -> None:
        t0 = time.perf_counter()
        result: list[Any] | None = None
        error: BaseException | None = None
        try:
            if job.cancelled.is_set() or job.finished:
                return
            if self._stop.is_set():
                raise WorkerShutdownError("worker stopped before xfeat query start")
            if time.monotonic() >= job.deadline:
                raise XFeatTimeoutError("xfeat rerank deadline expired before start")
            if self.xfeat is None:
                raise XFeatNotReadyError("xfeat not ready")
            raw_results = self.xfeat.rerank_batch(
                job.query_image,
                job.candidates,
                cancelled=job.cancelled.is_set,
                deadline=job.deadline,
            )
            if job.cancelled.is_set() or job.finished:
                return
            result = self._align_xfeat_results(job.candidates, raw_results)
        except Exception as e:
            error = self._coerce_xfeat_error(e)
        finally:
            if error is None and not job.finished and job.cancelled.is_set():
                error = XFeatTimeoutError("xfeat rerank cancelled")
            if (
                error is None
                and not job.cancelled.is_set()
                and not job.finished
                and time.monotonic() >= job.deadline
            ):
                error = XFeatTimeoutError("xfeat rerank deadline expired")
            completed = self._finish_query(job, result=result, error=error)
            if completed:
                logger.info(
                    "XFeat query finished status=%s (%.0fms)",
                    "error" if error else "done",
                    (time.perf_counter() - t0) * 1000,
                )

    # -- public API ----------------------------------------------------------

    def rerank_xfeat(
        self,
        query_image: bytes,
        candidates: Sequence[Any],
        timeout: float | None = None,
        *,
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[Any]:
        """Run one ordered XFeat batch with a queue-inclusive absolute deadline."""
        self._require_xfeat_ready()
        seconds = self.settings.xfeat_timeout if timeout is None else timeout
        if deadline is None:
            deadline = time.monotonic() + max(0.0, seconds)
        cancelled = cancel_event if cancel_event is not None else threading.Event()
        cond = self._query_condition
        job = XFeatQueryJob(
            query_image=query_image,
            candidates=tuple(candidates),
            deadline=deadline,
            done=cond,
            cancelled=cancelled,
        )
        with cond:
            if self._stop.is_set():
                raise WorkerShutdownError("worker is stopping or stopped")
            if job.cancelled.is_set():
                job.finished = True
                job.error = XFeatTimeoutError("xfeat rerank cancelled")
            else:
                self._query_jobs.put(job)
            while not job.finished:
                if self._stop.is_set():
                    job.cancelled.set()
                    job.finished = True
                    job.error = WorkerShutdownError("worker stopped")
                    break
                if job.cancelled.is_set():
                    job.finished = True
                    job.error = XFeatTimeoutError("xfeat rerank cancelled")
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    job.cancelled.set()
                    job.finished = True
                    job.error = XFeatTimeoutError(
                        f"xfeat rerank timed out after {seconds}s"
                    )
                    break
                cond.wait(timeout=remaining)
            if isinstance(job.error, BaseException):
                raise job.error
            if job.error is not None:
                raise XFeatRerankError(str(job.error))
            if job.result is None:
                raise XFeatRerankError("empty xfeat query result")
            return job.result

    def encode_vpr(
        self,
        image: Image.Image | bytes,
        timeout: float = 0.0,
        *,
        transform: str | None = None,
    ) -> list[float]:
        """Block until the worker encodes an image. Raises on failure/timeout."""
        self._require_ready()
        cond = self._query_condition
        deadline = time.monotonic() + timeout if timeout > 0 else None
        job = QueryJob(image=image, transform=transform, done=cond)
        with cond:
            if self._stop.is_set():
                raise WorkerShutdownError("worker is stopping or stopped")
            self._query_jobs.put(job)
            while not job.finished:
                if self._stop.is_set():
                    job.cancelled.set()
                    job.finished = True
                    job.error = WorkerShutdownError("worker stopped")
                    break
                remaining = (
                    deadline - time.monotonic() if deadline is not None else None
                )
                if remaining is not None and remaining <= 0:
                    job.cancelled.set()
                    job.finished = True
                    job.error = TimeoutError(f"query encode timed out after {timeout}s")
                    break
                cond.wait(timeout=remaining)
            if isinstance(job.error, BaseException):
                raise job.error
            if job.error:
                raise QueryError(job.error)
            if job.result is None:
                raise QueryError("empty query result")
            return job.result
