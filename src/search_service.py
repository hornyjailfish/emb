"""MegaLoc search orchestration with optional XFeat second-stage reranking."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import TYPE_CHECKING, Any

from src.contracts import SearchRequest
from src.images import ImageBackendUnavailable, ImageError, ImageLoader
from src.search import (
    TARGETS,
    _as_id_str,
    _as_image_url,
    aggregate_by_parent,
    bind_filters,
    build_candidate_query,
    candidate_limit,
    filter_top_views,
    get_target,
    hydrate_parents,
    rank_fused_views,
    unwrap_query_result,
)
from src.worker import XFeatNotReadyError, XFeatRerankError, XFeatTimeoutError
from src.xfeat import XFeatCandidate, XFeatCandidateResult

if TYPE_CHECKING:
    from src.config import Settings
    from src.db import Connection
    from src.vpr_service import VprService
    from src.worker import ModelWorker

__all__ = [
    "SearchError",
    "SearchModelError",
    "SearchService",
    "SearchTimeoutError",
    "SearchUnavailableError",
    "SearchValidationError",
]

logger = logging.getLogger(__name__)

_DEGRADED_STATUSES = frozenset(("no_image", "decode_error", "error"))
_CANDIDATE_LOAD_CONCURRENCY = 4


class SearchError(Exception):
    """Base error carrying the status/detail needed by the HTTP adapter."""

    status_code: int = 500

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail: str = detail


class SearchValidationError(SearchError):
    status_code = 400


class SearchUnavailableError(SearchError):
    status_code = 503


class SearchModelError(SearchError):
    status_code = 502


class SearchTimeoutError(SearchError):
    status_code = 504


class SearchService:
    """Complete search use case; dependencies are shared application runtime objects."""

    def __init__(
        self,
        settings: Settings,
        connection: Connection,
        image_loader: ImageLoader,
        vpr_service: VprService,
        worker: ModelWorker,
    ) -> None:
        self.settings = settings
        self.connection = connection
        self.image_loader = image_loader
        self.vpr_service = vpr_service
        self.worker = worker

    def targets(self) -> dict[str, dict[str, Any]]:
        """Describe registered targets, including their rerank capability."""
        return {
            name: {
                "source_table": target.source_table,
                "embedding_field": target.embedding_field,
                "query_backend": "megaloc",
                "parent_table": target.parent_table,
                "parent_field": target.parent_field,
                "filters": [f.key for f in target.filters],
                "parent_fields": list(target.parent_fields),
                "rerank_supported": target.image_expr is not None,
            }
            for name, target in TARGETS.items()
        }

    def _require_reranker_ready(self) -> None:
        if not getattr(self.settings, "xfeat_enabled", False):
            raise SearchUnavailableError("xfeat not ready")
        state = getattr(self.worker, "state", None)
        ready = getattr(state, "xfeat_ready", None)
        if not callable(ready) or not ready():
            raise SearchUnavailableError("xfeat not ready")

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SearchTimeoutError("xfeat rerank deadline exceeded")
        return remaining

    async def _load_candidate_images(
        self, rows: list[dict[str, Any]], deadline: float
    ) -> list[bytes | None]:
        """Load at most four candidate images concurrently within the deadline."""
        semaphore = asyncio.Semaphore(_CANDIDATE_LOAD_CONCURRENCY)

        async def load(raw: Any) -> bytes | None:
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                return None
            async with semaphore:
                return await self.image_loader.load(raw)

        load_timeout = self._remaining(deadline)
        tasks = [asyncio.create_task(load(row.get("image_url"))) for row in rows]
        if not tasks:
            return []
        try:
            done, pending = await asyncio.wait(tasks, timeout=load_timeout)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        # Inspect completed backend failures before a timeout so shared bucket
        # unavailability cannot be mislabeled as a partial/stalled rerank.
        backend_error: ImageBackendUnavailable | None = None
        completed: dict[asyncio.Task[bytes | None], Any] = {}
        for task in done:
            if task.cancelled():
                continue
            error = task.exception()
            completed[task] = error if error is not None else task.result()
            if isinstance(error, ImageBackendUnavailable) and backend_error is None:
                backend_error = error
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        if backend_error is not None:
            raise SearchUnavailableError(str(backend_error))
        if pending:
            raise SearchTimeoutError("xfeat rerank deadline exceeded")
        if any(task.cancelled() for task in tasks):
            raise SearchModelError("candidate image loading failed: CancelledError")

        loaded = [completed[task] for task in tasks]

        images: list[bytes | None] = []
        for item in loaded:
            if item is None:
                images.append(None)
            elif isinstance(item, ImageError):
                # Missing/malformed objects and isolated remote fetch failures
                # become no_image results in the one worker batch.
                images.append(None)
            elif isinstance(item, Exception):
                raise SearchModelError(
                    "candidate image loading failed: " + type(item).__name__
                )
            elif isinstance(item, BaseException):
                raise item
            else:
                images.append(item)
        return images

    async def _apply_rerank(
        self,
        rows: list[dict[str, Any]],
        query_image: bytes,
        *,
        candidate_k: int,
        deadline: float,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], str | None]:
        images = await self._load_candidate_images(rows, deadline)
        candidates = [
            XFeatCandidate(id=_as_id_str(row.get("id")), image=image)
            for row, image in zip(rows, images)
        ]

        timeout = self._remaining(deadline)
        cancel_event = threading.Event()
        try:
            # Preserve the original budget across executor and worker queues;
            # cancellation still reaches native work after this await times out.
            raw_results = await asyncio.wait_for(
                asyncio.to_thread(
                    self.worker.rerank_xfeat,
                    query_image,
                    candidates,
                    timeout=timeout,
                    deadline=deadline,
                    cancel_event=cancel_event,
                ),
                timeout=timeout,
            )
        except XFeatTimeoutError as exc:
            cancel_event.set()
            raise SearchTimeoutError("xfeat rerank deadline exceeded") from exc
        except TimeoutError as exc:
            cancel_event.set()
            raise SearchTimeoutError("xfeat rerank deadline exceeded") from exc
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except XFeatNotReadyError as exc:
            raise SearchUnavailableError("xfeat not ready") from exc
        except XFeatRerankError as exc:
            raise SearchModelError(f"xfeat rerank failed: {exc}") from exc
        except Exception as exc:
            raise SearchModelError(f"xfeat rerank failed: {exc}") from exc

        if time.monotonic() >= deadline:
            cancel_event.set()
            raise SearchTimeoutError("xfeat rerank deadline exceeded")
        if not isinstance(raw_results, (list, tuple)) or len(raw_results) != len(
            candidates
        ):
            count = len(raw_results) if isinstance(raw_results, (list, tuple)) else 0
            raise SearchModelError(
                f"xfeat returned {count} results for {len(candidates)} candidates"
            )

        results = list(raw_results)
        # Never trust a malformed adapter/fake to award evidence to an image
        # which was absent or could not be loaded.
        for index, candidate in enumerate(candidates):
            if (
                not candidate.image
                and getattr(results[index], "status", None) != "no_image"
            ):
                old = results[index]
                results[index] = XFeatCandidateResult(
                    id=str(getattr(old, "id", candidate.id)),
                    status="no_image",
                )

        try:
            ranked = rank_fused_views(
                rows,
                results,
                min_inliers=self.settings.xfeat_min_inliers,
                inlier_scale=self.settings.xfeat_inlier_scale,
                fusion_weight=self.settings.xfeat_fusion_weight,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise SearchModelError(f"xfeat rerank failed: {exc}") from exc

        degraded = sum(
            getattr(result, "status", None) in _DEGRADED_STATUSES for result in results
        )
        verified = sum(
            getattr(result, "status", None) == "verified" for result in results
        )
        metadata = {
            "backend": "xfeat",
            "status": "degraded" if degraded else "applied",
            "candidate_k": candidate_k,
            "candidates": len(rows),
            "verified": verified,
            "degraded": degraded,
        }
        warning: str | None = None
        if degraded:
            if len(results) > 0 and all(
                getattr(result, "status", None) == "no_image" for result in results
            ):
                warning = (
                    "all candidate images unavailable; MegaLoc ordering retained "
                    "with zero XFeat local evidence"
                )
            else:
                warning = (
                    f"xfeat rerank degraded for {degraded} candidate(s); affected "
                    "views retain MegaLoc scores with zero local evidence"
                )
        return ranked, metadata, warning

    async def search(self, payload: SearchRequest) -> dict[str, Any]:
        """Run legacy MegaLoc search or the opt-in two-stage XFeat flow."""
        has_image = bool(payload.image_url and str(payload.image_url).strip())
        image_ref = ImageLoader.describe(payload.image_url) if has_image else "none"

        logger.info(
            "Search request target=%s filters=%s image=%s top_k=%s min_score=%s",
            payload.target,
            payload.filters or {},
            image_ref,
            payload.top_k,
            payload.min_score,
        )

        # Keep this order aligned with the original route for legacy requests.
        if payload.top_k < 1:
            raise SearchValidationError("top_k must be >= 1")
        if payload.top_k > 100:
            raise SearchValidationError("top_k must be <= 100")
        if not -1.0 <= payload.min_score <= 1.0:
            raise SearchValidationError("min_score must be between -1 and 1")
        if payload.min_score > 0.0:
            logger.info(
                "Search min_score=%.4f is soft-deprecated; prefer client-side score "
                "filtering (noise floor only)",
                payload.min_score,
            )
        if not has_image:
            raise SearchValidationError("image_url required for VPR search")

        try:
            target = get_target(payload.target)
        except KeyError as exc:
            raise SearchValidationError(str(exc)) from exc

        if payload.include_images and not target.image_expr:
            raise SearchValidationError(
                f"target {target.name!r} does not support result images"
            )

        try:
            filter_clauses, filter_params = bind_filters(target, payload.filters)
        except ValueError as exc:
            raise SearchValidationError(str(exc)) from exc

        rerank = bool(payload.rerank)
        requested_candidate_k = payload.rerank_candidate_k
        if not rerank and requested_candidate_k is not None:
            raise SearchValidationError("rerank_candidate_k requires rerank=true")

        candidate_k: int | None = None
        if rerank:
            if requested_candidate_k is None:
                candidate_k = max(payload.top_k, int(self.settings.xfeat_candidate_k))
            else:
                if not isinstance(requested_candidate_k, int) or isinstance(
                    requested_candidate_k, bool
                ):
                    raise SearchValidationError("rerank_candidate_k must be an integer")
                if requested_candidate_k < payload.top_k:
                    raise SearchValidationError("rerank_candidate_k must be >= top_k")
                if requested_candidate_k > 100:
                    raise SearchValidationError("rerank_candidate_k must be <= 100")
                candidate_k = requested_candidate_k
            if not target.image_expr:
                raise SearchValidationError(
                    f"target {target.name!r} does not support XFeat reranking"
                )
            self._require_reranker_ready()

        # VprService loads the query bytes once and reuses them for MegaLoc.
        encoded = await self.vpr_service.encode(
            payload.image_url,  # type: ignore[arg-type]
            transform=None,
        )
        # Encoding is deliberately outside the rerank-stage budget.
        deadline = (
            time.monotonic() + max(0.0, float(self.settings.xfeat_timeout))
            if rerank
            else None
        )
        logger.info(
            "Search query encoded dim=%d target=%s field=%s",
            len(encoded.embedding),
            target.name,
            target.embedding_field,
        )

        conn = self.connection
        if not conn.ready.is_set() or conn.db is None:
            raise SearchUnavailableError("database unavailable")

        if rerank:
            # The effective rerank k is an exact view-pool cap, independent of
            # final top_k and of any legacy target headroom multiplier.
            limit = candidate_k
            assert limit is not None
        else:
            limit = candidate_limit(target, payload.top_k)
        sql = build_candidate_query(
            target,
            filter_clauses=filter_clauses,
            limit=limit,
            min_score=payload.min_score,
            include_image=rerank or payload.include_images,
        )
        params: dict[str, Any] = {
            "query": encoded.embedding,
            "min_score": payload.min_score,
            **filter_params,
        }

        query_timeout = self._remaining(deadline) if deadline is not None else None
        try:
            await conn.ready.wait()
            if query_timeout is None:
                raw = await conn.db.query(sql, params)
            else:
                # Candidate retrieval is part of the rerank-stage budget too.
                # Legacy search keeps its original unbounded SDK await.
                raw = await asyncio.wait_for(
                    conn.db.query(sql, params), timeout=query_timeout
                )
        except TimeoutError as exc:
            if deadline is not None:
                raise SearchTimeoutError("xfeat rerank deadline exceeded") from exc
            logger.warning(
                "Search query failed target=%s filters=%s image=%s: %s",
                target.name,
                payload.filters or {},
                image_ref,
                exc,
            )
            raise SearchModelError(f"search query failed: {exc}") from exc
        except Exception as exc:
            logger.warning(
                "Search query failed target=%s filters=%s image=%s: %s",
                target.name,
                payload.filters or {},
                image_ref,
                exc,
            )
            raise SearchModelError(f"search query failed: {exc}") from exc

        rows = unwrap_query_result(raw)
        rerank_metadata: dict[str, Any] | None = None
        degradation_warning: str | None = None
        if rerank:
            assert deadline is not None and candidate_k is not None
            # This is only pre-fusion row normalization/capping. min_score was
            # already applied by SurrealQL and is never applied to fused scores.
            candidates = filter_top_views(
                rows, top_k=candidate_k, min_score=payload.min_score
            )
            ranked, rerank_metadata, degradation_warning = await self._apply_rerank(
                candidates,
                encoded.image,
                candidate_k=candidate_k,
                deadline=deadline,
            )
            # Never call filter_top_views here: its early break assumes cosine
            # ordering and min_score has no meaning for fused scores.
            selected = ranked[: payload.top_k]
        else:
            selected = filter_top_views(
                rows, top_k=payload.top_k, min_score=payload.min_score
            )

        if target.parent_field:
            hits = aggregate_by_parent(
                selected,
                parent_field=target.parent_field,
                include_images=payload.include_images,
            )
            hits = await hydrate_parents(conn.db, target, hits)
        else:
            hits = []
            for row in selected:
                hit: dict[str, Any] = {
                    "id": str(row.get("id")),
                    "score": float(row["score"]),
                }
                if rerank:
                    for key in ("megaloc_score", "xfeat"):
                        if key in row:
                            hit[key] = row[key]
                if payload.include_images and "image_url" in row:
                    hit["image_url"] = _as_image_url(row["image_url"])
                hits.append(hit)

        top = (
            ", ".join(
                f"{hit.get('id')}={hit.get('score'):.4f}"
                if isinstance(hit.get("score"), (int, float))
                else str(hit.get("id"))
                for hit in hits[:5]
            )
            or "(none)"
        )
        logger.info(
            "Search done target=%s filters=%s min_score=%s views=%d hits=%d top=[%s]",
            target.name,
            payload.filters or {},
            payload.min_score,
            len(selected),
            len(hits),
            top,
        )

        body: dict[str, Any] = {
            "target": target.name,
            "top_k": payload.top_k,
            "min_score": payload.min_score,
            "count": len(hits),
            "results": hits,
        }
        warnings: list[str] = []
        if payload.min_score > 0.0:
            warnings.append(
                "min_score is soft-deprecated: optional noise floor only; "
                "prefer top_k + client-side score filtering"
            )
        if rerank:
            body["score_type"] = "megaloc+xfeat"
            body["rerank"] = rerank_metadata
            if degradation_warning:
                warnings.append(degradation_warning)
        if warnings:
            body["warnings"] = warnings
        return body
