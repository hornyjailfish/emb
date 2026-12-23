"""Fake-backed tests for MegaLoc search and optional XFeat orchestration."""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from surrealdb import File

from src.contracts import EncodedQuery, SearchRequest
from src.ids import record_key
from src.images import ImageBackendUnavailable, ImageFetchError
from src.search import SearchTarget, filter_top_views, parent_score
from src.search_service import (
    SearchModelError,
    SearchService,
    SearchTimeoutError,
    SearchUnavailableError,
    SearchValidationError,
)
from src.state import ServiceState
from src.worker import (
    ModelWorker,
    XFeatNotReadyError,
    XFeatRerankError,
    XFeatTimeoutError,
)
from src.xfeat import XFeatCandidateResult


def make_settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "xfeat_enabled": True,
        "xfeat_candidate_k": 4,
        "xfeat_min_inliers": 8,
        "xfeat_inlier_scale": 32,
        "xfeat_fusion_weight": 0.25,
        "xfeat_timeout": 0.5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_rows(count: int = 3, *, shared_parent: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "id": f"marker_views:{index}",
            "marker": "markers:shared" if shared_parent else f"markers:{index}",
            "score": 0.9 - index * 0.05,
            "image_url": f"image-{index}",
        }
        for index in range(count)
    ]


def make_request(**overrides: Any) -> SearchRequest:
    values: dict[str, Any] = {
        "target": "markers",
        "image_url": "https://query.example/image.jpg",
        "top_k": 2,
        "min_score": 0.0,
    }
    values.update(overrides)
    return SearchRequest(**values)


class FakeDB:
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        parents: dict[str, dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.rows = rows
        self.parents = parents or {}
        self.error = error
        self.queries: list[tuple[str, dict[str, Any]]] = []

    async def query(self, sql: str, params: dict[str, Any]) -> Any:
        self.queries.append((sql, params))
        if "FROM embeddings" in sql:
            if self.error:
                raise self.error
            return [list(self.rows)]
        if "FROM $ids" in sql:
            hydrated = []
            for rid in params["ids"]:
                key = record_key(rid)
                if key in self.parents:
                    hydrated.append({"id": rid, **self.parents[key]})
            return [hydrated]
        raise AssertionError(f"unexpected query: {sql}")


class FakeConnection:
    def __init__(self, db: FakeDB, *, ready: bool = True) -> None:
        self.db = db
        self.ready = asyncio.Event()
        if ready:
            self.ready.set()


class FakeVprService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[Any, Any]] = []

    async def encode(self, raw: Any, transform: Any = None) -> EncodedQuery:
        self.calls.append((raw, transform))
        if self.error:
            raise self.error
        return EncodedQuery(image=b"query-image-bytes", embedding=[0.1, 0.2])


class FakeImageLoader:
    def __init__(self, handler: Any = None) -> None:
        self.handler = handler
        self.calls: list[Any] = []

    async def load(self, raw: Any) -> bytes:
        self.calls.append(raw)
        result = self.handler(raw) if self.handler else b"candidate-image"
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, BaseException):
            raise result
        return result


class FakeWorker:
    def __init__(
        self,
        *,
        state: str = "ready",
        result_factory: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.state = ServiceState()
        self.state.set_xfeat_state(state)
        self.result_factory = result_factory
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def rerank_xfeat(
        self,
        query_image: bytes,
        candidates: list[Any],
        timeout: float,
        *,
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[XFeatCandidateResult]:
        self.calls.append(
            {
                "query_image": query_image,
                "candidates": candidates,
                "timeout": timeout,
                "deadline": deadline,
                "cancel_event": cancel_event,
            }
        )
        if self.error:
            raise self.error
        if self.result_factory:
            return self.result_factory(query_image, candidates, timeout)
        return [
            XFeatCandidateResult(id=candidate.id, status="too_few_matches")
            for candidate in candidates
        ]


@dataclass
class Harness:
    service: SearchService
    db: FakeDB
    connection: FakeConnection
    loader: FakeImageLoader
    vpr: FakeVprService
    worker: FakeWorker


def make_harness(
    *,
    rows: list[dict[str, Any]] | None = None,
    settings: Any = None,
    loader: FakeImageLoader | None = None,
    worker: FakeWorker | None = None,
    db_ready: bool = True,
    db_error: Exception | None = None,
    parents: dict[str, dict[str, Any]] | None = None,
) -> Harness:
    actual_rows = make_rows() if rows is None else rows
    db = FakeDB(actual_rows, error=db_error, parents=parents)
    connection = FakeConnection(db, ready=db_ready)
    loader = loader or FakeImageLoader()
    vpr = FakeVprService()
    worker = worker or FakeWorker()
    service = SearchService(
        settings or make_settings(), connection, loader, vpr, worker
    )
    return Harness(
        service=service,
        db=db,
        connection=connection,
        loader=loader,
        vpr=vpr,
        worker=worker,
    )


def response_views(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [view for hit in body["results"] for view in hit["views"]]


class LegacySearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_omitted_and_false_rerank_exact_legacy_response(self) -> None:
        for rerank_value in (None, False):
            with self.subTest(rerank=rerank_value):
                harness = make_harness(rows=make_rows(1))
                overrides: dict[str, Any] = {"top_k": 1}
                if rerank_value is not None:
                    overrides["rerank"] = rerank_value
                body = await harness.service.search(make_request(**overrides))
                self.assertEqual(
                    body,
                    {
                        "target": "markers",
                        "top_k": 1,
                        "min_score": 0.0,
                        "count": 1,
                        "results": [
                            {
                                "id": "markers:0",
                                "peak": 0.9,
                                "views": [{"id": "marker_views:0", "score": 0.9}],
                                "score": parent_score(0.9, 1),
                            }
                        ],
                    },
                )
                self.assertEqual(len(harness.vpr.calls), 1)
                self.assertEqual(harness.vpr.calls[0][1], None)
                self.assertEqual(harness.loader.calls, [])
                self.assertEqual(harness.worker.calls, [])
                candidate_sql = harness.db.queries[0][0]
                self.assertNotIn("image_url", candidate_sql)
                self.assertIn("LIMIT 1", candidate_sql)

    async def test_include_images_adds_references_without_loading_candidates(
        self,
    ) -> None:
        rows = make_rows(1)
        rows[0]["image_url"] = File("marker_images", "/candidate.jpg")
        harness = make_harness(rows=rows)
        body = await harness.service.search(make_request(top_k=1, include_images=True))
        self.assertEqual(
            body["results"][0]["views"][0]["image_url"],
            "marker_images:/candidate.jpg",
        )
        self.assertIn("data.image_url AS image_url", harness.db.queries[0][0])
        self.assertEqual(harness.loader.calls, [])
        self.assertEqual(harness.worker.calls, [])

    async def test_rerank_does_not_expose_images_unless_requested(self) -> None:
        harness = make_harness(rows=make_rows(1))
        body = await harness.service.search(make_request(top_k=1, rerank=True))
        self.assertNotIn("image_url", body["results"][0]["views"][0])

    async def test_legacy_validation_order_is_preserved(self) -> None:
        harness = make_harness()
        with self.assertRaises(SearchValidationError) as caught:
            await harness.service.search(
                make_request(top_k=0, image_url=None, rerank_candidate_k=10)
            )
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(caught.exception.detail, "top_k must be >= 1")
        self.assertEqual(harness.vpr.calls, [])
        self.assertEqual(harness.worker.calls, [])

    async def test_remaining_legacy_validation_precedence(self) -> None:
        cases = [
            ({"top_k": 101, "image_url": None}, "top_k must be <= 100"),
            (
                {"min_score": 1.1, "image_url": None},
                "min_score must be between -1 and 1",
            ),
            (
                {"min_score": -1.1, "image_url": None},
                "min_score must be between -1 and 1",
            ),
            (
                {"image_url": None, "target": "missing"},
                "image_url required for VPR search",
            ),
            ({"target": "missing", "filters": {"bad": 1}}, "unknown search target"),
            (
                {"filters": {"bad": 1}, "rerank_candidate_k": 10},
                "unsupported filters for target",
            ),
        ]
        for overrides, message in cases:
            with self.subTest(message=message):
                harness = make_harness()
                with self.assertRaises(SearchValidationError) as caught:
                    await harness.service.search(make_request(**overrides))
                self.assertIn(message, caught.exception.detail)
                self.assertEqual(harness.vpr.calls, [])
                self.assertEqual(harness.worker.calls, [])

    async def test_candidate_override_requires_rerank(self) -> None:
        harness = make_harness()
        with self.assertRaisesRegex(SearchValidationError, "requires rerank=true"):
            await harness.service.search(
                make_request(rerank=False, rerank_candidate_k=4)
            )
        self.assertEqual(harness.vpr.calls, [])
        self.assertEqual(harness.worker.calls, [])

    async def test_legacy_min_score_warning_and_sql_remain(self) -> None:
        harness = make_harness(rows=make_rows(1))
        body = await harness.service.search(make_request(top_k=1, min_score=0.2))
        self.assertEqual(len(body["warnings"]), 1)
        self.assertIn("soft-deprecated", body["warnings"][0])
        self.assertNotIn("score_type", body)
        self.assertNotIn("rerank", body)
        sql, params = harness.db.queries[0]
        self.assertIn(">= $min_score", sql)
        self.assertNotIn("image_url", sql)
        self.assertEqual(params["min_score"], 0.2)

    async def test_legacy_non_parent_hits_and_hydration(self) -> None:
        plain = SearchTarget(name="plain", source_table="embeddings")
        with patch.dict("src.search.TARGETS", {"plain": plain}):
            harness = make_harness(rows=[{"id": "embeddings:1", "score": 0.7}])
            body = await harness.service.search(make_request(target="plain", top_k=1))
        self.assertEqual(body["results"], [{"id": "embeddings:1", "score": 0.7}])
        self.assertEqual(len(harness.db.queries), 1)
        self.assertEqual(harness.worker.calls, [])

        harness = make_harness(
            rows=make_rows(1),
            parents={"markers:0": {"label": "legacy marker"}},
        )
        body = await harness.service.search(make_request(top_k=1))
        self.assertEqual(body["results"][0]["label"], "legacy marker")

    def test_target_listing_adds_rerank_support(self) -> None:
        targets = make_harness().service.targets()
        self.assertTrue(targets["markers"]["rerank_supported"])
        self.assertTrue(targets["markers_vpr"]["rerank_supported"])
        self.assertEqual(targets["markers"]["source_table"], "embeddings")
        self.assertEqual(targets["markers"]["filters"], ["level"])


class RerankSuccessTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_pool_is_independent_of_final_top_k(self) -> None:
        harness = make_harness(rows=make_rows(4, shared_parent=True))
        body = await harness.service.search(make_request(top_k=2, rerank=True))
        sql = harness.db.queries[0][0]
        self.assertIn("LIMIT 4", sql)
        self.assertIn("data.image_url AS image_url", sql)
        self.assertEqual(len(harness.worker.calls[0]["candidates"]), 4)
        self.assertEqual(body["count"], 1)
        self.assertEqual(len(body["results"][0]["views"]), 2)
        self.assertEqual(
            body["rerank"],
            {
                "backend": "xfeat",
                "status": "applied",
                "candidate_k": 4,
                "candidates": 4,
                "verified": 0,
                "degraded": 0,
            },
        )
        self.assertEqual(body["score_type"], "megaloc+xfeat")
        self.assertNotIn("warnings", body)

    async def test_explicit_pool_and_default_minimum_top_k(self) -> None:
        explicit = make_harness(rows=make_rows(3))
        await explicit.service.search(
            make_request(top_k=2, rerank=True, rerank_candidate_k=3)
        )
        self.assertIn("LIMIT 3", explicit.db.queries[0][0])

        default = make_harness(
            rows=make_rows(6), settings=make_settings(xfeat_candidate_k=2)
        )
        body = await default.service.search(make_request(top_k=6, rerank=True))
        self.assertEqual(body["rerank"]["candidate_k"], 6)
        self.assertIn("LIMIT 6", default.db.queries[0][0])

    async def test_fusion_reorders_then_slices_and_hydrates(self) -> None:
        def results(_query: bytes, candidates: list[Any], _timeout: float) -> list[Any]:
            return [
                XFeatCandidateResult(
                    id=candidate.id,
                    status="verified"
                    if candidate.id == "marker_views:2"
                    else "not_verified",
                    matches=20,
                    inliers=20,
                )
                for candidate in candidates
            ]

        harness = make_harness(
            rows=make_rows(3),
            worker=FakeWorker(result_factory=results),
            parents={"markers:2": {"label": "winning marker"}},
        )
        body = await harness.service.search(make_request(top_k=2, rerank=True))
        views = response_views(body)
        self.assertEqual(len(views), 2)
        self.assertEqual(views[0]["id"], "marker_views:2")
        self.assertEqual(views[0]["megaloc_score"], 0.8)
        self.assertAlmostEqual(views[0]["score"], 0.95625)
        self.assertEqual(views[0]["xfeat"]["inlier_ratio"], 1.0)
        self.assertEqual(body["results"][0]["label"], "winning marker")
        self.assertEqual(body["results"][0]["peak"], 0.95625)
        self.assertEqual(body["rerank"]["verified"], 1)
        # not_verified is normal zero evidence, even with a malformed count.
        other = next(view for view in views if view["id"] != "marker_views:2")
        self.assertEqual(other["xfeat"]["score"], 0.0)
        self.assertEqual(other["score"], other["megaloc_score"])

    async def test_min_score_stays_in_sql_and_no_post_fusion_filter(self) -> None:
        harness = make_harness(rows=make_rows(3))
        with patch(
            "src.search_service.filter_top_views", wraps=filter_top_views
        ) as filtering:
            body = await harness.service.search(
                make_request(top_k=2, min_score=0.75, rerank=True)
            )
        self.assertEqual(filtering.call_count, 1)
        self.assertEqual(filtering.call_args.kwargs["top_k"], 4)
        sql, params = harness.db.queries[0]
        self.assertIn(
            "vector::similarity::cosine(embedding, $query) >= $min_score", sql
        )
        self.assertLess(sql.index(">= $min_score"), sql.index("LIMIT 4"))
        self.assertEqual(params["min_score"], 0.75)
        self.assertEqual(len(response_views(body)), 2)
        self.assertEqual(len(body["warnings"]), 1)
        self.assertIn("soft-deprecated", body["warnings"][0])

    async def test_query_load_encode_once_and_native_file_passthrough(self) -> None:
        native = File("marker_images", "/candidate.jpg")
        rows = make_rows(1)
        rows[0]["image_url"] = native
        harness = make_harness(rows=rows)
        query_ref = "https://query.example/private.jpg?sig=secret"
        await harness.service.search(
            make_request(top_k=1, image_url=query_ref, rerank=True)
        )
        self.assertEqual(harness.vpr.calls, [(query_ref, None)])
        self.assertEqual(len(harness.loader.calls), 1)
        self.assertIs(harness.loader.calls[0], native)
        call = harness.worker.calls[0]
        self.assertEqual(call["query_image"], b"query-image-bytes")
        self.assertEqual(call["candidates"][0].image, b"candidate-image")
        self.assertGreater(call["timeout"], 0.0)
        self.assertLessEqual(call["timeout"], 0.5)
        self.assertIsInstance(call["deadline"], float)
        self.assertIsInstance(call["cancel_event"], threading.Event)
        self.assertFalse(call["cancel_event"].is_set())

    async def test_candidate_load_concurrency_is_four(self) -> None:
        class BoundedLoader(FakeImageLoader):
            def __init__(self) -> None:
                super().__init__()
                self.active = 0
                self.peak = 0
                self.four_started = asyncio.Event()
                self.release = asyncio.Event()

            async def load(self, raw: Any) -> bytes:
                self.calls.append(raw)
                self.active += 1
                self.peak = max(self.peak, self.active)
                if self.active == 4:
                    self.four_started.set()
                try:
                    await self.release.wait()
                    return b"candidate-image"
                finally:
                    self.active -= 1

        loader = BoundedLoader()
        harness = make_harness(rows=make_rows(8), loader=loader)
        task = asyncio.create_task(
            harness.service.search(
                make_request(top_k=8, rerank=True, rerank_candidate_k=8)
            )
        )
        await asyncio.wait_for(loader.four_started.wait(), timeout=0.2)
        self.assertEqual(loader.active, 4)
        self.assertEqual(loader.peak, 4)
        loader.release.set()
        body = await asyncio.wait_for(task, timeout=0.5)
        self.assertEqual(body["rerank"]["candidates"], 8)
        self.assertEqual(loader.peak, 4)


class RerankValidationAndReadinessTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_explicit_candidate_counts(self) -> None:
        for value in (0, 1, 101):
            with self.subTest(value=value):
                harness = make_harness()
                with self.assertRaises(SearchValidationError) as caught:
                    await harness.service.search(
                        make_request(top_k=2, rerank=True, rerank_candidate_k=value)
                    )
                self.assertEqual(caught.exception.status_code, 400)
                self.assertEqual(harness.vpr.calls, [])
                self.assertEqual(harness.worker.calls, [])

    async def test_unsupported_target_is_400(self) -> None:
        harness = make_harness()
        target = SearchTarget(name="plain", source_table="embeddings")
        with patch.dict("src.search.TARGETS", {"plain": target}):
            with self.assertRaisesRegex(SearchValidationError, "does not support"):
                await harness.service.search(make_request(target="plain", rerank=True))
        self.assertEqual(harness.vpr.calls, [])
        self.assertEqual(harness.worker.calls, [])

    async def test_disabled_loading_and_failed_reranker_are_503(self) -> None:
        cases = [
            (make_settings(xfeat_enabled=False), FakeWorker(state="ready")),
            (make_settings(), FakeWorker(state="loading")),
            (make_settings(), FakeWorker(state="error")),
            (make_settings(), FakeWorker(state="disabled")),
        ]
        for settings, worker in cases:
            with self.subTest(
                enabled=settings.xfeat_enabled, state=worker.state.xfeat_state
            ):
                harness = make_harness(settings=settings, worker=worker)
                with self.assertRaises(SearchUnavailableError) as caught:
                    await harness.service.search(make_request(rerank=True))
                self.assertEqual(caught.exception.status_code, 503)
                self.assertEqual(harness.vpr.calls, [])
                self.assertEqual(worker.calls, [])

    async def test_readiness_race_from_worker_is_503(self) -> None:
        harness = make_harness(
            rows=make_rows(1), worker=FakeWorker(error=XFeatNotReadyError("not loaded"))
        )
        with self.assertRaises(SearchUnavailableError) as caught:
            await harness.service.search(make_request(top_k=1, rerank=True))
        self.assertEqual(caught.exception.status_code, 503)

    async def test_database_readiness_and_query_errors_keep_legacy_mapping(
        self,
    ) -> None:
        unavailable = make_harness(db_ready=False)
        with self.assertRaises(SearchUnavailableError) as caught:
            await unavailable.service.search(make_request())
        self.assertEqual(caught.exception.status_code, 503)

        failed = make_harness(db_error=RuntimeError("query exploded"))
        with self.assertRaises(SearchModelError) as caught:
            await failed.service.search(make_request())
        self.assertEqual(caught.exception.status_code, 502)
        self.assertEqual(caught.exception.detail, "search query failed: query exploded")


class RerankFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_isolated_remote_failures_degrade_and_retain_scores(self) -> None:
        def load(raw: Any) -> Any:
            if raw == "image-1":
                return ImageFetchError("remote 404", status_code=404)
            if raw == "image-2":
                return ImageFetchError("network failed", upstream=True)
            return b"good-image"

        def results(_query: bytes, candidates: list[Any], _timeout: float) -> list[Any]:
            return [
                XFeatCandidateResult(
                    id=candidate.id,
                    status="verified" if candidate.image else "no_image",
                    matches=20,
                    inliers=16 if candidate.image else 0,
                )
                for candidate in candidates
            ]

        harness = make_harness(
            loader=FakeImageLoader(load), worker=FakeWorker(result_factory=results)
        )
        body = await harness.service.search(make_request(top_k=3, rerank=True))
        self.assertEqual(body["rerank"]["status"], "degraded")
        self.assertEqual(body["rerank"]["degraded"], 2)
        self.assertEqual(body["rerank"]["verified"], 1)
        self.assertEqual(len(body["warnings"]), 1)
        self.assertIn("degraded for 2", body["warnings"][0])
        views = response_views(body)
        self.assertEqual(len(views), 3)
        for view in views:
            if view["xfeat"]["status"] == "no_image":
                self.assertEqual(view["xfeat"]["score"], 0.0)
                self.assertEqual(view["score"], view["megaloc_score"])

    async def test_existing_and_degradation_warnings_combine(self) -> None:
        harness = make_harness(rows=make_rows(1))
        harness.db.rows[0]["image_url"] = None
        body = await harness.service.search(
            make_request(top_k=1, min_score=0.1, rerank=True)
        )
        self.assertEqual(len(body["warnings"]), 2)
        self.assertIn("soft-deprecated", body["warnings"][0])
        self.assertIn("all candidate images unavailable", body["warnings"][1])

    async def test_all_missing_images_return_degraded_megaloc_order(self) -> None:
        rows = make_rows(3)
        for row in rows:
            row["image_url"] = None
        harness = make_harness(rows=rows)
        body = await harness.service.search(make_request(top_k=3, rerank=True))
        self.assertEqual(body["rerank"]["status"], "degraded")
        self.assertEqual(body["rerank"]["degraded"], 3)
        self.assertEqual(harness.loader.calls, [])
        self.assertEqual(len(harness.worker.calls), 1)
        self.assertTrue(
            all(call.image is None for call in harness.worker.calls[0]["candidates"])
        )
        views = response_views(body)
        self.assertEqual(
            [view["id"] for view in views],
            ["marker_views:0", "marker_views:1", "marker_views:2"],
        )
        for view in views:
            self.assertEqual(view["xfeat"]["status"], "no_image")
            self.assertEqual(view["score"], view["megaloc_score"])
        self.assertIn("all candidate images unavailable", body["warnings"][0])

    async def test_decode_match_and_nonverified_status_policy(self) -> None:
        statuses = [
            "decode_error",
            "error",
            "too_few_matches",
            "not_verified",
            "verified",
        ]

        def results(_query: bytes, candidates: list[Any], _timeout: float) -> list[Any]:
            return [
                XFeatCandidateResult(
                    id=candidate.id,
                    status=statuses[index],
                    matches=20,
                    inliers=20,
                )
                for index, candidate in enumerate(candidates)
            ]

        harness = make_harness(
            rows=make_rows(5), worker=FakeWorker(result_factory=results)
        )
        body = await harness.service.search(make_request(top_k=5, rerank=True))
        self.assertEqual(body["rerank"]["degraded"], 2)
        self.assertEqual(body["rerank"]["verified"], 1)
        self.assertEqual(body["rerank"]["status"], "degraded")
        by_status = {view["xfeat"]["status"]: view for view in response_views(body)}
        for status in ("decode_error", "error", "too_few_matches", "not_verified"):
            self.assertEqual(by_status[status]["xfeat"]["score"], 0.0)
        self.assertGreater(by_status["verified"]["xfeat"]["score"], 0.0)

    async def test_mixed_missing_and_backend_unavailable_is_503(self) -> None:
        rows = make_rows(3)
        rows[0]["image_url"] = None

        def load(raw: Any) -> Any:
            if raw == "image-1":
                return ImageBackendUnavailable("bucket transport unavailable")
            return b"good-image"

        harness = make_harness(rows=rows, loader=FakeImageLoader(load))
        with self.assertRaises(SearchUnavailableError) as caught:
            await harness.service.search(make_request(top_k=3, rerank=True))
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(harness.worker.calls, [])

    async def test_backend_unavailable_wins_over_stalled_candidate(self) -> None:
        def load(raw: Any) -> Any:
            if raw == "image-0":
                return ImageBackendUnavailable("bucket auth unavailable")

            async def stalled() -> bytes:
                await asyncio.sleep(10)
                return b"late"

            return stalled()

        harness = make_harness(
            rows=make_rows(2),
            loader=FakeImageLoader(load),
            settings=make_settings(xfeat_timeout=0.01),
        )
        with self.assertRaises(SearchUnavailableError) as caught:
            await harness.service.search(make_request(top_k=2, rerank=True))
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(harness.worker.calls, [])

    async def test_whole_batch_failures_are_502(self) -> None:
        for error in (
            XFeatRerankError("bad homography batch"),
            RuntimeError("worker died"),
        ):
            with self.subTest(error=type(error).__name__):
                harness = make_harness(
                    rows=make_rows(1), worker=FakeWorker(error=error)
                )
                with self.assertRaises(SearchModelError) as caught:
                    await harness.service.search(make_request(top_k=1, rerank=True))
                self.assertEqual(caught.exception.status_code, 502)

    async def test_worker_timeout_error_is_504(self) -> None:
        harness = make_harness(
            rows=make_rows(1), worker=FakeWorker(error=XFeatTimeoutError("deadline"))
        )
        with self.assertRaises(SearchTimeoutError) as caught:
            await harness.service.search(make_request(top_k=1, rerank=True))
        self.assertEqual(caught.exception.status_code, 504)

    async def test_candidate_query_deadline_is_504_and_cancels_db_wait(self) -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()

        class StalledCandidateDB(FakeDB):
            async def query(self, sql: str, params: dict[str, Any]) -> Any:
                if "FROM embeddings" in sql:
                    started.set()
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        cancelled.set()
                        raise
                return await super().query(sql, params)

        harness = make_harness(
            rows=make_rows(1), settings=make_settings(xfeat_timeout=0.01)
        )
        harness.connection.db = StalledCandidateDB(make_rows(1))
        with self.assertRaises(SearchTimeoutError) as caught:
            await asyncio.wait_for(
                harness.service.search(make_request(top_k=1, rerank=True)),
                timeout=0.5,
            )
        self.assertEqual(caught.exception.status_code, 504)
        self.assertTrue(started.is_set())
        self.assertTrue(cancelled.is_set())
        self.assertEqual(harness.loader.calls, [])
        self.assertEqual(harness.worker.calls, [])

    async def test_candidate_loading_deadline_is_504(self) -> None:
        async def stalled(_raw: Any) -> bytes:
            await asyncio.sleep(10)
            return b"late"

        harness = make_harness(
            rows=make_rows(1),
            loader=FakeImageLoader(stalled),
            settings=make_settings(xfeat_timeout=0.01),
        )
        with self.assertRaises(SearchTimeoutError) as caught:
            await harness.service.search(make_request(top_k=1, rerank=True))
        self.assertEqual(caught.exception.status_code, 504)
        self.assertEqual(harness.worker.calls, [])

    async def test_late_worker_result_is_discarded_as_504(self) -> None:
        def slow_results(
            _query: bytes, candidates: list[Any], _timeout: float
        ) -> list[Any]:
            time.sleep(0.05)
            return [
                XFeatCandidateResult(
                    id=candidate.id, status="verified", matches=20, inliers=20
                )
                for candidate in candidates
            ]

        harness = make_harness(
            rows=make_rows(1),
            worker=FakeWorker(result_factory=slow_results),
            settings=make_settings(xfeat_timeout=0.005),
        )
        with self.assertRaises(SearchTimeoutError) as caught:
            await harness.service.search(make_request(top_k=1, rerank=True))
        self.assertEqual(caught.exception.status_code, 504)

    async def test_delayed_real_worker_start_uses_original_deadline_and_cancellation(
        self,
    ) -> None:
        settings = make_settings(
            xfeat_timeout=0.05, device="cpu", worker_shutdown_timeout=1.0
        )
        with patch("src.worker.get_settings", return_value=settings):
            state = ServiceState()
            real_worker = ModelWorker(state)
        adapter = Mock()
        real_worker._load_megaloc = lambda: object()
        real_worker._load_xfeat = lambda: adapter
        real_worker.start()
        release_start = threading.Event()
        thread_finished = threading.Event()
        worker_errors: list[BaseException] = []
        real_to_thread = asyncio.to_thread
        try:

            async def wait_until_ready() -> None:
                while not state.xfeat_ready():
                    await asyncio.sleep(0.001)

            await asyncio.wait_for(wait_until_ready(), timeout=1.0)
            harness = make_harness(rows=make_rows(1), settings=settings)
            harness.service.worker = real_worker
            loop = asyncio.get_running_loop()

            def delayed_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
                future = loop.create_future()

                def run() -> None:
                    release_start.wait()
                    try:
                        func(*args, **kwargs)
                    except BaseException as exc:
                        worker_errors.append(exc)
                    finally:
                        thread_finished.set()

                threading.Thread(
                    target=run, name="delayed-test-executor", daemon=True
                ).start()
                return future

            with (
                patch.object(
                    real_worker, "rerank_xfeat", wraps=real_worker.rerank_xfeat
                ) as boundary,
                patch.object(
                    harness.service,
                    "_apply_rerank",
                    wraps=harness.service._apply_rerank,
                ) as apply_rerank,
                patch("src.search_service.asyncio.to_thread", new=delayed_to_thread),
            ):
                with self.assertRaises(SearchTimeoutError) as caught:
                    await harness.service.search(make_request(top_k=1, rerank=True))
                self.assertEqual(caught.exception.status_code, 504)
                boundary.assert_not_called()

                original_deadline = apply_rerank.call_args.kwargs["deadline"]
                release_start.set()
                self.assertTrue(await real_to_thread(thread_finished.wait, 1.0))

            self.assertEqual(boundary.call_count, 1)
            kwargs = boundary.call_args.kwargs
            self.assertEqual(kwargs["deadline"], original_deadline)
            self.assertIsInstance(kwargs["cancel_event"], threading.Event)
            self.assertTrue(kwargs["cancel_event"].is_set())
            self.assertEqual(len(worker_errors), 1)
            self.assertIsInstance(worker_errors[0], XFeatTimeoutError)
            adapter.rerank_batch.assert_not_called()
        finally:
            release_start.set()
            real_worker.stop()


if __name__ == "__main__":
    unittest.main()
