"""HTTP contract, proxy, SSE, and health tests using isolated runtimes."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from src.app import Runtime, create_app
from src.contracts import EncodedQuery
from src.events import EventBus
from src.images import (
    ImageBackendUnavailable,
    ImageFetchError,
    ImageLoader,
    ImageNotFound,
    InvalidImageReference,
)
from src.search import parent_score
from src.search_service import SearchService, SearchTimeoutError
from src.state import ServiceState
from src.vpr_service import VprBadRequestError, VprService, VprUnprocessableEntityError
from src.worker import ModelNotReadyError, QueryError, XFeatTimeoutError
from src.xfeat import XFeatCandidateResult


def make_settings(**overrides):
    values = dict(
        device="cpu",
        surrealdb_namespace="main",
        surrealdb_name="vision",
        queue_capacity=100,
        queue_poll_interval=2.0,
        megaloc_repo="gmberton/MegaLoc",
        vpr_image_size=322,
        vpr_transform="squash",
        xfeat_enabled=False,
        query_timeout=0.0,
        hf_home="D:/models/",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def make_runtime(**overrides):
    settings = overrides.pop("settings", make_settings())
    state = overrides.pop("state", ServiceState())
    connection = overrides.pop("connection", SimpleNamespace())
    if not hasattr(connection, "read_file"):
        connection.read_file = mock.AsyncMock(return_value=b"image")
    image_loader = overrides.pop("image_loader", ImageLoader(connection))
    event_bus = overrides.pop("event_bus", EventBus())
    vpr = overrides.pop(
        "vpr",
        SimpleNamespace(
            generate=mock.AsyncMock(
                return_value={"accepted": [], "count": 0, "backend": "megaloc"}
            ),
            encode=mock.AsyncMock(),
            queue_info=mock.Mock(return_value={"queue_capacity": 100, "queue_size": 0}),
        ),
    )
    search = overrides.pop(
        "search",
        SimpleNamespace(search=mock.AsyncMock(), targets=mock.Mock(return_value={})),
    )
    values = dict(
        settings=settings,
        state=state,
        worker=SimpleNamespace(),
        connection=connection,
        image_loader=image_loader,
        event_bus=event_bus,
        store=SimpleNamespace(),
        vpr=vpr,
        search=search,
    )
    values.update(overrides)
    return Runtime(**values)


def make_client(runtime: Runtime, *, raise_server_exceptions=False):
    return TestClient(
        create_app(runtime), raise_server_exceptions=raise_server_exceptions
    )


def make_search_runtime(*, rows=None, db_ready=True, db_error=None, worker_error=None):
    settings = make_settings(
        xfeat_enabled=True,
        xfeat_candidate_k=40,
        xfeat_timeout=1.0,
        xfeat_min_inliers=8,
        xfeat_inlier_scale=32.0,
        xfeat_fusion_weight=0.25,
    )
    state = ServiceState()
    state.set_xfeat_state("ready")
    ready = asyncio.Event()
    if db_ready:
        ready.set()

    async def query(sql, _params):
        if "FROM embeddings" in sql:
            if db_error is not None:
                raise db_error
            return [list(rows or [])]
        if "FROM $ids" in sql:
            return [[]]
        raise AssertionError(f"unexpected query: {sql}")

    db = SimpleNamespace(query=mock.AsyncMock(side_effect=query))
    connection = SimpleNamespace(
        ready=ready, db=db, read_file=mock.AsyncMock(return_value=b"image")
    )
    image_loader = SimpleNamespace(
        load=mock.AsyncMock(return_value=b"candidate-image"),
        describe=ImageLoader.describe,
    )
    vpr = SimpleNamespace(
        encode=mock.AsyncMock(
            return_value=EncodedQuery(image=b"query-image", embedding=[0.1, 0.2])
        )
    )

    def rerank(_query_image, candidates, **_kwargs):
        if worker_error is not None:
            raise worker_error
        return [
            XFeatCandidateResult(
                id=candidate.id,
                status="no_image" if candidate.image is None else "too_few_matches",
            )
            for candidate in candidates
        ]

    worker = SimpleNamespace(state=state, rerank_xfeat=mock.Mock(side_effect=rerank))
    search = SearchService(settings, connection, image_loader, vpr, worker)
    return make_runtime(
        settings=settings,
        state=state,
        connection=connection,
        image_loader=image_loader,
        vpr=vpr,
        worker=worker,
        search=search,
    )


def next_sse(lines):
    for line in lines:
        if line:
            return line
    raise AssertionError("SSE stream ended before the next event")


class RouteParityTests(unittest.TestCase):
    def test_route_names_order_methods_and_statuses(self):
        app = create_app(make_runtime())
        routes = [route for route in app.routes if isinstance(route, APIRoute)]
        self.assertEqual(
            [route.name for route in routes],
            [
                "generate",
                "vpr_generate",
                "encode",
                "vpr_encode",
                "search",
                "search_targets",
                "health",
                "tasks",
                "task_status",
                "get_file",
                "queue_stream",
                "dashboard",
                "dashboard_css",
                "dashboard_js",
            ],
        )
        self.assertEqual(
            [(route.path, sorted(route.methods)) for route in routes],
            [
                ("/generate", ["POST"]),
                ("/vpr/generate", ["POST"]),
                ("/encode", ["POST"]),
                ("/vpr/encode", ["POST"]),
                ("/search", ["POST"]),
                ("/search/targets", ["GET"]),
                ("/health", ["GET"]),
                ("/tasks", ["GET"]),
                ("/tasks/{record_id}", ["GET"]),
                ("/files/{bucket}/{path:path}", ["GET"]),
                ("/queue/stream", ["GET"]),
                ("/", ["GET"]),
                ("/dashboard/style.css", ["GET"]),
                ("/dashboard/app.js", ["GET"]),
            ],
        )
        schema = app.openapi()
        self.assertEqual(
            list(schema["paths"]),
            [route.path.replace("{path:path}", "{path}") for route in routes],
        )
        self.assertIn("202", schema["paths"]["/generate"]["post"]["responses"])
        self.assertIn("202", schema["paths"]["/vpr/generate"]["post"]["responses"])
        self.assertIn("200", schema["paths"]["/encode"]["post"]["responses"])
        generate_body = schema["paths"]["/generate"]["post"]["requestBody"]
        self.assertEqual(
            generate_body["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/GenerateRequest",
        )
        search_props = schema["components"]["schemas"]["SearchRequest"]["properties"]
        self.assertEqual(search_props["top_k"]["default"], 10)
        self.assertEqual(search_props["min_score"]["default"], 0.0)
        self.assertTrue(search_props["min_score"]["deprecated"])
        self.assertFalse(search_props["rerank"]["default"])

    def test_main_is_only_a_compatibility_export(self):
        import src.app as app_module
        import src.main as main_module

        self.assertIs(main_module.app, app_module.app)


class DashboardTests(unittest.TestCase):
    def test_dashboard_serves_html_css_and_js_console(self):
        client = make_client(make_runtime())
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/html"))
        self.assertEqual(response.headers["cache-control"], "no-cache")
        self.assertIn('id="search-form"', response.text)
        self.assertIn('id="tasks"', response.text)
        self.assertIn('id="min-score"', response.text)
        self.assertIn('id="rerank"', response.text)
        self.assertIn('id="xfeat-summary"', response.text)
        self.assertIn('id="score-distribution"', response.text)
        self.assertIn('id="task-summary"', response.text)
        self.assertIn('href="/dashboard/style.css"', response.text)
        self.assertIn('src="/dashboard/app.js"', response.text)
        self.assertIn('<tbody id="results">', response.text)
        self.assertNotIn("<table></table>", response.text)

        css = client.get("/dashboard/style.css")
        self.assertEqual(css.status_code, 200)
        self.assertTrue(css.headers["content-type"].startswith("text/css"))
        self.assertIn(".result-image", css.text)

        js = client.get("/dashboard/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertTrue(js.headers["content-type"].startswith("application/javascript"))
        self.assertIn('new EventSource("/queue/stream")', js.text)
        self.assertIn('api("/search"', js.text)
        self.assertIn('api("/tasks")', js.text)
        self.assertIn("include_images: true", js.text)
        self.assertIn("payload.rerank = true", js.text)
        self.assertIn("performance.now()", js.text)


class EncodeAndSearchTests(unittest.TestCase):
    def test_encode_envelope_and_alias(self):
        runtime = make_runtime()
        runtime.vpr.encode.return_value = EncodedQuery(
            image=b"image", embedding=[0.1, 0.2, 0.3]
        )
        client = make_client(runtime)
        response = client.post("/encode", json={"image_url": "bucket:/image"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "embedding": [0.1, 0.2, 0.3],
                "dim": 3,
                "backend": "megaloc",
                "transform": "squash",
                "image_size": 322,
            },
        )
        runtime.vpr.encode.assert_awaited_once_with("bucket:/image", None)

        runtime.vpr.encode.reset_mock()
        response = client.post(
            "/vpr/encode",
            json={"image_url": " bucket:/image ", "transform": " LETTERBOX "},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["transform"], "letterbox")
        runtime.vpr.encode.assert_awaited_once_with(" bucket:/image ", "letterbox")

    def test_encode_error_mapping(self):
        cases = [
            (VprBadRequestError("bad request"), 400, "bad request"),
            (VprUnprocessableEntityError("bad transform"), 422, "bad transform"),
            (
                InvalidImageReference("invalid image reference"),
                400,
                "invalid image reference",
            ),
            (ImageNotFound("image not found"), 404, "image not found"),
            (ImageBackendUnavailable("bucket unavailable"), 503, "bucket unavailable"),
            (
                ImageFetchError("remote rejected", status_code=404),
                400,
                "remote rejected",
            ),
            (ImageFetchError("network down", upstream=True), 502, "network down"),
            (ModelNotReadyError("model loading"), 503, "model loading"),
            (TimeoutError("query timed out"), 503, "query timed out"),
            (QueryError("inference failed"), 502, "inference failed"),
        ]
        for error, status, detail in cases:
            with self.subTest(error=type(error).__name__, status=status):
                runtime = make_runtime()
                runtime.vpr.encode.side_effect = error
                response = make_client(runtime).post(
                    "/encode", json={"image_url": "bucket:/image"}
                )
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json(), {"detail": detail})

    def test_missing_image_is_400_on_both_encode_paths(self):
        client = make_client(make_runtime())
        for path, payload in (
            ("/encode", {}),
            ("/encode", {"image_url": ""}),
            ("/encode", {"image_url": " \t"}),
            ("/vpr/encode", {"image_url": ""}),
            ("/vpr/encode", {"image_url": " "}),
        ):
            with self.subTest(path=path, payload=payload):
                response = client.post(path, json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["detail"], "image_url is required")

    def test_encode_bucket_keys_reach_read_file_unchanged(self):
        runtime = make_runtime()
        worker = SimpleNamespace(encode_vpr=mock.Mock(return_value=[0.25]))
        runtime.vpr = VprService(
            runtime.settings,
            runtime.state,
            worker,
            runtime.connection,
            runtime.image_loader,
            runtime.store,
            runtime.event_bus,
        )
        client = make_client(runtime)
        cases = (
            ("/encode", "marker_images:/trailing ", "marker_images", "/trailing "),
            (
                "/vpr/encode",
                "marker_images://nested/query",
                "marker_images",
                "//nested/query",
            ),
        )
        for path, image_url, bucket, key in cases:
            with self.subTest(image_url=image_url):
                response = client.post(path, json={"image_url": image_url})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["embedding"], [0.25])
        self.assertEqual(
            runtime.connection.read_file.await_args_list,
            [mock.call(bucket, key) for _, _, bucket, key in cases],
        )

    def test_rerank_candidate_k_rejects_non_json_integers(self):
        runtime = make_runtime()
        client = make_client(runtime)
        for value in (True, "4", 4.0, 4.5):
            with self.subTest(value=value):
                response = client.post(
                    "/search",
                    json={
                        "image_url": "bucket:/query",
                        "rerank": True,
                        "rerank_candidate_k": value,
                    },
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.json(),
                    {"detail": "rerank_candidate_k must be an integer"},
                )
        runtime.search.search.assert_not_awaited()

    def test_other_validation_is_422_and_top_k_keeps_legacy_coercion(self):
        runtime = make_runtime()
        client = make_client(runtime)
        response = client.post(
            "/search", json={"image_url": "bucket:/query", "top_k": "not-an-int"}
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"][0]["loc"], ["body", "top_k"])

        runtime.search.search.return_value = {}
        for value in ("4", 4.0):
            with self.subTest(value=value):
                response = client.post(
                    "/search", json={"image_url": "bucket:/query", "top_k": value}
                )
                self.assertEqual(response.status_code, 200)
                request = runtime.search.search.await_args.args[0]
                self.assertEqual(request.top_k, 4)
                self.assertIs(type(request.top_k), int)

    def test_search_response_and_error_mapping(self):
        result = {
            "target": "markers",
            "top_k": 10,
            "min_score": 0.0,
            "count": 1,
            "results": [{"id": "markers:a", "score": 0.8}],
            "score_type": "megaloc+xfeat",
            "rerank": {
                "backend": "xfeat",
                "status": "applied",
                "candidate_k": 40,
                "candidates": 1,
                "verified": 1,
                "degraded": 0,
            },
        }
        runtime = make_runtime()
        runtime.search.search.return_value = result
        response = make_client(runtime).post(
            "/search", json={"image_url": "bucket:/query", "rerank": True}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), result)
        request = runtime.search.search.await_args.args[0]
        self.assertTrue(request.rerank)

        runtime.search.search.side_effect = SearchTimeoutError("rerank timed out")
        response = make_client(runtime).post(
            "/search", json={"image_url": "bucket:/query", "rerank": True}
        )
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json(), {"detail": "rerank timed out"})

    def test_targets_come_from_search_service_with_rerank_support(self):
        targets = {
            "markers": {
                "source_table": "embeddings",
                "embedding_field": "embedding",
                "query_backend": "megaloc",
                "parent_table": "markers",
                "parent_field": "data.marker",
                "filters": ["level"],
                "parent_fields": ["level", "zone", "geometry", "label"],
                "rerank_supported": True,
            }
        }
        runtime = make_runtime()
        runtime.search.targets.return_value = targets
        response = make_client(runtime).get("/search/targets")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), targets)
        runtime.search.targets.assert_called_once_with()


class SearchServiceEndpointIntegrationTests(unittest.TestCase):
    def test_exact_legacy_response_body(self):
        runtime = make_search_runtime(
            rows=[
                {
                    "id": "marker_views:0",
                    "marker": "markers:0",
                    "score": 0.9,
                    "image_url": "bucket:/candidate",
                }
            ]
        )
        response = make_client(runtime).post(
            "/search", json={"image_url": "bucket:/query", "top_k": 1}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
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
        runtime.vpr.encode.assert_awaited_once_with("bucket:/query", transform=None)

    def test_real_service_maps_400_503_and_502(self):
        invalid = make_search_runtime()
        response = make_client(invalid).post(
            "/search", json={"image_url": "bucket:/query", "top_k": 0}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "top_k must be >= 1"})
        invalid.vpr.encode.assert_not_awaited()

        unavailable = make_search_runtime(db_ready=False)
        response = make_client(unavailable).post(
            "/search", json={"image_url": "bucket:/query"}
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "database unavailable"})

        failed = make_search_runtime(db_error=RuntimeError("query exploded"))
        response = make_client(failed).post(
            "/search", json={"image_url": "bucket:/query"}
        )
        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json(), {"detail": "search query failed: query exploded"}
        )

    def test_real_service_maps_rerank_timeout_to_504(self):
        runtime = make_search_runtime(
            rows=[
                {
                    "id": "marker_views:0",
                    "marker": "markers:0",
                    "score": 0.9,
                    "image_url": "bucket:/candidate",
                }
            ],
            worker_error=XFeatTimeoutError("deadline"),
        )
        response = make_client(runtime).post(
            "/search", json={"image_url": "bucket:/query", "rerank": True}
        )
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json(), {"detail": "xfeat rerank deadline exceeded"})

    def test_real_service_returns_degraded_rerank_response(self):
        runtime = make_search_runtime(
            rows=[
                {
                    "id": "marker_views:0",
                    "marker": "markers:0",
                    "score": 0.9,
                    "image_url": None,
                }
            ]
        )
        response = make_client(runtime).post(
            "/search", json={"image_url": "bucket:/query", "rerank": True}
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            body["rerank"],
            {
                "backend": "xfeat",
                "status": "degraded",
                "candidate_k": 40,
                "candidates": 1,
                "verified": 0,
                "degraded": 1,
            },
        )
        self.assertEqual(
            body["warnings"],
            [
                "all candidate images unavailable; MegaLoc ordering retained with "
                "zero XFeat local evidence"
            ],
        )
        self.assertEqual(body["results"][0]["peak"], 0.9)

    def test_valid_candidate_k_boundaries_execute_in_real_service(self):
        for candidate_k in (1, 100):
            with self.subTest(candidate_k=candidate_k):
                runtime = make_search_runtime()
                response = make_client(runtime).post(
                    "/search",
                    json={
                        "image_url": "bucket:/query",
                        "top_k": "1",
                        "rerank": True,
                        "rerank_candidate_k": candidate_k,
                    },
                )
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["top_k"], 1)
                self.assertEqual(body["rerank"]["candidate_k"], candidate_k)
                candidate_sql = runtime.connection.db.query.await_args_list[0].args[0]
                self.assertIn(f"LIMIT {candidate_k}", candidate_sql)
                runtime.vpr.encode.assert_awaited_once_with(
                    "bucket:/query", transform=None
                )


class TaskAndHealthTests(unittest.TestCase):
    def test_task_list_redacts_but_detail_keeps_embedding(self):
        state = ServiceState()
        state.set_task("marker_views:a", "done", embedding=[0.25, -0.5], kind="vpr")
        client = make_client(make_runtime(state=state))
        response = client.get("/tasks")
        self.assertEqual(response.status_code, 200)
        row = response.json()["marker_views:a"]
        self.assertNotIn("embedding", row)
        self.assertTrue(row["has_embedding"])
        self.assertEqual(row["dim"], 2)

        response = client.get("/tasks/marker_views:a")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["embedding"], [0.25, -0.5])
        self.assertEqual(response.json()["record_id"], "marker_views:a")
        self.assertEqual(client.get("/tasks/missing").status_code, 404)

    def test_health_preserves_fields_and_reports_reranker(self):
        state = ServiceState()
        state.set_model_state("ready")
        state.set_db_status(True)
        state.set_xfeat_state("error", "load failed")
        state.set_task("marker_views:a", "queued")
        state.bump(True)
        state.bump(False)
        settings = make_settings(xfeat_enabled=True)
        runtime = make_runtime(settings=settings, state=state)
        runtime.vpr.queue_info.return_value = {"queue_capacity": 7, "queue_size": 1}
        response = make_client(runtime).get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        expected_fields = {
            "worker_status",
            "model_error",
            "backend",
            "device",
            "uptime_seconds",
            "db_connected",
            "db_error",
            "db_namespace",
            "db_database",
            "metrics",
            "pending",
            "queue_capacity",
            "queue_size",
            "queue_poll_interval",
            "megaloc_repo",
            "vpr_image_size",
            "vpr_transform",
            "reranker",
        }
        self.assertEqual(set(body), expected_fields)
        self.assertEqual(body["worker_status"], "ready")
        self.assertTrue(body["db_connected"])
        self.assertEqual(body["metrics"], {"total_processed": 1, "total_errors": 1})
        self.assertEqual(body["pending"], 1)
        self.assertEqual(body["queue_capacity"], 7)
        self.assertEqual(body["queue_size"], 1)
        self.assertEqual(
            body["reranker"],
            {
                "backend": "xfeat",
                "enabled": True,
                "state": "error",
                "error": "load failed",
                "device": "cpu",
            },
        )


class FileProxyTests(unittest.TestCase):
    def test_success_preserves_proxy_key_and_mime(self):
        runtime = make_runtime()
        runtime.connection.read_file.return_value = b"png bytes"
        response = make_client(runtime).get("/files/bucket/nested/image.png")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"png bytes")
        self.assertEqual(response.headers["content-type"], "image/png")
        runtime.connection.read_file.assert_awaited_once_with(
            "bucket", "/nested/image.png"
        )

        runtime.connection.read_file.reset_mock()
        response = make_client(runtime).get("/files/bucket/blob.unknown-extension")
        self.assertEqual(response.headers["content-type"], "application/octet-stream")

    def test_missing_empty_backend_and_malformed_reads(self):
        for result in (None, b""):
            with self.subTest(result=result):
                runtime = make_runtime()
                runtime.connection.read_file.return_value = result
                response = make_client(runtime).get("/files/bucket/missing")
                self.assertEqual(response.status_code, 404)

        runtime = make_runtime()
        runtime.connection.read_file.side_effect = RuntimeError("permission denied")
        response = make_client(runtime).get("/files/bucket/image.png")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "failed to read file"})

        runtime.connection.read_file.side_effect = ValueError("invalid file path")
        response = make_client(runtime).get("/files/bucket/image.png")
        self.assertEqual(response.status_code, 400)

        runtime.connection.read_file.side_effect = ValueError("unexpected file result")
        response = make_client(runtime).get("/files/bucket/image.png")
        self.assertEqual(response.status_code, 503)

    def test_http_only_path_safety_rejects_before_read(self):
        runtime = make_runtime()
        client = make_client(runtime)
        for url in (
            "/files/bad%20bucket/image.png",
            "/files/bucket/a%20b.png",
            "/files/bucket/a%5Cb.png",
            "/files/bucket/%22quoted%22.png",
            "/files/bucket/a%09b.png",
        ):
            with self.subTest(url=url):
                self.assertEqual(client.get(url).status_code, 400)
        runtime.connection.read_file.assert_not_awaited()


class QueueStreamTests(unittest.TestCase):
    def test_snapshot_events_heartbeat_shutdown_and_headers(self):
        runtime = make_runtime()
        runtime.vpr.queue_info.return_value = {"queue_capacity": 5, "queue_size": 2}
        with make_client(runtime).stream("GET", "/queue/stream") as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(
                response.headers["content-type"].startswith("text/event-stream")
            )
            self.assertEqual(
                response.headers["cache-control"], "no-cache, no-transform"
            )
            self.assertEqual(response.headers["connection"], "keep-alive")
            self.assertEqual(response.headers["x-accel-buffering"], "no")
            lines = response.iter_lines()

            snapshot_line = next_sse(lines)
            self.assertTrue(snapshot_line.startswith("data: "))
            snapshot = json.loads(snapshot_line[6:])
            self.assertEqual(snapshot["type"], "snapshot")
            self.assertEqual(snapshot["data"]["queue_capacity"], 5)
            self.assertEqual(snapshot["data"]["queue_size"], 2)
            self.assertIn("model", snapshot["data"])
            self.assertIn("xfeat", snapshot["data"])

            runtime.event_bus.publish(
                {"record_id": "marker_views:a", "status": "queued", "kind": "vpr"}
            )
            event = json.loads(next_sse(lines)[6:])
            self.assertEqual(event["type"], "task")
            self.assertEqual(event["data"]["record_id"], "marker_views:a")
            self.assertEqual(event["data"]["status"], "queued")

            self.assertEqual(next_sse(lines), ":")
            runtime.event_bus.close()
            shutdown = json.loads(next_sse(lines)[6:])
            self.assertEqual(shutdown, {"type": "shutdown"})
        self.assertEqual(len(runtime.event_bus._subscribers), 0)

    def test_closed_bus_emits_immediate_shutdown(self):
        runtime = make_runtime()
        runtime.event_bus.close()
        with make_client(runtime).stream("GET", "/queue/stream") as response:
            event = json.loads(next_sse(response.iter_lines())[6:])
            self.assertEqual(event, {"type": "shutdown"})


if __name__ == "__main__":
    unittest.main()
