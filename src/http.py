"""Thin FastAPI handlers for the VPR embedding service."""

from __future__ import annotations

import logging
import mimetypes
from pathlib import Path
from typing import Any, NoReturn

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from src.contracts import (
    EncodeRequest,
    GenerateRequest,
    SearchRequest,
    VprEncodeRequest,
)
from src.images import (
    ImageBackendUnavailable,
    ImageError,
    ImageFetchError,
    ImageNotFound,
    InvalidImageReference,
)
from src.search_service import SearchError
from src.vpr_service import VprService, VprValidationError
from src.worker import ModelNotReadyError, QueryError

logger = logging.getLogger("vpr_service.http")

_DASHBOARD_DIR = Path(__file__).with_name("dashboard")
_DASHBOARD_HTML = (_DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
_DASHBOARD_CSS = (_DASHBOARD_DIR / "style.css").read_text(encoding="utf-8")
_DASHBOARD_JS = (_DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")


def _runtime(request: Request) -> Any:
    """Resolve the runtime for this app, never a module-level mutable global."""
    return request.app.state.runtime


async def _handle_request_validation_error(
    request: Request, exc: RequestValidationError
) -> Response:
    if any(
        (loc := error.get("loc", ())) and loc[-1] == "rerank_candidate_k"
        for error in exc.errors()
    ):
        return JSONResponse(
            status_code=400,
            content={"detail": "rerank_candidate_k must be an integer"},
        )
    return await request_validation_exception_handler(request, exc)


def _safe_path_segment(seg: str) -> bool:
    """Reject path/bucket pieces that should not reach the files API."""
    if not seg:
        return False
    for ch in seg:
        if ch in ('"', "\\") or ch.isspace() or not ch.isprintable():
            return False
    return True


def _raise_image_error(exc: ImageError) -> NoReturn:
    if isinstance(exc, InvalidImageReference):
        status = 400
    elif isinstance(exc, ImageNotFound):
        status = 404
    elif isinstance(exc, ImageBackendUnavailable):
        status = 503
    elif isinstance(exc, ImageFetchError):
        status = 502 if exc.upstream else 400
    else:
        status = 400
    raise HTTPException(status, str(exc)) from exc


def _raise_query_error(exc: Exception) -> NoReturn:
    if isinstance(exc, (ModelNotReadyError, TimeoutError)):
        raise HTTPException(503, str(exc)) from exc
    if isinstance(exc, QueryError):
        raise HTTPException(502, str(exc)) from exc
    raise exc


async def dashboard():
    """Serve the dependency-free task and image-search test console."""
    return HTMLResponse(_DASHBOARD_HTML, headers={"Cache-Control": "no-cache"})


async def dashboard_css():
    return Response(
        _DASHBOARD_CSS,
        media_type="text/css",
        headers={"Cache-Control": "no-cache"},
    )


async def dashboard_js():
    return Response(
        _DASHBOARD_JS,
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache"},
    )


async def generate(request: Request, payload: GenerateRequest):
    """Queue MegaLoc embeds."""
    try:
        return await _runtime(request).vpr.generate(payload)
    except VprValidationError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


async def vpr_generate(request: Request, payload: GenerateRequest):
    """Alias of ``POST /generate``."""
    try:
        return await _runtime(request).vpr.generate(payload)
    except VprValidationError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


async def _encode(request: Request, payload: VprEncodeRequest):
    runtime = _runtime(request)
    if not (payload.image_url and str(payload.image_url).strip()):
        raise HTTPException(400, "image_url is required")
    try:
        transform = VprService._parse_transform(payload.transform)
        result = await runtime.vpr.encode(payload.image_url, transform)
        return {
            "embedding": result.embedding,
            "dim": len(result.embedding),
            "backend": "megaloc",
            "transform": transform or runtime.settings.vpr_transform,
            "image_size": runtime.settings.vpr_image_size,
        }
    except VprValidationError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    except ImageError as exc:
        _raise_image_error(exc)
    except (ModelNotReadyError, TimeoutError, QueryError) as exc:
        _raise_query_error(exc)


async def encode(request: Request, payload: EncodeRequest):
    """Sync MegaLoc descriptor."""
    return await _encode(
        request,
        VprEncodeRequest(
            image_url=payload.image_url or "",
            transform=payload.transform,
        ),
    )


async def vpr_encode(request: Request, payload: VprEncodeRequest):
    """Alias of ``POST /encode``."""
    return await _encode(request, payload)


async def search(request: Request, payload: SearchRequest):
    runtime = _runtime(request)
    has_image = bool(payload.image_url and str(payload.image_url).strip())
    image_ref = (
        runtime.image_loader.describe(payload.image_url) if has_image else "none"
    )
    logger.info(
        "Search request target=%s filters=%s image=%s top_k=%s min_score=%s",
        payload.target,
        payload.filters or {},
        image_ref,
        payload.top_k,
        payload.min_score,
    )
    try:
        result = await runtime.search.search(payload)
    except SearchError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    except ImageError as exc:
        _raise_image_error(exc)
    except (ModelNotReadyError, TimeoutError, QueryError) as exc:
        _raise_query_error(exc)
    logger.info(
        "Search complete target=%s rerank=%s parents=%d",
        payload.target,
        payload.rerank,
        result.get("count", 0),
    )
    return result


async def search_targets(request: Request):
    """List registered search targets and their filter keys."""
    return _runtime(request).search.targets()


async def health(request: Request):
    runtime = _runtime(request)
    settings = runtime.settings
    snapshot = runtime.state.snapshot()
    queue = runtime.vpr.queue_info()
    return {
        "worker_status": snapshot["model"],
        "model_error": snapshot["model_error"],
        "backend": "megaloc",
        "device": settings.device,
        "uptime_seconds": snapshot["uptime_seconds"],
        "db_connected": snapshot["db_connected"],
        "db_error": snapshot["db_error"],
        "db_namespace": settings.surrealdb_namespace,
        "db_database": settings.surrealdb_name,
        "metrics": {
            "total_processed": snapshot["processed"],
            "total_errors": snapshot["errors"],
        },
        "pending": snapshot["pending"],
        "queue_capacity": queue["queue_capacity"],
        "queue_size": queue["queue_size"],
        "queue_poll_interval": settings.queue_poll_interval,
        "megaloc_repo": settings.megaloc_repo,
        "vpr_image_size": settings.vpr_image_size,
        "vpr_transform": settings.vpr_transform,
        "reranker": {
            "backend": "xfeat",
            "enabled": settings.xfeat_enabled,
            "state": snapshot["xfeat"],
            "error": snapshot["xfeat_error"],
            "device": settings.device,
        },
    }


async def tasks(request: Request):
    return _runtime(request).state.all_tasks()


async def task_status(request: Request, record_id: str):
    task = _runtime(request).state.get_task(record_id)
    if task is None:
        raise HTTPException(404, "unknown task")
    return {"record_id": record_id, **task}


async def get_file(request: Request, bucket: str, path: str):
    runtime = _runtime(request)
    if not _safe_path_segment(bucket) or "/" in bucket:
        raise HTTPException(400, "invalid bucket name")
    key_body = path.lstrip("/")
    if not _safe_path_segment(key_body):
        raise HTTPException(400, "invalid file path")

    # The proxy historically represents bucket:/key as /files/bucket/key.
    # Preserve that public mapping; native/internal File reads keep exact keys.
    file_key = f"/{key_body}"
    try:
        data = await runtime.connection.read_file(bucket, file_key)
    except ValueError as exc:
        if str(exc).startswith("invalid file path"):
            raise HTTPException(400, str(exc)) from exc
        logger.error("Failed to read file %s:%s: %s", bucket, file_key, exc)
        raise HTTPException(503, "failed to read file") from exc
    except Exception as exc:
        logger.error("Failed to read file %s:%s: %s", bucket, file_key, exc)
        raise HTTPException(503, "failed to read file") from exc
    if not data:
        raise HTTPException(404, "file not found")
    content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return Response(content=data, media_type=content_type)


async def queue_stream(request: Request):
    runtime = _runtime(request)
    snapshot = {**runtime.state.snapshot(), **runtime.vpr.queue_info()}
    return StreamingResponse(
        runtime.event_bus.stream(snapshot, request.is_disconnected),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def register_routes(app: FastAPI) -> None:
    """Register concrete routes in the legacy public order."""
    app.add_exception_handler(RequestValidationError, _handle_request_validation_error)
    app.add_api_route("/generate", generate, methods=["POST"], status_code=202)
    app.add_api_route("/vpr/generate", vpr_generate, methods=["POST"], status_code=202)
    app.add_api_route("/encode", encode, methods=["POST"])
    app.add_api_route("/vpr/encode", vpr_encode, methods=["POST"])
    app.add_api_route("/search", search, methods=["POST"])
    app.add_api_route("/search/targets", search_targets, methods=["GET"])
    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_route("/tasks", tasks, methods=["GET"])
    app.add_api_route("/tasks/{record_id}", task_status, methods=["GET"])
    app.add_api_route("/files/{bucket}/{path:path}", get_file, methods=["GET"])
    app.add_api_route("/queue/stream", queue_stream, methods=["GET"])
    app.add_api_route("/", dashboard, methods=["GET"])
    app.add_api_route("/dashboard/style.css", dashboard_css, methods=["GET"])
    app.add_api_route("/dashboard/app.js", dashboard_js, methods=["GET"])
