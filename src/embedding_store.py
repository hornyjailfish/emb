"""Marker-view preparation and embedding/queue persistence."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from surrealdb import AsyncSurrealConnection, RecordID

from src.db import Connection
from src.ids import parse_record_id, record_key

logger = logging.getLogger(__name__)

_PENDING_SQL = (
    "SELECT id, data, hash_snapshot FROM embedding_queue "
    "WHERE status = 'pending' LIMIT 50"
)


@dataclass
class PreparedMarkerView:
    image_url: Any
    image_hash: str | None


def _queue_rid(task_id: str) -> RecordID:
    return RecordID("embedding_queue", parse_record_id(task_id).id)


def _embeddings_rid(task_id: str) -> RecordID:
    return RecordID("embeddings", parse_record_id(task_id).id)


def _marker_view_key(row: dict[str, Any]) -> str | None:
    """Resolve a raw marker_views key from queue data or its shared row key."""
    data = row.get("data")
    if data is not None:
        try:
            if isinstance(data, RecordID):
                return record_key(data)
            return record_key(str(data))
        except Exception:
            pass

    queue_id = row.get("id")
    if queue_id is None:
        return None
    try:
        if isinstance(queue_id, RecordID):
            return record_key(RecordID("marker_views", queue_id.id))
        parsed = parse_record_id(str(queue_id))
        return record_key(RecordID("marker_views", parsed.id))
    except Exception:
        return None


def _query_rows(result: Any) -> list[Any]:
    """Flatten the first result set from a single-statement SDK query."""
    if result is None:
        return []
    if isinstance(result, dict):
        return [result]
    if not isinstance(result, list) or not result:
        return []
    if isinstance(result[0], list):
        return list(result[0])
    return result


class EmbeddingStore:
    """Own all database reads and writes for marker-view embedding jobs."""

    def __init__(self, connection: Connection):
        self.connection = connection

    @staticmethod
    def is_marker_view(task_id: str) -> bool:
        try:
            return parse_record_id(task_id).table_name == "marker_views"
        except Exception:
            return False

    async def _set_queue_status(
        self,
        task_id: str,
        status: str,
        error: str | None = None,
        *,
        image_hash: str | None = None,
    ) -> None:
        """Best-effort queue mirror; terminal states get more retry attempts."""
        try:
            queue_rid = _queue_rid(task_id)
        except Exception as exc:
            logger.warning("Cannot derive embedding_queue id for %s: %s", task_id, exc)
            return

        payload: dict[str, Any] = {
            "status": status,
            "error_message": error,
        }
        if image_hash is not None:
            payload["hash_snapshot"] = image_hash

        retries = 4 if status in ("done", "failed") else 2

        async def _write(db: AsyncSurrealConnection) -> None:
            await db.update(queue_rid).merge(payload)

        try:
            await self.connection.run(_write, retries=retries)
        except Exception as exc:
            logger.error(
                "Failed to update embedding_queue %s → %s after retries: %s",
                task_id,
                status,
                exc,
            )

    async def begin(
        self, task_id: str, image_override: Any = None
    ) -> PreparedMarkerView:
        """Mark processing, then sample the current marker-view hash and image."""
        await self._set_queue_status(task_id, "processing")
        rid = parse_record_id(task_id)

        async def _select(db: AsyncSurrealConnection):
            return await db.select(rid)

        record = await self.connection.run(_select, retries=2)
        if isinstance(record, list):
            record = record[0] if record else None
        if not isinstance(record, dict):
            raise ValueError("record not found")

        raw_hash = record.get("image_hash")
        normalized_hash = str(raw_hash).strip() if raw_hash is not None else ""
        image_url = (
            image_override if image_override is not None else record.get("image_url")
        )
        return PreparedMarkerView(
            image_url=image_url,
            image_hash=normalized_hash or None,
        )

    async def succeed(
        self,
        task_id: str,
        embedding: list[float],
        image_hash: str | None,
        model: str,
    ) -> None:
        """Persist the vector, then mirror done and the sampled hash best-effort."""
        marker_view = parse_record_id(task_id)
        embedding_rid = _embeddings_rid(task_id)
        payload = {
            "embedding": embedding,
            "model": model,
            "data": marker_view,
        }

        async def _upsert(db: AsyncSurrealConnection) -> None:
            await db.upsert(embedding_rid).merge(payload)

        await self.connection.run(_upsert, retries=3)
        await self._set_queue_status(task_id, "done", image_hash=image_hash)

    async def fail(self, task_id: str, error: str) -> None:
        """Mirror a terminal failure without raising a queue-write error."""
        await self._set_queue_status(task_id, "failed", error)

    async def pending(self) -> list[str]:
        """Return raw marker-view keys for at most 50 pending queue rows."""

        async def _fetch(db: AsyncSurrealConnection):
            return await db.query(_PENDING_SQL)

        raw = await self.connection.run(_fetch, retries=1)
        task_ids: list[str] = []
        for row in _query_rows(raw):
            if not isinstance(row, dict):
                continue
            task_id = _marker_view_key(row)
            if task_id:
                task_ids.append(task_id)
        return task_ids
