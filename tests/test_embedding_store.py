"""Focused tests for marker-view embedding persistence."""

import unittest
from typing import cast

from surrealdb import RecordID

from src.db import Connection
from src.embedding_store import EmbeddingStore, PreparedMarkerView


class FakeMerge:
    def __init__(self, database, operation, rid):
        self.database = database
        self.operation = operation
        self.rid = rid

    async def merge(self, payload):
        self.database.operations.append((self.operation, self.rid, payload))
        errors = self.database.write_errors[self.operation]
        if errors:
            raise errors.pop(0)


class FakeDB:
    def __init__(self, select_result=None, query_result=None):
        self.select_result = select_result
        self.query_result = query_result
        self.select_error: Exception | None = None
        self.query_error: Exception | None = None
        self.write_errors = {"update": [], "upsert": []}
        self.operations = []

    async def select(self, rid):
        self.operations.append(("select", rid, None))
        if self.select_error is not None:
            raise self.select_error
        return self.select_result

    async def query(self, sql):
        self.operations.append(("query", sql, None))
        if self.query_error is not None:
            raise self.query_error
        return self.query_result

    def update(self, rid):
        return FakeMerge(self, "update", rid)

    def upsert(self, rid):
        return FakeMerge(self, "upsert", rid)


class FakeConnection:
    def __init__(self, database):
        self.db = database
        self.retries = []

    async def run(self, operation, *, retries=2, ready_timeout=None):
        self.retries.append(retries)
        return await operation(self.db)


def make_store(select_result=None, query_result=None):
    database = FakeDB(select_result, query_result)
    connection = FakeConnection(database)
    store_connection = cast(Connection, cast(object, connection))
    return EmbeddingStore(store_connection), database, connection


class MarkerViewDetectionTests(unittest.TestCase):
    def test_marker_views_are_distinguished_from_free_form_ids(self):
        for task_id in ("marker_views:abc", "marker_views:⟨1abc⟩"):
            with self.subTest(task_id=task_id):
                self.assertTrue(EmbeddingStore.is_marker_view(task_id))

        for task_id in (
            "free-form-client-id",
            "other_table:abc",
            "marker_views:",
            "",
            "https://example.com/image.png",
        ):
            with self.subTest(task_id=task_id):
                self.assertFalse(EmbeddingStore.is_marker_view(task_id))


class EmbeddingStoreTests(unittest.IsolatedAsyncioTestCase):
    def assert_rid(self, rid, table, ident):
        self.assertIsInstance(rid, RecordID)
        self.assertEqual((rid.table_name, rid.id), (table, ident))

    async def test_begin_and_succeed_success_sequence(self):
        row_image = object()
        store, database, connection = make_store(
            {"image_url": row_image, "image_hash": "  hash-1  "}
        )
        task_id = "marker_views:1abc"
        vector = [0.25, 0.75]

        prepared = await store.begin(task_id)
        self.assertEqual(
            prepared, PreparedMarkerView(image_url=row_image, image_hash="hash-1")
        )
        await store.succeed(task_id, vector, prepared.image_hash, "model-label")

        self.assertEqual(
            [operation[0] for operation in database.operations],
            ["update", "select", "upsert", "update"],
        )
        processing, select, upsert, done = database.operations
        self.assert_rid(processing[1], "embedding_queue", "1abc")
        self.assertEqual(processing[2], {"status": "processing", "error_message": None})
        self.assertNotIn("hash_snapshot", processing[2])
        self.assert_rid(select[1], "marker_views", "1abc")
        self.assert_rid(upsert[1], "embeddings", "1abc")
        self.assertEqual(set(upsert[2]), {"embedding", "model", "data"})
        self.assertEqual(upsert[2]["embedding"], vector)
        self.assertEqual(upsert[2]["model"], "model-label")
        self.assert_rid(upsert[2]["data"], "marker_views", "1abc")
        self.assert_rid(done[1], "embedding_queue", "1abc")
        self.assertEqual(
            done[2],
            {
                "status": "done",
                "error_message": None,
                "hash_snapshot": "hash-1",
            },
        )
        self.assertEqual(connection.retries, [2, 2, 3, 4])

    async def test_begin_uses_override_but_always_selects_hash(self):
        override = object()
        store, database, _ = make_store(
            {"image_url": "database-image", "image_hash": "   "}
        )

        prepared = await store.begin("marker_views:abc", override)

        self.assertIs(prepared.image_url, override)
        self.assertIsNone(prepared.image_hash)
        self.assertEqual(
            [operation[0] for operation in database.operations], ["update", "select"]
        )

    async def test_missing_marker_view_raises_after_processing_write(self):
        for result in (None, [], [None], "missing"):
            with self.subTest(result=result):
                store, database, connection = make_store(result)
                with self.assertRaisesRegex(ValueError, "record not found"):
                    await store.begin("marker_views:abc")
                self.assertEqual(
                    [operation[0] for operation in database.operations],
                    ["update", "select"],
                )
                self.assertEqual(connection.retries, [2, 2])

    async def test_select_failure_propagates(self):
        failure = RuntimeError("select failed")
        store, database, _ = make_store()
        database.select_error = failure

        with self.assertRaises(RuntimeError) as raised:
            await store.begin("marker_views:abc")

        self.assertIs(raised.exception, failure)
        self.assertEqual(
            [operation[0] for operation in database.operations], ["update", "select"]
        )

    async def test_begin_swallows_processing_queue_write_failure(self):
        store, database, _ = make_store({"image_url": "image", "image_hash": "hash"})
        database.write_errors["update"].append(RuntimeError("queue unavailable"))

        with self.assertLogs("src.embedding_store", level="ERROR") as logs:
            prepared = await store.begin("marker_views:abc")

        self.assertEqual(prepared.image_url, "image")
        self.assertEqual(prepared.image_hash, "hash")
        self.assertEqual(
            [operation[0] for operation in database.operations], ["update", "select"]
        )
        self.assertIn("queue unavailable", "\n".join(logs.output))

    async def test_upsert_failure_propagates_without_done_or_hash_write(self):
        failure = RuntimeError("upsert failed")
        store, database, connection = make_store()
        database.write_errors["upsert"].append(failure)

        with self.assertRaises(RuntimeError) as raised:
            await store.succeed(
                "marker_views:abc", [1.0], "sampled-hash", "model-label"
            )

        self.assertIs(raised.exception, failure)
        self.assertEqual(
            [operation[0] for operation in database.operations], ["upsert"]
        )
        self.assertEqual(connection.retries, [3])

    async def test_succeed_swallows_done_queue_write_failure_after_upsert(self):
        store, database, connection = make_store()
        database.write_errors["update"].append(RuntimeError("done write failed"))

        with self.assertLogs("src.embedding_store", level="ERROR"):
            await store.succeed(
                "marker_views:abc", [1.0], "sampled-hash", "model-label"
            )

        self.assertEqual(
            [operation[0] for operation in database.operations], ["upsert", "update"]
        )
        done = database.operations[-1][2]
        self.assertEqual(done["status"], "done")
        self.assertEqual(done["hash_snapshot"], "sampled-hash")
        self.assertEqual(connection.retries, [3, 4])

    async def test_fail_swallows_queue_error_and_never_writes_hash(self):
        store, database, connection = make_store()
        database.write_errors["update"].append(RuntimeError("failed write failed"))

        with self.assertLogs("src.embedding_store", level="ERROR"):
            await store.fail("marker_views:abc", "inference failed")

        self.assertEqual(len(database.operations), 1)
        operation, rid, payload = database.operations[0]
        self.assertEqual(operation, "update")
        self.assert_rid(rid, "embedding_queue", "abc")
        self.assertEqual(
            payload, {"status": "failed", "error_message": "inference failed"}
        )
        self.assertNotIn("hash_snapshot", payload)
        self.assertEqual(connection.retries, [4])

    async def test_done_omits_hash_snapshot_when_sampled_hash_is_none(self):
        store, database, _ = make_store()

        await store.succeed("marker_views:abc", [1.0], None, "model-label")

        done = database.operations[-1][2]
        self.assertEqual(done["status"], "done")
        self.assertNotIn("hash_snapshot", done)

    async def test_pending_normalizes_data_and_shared_keys(self):
        rows = [
            {
                "id": RecordID("embedding_queue", "ignored"),
                "data": RecordID("marker_views", "abc"),
            },
            {"data": "marker_views:⟨1abc⟩"},
            {"id": RecordID("embedding_queue", "2xyz")},
            {"id": "embedding_queue:⟨3qrs⟩"},
            {
                "id": RecordID("embedding_queue", "fallback"),
                "data": "invalid-data",
            },
            {"id": "invalid-id"},
            "not-a-row",
        ]
        store, database, connection = make_store(query_result=[rows])

        pending = await store.pending()

        self.assertEqual(
            pending,
            [
                "marker_views:abc",
                "marker_views:1abc",
                "marker_views:2xyz",
                "marker_views:3qrs",
                "marker_views:fallback",
            ],
        )
        operation, sql, _ = database.operations[0]
        self.assertEqual(operation, "query")
        self.assertEqual(
            sql,
            "SELECT id, data, hash_snapshot FROM embedding_queue "
            "WHERE status = 'pending' LIMIT 50",
        )
        self.assertEqual(connection.retries, [1])


if __name__ == "__main__":
    unittest.main()
