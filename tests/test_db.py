"""Connection recovery and exact-key native SurrealDB bucket reads."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from surrealdb import File
from surrealdb.errors import (
    ConnectionUnavailableError as SurrealConnectionUnavailableError,
)
from surrealdb.errors import (
    NotAllowedError,
    TransportError,
)

import src.db as db_module
from src.db import Connection, ConnectionUnavailableError


class FakeSettings:
    def __init__(self, ready_timeout=0.2):
        self.db_ready_timeout = ready_timeout
        self.surrealdb_host = "ws://localhost:8000/rpc"
        self.surrealdb_namespace = "main"
        self.surrealdb_name = "vision"
        self.surrealdb_auth_level = "root"

    def signin_vars(self):
        return {"username": "root", "password": "secret"}


class FakeState:
    def __init__(self):
        self.db_status = []

    def set_db_status(self, connected, error):
        self.db_status.append((connected, error))


class FakeDB:
    def __init__(self, file_results=()):
        self.files = SimpleNamespace(get=AsyncMock(side_effect=file_results))
        self.signin = AsyncMock()
        self.use = AsyncMock()
        self.close = AsyncMock()
        self.version = AsyncMock(return_value="3.0.0")


def make_connection(database=None, ready_timeout=0.2):
    settings = FakeSettings(ready_timeout)
    state = FakeState()
    connection = Connection(settings, state)
    connection.db = database if database is not None else FakeDB([b"payload"])
    connection.ready.set()
    return connection


class ReadFileTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_native_file_for_every_key_shape(self):
        keys = (
            "/a",
            "//a",
            "/nested/path/image.png",
            "/1yhf83tq1chseep1ts1s/view.png",
            "/folder/my file.png",
            "/café/naïve.png",
            "/camera/📷/🗺️.png",
        )
        for key in keys:
            with self.subTest(key=key):
                database = FakeDB([b"payload"])
                connection = make_connection(database)

                self.assertEqual(await connection.read_file("b", key), b"payload")
                database.files.get.assert_awaited_once()
                pointer = database.files.get.await_args.args[0]
                self.assertIsInstance(pointer, File)
                self.assertEqual(pointer.bucket, "b")
                self.assertEqual(pointer.key, key)

    async def test_missing_and_empty_blobs_return_none(self):
        for result in (None, b"", bytearray(), memoryview(b"")):
            with self.subTest(result=result):
                database = FakeDB([result])
                connection = make_connection(database)
                self.assertIsNone(await connection.read_file("b", "/empty"))

    async def test_binary_results_are_normalized_to_bytes(self):
        for result in (bytearray(b"abc"), memoryview(b"abc")):
            with self.subTest(type=type(result).__name__):
                database = FakeDB([result])
                connection = make_connection(database)
                value = await connection.read_file("b", "/image")
                self.assertIs(type(value), bytes)
                self.assertEqual(value, b"abc")

    async def test_unexpected_result_type_raises(self):
        for result in ({}, [], "not bytes", 42):
            with self.subTest(type=type(result).__name__):
                database = FakeDB([result])
                connection = make_connection(database)
                with self.assertRaisesRegex(ValueError, "unexpected file result"):
                    await connection.read_file("b", "/image")

    async def test_empty_or_slash_only_key_is_rejected_before_read(self):
        database = FakeDB([b"payload"])
        connection = make_connection(database)
        for key in ("", "/", "////"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "invalid file path"):
                    await connection.read_file("b", key)
        database.files.get.assert_not_awaited()

    async def test_expired_token_reauthenticates_and_retries_same_file(self):
        expired = NotAllowedError("Auth", "token expired")
        database = FakeDB([expired, b"payload"])
        connection = make_connection(database)

        self.assertEqual(await connection.read_file("b", "//a"), b"payload")
        self.assertEqual(database.files.get.await_count, 2)
        database.signin.assert_awaited_once_with(connection.settings.signin_vars())
        database.use.assert_awaited_once_with("main", "vision")
        database.close.assert_not_awaited()
        for call in database.files.get.await_args_list:
            self.assertEqual(call.args[0].key, "//a")

    async def test_transport_failure_reconnects_and_retries(self):
        old_database = FakeDB([SurrealConnectionUnavailableError("connection lost")])
        new_database = FakeDB([b"payload"])
        connection = make_connection(old_database)

        with patch.object(
            db_module, "_connect_db", new=AsyncMock(return_value=new_database)
        ) as connect_db:
            self.assertEqual(await connection.read_file("b", "/nested/a"), b"payload")

        old_database.close.assert_awaited_once()
        connect_db.assert_awaited_once_with(connection.settings)
        new_database.files.get.assert_awaited_once()
        self.assertIs(connection.db, new_database)
        self.assertTrue(connection.ready.is_set())

    async def test_persistent_transport_failure_is_not_missing_file(self):
        failure = TransportError("backend still unavailable")
        database = FakeDB([failure, failure, failure])
        connection = make_connection(database)
        connection.force_reconnect = AsyncMock(return_value=True)

        with self.assertRaises(TransportError) as raised:
            await connection.read_file("b", "/image")
        self.assertIs(raised.exception, failure)
        self.assertEqual(database.files.get.await_count, 3)
        self.assertEqual(connection.force_reconnect.await_count, 2)

    async def test_ready_timeout_raises_typed_unavailable_error(self):
        database = FakeDB([b"payload"])
        connection = make_connection(database, ready_timeout=0.01)
        connection.ready.clear()

        with self.assertRaises(ConnectionUnavailableError) as raised:
            await connection.read_file("b", "/image")
        self.assertIsInstance(raised.exception.__cause__, asyncio.TimeoutError)
        database.files.get.assert_not_awaited()

    async def test_ready_timeout_falls_back_to_ten_seconds(self):
        database = FakeDB([b"payload"])
        connection = make_connection(database)
        del connection.settings.db_ready_timeout
        observed_timeouts = []

        async def fake_wait_for(awaitable, timeout):
            observed_timeouts.append(timeout)
            awaitable.close()

        with patch.object(
            db_module.asyncio,
            "wait_for",
            new=AsyncMock(side_effect=fake_wait_for),
        ):
            self.assertEqual(await connection.read_file("b", "/image"), b"payload")
        self.assertEqual(observed_timeouts, [10])


class ConnectionLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_signin_uses_configured_auth_and_namespace(self):
        database = FakeDB()
        settings = FakeSettings()

        await db_module._signin(database, settings)

        database.signin.assert_awaited_once_with(settings.signin_vars())
        database.use.assert_awaited_once_with("main", "vision")

    async def test_connect_constructs_signs_in_and_closes_partial_on_failure(self):
        settings = FakeSettings()
        database = FakeDB()
        with (
            patch.object(db_module, "AsyncSurreal", return_value=database) as factory,
            patch.object(
                db_module,
                "_signin",
                new=AsyncMock(side_effect=RuntimeError("signin failed")),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "signin failed"):
                await db_module._connect_db(settings)

        factory.assert_called_once_with(settings.surrealdb_host)
        database.close.assert_awaited_once()

    async def test_connect_sets_ready_and_close_clears_it(self):
        settings = FakeSettings()
        state = FakeState()
        connection = Connection(settings, state)
        database = FakeDB()

        with patch.object(
            db_module, "_connect_db", new=AsyncMock(return_value=database)
        ):
            self.assertTrue(await connection.connect())

        self.assertIs(connection.db, database)
        self.assertTrue(connection.ready.is_set())
        self.assertEqual(state.db_status[-1], (True, None))

        await connection.close()
        self.assertIsNone(connection.db)
        self.assertFalse(connection.ready.is_set())
        database.close.assert_awaited_once()

    async def test_connect_failure_is_reported_without_raising(self):
        settings = FakeSettings()
        state = FakeState()
        connection = Connection(settings, state)

        with patch.object(
            db_module,
            "_connect_db",
            new=AsyncMock(side_effect=RuntimeError("offline")),
        ):
            self.assertFalse(await connection.connect())

        self.assertIsNone(connection.db)
        self.assertFalse(connection.ready.is_set())
        self.assertEqual(state.db_status[-1], (False, "offline"))

    async def test_liveness_loop_probes_ready_connection(self):
        database = FakeDB()
        connection = make_connection(database)
        probed = asyncio.Event()

        async def version():
            probed.set()
            return "3.0.0"

        database.version = AsyncMock(side_effect=version)
        task = asyncio.create_task(connection.reconnect_loop())
        await asyncio.wait_for(probed.wait(), timeout=0.2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        database.version.assert_awaited_once()
        database.close.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
