"""SurrealDB session recovery, operation execution, and native bucket reads."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from surrealdb import AsyncSurreal, AsyncSurrealConnection, File
from surrealdb.errors import (
    ConnectionUnavailableError as SurrealConnectionUnavailableError,
)
from surrealdb.errors import (
    NotAllowedError,
    TransportError,
)

if TYPE_CHECKING:
    from src.config import Settings
    from src.state import ServiceState

logger = logging.getLogger(__name__)


class ConnectionUnavailableError(RuntimeError):
    """Raised when a synchronous DB operation cannot wait for readiness."""


async def _signin(db: AsyncSurrealConnection, s: Settings) -> None:
    """Authenticate ``db`` at the configured auth level, then select NS/DB."""
    await db.signin(s.signin_vars())
    await db.use(s.surrealdb_namespace, s.surrealdb_name)


async def _connect_db(s: Settings) -> AsyncSurrealConnection:
    db = AsyncSurreal(s.surrealdb_host)
    try:
        await _signin(db, s)
    except Exception:
        await _close_quietly(db)
        raise
    return db


async def _close_quietly(db: Any) -> None:
    try:
        await db.close()
    except Exception as e:
        logger.debug("Error closing partial DB connection: %s", e)


def _is_token_expired(exc: BaseException) -> bool:
    """True when Surreal rejected the session token — re-signin fixes it."""
    if isinstance(exc, NotAllowedError) and (
        exc.is_token_expired or exc.is_invalid_auth
    ):
        return True
    msg = str(exc).lower()
    return "token expired" in msg or "invalid auth" in msg


def _is_connection_dead(exc: BaseException) -> bool:
    """True when the transport is gone and a full reconnect is needed."""
    return isinstance(exc, (SurrealConnectionUnavailableError, TransportError))


class Connection:
    """DB connection holder that tolerates an unavailable SurrealDB.

    Never crashes the app on startup: it connects best-effort, reconnects in
    the background, and gates dispatch/persist/proxy behind a ready event.

    Token expiry (e.g. after a long CPU embed) is handled by ``run()``:
    re-signin on the same socket, then retry. Transport death still does a
    full reconnect.
    """

    def __init__(self, s: Settings, state: ServiceState):
        self.settings = s
        self.state = state
        self.db: AsyncSurrealConnection | None = None
        self.ready = asyncio.Event()
        self._announced_down = False
        self._auth_lock = asyncio.Lock()

    async def connect(self) -> bool:
        self.ready.clear()
        try:
            self.db = await _connect_db(self.settings)
        except Exception as e:
            self.db = None
            self.state.set_db_status(False, str(e))
            if not self._announced_down:
                logger.error("SurrealDB unavailable: %s (retrying every 5s)", e)
                self._announced_down = True
            return False

        self.state.set_db_status(True, None)
        self.ready.set()
        self._announced_down = False
        logger.info(
            "Connected to SurrealDB (%s/%s, auth=%s)",
            self.settings.surrealdb_namespace,
            self.settings.surrealdb_name,
            self.settings.surrealdb_auth_level,
        )
        return True

    async def reauth(self) -> bool:
        """Fresh sign-in on the existing connection (token expired)."""
        async with self._auth_lock:
            db = self.db
            if db is None:
                logger.warning("SurrealDB re-auth: no connection — reconnecting")
                return await self.connect()
            s = self.settings
            try:
                logger.warning(
                    "SurrealDB token expired — re-signing in (level=%s)",
                    s.surrealdb_auth_level,
                )
                await _signin(db, s)
                self.state.set_db_status(True, None)
                self.ready.set()
                logger.info(
                    "SurrealDB re-authenticated (level=%s)", s.surrealdb_auth_level
                )
                return True
            except Exception as e:
                logger.error("SurrealDB re-auth failed: %s — full reconnect", e)
                await self.close()
                self.state.set_db_status(False, str(e))
                return await self.connect()

    async def force_reconnect(self, reason: str = "reconnect") -> bool:
        """Drop the socket and open a new session."""
        async with self._auth_lock:
            logger.warning("SurrealDB %s — reconnecting", reason)
            await self.close()
            self.state.set_db_status(False, reason)
            return await self.connect()

    async def run(self, op, *, retries: int = 2, ready_timeout: float | None = None):
        """Run ``await op(db)``; re-auth on token expiry, reconnect if socket dies.

        ``op`` is an async callable that receives the live connection. The
        optional readiness timeout is used by synchronous bucket reads; the
        default retains the original indefinite wait for background DB work.
        """
        last: BaseException | None = None
        attempts = max(1, retries + 1)
        for i in range(attempts):
            try:
                if ready_timeout is None:
                    await self.ready.wait()
                else:
                    await asyncio.wait_for(self.ready.wait(), timeout=ready_timeout)
            except asyncio.TimeoutError as e:
                raise ConnectionUnavailableError(
                    f"SurrealDB not ready within {ready_timeout} seconds"
                ) from e

            db = self.db
            if db is None:
                ok = await self.force_reconnect("connection missing")
                if not ok:
                    last = RuntimeError("SurrealDB unavailable")
                    continue
                db = self.db
                if db is None:
                    last = RuntimeError("SurrealDB unavailable")
                    continue
            try:
                return await op(db)
            except Exception as e:
                last = e
                if i + 1 >= attempts:
                    raise
                if _is_token_expired(e):
                    ok = await self.reauth()
                    if ok:
                        continue
                    raise
                if _is_connection_dead(e):
                    ok = await self.force_reconnect(f"connection error: {e}")
                    if ok:
                        continue
                    raise
                raise
        assert last is not None
        raise last

    async def read_file(self, bucket: str, key: str) -> bytes | None:
        """Read a native bucket object without altering its exact key.

        Only ``None`` and zero-byte blobs denote a missing image. SDK, auth,
        transport, and unexpected-result errors remain distinguishable from a
        missing object by callers.
        """
        # Validation deliberately uses a copy: "//a" and "/a" are distinct keys.
        if not key.lstrip("/"):
            raise ValueError("invalid file path")

        pointer = File(bucket, key)

        async def read(db: AsyncSurrealConnection) -> Any:
            return await db.files.get(pointer)

        ready_timeout = getattr(self.settings, "db_ready_timeout", 10)
        data = await self.run(read, ready_timeout=ready_timeout)
        if data is None:
            return None
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ValueError(f"unexpected file result: {type(data).__name__}")
        # Empty blobs stay out of model inference and map to "not found".
        return bytes(data) or None

    async def reconnect_loop(self) -> None:
        while True:
            if not self.ready.is_set():
                # Not connected (startup failure or a detected drop): retry.
                await self.connect()
                await asyncio.sleep(5)
                continue

            # Connected: light liveness probe so a mid-run drop self-heals.
            try:
                db = self.db
                if db is None:
                    raise SurrealConnectionUnavailableError("no db")
                await db.version()
            except Exception as e:
                if _is_token_expired(e):
                    await self.reauth()
                else:
                    await self.force_reconnect("connection lost")
            else:
                await asyncio.sleep(30)

    async def close(self) -> None:
        db = self.db
        self.db = None
        self.ready.clear()
        if db is not None:
            try:
                await db.close()
            except Exception as e:
                logger.debug("Error closing DB connection: %s", e)
