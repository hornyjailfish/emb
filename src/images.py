"""Image loading with exact bucket keys, typed errors, and safe log labels."""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any
from urllib.parse import unquote_to_bytes, urlsplit, urlunsplit

import httpx
from surrealdb import File

from src.db import Connection, ConnectionUnavailableError

__all__ = [
    "ImageBackendUnavailable",
    "ImageError",
    "ImageFetchError",
    "ImageLoader",
    "ImageNotFound",
    "InvalidImageReference",
]

logger = logging.getLogger(__name__)

_HTTP_TIMEOUT = 15.0
_MIN_RAW_BASE64_BYTES = 24
_MAX_URL_LABEL = 120


class ImageError(Exception):
    """Base class for safe, expected image-loading failures."""


class InvalidImageReference(ImageError):
    """The reference is malformed, unsupported, or not valid base64."""


class ImageNotFound(ImageError):
    """A valid bucket pointer resolved to a missing or empty object."""


class ImageFetchError(ImageError):
    """A remote image could not be fetched or returned an invalid response.

    ``status_code`` is the remote HTTP status, when one was received.
    ``upstream`` distinguishes network/5xx failures (map to 502) from remote
    4xx and invalid responses (map to 400).
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        upstream: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.upstream = upstream


class ImageBackendUnavailable(ImageError):
    """The DB is not ready or a bucket read failed in auth/SDK/transport."""


def _as_file(raw: Any) -> File | None:
    """Parse a native/string bucket pointer without changing its key.

    String forms are ``bucket:/key`` and ``bucket://key``; the latter has the
    exact key ``//key``. The optional serialized ``f\"...\"`` wrapper is also
    accepted. Only structural validation belongs here, not HTTP proxy policy.
    """
    if isinstance(raw, File):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None

    s = raw
    low = s.lower()
    if low.startswith(("http://", "https://", "data:")):
        return None

    if len(s) >= 3 and s[0] == "f" and s[1] in "'\"" and s[-1] == s[1]:
        s = s[2:-1]
        low = s.lower()
        if low.startswith(("http://", "https://", "data:")):
            return None

    bucket, sep, path = s.partition(":")
    if not sep or not bucket.strip() or "/" in bucket or not path:
        return None
    if not path.startswith("/") or not path.lstrip("/"):
        return None
    return File(bucket, path)


def _log_safe_text(value: Any) -> str:
    """Keep spaces/Unicode readable while preventing multiline log injection."""
    text = str(value)
    return "".join(
        ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii")
        for ch in text
    )


def _describe_http(raw: str) -> str:
    try:
        parts = urlsplit(raw)
        host = parts.hostname
        if not host:
            raise ValueError("missing host")
        if ":" in host:
            host = f"[{host}]"
        port = parts.port
        authority = host if port is None else f"{host}:{port}"
        # Deliberately omit userinfo, query, and fragment (signed credentials).
        label = urlunsplit((parts.scheme, authority, parts.path, "", ""))
    except (TypeError, ValueError, UnicodeError):
        scheme = raw.partition(":")[0].lower()
        return f"{scheme}_url(invalid)"
    if len(label) > _MAX_URL_LABEL:
        return label[: _MAX_URL_LABEL - 3] + "..."
    return label


def _describe(raw: Any) -> str:
    if raw is None:
        return "none"
    if isinstance(raw, File):
        return f"file:{_log_safe_text(raw.bucket)}:{_log_safe_text(raw.key)}"
    if not isinstance(raw, str):
        return type(raw).__name__

    s = raw.strip()
    if not s:
        return "empty"
    if s.startswith("data:"):
        _, sep, payload = s.partition(",")
        if not sep:
            return "data_url(invalid)"
        return f"data_url(len={len(payload)})"
    if s.startswith(("http://", "https://")):
        return _describe_http(s)

    ref = _as_file(raw)
    if ref is not None:
        return f"file:{_log_safe_text(ref.bucket)}:{_log_safe_text(ref.key)}"

    # Every remaining string follows the bare-base64 dispatch path. Never echo
    # even a short body, and never echo malformed pointers that may be secrets.
    return f"base64(len={len(s)})"


def _log_failure(raw: Any, exc: BaseException) -> None:
    logger.warning(
        "Image load failed (%s): %s", type(exc).__name__, ImageLoader.describe(raw)
    )


def _decode_data_url(raw: str) -> bytes:
    header, sep, payload = raw.partition(",")
    if not sep:
        raise InvalidImageReference("invalid image reference")
    try:
        if ";base64" in header:
            data = base64.b64decode("".join(payload.split()), validate=True)
        else:
            data = unquote_to_bytes(payload)
    except Exception as exc:
        _log_failure(raw, exc)
        raise InvalidImageReference("invalid image reference") from exc
    if not data:
        raise InvalidImageReference("invalid image reference")
    return data


def _decode_raw_base64(raw: str) -> bytes:
    try:
        data = base64.b64decode("".join(raw.split()), validate=True)
    except Exception as exc:
        _log_failure(raw, exc)
        raise InvalidImageReference("invalid image reference") from exc
    # Retain the existing guard that rejects short arbitrary strings decoded as
    # base64. Data URLs are explicit references and do not need this heuristic.
    if len(data) < _MIN_RAW_BASE64_BYTES:
        raise InvalidImageReference("invalid image reference")
    return data


def _status_error(status_code: int) -> ImageFetchError:
    if 400 <= status_code < 500:
        return ImageFetchError(
            f"remote image returned HTTP {status_code}",
            status_code=status_code,
        )
    if status_code >= 500:
        return ImageFetchError(
            f"remote image returned HTTP {status_code}",
            status_code=status_code,
            upstream=True,
        )
    # Redirects and other non-success statuses are invalid image responses, not
    # service outages. This preserves the previous no-redirect fetch behavior.
    return ImageFetchError(
        "invalid remote image response",
        status_code=status_code,
    )


class ImageLoader:
    """Resolve one image through an injected resilient DB connection."""

    def __init__(self, connection: Connection) -> None:
        self.connection = connection

    @staticmethod
    def describe(raw: Any) -> str:
        """Return a log-safe label without payloads or URL credentials."""
        return _describe(raw)

    async def _load_file(self, ref: File, raw: Any) -> bytes:
        if not ref.bucket.strip() or "/" in ref.bucket or not ref.key.lstrip("/"):
            raise InvalidImageReference("invalid image reference")
        try:
            data = await self.connection.read_file(ref.bucket, ref.key)
        except ConnectionUnavailableError as exc:
            _log_failure(raw, exc)
            raise ImageBackendUnavailable("image backend unavailable") from exc
        except Exception as exc:
            # Auth, permission, reconnect exhaustion, and SDK result failures
            # are backend failures, never malformed-client-input failures.
            _log_failure(raw, exc)
            raise ImageBackendUnavailable("image backend unavailable") from exc

        if data is None or data == b"":
            raise ImageNotFound("image not found")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            exc = TypeError(f"unexpected file result: {type(data).__name__}")
            _log_failure(raw, exc)
            raise ImageBackendUnavailable("image backend unavailable") from exc
        return bytes(data)

    async def _fetch(self, url: str) -> bytes:
        try:
            async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
                response = await client.get(url)
                status_code = response.status_code
                content = response.content
        except httpx.InvalidURL as exc:
            _log_failure(url, exc)
            raise ImageFetchError("invalid remote image URL") from None
        except httpx.DecodingError as exc:
            _log_failure(url, exc)
            raise ImageFetchError("invalid remote image response") from None
        except httpx.UnsupportedProtocol as exc:
            _log_failure(url, exc)
            raise ImageFetchError("invalid remote image URL") from None
        except httpx.HTTPStatusError as exc:
            _log_failure(url, exc)
            status_code = exc.response.status_code
            raise _status_error(status_code) from None
        except httpx.RequestError as exc:
            _log_failure(url, exc)
            raise ImageFetchError("remote image fetch failed", upstream=True) from None
        except ValueError as exc:
            _log_failure(url, exc)
            raise ImageFetchError("invalid remote image response") from None
        except Exception as exc:
            _log_failure(url, exc)
            raise ImageFetchError("remote image fetch failed", upstream=True) from None

        if not isinstance(status_code, int):
            error = ImageFetchError("invalid remote image response")
            _log_failure(url, error)
            raise error
        if not 200 <= status_code < 300:
            error = _status_error(status_code)
            _log_failure(url, error)
            raise error
        if not isinstance(content, (bytes, bytearray, memoryview)) or not content:
            error = ImageFetchError(
                "invalid remote image response", status_code=status_code
            )
            _log_failure(url, error)
            raise error
        return bytes(content)

    async def load(self, raw: Any) -> bytes:
        """Load bytes, or raise an ``ImageError`` subclass.

        Dispatch is intentionally ordered: data URL, HTTP(S), native/string
        bucket pointer, then bare base64. Bucket keys are never normalized.
        """
        if isinstance(raw, File):
            return await self._load_file(raw, raw)
        if not isinstance(raw, str):
            raise InvalidImageReference("invalid image reference")

        s = raw.strip()
        if not s:
            raise InvalidImageReference("invalid image reference")
        if s.startswith("data:"):
            return await asyncio.to_thread(_decode_data_url, s)
        if s.startswith(("http://", "https://")):
            return await self._fetch(s)

        # Parse the original string, not the stripped dispatch copy: trailing
        # and interior spaces can be part of an exact bucket key.
        ref = _as_file(raw)
        if ref is not None:
            return await self._load_file(ref, raw)
        return await asyncio.to_thread(_decode_raw_base64, s)
