"""Focused tests for image parsing, loading, error mapping, and redaction."""

from __future__ import annotations

import base64
import unittest
from unittest import mock

import httpx
from surrealdb import File

from src.db import ConnectionUnavailableError
from src.images import (
    ImageBackendUnavailable,
    ImageError,
    ImageFetchError,
    ImageLoader,
    ImageNotFound,
    InvalidImageReference,
    _as_file,
)


class FakeConnection:
    def __init__(self, *, result=None, error: Exception | None = None) -> None:
        if error is not None:
            self.read_file = mock.AsyncMock(side_effect=error)
        else:
            self.read_file = mock.AsyncMock(return_value=result)

    @property
    def db(self):
        raise AssertionError("ImageLoader must not access connection.db")


class FakeHTTPClient:
    def __init__(self, *, response=None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.requested_url: str | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def get(self, url: str):
        self.requested_url = url
        if self.error is not None:
            raise self.error
        return self.response


def _response(status_code: int, content: bytes = b"image") -> httpx.Response:
    request = httpx.Request("GET", "https://example.test/image.png")
    return httpx.Response(status_code, content=content, request=request)


def _mapped_status(exc: ImageFetchError) -> int:
    """The WP-1C route mapping expressed using only public error fields."""
    return 502 if exc.upstream else 400


class ImageErrorTests(unittest.TestCase):
    def test_hierarchy(self) -> None:
        for cls in (
            InvalidImageReference,
            ImageNotFound,
            ImageFetchError,
            ImageBackendUnavailable,
        ):
            self.assertTrue(issubclass(cls, ImageError))


class FileParserTests(unittest.TestCase):
    def test_exact_string_keys(self) -> None:
        bucket = "b"
        cases = [
            ("b:/a", "/a"),
            ("b://a", "//a"),
            (f"{bucket}://a", "//a"),
            ('f"b://a"', "//a"),
            ("b:/a b", "/a b"),
            ("b:/café/東京/😀.png", "/café/東京/😀.png"),
            ("b:///nested//a", "///nested//a"),
        ]
        for raw, expected_key in cases:
            with self.subTest(raw=raw):
                ref = _as_file(raw)
                self.assertIsInstance(ref, File)
                self.assertEqual(ref.bucket, "b")
                self.assertEqual(ref.key, expected_key)

    def test_no_http_proxy_whitespace_or_character_policy(self) -> None:
        raw = 'b:/folder/a b/"quoted"/café 😀.png'
        ref = _as_file(raw)
        self.assertIsNotNone(ref)
        self.assertEqual(ref.key, '/folder/a b/"quoted"/café 😀.png')

    def test_trailing_key_space_is_not_stripped(self) -> None:
        ref = _as_file("b:/a ")
        self.assertIsNotNone(ref)
        self.assertEqual(ref.key, "/a ")

    def test_native_file_passthrough(self) -> None:
        ref = File("b", "//a b/café 😀.png")
        self.assertIs(_as_file(ref), ref)

    def test_non_file_references_are_rejected(self) -> None:
        for raw in (
            None,
            123,
            "",
            "plain",
            "b:relative",
            "b:",
            "b:/",
            "b://",
            ":/a",
            "data:image/png;base64,AAAA",
            "http://example.test/a",
            "https://example.test/a",
        ):
            with self.subTest(raw=raw):
                self.assertIsNone(_as_file(raw))


class BucketLoadTests(unittest.IsolatedAsyncioTestCase):
    async def test_string_double_slash_key_reaches_connection_exactly(self) -> None:
        conn = FakeConnection(result=b"image")
        loader = ImageLoader(conn)

        self.assertEqual(await loader.load("b://a"), b"image")
        conn.read_file.assert_awaited_once_with("b", "//a")

    async def test_native_file_preserves_spaces_unicode_and_slashes(self) -> None:
        conn = FakeConnection(result=b"image")
        loader = ImageLoader(conn)
        ref = File("bucket name", "//a b/café 😀.png")

        self.assertEqual(await loader.load(ref), b"image")
        conn.read_file.assert_awaited_once_with("bucket name", "//a b/café 😀.png")

    async def test_bytearray_and_memoryview_become_bytes(self) -> None:
        for value in (bytearray(b"image"), memoryview(b"image")):
            with self.subTest(type=type(value).__name__):
                conn = FakeConnection(result=value)
                result = await ImageLoader(conn).load("b:/a")
                self.assertIs(type(result), bytes)
                self.assertEqual(result, b"image")

    async def test_missing_and_empty_objects_are_not_found(self) -> None:
        for value in (None, b""):
            with self.subTest(value=value):
                conn = FakeConnection(result=value)
                with self.assertRaises(ImageNotFound) as ctx:
                    await ImageLoader(conn).load("b:/missing")
                self.assertEqual(str(ctx.exception), "image not found")

    async def test_readiness_auth_and_sdk_failures_are_backend_errors(self) -> None:
        errors = (
            ConnectionUnavailableError("DB not ready"),
            PermissionError("permission denied"),
            RuntimeError("SDK failed"),
        )
        for error in errors:
            with self.subTest(error=type(error).__name__):
                conn = FakeConnection(error=error)
                with self.assertLogs("src.images", level="WARNING") as logs:
                    with self.assertRaises(ImageBackendUnavailable) as ctx:
                        await ImageLoader(conn).load("b:/a")
                self.assertEqual(str(ctx.exception), "image backend unavailable")
                self.assertIn(type(error).__name__, "\n".join(logs.output))
                self.assertIs(ctx.exception.__cause__, error)

    async def test_unexpected_backend_result_is_backend_error(self) -> None:
        conn = FakeConnection(result="not bytes")
        with self.assertLogs("src.images", level="WARNING"):
            with self.assertRaises(ImageBackendUnavailable):
                await ImageLoader(conn).load("b:/a")

    async def test_malformed_native_file_is_invalid_before_db_read(self) -> None:
        conn = FakeConnection(result=b"image")
        with self.assertRaises(InvalidImageReference):
            await ImageLoader(conn).load(File("b", "//"))
        conn.read_file.assert_not_awaited()


class InlineImageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.payload = bytes(range(32))
        self.encoded = base64.b64encode(self.payload).decode("ascii")
        self.conn = FakeConnection(result=b"wrong")
        self.loader = ImageLoader(self.conn)

    async def test_base64_data_url(self) -> None:
        raw = f"data:image/png;base64,{self.encoded}"
        self.assertEqual(await self.loader.load(raw), self.payload)
        self.conn.read_file.assert_not_awaited()

    async def test_percent_encoded_data_url(self) -> None:
        self.assertEqual(
            await self.loader.load("data:text/plain,hello%20world"),
            b"hello world",
        )

    async def test_bare_base64_allows_whitespace(self) -> None:
        raw = f"  {self.encoded[:12]}\n{self.encoded[12:]}  "
        self.assertEqual(await self.loader.load(raw), self.payload)
        self.conn.read_file.assert_not_awaited()

    async def test_bad_base64_is_invalid_reference(self) -> None:
        for raw in ("not-base64!!!", "data:image/png;base64,%%%"):
            with self.subTest(raw=raw):
                with self.assertLogs("src.images", level="WARNING") as logs:
                    with self.assertRaises(InvalidImageReference) as ctx:
                        await self.loader.load(raw)
                self.assertEqual(str(ctx.exception), "invalid image reference")
                self.assertNotIn(raw, "\n".join(logs.output))

    async def test_short_or_empty_inline_values_are_invalid(self) -> None:
        for raw in (
            None,
            123,
            "",
            "   ",
            "YWJj",
            "data:image/png;base64,",
            "data:image/png;base64",
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(InvalidImageReference):
                    await self.loader.load(raw)


class RemoteImageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.loader = ImageLoader(FakeConnection())

    async def test_success_uses_full_url_and_returns_bytes(self) -> None:
        url = "https://user:pass@example.test/image.png?sig=secret#fragment"
        client = FakeHTTPClient(response=_response(200, b"remote image"))
        with mock.patch("src.images.httpx.AsyncClient", return_value=client) as factory:
            self.assertEqual(await self.loader.load(url), b"remote image")
        factory.assert_called_once_with(timeout=15.0)
        self.assertEqual(client.requested_url, url)

    async def test_remote_4xx_maps_to_400(self) -> None:
        client = FakeHTTPClient(response=_response(404))
        with mock.patch("src.images.httpx.AsyncClient", return_value=client):
            with self.assertLogs("src.images", level="WARNING"):
                with self.assertRaises(ImageFetchError) as ctx:
                    await self.loader.load("https://example.test/missing")
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertFalse(ctx.exception.upstream)
        self.assertEqual(_mapped_status(ctx.exception), 400)

    async def test_remote_5xx_maps_to_502(self) -> None:
        client = FakeHTTPClient(response=_response(503))
        with mock.patch("src.images.httpx.AsyncClient", return_value=client):
            with self.assertLogs("src.images", level="WARNING"):
                with self.assertRaises(ImageFetchError) as ctx:
                    await self.loader.load("https://example.test/unavailable")
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertTrue(ctx.exception.upstream)
        self.assertEqual(_mapped_status(ctx.exception), 502)

    async def test_redirect_is_invalid_response_and_maps_to_400(self) -> None:
        client = FakeHTTPClient(response=_response(302))
        with mock.patch("src.images.httpx.AsyncClient", return_value=client):
            with self.assertLogs("src.images", level="WARNING"):
                with self.assertRaises(ImageFetchError) as ctx:
                    await self.loader.load("https://example.test/redirect")
        self.assertEqual(ctx.exception.status_code, 302)
        self.assertFalse(ctx.exception.upstream)
        self.assertEqual(_mapped_status(ctx.exception), 400)

    async def test_empty_success_response_is_invalid_and_maps_to_400(self) -> None:
        client = FakeHTTPClient(response=_response(200, b""))
        with mock.patch("src.images.httpx.AsyncClient", return_value=client):
            with self.assertLogs("src.images", level="WARNING"):
                with self.assertRaises(ImageFetchError) as ctx:
                    await self.loader.load("https://example.test/empty")
        self.assertEqual(ctx.exception.status_code, 200)
        self.assertFalse(ctx.exception.upstream)
        self.assertEqual(_mapped_status(ctx.exception), 400)

    async def test_network_failure_maps_to_502(self) -> None:
        request = httpx.Request("GET", "https://example.test/image.png")
        error = httpx.ConnectError("connection refused", request=request)
        client = FakeHTTPClient(error=error)
        with mock.patch("src.images.httpx.AsyncClient", return_value=client):
            with self.assertLogs("src.images", level="WARNING"):
                with self.assertRaises(ImageFetchError) as ctx:
                    await self.loader.load("https://example.test/image.png")
        self.assertIsNone(ctx.exception.status_code)
        self.assertTrue(ctx.exception.upstream)
        self.assertEqual(_mapped_status(ctx.exception), 502)

    async def test_invalid_url_and_decoding_failure_map_to_400(self) -> None:
        request = httpx.Request("GET", "https://example.test/image.png")
        errors = (
            httpx.InvalidURL("invalid host"),
            httpx.DecodingError("invalid content encoding", request=request),
        )
        for error in errors:
            with self.subTest(error=type(error).__name__):
                client = FakeHTTPClient(error=error)
                with mock.patch("src.images.httpx.AsyncClient", return_value=client):
                    with self.assertLogs("src.images", level="WARNING"):
                        with self.assertRaises(ImageFetchError) as ctx:
                            await self.loader.load("https://example.test/image.png")
                self.assertIsNone(ctx.exception.status_code)
                self.assertFalse(ctx.exception.upstream)
                self.assertEqual(_mapped_status(ctx.exception), 400)


class DescribeTests(unittest.TestCase):
    def test_http_redacts_userinfo_query_and_fragment(self) -> None:
        raw = (
            "https://alice:password@example.com:8443/path/image.png"
            "?X-Amz-Signature=TOPSECRET&token=SECRET#PRIVATE"
        )
        label = ImageLoader.describe(raw)
        self.assertEqual(label, "https://example.com:8443/path/image.png")
        for secret in ("alice", "password", "TOPSECRET", "SECRET", "PRIVATE"):
            self.assertNotIn(secret, label)

    def test_malformed_http_does_not_fall_back_to_raw_url(self) -> None:
        raw = "https://user:password@[invalid/path?token=SECRET#PRIVATE"
        label = ImageLoader.describe(raw)
        self.assertEqual(label, "https_url(invalid)")
        self.assertNotIn("password", label)
        self.assertNotIn("SECRET", label)

    def test_data_and_bare_base64_bodies_are_never_returned(self) -> None:
        body = "SUPERSECRETBASE64BODY"
        data_label = ImageLoader.describe(f"data:image/png;base64,{body}")
        bare_label = ImageLoader.describe(body)
        short_label = ImageLoader.describe("YWJj")
        self.assertEqual(data_label, f"data_url(len={len(body)})")
        self.assertEqual(bare_label, f"base64(len={len(body)})")
        self.assertEqual(short_label, "base64(len=4)")
        self.assertNotIn(body, data_label)
        self.assertNotIn(body, bare_label)
        self.assertNotIn("YWJj", short_label)

    def test_file_label_preserves_readable_key_and_escapes_controls(self) -> None:
        label = ImageLoader.describe(File("b", "//a b/café 😀\n.png"))
        self.assertIn("//a b/café 😀", label)
        self.assertIn("\\n.png", label)
        self.assertNotIn("\n.png", label)

    def test_non_string_and_empty_labels(self) -> None:
        self.assertEqual(ImageLoader.describe(None), "none")
        self.assertEqual(ImageLoader.describe(b"bytes"), "bytes")
        self.assertEqual(ImageLoader.describe("  "), "empty")


class LoggingRedactionTests(unittest.IsolatedAsyncioTestCase):
    async def test_network_log_has_type_and_redacted_description_only(self) -> None:
        url = "https://user:password@example.test/image.png?sig=SECRET#PRIVATE"
        request = httpx.Request("GET", url)
        error = httpx.ConnectError(f"failed to fetch {url}", request=request)
        client = FakeHTTPClient(error=error)
        loader = ImageLoader(FakeConnection())

        with mock.patch("src.images.httpx.AsyncClient", return_value=client):
            with self.assertLogs("src.images", level="WARNING") as logs:
                with self.assertRaises(ImageFetchError):
                    await loader.load(url)

        message = "\n".join(logs.output)
        self.assertIn("ConnectError", message)
        self.assertIn("https://example.test/image.png", message)
        for secret in ("user", "password", "sig=SECRET", "SECRET", "PRIVATE"):
            self.assertNotIn(secret, message)


if __name__ == "__main__":
    unittest.main()
