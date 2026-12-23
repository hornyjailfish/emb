"""Synthetic tests for extracted helpers (no DB, no model)."""

import unittest

from surrealdb import File, RecordID
from surrealdb.errors import InvalidRecordIdError

from src.embedding_store import _marker_view_key, _queue_rid
from src.http import _safe_path_segment
from src.ids import parse_record_id, record_key
from src.images import (
    ImageLoader,
    InvalidImageReference,
    _as_file,
    _decode_data_url,
    _decode_raw_base64,
)
from src.worker import _to_list


class ToListTests(unittest.TestCase):
    def test_none_is_empty(self):
        self.assertEqual(_to_list(None), [])

    def test_list_becomes_floats(self):
        self.assertEqual(_to_list([1, 2, 3]), [1.0, 2.0, 3.0])

    def test_tolist_object(self):
        class Vec:
            def tolist(self):
                return [1, 2, 3]

        self.assertEqual(_to_list(Vec()), [1.0, 2.0, 3.0])


class AsFileTests(unittest.TestCase):
    def test_native_passthrough(self):
        f = File("images", "/a.png")
        self.assertIs(_as_file(f), f)

    def test_string_forms(self):
        self.assertEqual(_as_file("bkt:/path/img.png"), File("bkt", "/path/img.png"))
        self.assertEqual(_as_file("bkt://path"), File("bkt", "//path"))
        self.assertEqual(_as_file('f"bkt:/path"'), File("bkt", "/path"))

    def test_data_url_is_not_a_file(self):
        self.assertIsNone(_as_file("data:image/jpeg;base64,AAAA"))
        self.assertIsNone(_as_file("data:image/png;base64,iVBOR"))

    def test_http_and_junk(self):
        self.assertIsNone(_as_file("http://x/y.png"))
        self.assertIsNone(_as_file("plain"))
        self.assertIsNone(_as_file(None))
        self.assertIsNone(_as_file(123))


class SafePathSegmentTests(unittest.TestCase):
    def test_valid(self):
        self.assertTrue(_safe_path_segment("img-123.png"))
        self.assertTrue(_safe_path_segment("folder/sub"))

    def test_invalid(self):
        self.assertFalse(_safe_path_segment(""))
        self.assertFalse(_safe_path_segment('a"b'))
        self.assertFalse(_safe_path_segment("a\\b"))
        self.assertFalse(_safe_path_segment("a b"))
        self.assertFalse(_safe_path_segment("a\tb"))
        self.assertFalse(_safe_path_segment("a\nb"))


class ParseRecordIdTests(unittest.TestCase):
    def test_valid(self):
        rid = parse_record_id("marker_views:abc123")
        self.assertIsInstance(rid, RecordID)
        self.assertEqual(str(rid), "marker_views:abc123")

    def test_digit_leading_id_stays_bare(self):
        raw = "marker_views:1yhf83tq1chseep1ts1s"
        rid = parse_record_id(raw)
        self.assertEqual(rid.id, "1yhf83tq1chseep1ts1s")
        self.assertEqual(record_key(rid), raw)
        display = str(rid)
        self.assertTrue(display.startswith("marker_views:"))
        self.assertEqual(display[13], "⟨")
        self.assertEqual(display[-1], "⟩")
        self.assertNotEqual(rid.id, RecordID.parse(display).id)
        self.assertEqual(RecordID.parse(display).id, "⟨1yhf83tq1chseep1ts1s⟩")
        self.assertEqual(parse_record_id(display).id, "1yhf83tq1chseep1ts1s")
        self.assertEqual(parse_record_id(display), rid)

    def test_accepts_already_escaped_client_input(self):
        rid = parse_record_id("marker_views:⟨1yhf83tq1chseep1ts1s⟩")
        self.assertEqual(rid.id, "1yhf83tq1chseep1ts1s")
        self.assertEqual(record_key(rid), "marker_views:1yhf83tq1chseep1ts1s")

    def test_invalid_raises_sdk_error(self):
        with self.assertRaises(InvalidRecordIdError):
            parse_record_id("invalid")


class QueueRidTests(unittest.TestCase):
    def test_maps_marker_views_key_to_embedding_queue(self):
        self.assertEqual(
            str(_queue_rid("marker_views:abc123")), "embedding_queue:abc123"
        )

    def test_preserves_string_key(self):
        q = _queue_rid("marker_views:abc123")
        self.assertEqual(q.table_name, "embedding_queue")
        self.assertEqual(q.id, "abc123")

    def test_digit_leading_and_escaped_forms(self):
        bare = "marker_views:1yhf83tq1chseep1ts1s"
        escaped = "marker_views:⟨1yhf83tq1chseep1ts1s⟩"
        for source in (bare, escaped, str(RecordID.parse(bare))):
            with self.subTest(src=source.encode("unicode_escape")):
                q = _queue_rid(source)
                self.assertEqual(q.table_name, "embedding_queue")
                self.assertEqual(q.id, "1yhf83tq1chseep1ts1s")


class QueueRowKeyTests(unittest.TestCase):
    def test_from_data_field(self):
        key = _marker_view_key(
            {
                "id": RecordID("embedding_queue", "abc"),
                "data": RecordID("marker_views", "abc"),
            }
        )
        self.assertEqual(key, "marker_views:abc")

    def test_from_queue_id_fallback(self):
        key = _marker_view_key({"id": RecordID("embedding_queue", "xyz")})
        self.assertEqual(key, "marker_views:xyz")


class Base64ImageTests(unittest.TestCase):
    def _png_b64(self, w=64, h=48):
        import base64
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (w, h), (10, 20, 30)).save(buf, format="PNG")
        raw = buf.getvalue()
        return raw, base64.b64encode(raw).decode("ascii")

    def test_raw_base64(self):
        raw, b64 = self._png_b64()
        self.assertEqual(_decode_raw_base64(b64), raw)

    def test_data_url(self):
        raw, b64 = self._png_b64()
        self.assertEqual(_decode_data_url(f"data:image/png;base64,{b64}"), raw)

    def test_log_never_dumps_body(self):
        _, b64 = self._png_b64()
        label = ImageLoader.describe(b64)
        self.assertTrue(label.startswith("base64(len="))
        self.assertNotIn(b64[:32], label)
        data_label = ImageLoader.describe(f"data:image/jpeg;base64,{b64}")
        self.assertTrue(data_label.startswith("data_url("))
        self.assertNotIn(b64[:32], data_label)

    def test_rejects_garbage(self):
        with self.assertRaises(InvalidImageReference):
            _decode_raw_base64("not-base64!!!")
        with self.assertRaises(InvalidImageReference):
            _decode_raw_base64("draft:/x.png")


if __name__ == "__main__":
    unittest.main()
