"""Deterministic synthetic tests plus opt-in real-model XFeat integration."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image, ImageDraw

from src.xfeat import (
    REVIEWED_XFEAT_REF,
    XFeatAdapter,
    XFeatCandidate,
    XFeatCandidateResult,
    XFeatError,
    XFeatTimeout,
    load_xfeat,
)


def _settings(**overrides):
    values = dict(
        xfeat_repo="verlab/accelerated_features",
        xfeat_ref=REVIEWED_XFEAT_REF,
        xfeat_max_keypoints=4096,
        xfeat_max_image_side=100,
        xfeat_ransac_threshold=3.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _png(width=64, height=48, color=(30, 60, 90), mode="RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _image_bytes(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _textured_scene(seed: int):
    """Build a deterministic, feature-rich planar scene without fixture downloads."""
    import numpy as np

    rng = np.random.default_rng(seed)
    coarse = rng.integers(32, 224, size=(30, 40, 3), dtype=np.uint8)
    image = Image.fromarray(coarse, "RGB").resize((480, 360), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 471, 351), outline=(238, 238, 228), width=6)
    for row in range(3):
        for column in range(5):
            left = 30 + column * 86 + int(rng.integers(-7, 8))
            top = 26 + row * 100 + int(rng.integers(-6, 7))
            right = left + 64 + int(rng.integers(-4, 5))
            bottom = top + 72 + int(rng.integers(-4, 5))
            color = tuple(int(value) for value in rng.integers(35, 220, size=3))
            draw.rectangle(
                (left, top, right, bottom),
                fill=color,
                outline=(20, 25, 30),
                width=3,
            )
            draw.line(
                ((left + right) // 2, top, (left + right) // 2, bottom),
                fill=(225, 225, 215),
                width=2,
            )
            draw.line(
                (left, (top + bottom) // 2, right, (top + bottom) // 2),
                fill=(25, 30, 35),
                width=2,
            )
    for _ in range(90):
        x = int(rng.integers(14, 450))
        y = int(rng.integers(14, 340))
        dx = int(rng.integers(-14, 15))
        dy = int(rng.integers(-14, 15))
        color = tuple(int(value) for value in rng.integers(0, 256, size=3))
        draw.line((x, y, x + dx, y + dy), fill=color, width=2)
    pixels = np.asarray(image).astype(np.int16)
    grain = rng.integers(-10, 11, size=pixels.shape, dtype=np.int16)
    return Image.fromarray(np.clip(pixels + grain, 0, 255).astype(np.uint8), "RGB")


def _features(points):
    import torch

    count = len(points)
    return {
        "keypoints": torch.tensor(points, dtype=torch.float32).reshape(count, 2),
        "scores": torch.ones(count),
        "descriptors": torch.ones((count, 4), dtype=torch.float32),
    }


def _points(count=4):
    return [(float(i * 5), float(i * 3)) for i in range(count)]


def _indices(count=4):
    import torch

    indices = torch.arange(count)
    return indices, indices.clone()


class FakeModel:
    def __init__(self, outputs, match_results=()):
        self.outputs = list(outputs)
        self.match_results = list(match_results)
        self.detect_calls = []
        self.match_calls = []

    def detectAndCompute(self, tensor, top_k=None):
        index = len(self.detect_calls)
        self.detect_calls.append((tensor.detach().clone(), top_k))
        outcome = self.outputs[index]
        if isinstance(outcome, Exception):
            raise outcome
        return [outcome]

    def match(self, query_descriptors, candidate_descriptors, min_cossim):
        index = len(self.match_calls)
        self.match_calls.append((query_descriptors, candidate_descriptors, min_cossim))
        outcome = self.match_results[index]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeCV2:
    RANSAC = 0

    def __init__(self, responses=(), *, usac=True):
        if usac:
            self.USAC_MAGSAC = 8
        self.responses = list(responses)
        self.calls = []

    def findHomography(self, query_points, candidate_points, method, threshold):
        import numpy as np

        index = len(self.calls)
        self.calls.append(
            (query_points.copy(), candidate_points.copy(), method, threshold)
        )
        if index < len(self.responses):
            response = self.responses[index]
        else:
            response = (
                np.eye(3, dtype=np.float64),
                np.ones((len(query_points), 1), dtype=np.uint8),
            )
        if isinstance(response, Exception):
            raise response
        return response


def _adapter(outputs, match_results=(), *, cv2=None, settings=None):
    model = FakeModel(outputs, match_results)
    adapter = XFeatAdapter(
        model,
        settings or _settings(),
        cv2_module=cv2 if cv2 is not None else FakeCV2(),
    )
    return adapter, model


def _rerank(adapter, candidates, image=None):
    return adapter.rerank_batch(
        image if image is not None else _png(),
        candidates,
        cancelled=lambda: False,
        deadline=time.monotonic() + 30.0,
    )


class PublicContractTests(unittest.TestCase):
    def test_result_defaults_and_no_geometry_fields(self):
        result = XFeatCandidateResult("view:1", "too_few_matches")
        self.assertEqual(
            result,
            XFeatCandidateResult("view:1", "too_few_matches", 0, 0, 0.0),
        )
        self.assertEqual(
            set(result.__dataclass_fields__),
            {"id", "status", "matches", "inliers", "inlier_ratio"},
        )

    def test_module_import_does_not_import_heavy_backends(self):
        root = Path(__file__).resolve().parents[1]
        script = (
            "import sys; import src.xfeat; "
            "assert 'torch' not in sys.modules; "
            "assert 'cv2' not in sys.modules; "
            "assert 'modules.xfeat' not in sys.modules"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class PreprocessingTests(unittest.TestCase):
    def test_rgb_aspect_preserving_downscale_and_no_upscale(self):
        query_features = _features([])
        candidate_features = _features([])
        adapter, model = _adapter(
            [query_features, candidate_features],
            settings=_settings(xfeat_max_keypoints=17, xfeat_max_image_side=100),
        )
        query = _png(200, 80, color=(255, 0, 0))
        candidate = _png(40, 20, color=(0, 128, 255, 100), mode="RGBA")

        results = _rerank(
            adapter, [XFeatCandidate("candidate", candidate)], image=query
        )

        self.assertEqual(results[0].status, "too_few_matches")
        self.assertEqual(len(model.detect_calls), 2)
        query_tensor, query_top_k = model.detect_calls[0]
        candidate_tensor, candidate_top_k = model.detect_calls[1]
        self.assertEqual(tuple(query_tensor.shape), (1, 3, 40, 100))
        self.assertEqual(tuple(candidate_tensor.shape), (1, 3, 20, 40))
        self.assertEqual((query_top_k, candidate_top_k), (17, 17))
        self.assertEqual(query_tensor.dtype, candidate_tensor.dtype)
        self.assertTrue(torch_is_float32(query_tensor))
        self.assertEqual(query_tensor[0, :, 0, 0].tolist(), [1.0, 0.0, 0.0])
        candidate_pixel = candidate_tensor[0, :, 0, 0].tolist()
        self.assertAlmostEqual(candidate_pixel[0], 0.0)
        self.assertAlmostEqual(candidate_pixel[1], 128.0 / 255.0)
        self.assertAlmostEqual(candidate_pixel[2], 1.0)


def torch_is_float32(tensor):
    import torch

    return tensor.dtype == torch.float32


class RerankTests(unittest.TestCase):
    def test_query_extracted_once_and_results_preserve_input_order(self):
        query = _features(_points())
        candidate_features = [_features(_points()) for _ in range(3)]
        cv2 = FakeCV2()
        adapter, model = _adapter(
            [query, *candidate_features],
            [_indices(), _indices(), _indices()],
            cv2=cv2,
        )
        candidates = [XFeatCandidate(key, _png()) for key in ("c", "a", "b")]

        results = _rerank(adapter, candidates)

        self.assertEqual([result.id for result in results], ["c", "a", "b"])
        self.assertTrue(all(result.status == "verified" for result in results))
        self.assertEqual(len(model.detect_calls), 4)  # one query + three candidates
        self.assertEqual(len(model.match_calls), 3)
        for index, call in enumerate(model.match_calls):
            self.assertIs(call[0], query["descriptors"])
            self.assertIs(call[1], candidate_features[index]["descriptors"])
            self.assertEqual(call[2], -1.0)

    def test_fewer_than_four_matches_skips_homography(self):
        cv2 = FakeCV2()
        adapter, _ = _adapter(
            [_features(_points(3)), _features(_points(3))],
            [_indices(3)],
            cv2=cv2,
        )

        result = _rerank(adapter, [XFeatCandidate("few", _png())])[0]

        self.assertEqual(result.status, "too_few_matches")
        self.assertEqual(result.matches, 3)
        self.assertEqual((result.inliers, result.inlier_ratio), (0, 0.0))
        self.assertEqual(cv2.calls, [])

    def test_mask_derives_inliers_ratio_and_usac_threshold(self):
        import numpy as np

        cv2 = FakeCV2(
            [(np.eye(3), np.array([[1], [0], [1], [128], [0]], dtype=np.uint8))]
        )
        adapter, _ = _adapter(
            [_features(_points(5)), _features(_points(5))],
            [_indices(5)],
            cv2=cv2,
            settings=_settings(xfeat_ransac_threshold=4.5),
        )

        result = _rerank(adapter, [XFeatCandidate("mask", _png())])[0]

        self.assertEqual(result.status, "verified")
        self.assertEqual((result.matches, result.inliers), (5, 3))
        self.assertAlmostEqual(result.inlier_ratio, 0.6)
        self.assertEqual(cv2.calls[0][2], cv2.USAC_MAGSAC)
        self.assertEqual(cv2.calls[0][3], 4.5)

    def test_ransac_fallback_when_usac_is_unavailable(self):
        cv2 = FakeCV2(usac=False)
        adapter, _ = _adapter(
            [_features(_points()), _features(_points())],
            [_indices()],
            cv2=cv2,
        )

        result = _rerank(adapter, [XFeatCandidate("fallback", _png())])[0]

        self.assertEqual(result.status, "verified")
        self.assertEqual(cv2.calls[0][2], cv2.RANSAC)

    def test_empty_or_invalid_homography_or_mask_is_not_verified(self):
        import numpy as np

        valid_mask = np.ones((4, 1), dtype=np.uint8)
        cases = (
            (None, valid_mask),
            (np.empty((0, 0)), valid_mask),
            (np.full((3, 3), np.nan), valid_mask),
            (np.eye(2), valid_mask),
            (np.eye(3), None),
            (np.eye(3), np.empty((0, 1))),
            (np.eye(3), np.ones((3, 1))),
        )
        for homography, mask in cases:
            with self.subTest(
                homography_shape=getattr(homography, "shape", None),
                mask_shape=getattr(mask, "shape", None),
            ):
                cv2 = FakeCV2([(homography, mask)])
                adapter, _ = _adapter(
                    [_features(_points()), _features(_points())],
                    [_indices()],
                    cv2=cv2,
                )
                result = _rerank(adapter, [XFeatCandidate("invalid", _png())])[0]
                self.assertEqual(result.status, "not_verified")
                self.assertEqual(result.matches, 4)
                self.assertEqual((result.inliers, result.inlier_ratio), (0, 0.0))

    def test_missing_and_malformed_candidates_do_not_abort_batch(self):
        query = _features(_points())
        good = _features(_points())
        cv2 = FakeCV2([RuntimeError("candidate homography")])
        adapter, model = _adapter(
            [query, RuntimeError("candidate detect"), good, good, good],
            [RuntimeError("candidate match"), _indices(), _indices()],
            cv2=cv2,
        )
        candidates = [
            XFeatCandidate("none", None),
            XFeatCandidate("empty", b""),
            XFeatCandidate("decode", b"not an image"),
            XFeatCandidate("detect", _png()),
            XFeatCandidate("match", _png()),
            XFeatCandidate("geometry", _png()),
            XFeatCandidate("good", _png()),
        ]

        results = _rerank(adapter, candidates)

        self.assertEqual(
            [(result.id, result.status) for result in results],
            [
                ("none", "no_image"),
                ("empty", "no_image"),
                ("decode", "decode_error"),
                ("detect", "error"),
                ("match", "error"),
                ("geometry", "error"),
                ("good", "verified"),
            ],
        )
        self.assertEqual(results[5].matches, 4)
        self.assertEqual((results[5].inliers, results[5].inlier_ratio), (0, 0.0))
        self.assertEqual(len(model.detect_calls), 5)
        self.assertEqual(len(model.match_calls), 3)
        self.assertEqual(len(cv2.calls), 2)

    def test_query_decode_and_extraction_failures_are_global(self):
        for query, outputs in (
            (b"not an image", []),
            (_png(), [RuntimeError("query failed")]),
        ):
            with self.subTest(outputs=outputs):
                adapter, model = _adapter(outputs)
                with self.assertRaises(XFeatError):
                    _rerank(
                        adapter,
                        [XFeatCandidate("candidate", _png())],
                        image=query,
                    )
                self.assertEqual(model.match_calls, [])

    def test_deadline_is_checked_between_candidates(self):
        adapter, model = _adapter(
            [_features(_points()), _features(_points()), _features(_points())],
            [_indices(), _indices()],
        )
        candidates = [XFeatCandidate("first", _png()), XFeatCandidate("second", _png())]
        # Start, post-query, pre-first, then post-first/pre-second boundary.
        with mock.patch("src.xfeat.time.monotonic", side_effect=[0.0, 0.0, 0.0, 11.0]):
            with self.assertRaises(XFeatTimeout):
                adapter.rerank_batch(
                    _png(),
                    candidates,
                    cancelled=lambda: False,
                    deadline=10.0,
                )
        self.assertEqual(len(model.detect_calls), 2)
        self.assertEqual(len(model.match_calls), 1)

    def test_expired_deadline_and_cancellation_prevent_query_extraction(self):
        for cancelled, deadline in (
            (lambda: False, time.monotonic() - 1.0),
            (lambda: True, time.monotonic() + 30.0),
        ):
            with self.subTest(cancelled=cancelled()):
                adapter, model = _adapter([])
                with self.assertRaises(XFeatTimeout):
                    adapter.rerank_batch(
                        _png(),
                        [XFeatCandidate("candidate", _png())],
                        cancelled=cancelled,
                        deadline=deadline,
                    )
                self.assertEqual(model.detect_calls, [])

    def test_empty_batch_does_no_model_work(self):
        adapter, model = _adapter([])
        self.assertEqual(
            _rerank(adapter, []),
            [],
        )
        self.assertEqual(model.detect_calls, [])


class LoaderTests(unittest.TestCase):
    def test_pinned_hub_entry_and_forced_cpu(self):
        import torch

        settings = _settings(xfeat_max_keypoints=123)
        probes = []

        class FakeLoadedModel:
            def __init__(self):
                self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.to_calls = []
                self.eval_calls = 0

            def to(self, device):
                self.to_calls.append(device)
                return self

            def eval(self):
                self.eval_calls += 1
                return self

        loaded = FakeLoadedModel()

        def fake_hub_load(repo, entry, **kwargs):
            probes.append(torch.cuda.is_available())
            loaded.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            return loaded

        original_probe = torch.cuda.is_available
        fake_cv2 = FakeCV2()
        with (
            mock.patch.object(torch.hub, "load", side_effect=fake_hub_load) as hub_load,
            mock.patch.dict(sys.modules, {"cv2": fake_cv2}),
        ):
            adapter = load_xfeat(settings, "cpu")

        self.assertIs(adapter.model, loaded)
        self.assertEqual(probes, [False])
        self.assertIs(torch.cuda.is_available, original_probe)
        self.assertEqual(loaded.dev, torch.device("cpu"))
        self.assertEqual(loaded.to_calls, [torch.device("cpu")])
        self.assertEqual(loaded.eval_calls, 1)
        hub_load.assert_called_once_with(
            f"verlab/accelerated_features:{REVIEWED_XFEAT_REF}",
            "XFeat",
            pretrained=True,
            top_k=123,
            trust_repo=True,
            skip_validation=True,
        )

    def test_non_commit_refs_fail_before_backend_imports(self):
        root = Path(__file__).resolve().parents[1]
        invalid_refs = (None, "", "main", "master", "v0.1", "deadbeef", "g" * 40)
        script = f"""
import sys
from types import SimpleNamespace
from src.xfeat import XFeatError, load_xfeat
for ref in {invalid_refs!r}:
    settings = SimpleNamespace(
        xfeat_repo="verlab/accelerated_features",
        xfeat_ref=ref,
    )
    try:
        load_xfeat(settings, "cpu")
    except XFeatError as exc:
        assert "40-hex" in str(exc)
    else:
        raise AssertionError(f"accepted invalid ref: {{ref!r}}")
assert "torch" not in sys.modules
assert "cv2" not in sys.modules
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_hub_failure_is_global_error(self):
        import torch

        with (
            mock.patch.object(
                torch.hub, "load", side_effect=RuntimeError("hub unavailable")
            ),
            mock.patch.dict(sys.modules, {"cv2": FakeCV2()}),
        ):
            with self.assertRaises(XFeatError) as raised:
                load_xfeat(_settings(), "cpu")
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)


@unittest.skipUnless(
    os.environ.get("EMBED_REAL_XFEAT") == "1",
    "set EMBED_REAL_XFEAT=1 to run pinned XFeat weight integration tests",
)
class RealXFeatIntegrationTest(unittest.TestCase):
    """Opt-in real-model checks; may download source/weights into TORCH_HOME."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.adapter = load_xfeat(
                _settings(xfeat_max_image_side=640),
                "cpu",
            )
        except Exception as exc:
            raise unittest.SkipTest(f"real XFeat unavailable: {exc}") from exc

        scene = _textured_scene(seed=7)
        different_scene = _textured_scene(seed=29)
        cls.query = _image_bytes(scene)
        cls.same = cls.query
        cls.crop = _image_bytes(
            scene.crop((48, 32, 432, 320)).resize(scene.size, Image.Resampling.BICUBIC)
        )
        cls.viewpoint = _image_bytes(
            scene.transform(
                scene.size,
                Image.Transform.QUAD,
                (28, 20, 12, 330, 454, 344, 462, 18),
                resample=Image.Resampling.BICUBIC,
            )
        )
        import numpy as np

        illumination = np.asarray(scene, dtype=np.float32) / 255.0
        illumination = illumination**0.65 * np.array([0.82, 0.95, 1.08])
        cls.illumination = _image_bytes(
            Image.fromarray(
                np.clip(illumination * 255.0 + 4.0, 0, 255).astype(np.uint8),
                "RGB",
            )
        )
        cls.different = _image_bytes(different_scene)
        cls.textureless = _image_bytes(Image.new("RGB", scene.size, (128, 128, 128)))

    def test_scene_evidence_order_and_candidate_statuses(self):
        candidates = [
            XFeatCandidate("same", self.same),
            XFeatCandidate("crop", self.crop),
            XFeatCandidate("viewpoint", self.viewpoint),
            XFeatCandidate("illumination", self.illumination),
            XFeatCandidate("different", self.different),
            XFeatCandidate("textureless", self.textureless),
            XFeatCandidate("malformed", b"not an image"),
        ]
        results = self.adapter.rerank_batch(
            self.query,
            candidates,
            cancelled=lambda: False,
            deadline=time.monotonic() + 600.0,
        )
        by_id = {result.id: result for result in results}

        self.assertEqual(
            [result.id for result in results],
            [candidate.id for candidate in candidates],
        )
        positive_ids = ("same", "crop", "viewpoint", "illumination")
        for candidate_id in positive_ids:
            with self.subTest(candidate=candidate_id):
                result = by_id[candidate_id]
                self.assertEqual(result.status, "verified")
                self.assertGreaterEqual(result.matches, 4)
                self.assertGreater(result.inliers, 0)
                self.assertGreater(result.inliers, by_id["different"].inliers)
                self.assertGreater(
                    result.inlier_ratio,
                    by_id["different"].inlier_ratio,
                )
                self.assertGreater(result.inliers, by_id["textureless"].inliers)

        self.assertIn(
            by_id["textureless"].status,
            {"too_few_matches", "not_verified"},
        )
        self.assertEqual(by_id["textureless"].inliers, 0)
        self.assertEqual(by_id["malformed"].status, "decode_error")
        self.assertEqual(
            (
                by_id["malformed"].matches,
                by_id["malformed"].inliers,
                by_id["malformed"].inlier_ratio,
            ),
            (0, 0, 0.0),
        )


if __name__ == "__main__":
    unittest.main()
