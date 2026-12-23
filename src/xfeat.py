"""Standalone XFeat local-feature reranking and geometric verification.

Torch, NumPy, and OpenCV are imported lazily. The public result contract contains
only scalar match diagnostics; tensors, coordinates, and homographies stay here.
See ``XFEAT_UPSTREAM.md`` for the reviewed source revision and matching defaults.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.preprocess import open_image

REVIEWED_XFEAT_REF = "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
_SPARSE_MIN_COSSIM = -1.0


@dataclass
class XFeatCandidate:
    id: str
    image: bytes | None


@dataclass
class XFeatCandidateResult:
    id: str
    status: str
    matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0


class XFeatError(RuntimeError):
    """A global XFeat loading or query failure."""


class XFeatTimeout(TimeoutError):
    """The rerank deadline expired or its cooperative cancellation was set."""


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _positive_float(value: object, name: str) -> float:
    result = float(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _as_numpy(value):
    """Convert torch-like values without importing torch into this module."""
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class XFeatAdapter:
    """One loaded XFeat model plus the geometry settings for batch reranking."""

    def __init__(
        self,
        model,
        settings,
        *,
        cv2_module=None,
        torch_module=None,
    ):
        self.model = model
        self.max_keypoints = _positive_int(
            getattr(settings, "xfeat_max_keypoints", 4096),
            "xfeat_max_keypoints",
        )
        self.max_image_side = _positive_int(
            getattr(settings, "xfeat_max_image_side", 1024),
            "xfeat_max_image_side",
        )
        self.ransac_threshold = _positive_float(
            getattr(settings, "xfeat_ransac_threshold", 3.0),
            "xfeat_ransac_threshold",
        )
        self._cv2 = cv2_module
        self._torch = torch_module

    def _prepare_image(self, data: bytes):
        """Decode to RGB and only shrink an over-sized longest side."""
        from PIL import Image

        image = open_image(data)
        if image.mode != "RGB":
            image = image.convert("RGB")
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError("image has an empty dimension")
        longest = max(width, height)
        if longest <= self.max_image_side:
            return image
        scale = self.max_image_side / longest
        resized = (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        )
        return image.resize(resized, Image.Resampling.BICUBIC)

    def _image_tensor(self, image):
        """PIL RGB -> CPU float32 BCHW in [0, 1], without ImageNet scaling."""
        import numpy as np

        if self._torch is None:
            import torch

            self._torch = torch
        array = np.asarray(image, dtype=np.float32) / 255.0
        return self._torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

    def _detect(self, tensor):
        output = self.model.detectAndCompute(tensor, top_k=self.max_keypoints)
        if not isinstance(output, (list, tuple)) or len(output) != 1:
            raise RuntimeError("XFeat detectAndCompute must return one batch item")
        features = output[0]
        if not isinstance(features, dict):
            raise RuntimeError("XFeat feature output must be a dictionary")
        return features

    @staticmethod
    def _keypoints(features):
        import numpy as np

        try:
            points = _as_numpy(features["keypoints"]).astype(np.float32, copy=False)
            descriptors = features["descriptors"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError("XFeat output lacks keypoints/descriptors") from exc
        if points.ndim != 2 or points.shape[1] != 2:
            raise RuntimeError("XFeat keypoints must have shape (N, 2)")
        if len(descriptors) != len(points):
            raise RuntimeError("XFeat keypoint/descriptor counts differ")
        if not np.all(np.isfinite(points)):
            raise RuntimeError("XFeat returned non-finite keypoints")
        return points

    def _match_points(self, query_features, query_points, candidate_features):
        import numpy as np

        candidate_points = self._keypoints(candidate_features)
        if len(query_points) == 0 or len(candidate_points) == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty(
                (0, 2), dtype=np.float32
            )

        # match_xfeat's pinned high-level default is min_cossim=-1: MNN only.
        idx0, idx1 = self.model.match(
            query_features["descriptors"],
            candidate_features["descriptors"],
            min_cossim=_SPARSE_MIN_COSSIM,
        )
        idx0 = _as_numpy(idx0).reshape(-1).astype(np.int64, copy=False)
        idx1 = _as_numpy(idx1).reshape(-1).astype(np.int64, copy=False)
        if len(idx0) != len(idx1):
            raise RuntimeError("XFeat matcher returned misaligned indices")
        return query_points[idx0], candidate_points[idx1]

    def _verify(self, query_points, candidate_points, matches: int):
        """Return status/inliers/ratio without exposing geometry to callers."""
        import numpy as np

        if self._cv2 is None:
            import cv2

            self._cv2 = cv2
        method = getattr(self._cv2, "USAC_MAGSAC", self._cv2.RANSAC)
        homography, mask = self._cv2.findHomography(
            query_points,
            candidate_points,
            method,
            self.ransac_threshold,
        )
        try:
            if homography is None or mask is None:
                return "not_verified", 0, 0.0
            h = np.asarray(homography, dtype=np.float64)
            mask_values = np.asarray(mask).reshape(-1)
            if (
                h.shape != (3, 3)
                or not np.all(np.isfinite(h))
                or mask_values.size == 0
                or mask_values.size != matches
                or not np.all(np.isfinite(mask_values))
            ):
                return "not_verified", 0, 0.0
        except (TypeError, ValueError):
            return "not_verified", 0, 0.0

        inliers = int(np.count_nonzero(mask_values))
        return "verified", inliers, inliers / matches

    def _candidate_result(
        self,
        candidate: XFeatCandidate,
        query_features,
        query_points,
    ) -> XFeatCandidateResult:
        if not candidate.image:
            return XFeatCandidateResult(candidate.id, "no_image")

        try:
            image = self._prepare_image(candidate.image)
        except Exception:
            return XFeatCandidateResult(candidate.id, "decode_error")

        matches = 0
        try:
            features = self._detect(self._image_tensor(image))
            matched_query, matched_candidate = self._match_points(
                query_features, query_points, features
            )
            matches = len(matched_query)
            if matches < 4:
                return XFeatCandidateResult(
                    candidate.id, "too_few_matches", matches=matches
                )
            status, inliers, ratio = self._verify(
                matched_query, matched_candidate, matches
            )
            return XFeatCandidateResult(
                candidate.id,
                status,
                matches=matches,
                inliers=inliers,
                inlier_ratio=ratio,
            )
        except Exception:
            return XFeatCandidateResult(candidate.id, "error", matches=matches)

    @staticmethod
    def _check_control(cancelled: Callable[[], bool], deadline: float) -> None:
        if cancelled():
            raise XFeatTimeout("XFeat rerank cancelled")
        if time.monotonic() >= deadline:
            raise XFeatTimeout("XFeat rerank deadline exceeded")

    def rerank_batch(
        self,
        query_image: bytes,
        candidates: Sequence[XFeatCandidate],
        *,
        cancelled: Callable[[], bool],
        deadline: float,
    ) -> list[XFeatCandidateResult]:
        """Rerank in input order, raising only for global failure/timeout.

        Native model/OpenCV calls are not interruptible; control is checked
        before and after query extraction and around every candidate.
        """
        self._check_control(cancelled, deadline)
        if not candidates:
            return []

        try:
            image = self._prepare_image(query_image)
            query_features = self._detect(self._image_tensor(image))
            query_points = self._keypoints(query_features)
        except Exception as exc:
            raise XFeatError("XFeat query preprocessing/extraction failed") from exc
        self._check_control(cancelled, deadline)

        results: list[XFeatCandidateResult] = []
        for candidate in candidates:
            self._check_control(cancelled, deadline)
            results.append(
                self._candidate_result(candidate, query_features, query_points)
            )
            self._check_control(cancelled, deadline)
        return results


def load_xfeat(settings, device: str) -> XFeatAdapter:
    """Lazily load pinned torch-hub XFeat and OpenCV on the requested device."""
    repo = str(getattr(settings, "xfeat_repo", "verlab/accelerated_features")).strip()
    ref = str(getattr(settings, "xfeat_ref", "") or "").strip()
    if not repo or ":" in repo:
        raise XFeatError("xfeat_repo must be an owner/repository without a ref")
    if len(ref) != 40 or any(char not in "0123456789abcdefABCDEF" for char in ref):
        raise XFeatError("xfeat_ref must be a full immutable 40-hex commit ID")
    try:
        max_keypoints = _positive_int(
            getattr(settings, "xfeat_max_keypoints", 4096),
            "xfeat_max_keypoints",
        )
        _positive_int(
            getattr(settings, "xfeat_max_image_side", 1024),
            "xfeat_max_image_side",
        )
        _positive_float(
            getattr(settings, "xfeat_ransac_threshold", 3.0),
            "xfeat_ransac_threshold",
        )
    except (TypeError, ValueError) as exc:
        raise XFeatError("Invalid XFeat settings") from exc

    try:
        import cv2
        import torch

        requested_device = torch.device(device)
        original_cuda_probe = torch.cuda.is_available
        force_cpu = requested_device.type == "cpu"
        if force_cpu:
            # Upstream reads this probe in its constructor; .to() happens later.
            torch.cuda.is_available = lambda: False
        try:
            model = torch.hub.load(
                f"{repo}:{ref}",
                "XFeat",
                pretrained=True,
                top_k=max_keypoints,
                trust_repo=True,
                skip_validation=True,
            )
        finally:
            if force_cpu:
                torch.cuda.is_available = original_cuda_probe
        model = model.to(requested_device)
        model.dev = requested_device
        model.eval()
        return XFeatAdapter(
            model,
            settings,
            cv2_module=cv2,
            torch_module=torch,
        )
    except XFeatError:
        raise
    except Exception as exc:
        raise XFeatError(f"Failed to load XFeat from {repo}@{ref}") from exc
