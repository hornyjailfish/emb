"""Shared Pydantic request models and internal data contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, StrictInt

__all__ = [
    "EncodeRequest",
    "EncodedQuery",
    "GenerateItem",
    "GenerateRequest",
    "SearchRequest",
    "VprEncodeRequest",
]


class VprEncodeRequest(BaseModel):
    """Sync MegaLoc descriptor for one image."""

    image_url: str
    # squash | letterbox | center_crop — omit to use settings.vpr_transform
    transform: str | None = None


class EncodeRequest(BaseModel):
    """Root ``/encode`` body — image required."""

    image_url: str | None = None
    transform: str | None = None


class GenerateItem(BaseModel):
    """One async generate task (object form).

    ``id`` is the SSE /tasks key. Free-form ids need ``image_url`` and stay
    in-memory only. ``marker_views:...`` ids UPSERT ``embeddings.embedding``
    and mirror ``embedding_queue``; ``image_url`` is optional then (loaded from
    the record when omitted).
    """

    id: str
    image_url: str | None = None


class GenerateRequest(BaseModel):
    """Queue VPR embeds. Item form may be a bare record-id string or an object."""

    items: list[str | GenerateItem]
    transform: str | None = None


class SearchRequest(BaseModel):
    """Cosine VPR search over a registered target.

    Image-only query vs ``embeddings.embedding``. ``top_k`` is the number of
    **views** kept after cosine ranking (then collapsed onto parents).
    Parent score is ``max(sim) + α·log(1+n_views)`` (α = ``VIEW_COUNT_ALPHA``).
    ``filters`` keys depend on the target (markers*: ``level``).

    ``min_score`` is **soft-deprecated**: optional server-side view noise floor
    only (default ``0`` = off for typical scores). Prefer wide ``top_k`` +
    level filters here and threshold scores on the client. Do not treat it as
    relevance/confidence.
    """

    target: str = "markers"
    image_url: str | None = None
    top_k: int = 10
    # Soft-deprecated via description + OpenAPI `deprecated` (not
    # Field(deprecated=True) — that emits DeprecationWarning on every request).
    min_score: float = Field(
        default=0.0,
        description=(
            "SOFT-DEPRECATED optional view cosine noise floor before top_k. "
            "Default 0 (off for typical VPR scores). Prefer top_k + client-side "
            "score filtering; not a relevance/confidence gate. Retained for a "
            "possible server noise floor when the gallery is large."
        ),
        json_schema_extra={"deprecated": True},
    )
    filters: dict[str, Any] | None = None
    # Opt-in response metadata for visual clients; does not load candidate bytes.
    include_images: bool = False
    rerank: bool = False
    rerank_candidate_k: StrictInt | None = None


@dataclass
class EncodedQuery:
    """Loaded query image bytes and their MegaLoc descriptor."""

    image: bytes
    embedding: list[float]
