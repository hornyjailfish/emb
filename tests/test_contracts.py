"""Schema and default tests for shared request/data contracts."""

from __future__ import annotations

import unittest
import warnings
from dataclasses import fields, is_dataclass
from typing import get_type_hints

from pydantic import ValidationError

from src.contracts import (
    EncodedQuery,
    EncodeRequest,
    GenerateItem,
    GenerateRequest,
    SearchRequest,
    VprEncodeRequest,
)


class EncodeContractTests(unittest.TestCase):
    def test_vpr_encode_requires_image_and_defaults_transform(self) -> None:
        with self.assertRaises(ValidationError):
            _ = VprEncodeRequest.model_validate({})

        request = VprEncodeRequest(image_url="bucket:/image.jpg")
        self.assertEqual(request.image_url, "bucket:/image.jpg")
        self.assertIsNone(request.transform)
        self.assertEqual(
            VprEncodeRequest.model_json_schema()["required"], ["image_url"]
        )

    def test_root_encode_fields_are_optional(self) -> None:
        self.assertEqual(
            EncodeRequest().model_dump(), {"image_url": None, "transform": None}
        )
        self.assertNotIn("required", EncodeRequest.model_json_schema())


class GenerateContractTests(unittest.TestCase):
    def test_item_requires_id_and_defaults_image_url(self) -> None:
        with self.assertRaises(ValidationError):
            _ = GenerateItem.model_validate({})

        item = GenerateItem(id="marker_views:abc")
        self.assertEqual(item.id, "marker_views:abc")
        self.assertIsNone(item.image_url)
        self.assertEqual(GenerateItem.model_json_schema()["required"], ["id"])

    def test_request_accepts_both_item_forms_and_defaults_transform(self) -> None:
        request = GenerateRequest.model_validate(
            {
                "items": [
                    "marker_views:abc",
                    {
                        "id": "free-form",
                        "image_url": "https://example.test/a.jpg",
                    },
                ]
            }
        )
        self.assertEqual(request.items[0], "marker_views:abc")
        parsed_item = request.items[1]
        if isinstance(parsed_item, GenerateItem):
            self.assertEqual(parsed_item.id, "free-form")
        else:
            self.fail("object item was not parsed as GenerateItem")
        self.assertIsNone(request.transform)
        self.assertEqual(GenerateRequest.model_json_schema()["required"], ["items"])


class SearchContractTests(unittest.TestCase):
    def test_defaults_include_disabled_rerank(self) -> None:
        self.assertEqual(
            SearchRequest().model_dump(),
            {
                "target": "markers",
                "image_url": None,
                "top_k": 10,
                "min_score": 0.0,
                "filters": None,
                "include_images": False,
                "rerank": False,
                "rerank_candidate_k": None,
            },
        )
        self.assertNotIn("required", SearchRequest.model_json_schema())

    def test_min_score_openapi_metadata_is_preserved(self) -> None:
        prop: dict[str, object] = SearchRequest.model_json_schema()["properties"][
            "min_score"
        ]
        self.assertEqual(prop["default"], 0.0)
        self.assertIs(prop["deprecated"], True)
        self.assertEqual(
            prop["description"],
            "SOFT-DEPRECATED optional view cosine noise floor before top_k. Default 0 (off for typical VPR scores). Prefer top_k + client-side score filtering; not a relevance/confidence gate. Retained for a possible server noise floor when the gallery is large.",
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            _ = SearchRequest(min_score=0.25)

    def test_rerank_schema_has_no_service_level_constraints(self) -> None:
        properties: dict[str, object] = SearchRequest.model_json_schema()["properties"]
        self.assertEqual(
            properties["rerank"],
            {"default": False, "title": "Rerank", "type": "boolean"},
        )
        self.assertEqual(
            properties["rerank_candidate_k"],
            {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "default": None,
                "title": "Rerank Candidate K",
            },
        )

    def test_rerank_candidate_k_requires_an_explicit_json_integer(self) -> None:
        for value in (True, "4", 4.0, 4.5):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    _ = SearchRequest(rerank_candidate_k=value)

        self.assertEqual(SearchRequest(rerank_candidate_k=4).rerank_candidate_k, 4)
        for value in ("4", 4.0):
            with self.subTest(top_k=value):
                self.assertEqual(SearchRequest(top_k=value).top_k, 4)

    def test_rerank_cross_field_rules_are_not_model_validation(self) -> None:
        ignored_candidate = SearchRequest(rerank=False, rerank_candidate_k=0)
        self.assertFalse(ignored_candidate.rerank)
        self.assertEqual(ignored_candidate.rerank_candidate_k, 0)

        undersized_candidate = SearchRequest(
            top_k=10, rerank=True, rerank_candidate_k=9
        )
        self.assertEqual(undersized_candidate.rerank_candidate_k, 9)

        oversized_candidate = SearchRequest(rerank=True, rerank_candidate_k=101)
        self.assertEqual(oversized_candidate.rerank_candidate_k, 101)


class EncodedQueryTests(unittest.TestCase):
    def test_contains_image_bytes_and_embedding(self) -> None:
        image = b"encoded-image"
        embedding = [0.25, -0.5]
        query = EncodedQuery(image=image, embedding=embedding)

        self.assertTrue(is_dataclass(EncodedQuery))
        self.assertEqual(
            [field.name for field in fields(EncodedQuery)], ["image", "embedding"]
        )
        self.assertEqual(
            get_type_hints(EncodedQuery),
            {"image": bytes, "embedding": list[float]},
        )
        self.assertIs(query.image, image)
        self.assertIs(query.embedding, embedding)


if __name__ == "__main__":
    _ = unittest.main()
