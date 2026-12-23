# VPR service client contract

The service accepts **images only**. MegaLoc produces the stored/searchable
8448-dimensional descriptor; optional XFeat reranking compares local image
features and never writes vectors or search artifacts to SurrealDB.

## Common inputs

`image_url` accepts one of:

- an HTTP(S) image URL;
- a `data:` URL or bare base64 image;
- a SurrealDB bucket reference such as `bucket:/key` (the service needs DB
  access). Bucket keys are case-sensitive and are not whitespace-normalized.

Record and task ids use the unescaped `table:raw_id` form, for example
`marker_views:abc` and `markers:abc`.

## Endpoints

| Endpoint                               | Purpose                                                                  |
| -------------------------------------- | ------------------------------------------------------------------------ |
| `POST /encode`, `POST /vpr/encode`     | Synchronously return `{embedding, dim, backend, transform, image_size}`. |
| `POST /generate`, `POST /vpr/generate` | Queue embeddings; returns HTTP 202 and accepted task ids.                |
| `GET /tasks/{id}`                      | Return task state; completed tasks include their descriptor.             |
| `GET /tasks`                           | List task states without full descriptors.                               |
| `GET /queue/stream`                    | SSE task lifecycle: `queued` → `processing` → `done` or `error`.         |
| `POST /search`                         | MegaLoc image search, optionally followed by XFeat reranking.            |
| `GET /search/targets`                  | List target/filter capabilities and `rerank_supported`.                  |
| `GET /health`                          | Report model, DB, queue, and `reranker` health.                          |
| `GET /files/{bucket}/{path}`           | Read a file through the restricted HTTP proxy path policy.               |

For `/generate`, each item is either a `marker_views:…` id string or
`{"id": "…", "image_url": "…"}`. A free-form id requires `image_url` and
stays in memory. A marker-view task reads the DB row when no override is given
and updates `embeddings` plus `embedding_queue` on completion.

## Search request

```json
{
  "target": "markers",
  "image_url": "marker_images:/query.jpg",
  "top_k": 10,
  "filters": { "level": "basemap_floor:1" },
  "include_images": true,
  "rerank": true,
  "rerank_candidate_k": 40
}
```

| Field                | Contract                                                                                                                                                                                                                                             |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `target`             | Defaults to `markers`; `markers_vpr` is an alias.                                                                                                                                                                                                    |
| `image_url`          | Required.                                                                                                                                                                                                                                            |
| `top_k`              | Maximum final **views**, from 1 through 100, before parent aggregation. The response `count` is the number of parents.                                                                                                                               |
| `filters.level`      | Optional parent floor record id.                                                                                                                                                                                                                     |
| `min_score`          | Soft-deprecated MegaLoc cosine noise floor, default `0`; not a confidence or relevance gate. It is applied before the stage-1 cap, never to fused scores.                                                                                            |
| `include_images`     | Optional, default `false`. Adds each selected view's `image_url` without loading candidate bytes. Native DB file pointers are serialized as exact `bucket:/key` strings for use with the files proxy.                                                |
| `rerank`             | Optional, default `false`. Legacy search is unchanged when false.                                                                                                                                                                                    |
| `rerank_candidate_k` | Optional stage-1 view cap. It must be an explicit JSON integer (not a boolean, string, or float), satisfy `top_k <= k <= 100`, and be supplied only with `rerank=true`. Omitted means `max(top_k, XFEAT_CANDIDATE_K)`, with a default setting of 40. |

A target without candidate-image support rejects reranking with HTTP 400.

## Search response

With `rerank=false`, the response remains:

```json
{
  "target": "markers",
  "top_k": 10,
  "min_score": 0,
  "count": 1,
  "results": [
    {
      "id": "markers:abc",
      "score": 0.81,
      "peak": 0.7827,
      "views": [{ "id": "marker_views:xyz", "score": 0.7827 }]
    }
  ]
}
```

Parent metadata may also include `level`, `zone`, `geometry`, and `label`.
With `include_images=true`, each selected view also includes `image_url` (or
`null` when the view has no image). The default response shape is unchanged.
With `rerank=true`, the following fields are additive:

- top-level `score_type: "megaloc+xfeat"`;
- top-level `rerank` with `backend`, `status`, `candidate_k`, `candidates`,
  `verified`, and `degraded`;
- each view's original `megaloc_score` and scalar `xfeat` diagnostics:
  `status`, `matches`, `inliers`, `inlier_ratio`, and `score`;
- optional top-level `warnings` when any candidate was degraded.

Example reranked view:

```json
{
  "id": "marker_views:xyz",
  "score": 0.818125,
  "megaloc_score": 0.79,
  "xfeat": {
    "status": "verified",
    "matches": 40,
    "inliers": 12,
    "inlier_ratio": 0.3,
    "score": 0.1125
  }
}
```

### Scoring

For MegaLoc cosine `g`, matches `m`, and inliers `i`, default local evidence is

```text
l = min(1, i / 32) * (i / m)
fused = g + 0.25 * l
```

Only `verified` views with at least 8 inliers and at least one match receive
nonzero local evidence. `xfeat.score` is `l`; the view `score` is the fused
score. Other statuses are not hard-filtered and receive `l = 0`.

Candidates are ordered by fused score, then MegaLoc score, then original
position. Final `top_k` is applied after fusion. Parent aggregation uses
`max(fused) + 0.04 * log(1 + n_views)` and retains rerank diagnostics on views.
Scores are ranking signals, not calibrated probabilities.

## Failures and degraded results

| Condition                                                                      | Result                                                                              |
| ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------- |
| Invalid rerank arguments or unsupported target                                 | HTTP 400                                                                            |
| XFeat disabled, loading, failed, or otherwise not ready                        | HTTP 503                                                                            |
| Shared candidate-image backend unavailable                                     | HTTP 503                                                                            |
| Global XFeat adapter/model failure                                             | HTTP 502                                                                            |
| Rerank-stage deadline exceeded (default 20 seconds)                            | HTTP 504                                                                            |
| Isolated missing image, decode failure, remote fetch failure, or match failure | HTTP 200 with degraded metadata/warnings and zero local evidence for affected views |

Rerank `status` is `applied` or `degraded`. Per-view XFeat `status` can be
`verified`, `not_verified`, `too_few_matches`, `no_image`, `decode_error`, or
`error`. `not_verified` and `too_few_matches` do not mark the whole rerank
degraded.

## Operational opt-in

XFeat is **disabled by default**. Enabling it requires a reviewed immutable
revision, for example:

```dotenv
XFEAT_ENABLED=true
XFEAT_REF=e92685f57f8318b18725c5c8c0bd28c7fe188d9a
```

The worker loads XFeat lazily after MegaLoc. Clients should check
`GET /health` → `reranker.state == "ready"` before requesting reranking, and
`GET /search/targets` → `rerank_supported` for the selected target. Source and
weight caching constraints are in `XFEAT_UPSTREAM.md`.

Production rollout still requires quality and latency measurements on the
deployment's real image set; no such benchmark result is implied by this
contract.
