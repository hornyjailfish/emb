# Embeddings / VPR Service

Internal service that runs **MegaLoc** VPR, with optional **XFeat** search
reranking, on a single model-worker thread. Connects to SurrealDB
namespace/database configured via env (typically `main` / `vision`).
XFeat is disabled by default and never changes stored vectors or DB schema.

|              |                                                                         |
| ------------ | ----------------------------------------------------------------------- |
| Model        | [gmberton/MegaLoc](https://github.com/gmberton/MegaLoc) via `torch.hub` |
| Input        | image only                                                              |
| Output       | L2-normalized VPR descriptor (dim 8448)                                 |
| Vector field | `embeddings.embedding`                                                  |
| Sync key     | `marker_views.image_hash` ↔ `embedding_queue.hash_snapshot`             |

Requires `surrealdb>=3.0.0b10` (native `File` / CBOR tag 55, builder-style
`update().merge()` / `upsert().merge()`, `db.files.get`).

Vectors are **not** stored on `marker_views`. The service UPSERTs into the
`embeddings` table and mirrors job status onto `embedding_queue`. Free-form
VPR client ids (non-`marker_views`) stay in-memory only.

There is **no text embedding path**. Abstract text search (if needed) belongs
in Surreal full-text / the app, not this service.

## Backend (MegaLoc / VPR)

- Loaded with `torch.hub.load(megaloc_repo, megaloc_entry)` — raw torch /
  torchvision, **not** sentence-transformers.
- CUDA/CPU selection (`settings.device` / `check_cuda()`) and Windows
  below-normal process priority on CPU.
- Eval recipe: geometry → ToTensor → ImageNet normalize → forward.
- Geometry size default **322×322** (`VPR_IMAGE_SIZE`); mode default **squash**
  (`VPR_TRANSFORM`).
- Async jobs via `POST /generate` (and `/vpr/generate`) **or** the pending
  queue poller:
  - **`marker_views:…` ids** — load image from the row (or override
    `image_url`), sample `image_hash`, UPSERT `embeddings.embedding` +
    `data` + `model`, mirror `embedding_queue` (processing → done/failed +
    `hash_snapshot`). Descriptor also kept in `ServiceState` for
    `GET /tasks/{id}`.
  - **Free-form ids** — require `image_url`; status + descriptor in-memory /
    SSE only (no queue / embeddings write).

## Data model

### `marker_views` (SCHEMAFULL) — source records (no vectors)

| Field          | Type              | Notes                                                        |
| -------------- | ----------------- | ------------------------------------------------------------ |
| `marker`       | `record<markers>` | REFERENCE                                                    |
| `image_url`    | `file \| none`    | SurrealDB v3 file pointer (bucket `marker_images`)           |
| `content_type` | `string \| none`  |                                                              |
| `image_hash`   | `string \| none`  | `fn::image_hash(file::get(image_url))` — content fingerprint |
| `created_at`   | `datetime`        | READONLY default now                                         |

Out-of-sync is **not** stored here. Compare:

```surql
marker_views.image_hash != embedding_queue.hash_snapshot
```

### `embeddings` (SCHEMAFULL) — vectors

Row key matches the marker_views record key (`marker_views:abc` →
`embeddings:abc`). Service UPSERTs via `db.upsert(rid).merge({...})`.

| Field       | Type                   | Notes                              |
| ----------- | ---------------------- | ---------------------------------- |
| `embedding` | `array<float> \| none` | VPR descriptor (MegaLoc, dim 8448) |
| `model`     | `string`               | default / label `gmberton/MegaLoc` |
| `data`      | `record<marker_views>` | REFERENCE back to the view         |

HNSW (DB-side):

```surql
DEFINE INDEX IF NOT EXISTS megaloc_idx
  ON embeddings COLUMNS embedding HNSW DIMENSION 8448 DIST COSINE;
```

### `embedding_queue` (SCHEMAFULL) — job status

Row key matches the marker_views record key (`marker_views:abc` →
`embedding_queue:abc`), created by the app's `add_embedding_task` event.

| Field           | Type                                              | Notes                                                                      |
| --------------- | ------------------------------------------------- | -------------------------------------------------------------------------- |
| `data`          | `record<marker_views> \| none`                    |                                                                            |
| `hash_snapshot` | `string \| none`                                  | `marker_views.image_hash` at queue time; rewritten on **successful** embed |
| `status`        | `'pending' \| 'processing' \| 'failed' \| 'done'` | DEFAULT `'pending'`; mirrored by this service                              |
| `error_message` | `string \| none`                                  | set on failure                                                             |
| `updated_at`    | computed                                          | `VALUE time::now()`                                                        |

Event `add_embedding_task` (re)queues when `image_url` / `image_hash` changes
or the queue row's `hash_snapshot` mismatches the view.

### `markers` (parent)

| Field      | Type                    | Notes                   |
| ---------- | ----------------------- | ----------------------- |
| `level`    | `record<basemap_floor>` |                         |
| `zone`     | `record<zones> \| null` |                         |
| `geometry` | `geometry<point>`       | floor SVG space `[x,y]` |
| `label`    | `string \| null`        |                         |

## Architecture

One model-worker OS thread plus the main async loop; no live queries.
MegaLoc background jobs are not batched. MegaLoc and XFeat query jobs share one
FIFO-prioritized query queue, so enabling reranking never creates a second
inference thread.

- **Model worker** (`src/worker.py`) — loads MegaLoc lazily, then optionally
  loads XFeat when `XFEAT_ENABLED=true`. Query jobs are preferred over queued
  embedding jobs. XFeat uses separate aspect-preserving local-feature geometry.
- **Composition root** (`src/app.py`) — owns one `Runtime` containing settings,
  state, worker, DB `Connection`, `ImageLoader`, `EventBus`, `EmbeddingStore`,
  `VprService`, and `SearchService`. `src/http.py` contains thin HTTP adapters.
- **Main async loop** — `VprService` owns dispatch/collect and pending-queue
  polling; DB access and candidate image loading stay async. Lifespan closes
  SSE, stops the worker, joins background tasks, and closes the DB. A runtime
  cannot be replaced while a failed-stop worker thread is still alive.

Bridge: thread-safe `queue.Queue`s (`worker.jobs` / `worker.results` /
`worker._query_jobs`). Extracted modules do not import `main` or `app`;
`src/main.py` only re-exports `app` for the existing `run.py` entrypoint.

### SSE (`GET /queue/stream`)

Lifecycle: `queued` → `processing` → `done` | `error`
(plus `queue_done` when a busy wave drains). Events include `"kind": "vpr"`.
`done` events carry `dim` (not the full vector).

On app shutdown / uvicorn reload, `EventBus.close()` pushes a shutdown
sentinel to every subscriber. Generators also poll bus closure and
`request.is_disconnected()` on a 1s timeout with SSE comment heartbeats.

## Image handling

### Loading (`src/images.py`)

`ImageLoader` resolves `data:` / bare base64, `http(s)`, or Surreal `File` /
`bucket:/key` the same way for every endpoint. Every bucket read goes through
`Connection.read_file`. Native/string bucket keys are preserved exactly:
`bucket://asset` means key `//asset`, and spaces/Unicode are not stripped or
normalized. The files proxy retains its stricter HTTP-only path policy. Never
log payload bodies, base64, URL credentials/query strings, or fragments.

### VPR geometry (`src/preprocess.py`)

All modes produce an exact `size×size` RGB image (default size 322):

| Mode            | Env / field value  | Behavior                                                |
| --------------- | ------------------ | ------------------------------------------------------- |
| **squash**      | `squash` (default) | Stretch to square; ignore aspect (MegaLoc eval default) |
| **letterbox**   | `letterbox`        | Fit inside square, pad short axis (ImageNet-mean pad)   |
| **center_crop** | `center_crop`      | Scale so short side covers size, center-crop to square  |

Worker then applies ImageNet normalize and runs MegaLoc. Per-request override
via `transform` on `/encode` and `/generate`. Settings:
`VPR_IMAGE_SIZE`, `VPR_TRANSFORM`.

## Files

- `src/app.py` — `Runtime`, `create_app`, and worker-safe lifespan.
- `src/config.py` — pydantic-settings (`Settings`, `get_settings`).
- `src/contracts.py` — HTTP request models and `EncodedQuery`.
- `src/db.py` — resilient async `Connection` and exact-key bucket reads.
- `src/images.py` — shared `ImageLoader` and redacted image diagnostics.
- `src/events.py` — snapshot-on-connect `EventBus` / SSE stream.
- `src/embedding_store.py` — marker-view loading, vector UPSERTs, queue mirroring.
- `src/vpr_service.py` — encode/generate orchestration and background loops.
- `src/search.py` — target registry, candidate SQL, fusion, parent aggregation.
- `src/search_service.py` — MegaLoc search and optional XFeat second stage.
- `src/xfeat.py` — pinned XFeat adapter, matching, homography verification.
- `src/http.py` — thin route handlers and error mapping.
- `src/dashboard/` — dependency-free task/SSE and image-search console split
  into `index.html`, `style.css`, and `app.js`, with client-side score/task
  analytics and optional XFeat diagnostics.
- `src/preprocess.py` — `squash` / `letterbox` / `center_crop`, `transform_image`.
- `src/state.py` — `ServiceState`; model/XFeat status and in-memory tasks.
- `src/worker.py` — shared MegaLoc/XFeat worker and prioritized query jobs.
- `src/main.py` — compatibility `app` import only.
- `src/utils.py` — logging, dependency check, Windows priority.
- `run.py` — uvicorn entrypoint (`reload=True`).
- `CLIENT_CONTRACT.md` — client request/response and failure contract.
- `XFEAT_UPSTREAM.md` — reviewed XFeat revision, weights, and rollout evidence.
- `requirements.txt` — torch/torchvision, OpenCV/tqdm, HF hub/safetensors,
  `surrealdb>=3.0.0b10`.

## Settings (env)

| Key                       | Default             | Notes                                        |
| ------------------------- | ------------------- | -------------------------------------------- |
| `MEGALOC_REPO`            | `gmberton/MegaLoc`  | `torch.hub` repo                             |
| `MEGALOC_ENTRY`           | `get_trained_model` | hub entrypoint                               |
| `MEGALOC_MODEL_LABEL`     | `gmberton/MegaLoc`  | written to `embeddings.model`                |
| `VPR_IMAGE_SIZE`          | `322`               | square side in px                            |
| `VPR_TRANSFORM`           | `squash`            | `squash` \| `letterbox` \| `center_crop`     |
| `DEVICE`                  | auto cuda/cpu       |                                              |
| `HF_HOME`                 | `D:/models/`        |                                              |
| `QUERY_TIMEOUT`           | `0`                 | 0 = no timeout                               |
| `DB_READY_TIMEOUT`        | `10`                | max seconds for synchronous DB image reads   |
| `QUEUE_POLL_INTERVAL`     | `2`                 | seconds; `0` = disable pending poll          |
| `WORKER_SHUTDOWN_TIMEOUT` | `30`                | grace before reporting a live worker thread  |
| `XFEAT_ENABLED`           | `false`             | opt in; loading is lazy after MegaLoc        |
| `XFEAT_REF`               | none                | required full 40-hex commit when enabled     |
| `XFEAT_CANDIDATE_K`       | `40`                | default stage-1 view cap for rerank requests |
| `XFEAT_MAX_KEYPOINTS`     | `4096`              | sparse keypoint cap per image                |
| `XFEAT_MAX_IMAGE_SIDE`    | `1024`              | aspect-preserving longest-side downscale cap |
| `XFEAT_MIN_INLIERS`       | `8`                 | minimum for a nonzero local score            |
| `XFEAT_INLIER_SCALE`      | `32`                | inlier-count saturation scale                |
| `XFEAT_FUSION_WEIGHT`     | `0.25`              | bounded local-evidence weight                |
| `XFEAT_RANSAC_THRESHOLD`  | `3.0`               | homography threshold in resized pixels       |
| `XFEAT_TIMEOUT`           | `20`                | rerank-stage deadline in seconds             |
| `SURREALDB_NAMESPACE`     | (required)          | typically `main`                             |
| `SURREALDB_NAME`          | (required)          | typically `vision`                           |

## Search

`POST /search` encodes a query image with MegaLoc, runs cosine over a
registered **target**, keeps top-k **views**, collapses onto a parent. Source
table is always `embeddings`; view ids in the response are the linked
`marker_views` records (`SELECT data AS id`).

| Vector field | Query input |
| ------------ | ----------- |
| `embedding`  | image only  |

Registered targets: `markers`, `markers_vpr` (alias — same field/shape).

- Parent: `data.marker` → `markers`
- Parent hydrate fields: `level`, `zone`, `geometry`, `label`
- `top_k`: max **views** kept (not parents) — main retrieval cap
- `include_images=true`: opt-in per-view `image_url` response metadata for
  visual clients; default responses remain unchanged and candidate bytes are
  not loaded unless reranking is enabled
- `min_score`: **soft-deprecated** optional view cosine **noise floor**
  (default `0` = off for typical scores). Not a relevance/confidence gate;
  prefer client-side score filtering. Response may include `warnings` when
  `min_score > 0`. OpenAPI marks the field `deprecated`.
- Parent score: `max(sim) + α · log(1 + n_views)` (`VIEW_COUNT_ALPHA`, default `0.04`)
- Filter: `filters.level` → `data.marker.level` (`record<basemap_floor>`)

### Optional XFeat reranking

`rerank=false` preserves the legacy SQL, response shape, and scoring. With
`rerank=true`, the target must expose candidate images and XFeat must be
enabled and ready. `rerank_candidate_k` defaults to `max(top_k, 40)`, must be an
explicit JSON integer, and must satisfy `top_k <= k <= 100`; supplying it
without rerank is a 400. `GET /search/targets` adds `rerank_supported`.

The service encodes the query once, retrieves exactly up to the stage-1 view
cap, loads candidate images with at most four concurrent loads, and sends one
ordered XFeat batch through the same model worker. The default 20s rerank budget
starts after MegaLoc encoding and covers executor/worker queueing. XFeat uses
MNN matching (`min_cossim=-1`), up to 4096 keypoints, aspect-preserving
longest-side downscaling to 1024, and homography verification (RANSAC 3px).

For cosine `g`, matches `m`, and inliers `i`, a verified view with `i >= 8` and
`m > 0` receives local evidence `l = min(1, i/32) * (i/m)` and fused score
`g + 0.25*l`. Other statuses receive `l=0`; they are not hard filters. Rank by
fused score, then MegaLoc score, then original position, and apply final `top_k`
after fusion. Parent aggregation still uses `max(fused) + 0.04*log(1+n_views)`.

Rerank responses add `score_type="megaloc+xfeat"`, top-level `rerank`
metadata, and per-view `megaloc_score` plus scalar `xfeat` diagnostics
(`status`, `matches`, `inliers`, `inlier_ratio`, `score`). Disabled/unready
reranker or shared candidate-backend failure is 503; global adapter failure is
502; deadline is 504. Isolated image/decode/match failures return 200 with
`warnings`, degraded metadata, and zero local evidence for affected views.

Enablement requires `XFEAT_REF` to be a reviewed full commit. The reviewed ref
is `e92685f57f8318b18725c5c8c0bd28c7fe188d9a`; source/weight caching and the
moving-upstream-weight caveat are documented in `XFEAT_UPSTREAM.md`. Quality and
latency must be calibrated on the deployment image set before production
rollout. No XFeat descriptors or search artifacts are persisted.

### Extending to more tables

Register another `SearchTarget` in `src/search.py` → `TARGETS`.
`GET /search/targets` lists what is registered.

## Endpoints

- `GET /` — minimal HTML console for live task statuses and image-upload search;
  scores can be filtered client-side, with score/task analytics and optional
  XFeat rerank diagnostics (no dashboard-specific API response fields)
- `GET /dashboard/style.css`, `GET /dashboard/app.js` — dashboard assets
- `POST /encode` — sync one-shot vector  
  `{"image_url", "transform"?}` → `{embedding, dim, backend, …}`
- `POST /vpr/encode` — alias of `/encode`
- `POST /generate` — async batch → `202`  
  `{"items": ["marker_views:…"] | {"id", "image_url"?}], "transform"?}`  
  → UPSERT `embeddings.embedding` + queue for marker_views ids; free-form ids
  stay in-memory only
- `POST /vpr/generate` — alias of `/generate`
- `POST /search` — cosine VPR search (image required)
- `GET /search/targets` — registered targets + filter keys
- `GET /health` — device, queue sizes, DB ns/db, MegaLoc and XFeat status
- `GET /tasks`, `GET /tasks/{id}` — in-memory status; `done` includes
  `embedding`. List omits full vectors (`has_embedding` + `dim`)
- `GET /queue/stream` — SSE task feed
- `GET /files/{bucket}/{path}` — bucket file proxy

`image_url` accepts `data:` / base64, `http(s)`, or `bucket:/key` (needs DB).

## Conventions

- **Record IDs**: parse with `src.ids.parse_record_id()` (not bare
  `RecordID.parse`) and pass the object to the SDK (parameterized,
  injection-safe). Never interpolate raw IDs into SurrealQL.
  **Never** use `str(RecordID)` as something you parse back: digit-leading
  ids render as `table:⟨id⟩`, and `RecordID.parse` keeps the brackets inside
  `.id`, so `UPDATE` silently no-ops on a missing row. Task keys / logs / SSE
  use `src.ids.record_key(rid)` (`table:raw_id`, no escapes).
- **No regex** for validation. Path/bucket segments for the files proxy reject
  `"`, `\`, whitespace, control chars via `_safe_path_segment`.
- **File pointers**: SurrealDB v3 stores bucket refs as CBOR tag 55. Read via
  `Connection.read_file`, which calls `await db.files.get(File(bucket, key))` —
  never interpolate into SurrealQL. Preserve native `File.key` exactly.
  `image_url` on a record arrives as a `File`; string forms `bucket:/key` are
  still accepted by `ImageLoader`.
- **Writes (vectors)**: `await db.upsert(embeddings_rid).merge({embedding,
model, data})`. Never write vectors onto `marker_views`. Hash snapshot goes
  to `embedding_queue.hash_snapshot` only (on successful embed). Queue status
  via `await db.update(queue_rid).merge(...)`.
- **Writes (free-form ids)**: none — descriptors stay in `ServiceState`.
- **DB**: use the async SDK; it self-connects on first RPC. `src.db.Connection`
  retries on startup and pings liveness so an unavailable DB never crashes the
  app.
- DB access stays on the async loop; model inference stays on the worker thread.
