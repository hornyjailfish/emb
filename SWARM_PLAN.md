# Swarm implementation plan: bucket reads, XFeat reranking, and `main.py` decomposition

Date: 2026-11-27  
Status: **Plan only — no production implementation is included in this change**

## 1. Objective

Complete three related pieces of work without destabilizing the existing MegaLoc service:

1. Make SurrealDB bucket/file loading preserve keys, use the resilient DB connection, and report actionable failures.
2. Add XFeat as an **opt-in second-stage reranker** after MegaLoc candidate retrieval.
3. Reduce the 1,505-line `src/main.py` to a thin ASGI compatibility entry point by extracting deep behavioral modules with small interfaces.

The work must preserve all existing HTTP routes and normal-response behavior when XFeat reranking is not requested. In particular, `run.py` must continue to serve `src.main:app`.

## 2. Verified starting point

### Baseline

- `src/main.py`: 1,505 lines.
- Full synthetic suite with the project Scoop interpreter: **82 tests passed, 4 real-model tests skipped**.
- Command used:

```bat
C:\Users\5q\scoop\apps\python\current\python.exe -B -m unittest discover -s tests -v
```

- The default Miniconda `python` on this machine does not contain the project dependencies; do not use it for validation.
- Real MegaLoc tests remain opt-in through `EMBED_REAL_MODEL=1` and were not run.

### Live bucket investigation

Read-only probes were run against the live `main` / `vision` database and the running service. No rows or files were modified.

For an existing `marker_views` row with an ordinary `marker_images` key:

- Native `File` → `db.files.get(...)` returned **1,352,971 bytes**.
- Native `File` and `marker_images:/...` string forms both worked through `_image_bytes` at `src/main.py:632-676`.
- `GET /files/marker_images/...` returned **200**, `image/jpeg`, and the same **1,352,971 bytes**.

Therefore, ordinary `db.files.get(File(...))` loading is working. Do **not** replace the SDK file mechanism or rewrite all image loading based on an assumption that every bucket read is broken.

### Concrete bucket defects found

1. **Repeated leading slashes are corrupted — reproduced.**

   - `_as_file` removes repeated slashes at `src/main.py:145-147`.
   - `_read_file_bytes` applies `path.lstrip("/")` and constructs a new `File` from the stripped value at `src/main.py:221-225`.
   - Reproduced round trip: `File("b", "//a")` → string `f"b://a"` → `_as_file(...).key == "/a"`.
   - A mocked `_read_file_bytes(db, "b", "//a")` read `File(bucket="b", key="/a")`, not the original key.
   - This can return a false 404 or read the wrong object.

2. **Bucket reads bypass connection recovery.**

   - `Connection.run` owns reauthentication/reconnect retry behavior at `src/main.py:325-362`.
   - Native and string bucket reads call `conn.db` directly at `src/main.py:642` and `src/main.py:670`.
   - The proxy also calls `conn.db` directly at `src/main.py:1441-1443`.
   - Expired tokens/reconnecting transports can therefore fail on file reads even when normal DB operations recover.

3. **Errors are collapsed into a misleading invalid-image result.**

   - `_image_bytes` catches all bucket exceptions and returns `None` at `src/main.py:640-645` and `src/main.py:667-673`.
   - `/encode` then returns 400 `provide a valid image_url` at `src/main.py:1106-1108`.
   - Missing object, malformed pointer, permission failure, and DB outage are not distinguishable to the caller.
   - `/files` waits indefinitely for DB readiness at `src/main.py:1441`.

4. **HTTP path policy is mixed with internal SDK key policy.**

   - `_safe_path_segment` rejects whitespace at `src/main.py:176-183`; this is required for the external proxy by project rules.
   - Parameterized native `File` reads can safely support keys containing spaces/Unicode. Internal DB pointer handling and external URL-path validation should not be forced to share the same restriction.

5. **`_build_proxy_url` is dead production code.**

   - `src/main.py:158-173` has no production caller, hardcodes loopback, concatenates an unescaped key, and strips leading slashes.
   - Remove it during extraction rather than expanding the bug-fix scope to maintain an unused helper.

### Unreproduced part of the report

The exact user-facing bucket failure is still unknown. Before closing the bucket work, capture the failing endpoint, status, raw pointer shape (`File`, `bucket:/key`, `bucket://key`, `f"..."`), exact key, and server-side exception type. Do not log image bytes or base64 payloads. If the failing case is not a repeated-leading-slash key or connection/error-path case, add it as a new reproduction before changing more code.

## 3. Decisions and scope

### Binding implementation decisions

- Keep MegaLoc as the global recall stage; XFeat only reorders a larger MegaLoc candidate pool.
- Extend `POST /search`; do not add `/search/xfeat` or duplicate search targets.
- Add `rerank: bool = false` and `rerank_candidate_k: int | null = null`.
- Keep `top_k` as the maximum number of **final views before parent aggregation**.
- Keep `min_score` as a MegaLoc cosine noise floor, never as an XFeat/fused-score threshold.
- Use one prioritized XFeat **batch job per search** on the existing model worker; do not add a second inference thread.
- Do not persist XFeat descriptors, alter SurrealDB schema, or add a feature cache in the first version.
- Use aspect-preserving XFeat preprocessing; do not reuse MegaLoc squash/crop/letterbox geometry or ImageNet normalization.
- Default XFeat to disabled. An XFeat load failure must not break MegaLoc encode/generate/search.
- Use strict errors for global XFeat failures/timeouts; allow explicit per-candidate degradation.
- Start with robust homography verification. Evaluate fundamental-matrix verification later if real marker imagery is predominantly non-planar and homography validation is poor.
- Treat fusion constants as provisional until calibrated on labeled retrieval pairs and benchmarked on deployment hardware.
- Decompose by behavior, not one file per function. Only the integrator edits `src/main.py` during migration.

### Non-goals

- No replacement of MegaLoc, SurrealDB `File`, CBOR tag 55, or `db.files.get`.
- No text embedding path.
- No vectors on `marker_views`.
- No new DB tables or migrations.
- No generic reranker plugin registry for a single concrete implementation.
- No XFeat feature persistence, distributed queue, batching service, or additional worker thread.
- No silent MegaLoc fallback labelled as successful XFeat reranking.
- No default-on reranking until quality/latency validation is complete.

## 4. Target architecture

### Modules and interfaces

| Module                   | Responsibility                                                               | Caller-facing interface                                                                |
| ------------------------ | ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `src/db.py`              | SurrealDB session recovery, operation execution, bucket reads                | `Connection.connect()`, `run()`, `read_file()`, `reconnect_loop()`, `close()`, `ready` |
| `src/images.py`          | Resolve native `File`, string bucket pointers, data/base64, and HTTP images  | `ImageLoader.load(raw)`, `describe(raw)`                                               |
| `src/events.py`          | Event fan-out, SSE frames, heartbeat/disconnect/shutdown handling            | `EventBus.publish()`, `stream()`, `reset()`, `close()`                                 |
| `src/embedding_store.py` | `marker_views` reads plus embedding/queue persistence                        | `EmbeddingStore.begin()`, `succeed()`, `fail()`, `pending()`                           |
| `src/vpr_service.py`     | Generate, encode, dispatch, collect, pending poll, task lifecycle            | `VprService.generate()`, `encode()`, `queue_info()`, `start()`, `stop()`               |
| `src/search_service.py`  | Complete MegaLoc/XFeat search use case                                       | `SearchService.search(payload)`, `targets()`                                           |
| `src/xfeat.py`           | XFeat loading adapter, preprocessing, local matching, geometric verification | One ordered batch-rerank operation; no FastAPI/SurrealDB imports                       |
| `src/contracts.py`       | Shared Pydantic request types and internal data contracts                    | Types only; no behavior or route imports                                               |
| `src/http.py`            | HTTP validation, routes, response envelopes, status mapping                  | Thin FastAPI handlers                                                                  |
| `src/app.py`             | Composition root and lifespan ordering                                       | Construct one runtime and expose `app`                                                 |
| `src/main.py`            | Existing ASGI import path                                                    | `from src.app import app`                                                              |

`VprService.encode()` should return an internal `EncodedQuery` containing both the loaded query bytes and MegaLoc vector. HTTP encode handlers use only the vector; `SearchService` reuses the bytes for XFeat. This avoids downloading/decoding the query twice without adding a second public encode method.

`ImageLoader.load()` should return bytes on success and raise a small typed error hierarchy for invalid reference, not found, fetch/decode failure, and backend unavailable. It must not turn every failure into `None`.

### Dependency direction

```text
main -> app -> http -> vpr_service / search_service / events
app -> db / images / embedding_store / worker / state
vpr_service -> images / embedding_store / events / worker / state / contracts
search_service -> vpr_service / images / db / search / worker / contracts
embedding_store -> db / ids
images -> db
xfeat -> preprocess/open_image + torch/OpenCV (lazy)
worker -> xfeat / preprocess / config / state
```

Rules:

1. No extracted module imports `src.main` or `src.app`.
2. `src/contracts.py` imports no behavioral module.
3. `src/db.py` knows nothing about HTTP, image parsing, VPR, search, or SSE.
4. `src/images.py` depends on DB file reads; DB never depends on images.
5. `src/search.py` remains model-independent and owns pure query/ranking logic.
6. `src/xfeat.py` owns all tensors, keypoints, descriptors, matches, and homography masks.
7. Shared runtime objects are constructed once in `src/app.py` and injected; no module creates a second worker/state/connection/event bus.

### Lifespan invariants

Preserve startup order:

1. Runtime environment/process priority.
2. Reset event bus.
3. Construct and initially connect one `Connection` without crashing startup on DB failure.
4. Start one model worker.
5. Start reconnect, VPR dispatch, VPR collect, and pending-poll tasks.
6. Serve requests.

Preserve shutdown order:

1. Close event bus and wake SSE generators.
2. Yield once to the event loop.
3. Stop worker and wake all pending MegaLoc/XFeat waiters. Capture `WorkerShutdownError` if the thread remains alive, but do not return/raise yet.
4. In `finally`, cancel and gather background tasks with `return_exceptions=True`.
5. In the same cleanup path, close DB; only then propagate any worker shutdown error. Keep the failed runtime guarded against replacement while its worker thread lives.

Keep `app.state.conn` as a temporary compatibility alias during migration. Do not keep mutable `main.state` or `main.vpr_queue` aliases: rebinding those in tests would not rebind a service’s internal objects.

## 5. Work packages

### Phase 0 — Characterization and contract freeze

**Dependencies:** none  
**Parallelism:** test agents can work in parallel; one integrator approves interfaces.

#### WP-0A: HTTP and OpenAPI baseline

Own new characterization tests/fixtures only.

Cover:

- `/encode`, `/vpr/encode`, `/generate`, `/vpr/generate`.
- `/search`, `/search/targets`.
- `/health`, `/tasks`, `/tasks/{id}`.
- `/files/{bucket}/{path}` status/MIME behavior.
- `/queue/stream` snapshot, events, heartbeat, shutdown, and no-buffering headers.
- Route list, methods, operation IDs, request defaults, response bodies, and OpenAPI schema.

Record intentional failure-status changes from WP-1 separately so they are not mistaken for accidental regressions.

#### WP-0B: DB/VPR pipeline baseline

Use fake DB/worker adapters to characterize:

- Token-expired operation → reauth → retry.
- Transport failure → reconnect → retry.
- Marker-view success: processing → UPSERT → done + `hash_snapshot`.
- Free-form success with no DB writes.
- Marker-view SELECT failure, missing image, worker error, and UPSERT failure.
- Queue-status write failure versus embedding UPSERT failure.
- Duplicate in-flight generate still reported as accepted.
- Pending poll deduplication and interval-zero disablement.
- `queue_done` counts/reset behavior.

#### WP-0C: Interface and ownership review

Freeze the module interfaces in section 4, the error mapping in WP-1C, and the XFeat request/response contract in WP-4. Do not let independent agents invent incompatible alternatives after implementation starts.

**Phase gate:** baseline suite passes; new characterization tests pass; ownership map in section 8 is acknowledged.

---

### Phase 1 — Bucket fix and leaf infrastructure

**Dependencies:** Phase 0  
**Parallelism:** DB/images, events, and contracts can be implemented in parallel against frozen interfaces. The integrator alone updates `src/main.py` to delegate to them.

#### WP-1A: Extract `Connection` and preserve exact bucket keys

**Owns:** `src/db.py`, new DB/file tests, `src/config.py` for `DB_READY_TIMEOUT` only; compatibility export for `unwrap_query_result` if moved from `src/search.py`.

Steps:

1. Move connection construction, sign-in, reconnect, readiness, liveness, close, and classified retry logic from `src/main.py:190-394` into `src/db.py`.
2. Add `Connection.read_file(bucket, key)` as the only bucket-read operation used by images/proxy.
3. Route the SDK call through `Connection.run`, binding `File(bucket, key)` as a parameter. Never interpolate a file pointer into SurrealQL.
4. Validate that the key has non-empty content after removing leading slashes **for validation only**. Construct `File` with the original key, not the stripped key.
5. Do not edit `_as_file` in this package. WP-1B exclusively owns that parser and must remove its slash-collapsing loop so both native and string inputs preserve the original key.
6. Preserve the distinction between no object/empty object (`None`) and an SDK/transport/auth exception.
7. Keep empty blobs out of model inference.
8. Add a bounded DB-ready wait for synchronous bucket operations. Add `DB_READY_TIMEOUT` with a proposed default of **10 seconds**; on expiry report backend unavailable instead of waiting forever.
9. Keep proxy-specific `_safe_path_segment` checks at the HTTP proxy seam. Native parameterized `File` reads must not inherit HTTP whitespace/Unicode restrictions unless a separate security requirement is identified.
10. Move generic SDK result unwrapping to `db.py` only if useful; retain a `src.search.unwrap_query_result` re-export for existing tests.

Required exact-key tests:

- Native `File("b", "/a")` and `File("b", "//a")` through `Connection.read_file`; WP-1B owns string-pointer parser cases.
- Nested keys and digit-leading IDs.
- Assert the exact `File.bucket` and `File.key` passed to mocked `db.files.get`.
- Native keys containing spaces, accents, and emoji if supported by the installed SDK.
- Empty key, empty blob, missing object, unexpected result type.
- Expired token retry, reconnect retry, persistent DB failure, and readiness timeout.

**Intentional compatibility change:** string `bucket://key` must round-trip as key `//key`, not collapse to `/key`. Update the existing double-slash helper test to assert preservation rather than legacy corruption.

#### WP-1B: Extract `ImageLoader`

**Owns:** `src/images.py`, image loader tests.

Steps:

1. Move `_image_ref_log`, `_as_file`, base64/data decoders, HTTP loading, and `_image_bytes` from `src/main.py:86-155` and `src/main.py:594-676`.
2. Preserve dispatch order: data URL → HTTP(S) → Surreal `File`/string pointer → bare base64.
3. Remove the slash-collapsing loop from `_as_file`; preserve `path` exactly when constructing `File`. Validation may inspect a stripped copy, but must never pass it to `Connection.read_file`.
4. Do not apply `_safe_path_segment` or any other HTTP proxy path policy inside `_as_file`/internal SDK reads. Keep `_safe_path_segment` exclusively in `src/http.py` at the proxy boundary.
5. Use `Connection.read_file` for both native and string bucket references; no direct `conn.db` access.
6. Return bytes or raise typed errors; never silently convert backend exceptions to “invalid image.”
7. Log exception type plus `ImageLoader.describe(raw)` only. `describe` must redact HTTP(S) userinfo, query, and fragment as well as suppress data/base64 bodies; never log payload bodies or signed URL credentials.
8. Move VPR load timing/logging into `VprService`; keep model inference off the async loop.
9. Remove unused `_build_proxy_url` and its obsolete tests after replacement coverage exists.

Add parser tests for `b:/a`, `b://a`, an f-string-built `b://a`, `b:/a b`, and Unicode keys, proving exact key preservation and no HTTP path rejection; prove a native `File` is passed through unchanged. Add record-to-image integration tests with a native `File` returned from a mocked `marker_views` SELECT, plus equivalent `/encode`, `/search`, and `/files` coverage. Test URL description redaction with userinfo, query tokens, fragments, data URLs, and bare base64.

#### WP-1C: Route proxy and endpoint errors explicitly

**Owns:** integrator’s delegation changes and HTTP characterization tests.

Recommended sync mapping:

| Condition                                                       | `/files`                           | `/encode` and `/search`                                               | Queued generate                           |
| --------------------------------------------------------------- | ---------------------------------- | --------------------------------------------------------------------- | ----------------------------------------- |
| Malformed/unsupported reference or bad base64                   | 400                                | 400                                                                   | failed with `invalid image reference`     |
| Valid bucket pointer, object missing/empty                      | 404                                | 404 `image not found`                                                 | failed with `image not found`             |
| DB not ready, auth/permission, reconnect exhausted, SDK failure | 503 after bounded wait; log detail | 503                                                                   | failed with backend-specific safe message |
| HTTP fetch failure                                              | N/A                                | 400 for remote 4xx/invalid response; 502 for upstream/network failure | failed with safe fetch message            |
| Successful bytes                                                | Existing MIME response             | Existing model flow                                                   | Existing model flow                       |

The 404/503 distinctions are deliberate fixes to current misleading 400/500 behavior. Keep response details safe and stable; put exception detail in logs, not image payloads in responses.

#### WP-1D: Extract `EventBus` and request contracts

**Owns:** separate agents for `src/events.py` and `src/contracts.py`.

- Move `Broadcaster` and SSE generator mechanics from `src/main.py:397-439`, `src/main.py:1459-1491`, and `src/main.py:1504-1505`.
- Move request models from `src/main.py:1031-1095` without changing defaults/descriptions/OpenAPI deprecation metadata.
- Route decorators and `StreamingResponse` construction remain in the HTTP layer until Phase 3.

**Phase gate:** all bucket tests pass, ordinary live bucket read still returns identical bytes, repeated-leading-slash unit reproduction is fixed, bucket reads exercise reconnect/reauth, no image path uses raw `conn.db`, and the full suite passes.

---

### Phase 2 — Behavioral extraction and isolated XFeat implementation

**Dependencies:** Phase 1 interfaces  
**Parallelism:** persistence, VPR, search orchestration, XFeat adapter, and XFeat worker work can proceed in parallel against fakes. Merge in the order below; only the integrator edits `src/main.py`.

#### WP-2A: Extract `EmbeddingStore`

**Owns:** `src/embedding_store.py`, store tests.

Move:

- Queue/embeddings RecordID mapping and marker-view detection from `src/main.py:461-515`.
- Queue status mirroring from `src/main.py:518-564`.
- Embedding UPSERT from `src/main.py:567-591`.
- Marker-view SELECT/preparation from `src/main.py:795-823`.
- Pending SELECT and row normalization from `src/main.py:949-990`.

Preserve:

- Free-form IDs never cause DB writes.
- Queue status writes log/swallow failures; embedding UPSERT failures propagate.
- `hash_snapshot` is written only on successful embedding completion.
- `parse_record_id()` / `record_key()` remain mandatory; never interpolate raw IDs.
- `db.upsert(rid).merge(...)` writes only `embedding`, `model`, and `data` to `embeddings`.

#### WP-2B: Extract `VprService`

**Owns:** `src/vpr_service.py`, pipeline tests, coordinated migration of generate/encode tests.

Move:

- `VprQueueItem`, queue, busy-wave counters, queue info/idle accounting.
- Enqueue, dispatch, collect, pending poll from `src/main.py:693-990`.
- Sync encode from `src/main.py:1098-1149`.
- Generate normalization/acceptance from `src/main.py:1152-1198`.

Preserve:

- Query jobs retain priority over background embedding jobs.
- Duplicate/in-flight accepted response semantics.
- Free-form IDs require `image_url` and stay in memory.
- Descriptor retrieval through `GET /tasks/{id}`; list responses stay redacted.
- SSE `done` includes `dim`, not the full vector.
- Existing 400/422/502/503 behavior except intentional bucket error fixes.

Migrate tests that rebind `main.state`, `main.vpr_queue`, `main.worker`, or `main._load_vpr_image` to an isolated runtime/service fixture in the same merge. Do not leave misleading mutable-global aliases.

#### WP-2C: Extract `SearchService`

**Owns:** `src/search_service.py`, new search orchestration tests. Do not edit `src/search.py` in this package.

Move the body of `src/main.py:1251-1395` behind `SearchService.search()` and `targets()` while retaining pure query/ranking functions in `src/search.py`.

Initially preserve direct search DB behavior and exact validation order. Do not combine this extraction with XFeat ranking changes.

Add route/service tests for top-k/min-score bounds, missing image, unknown target/filter, DB unavailable, query failure, hydration, non-parent hits, and warnings.

#### WP-2D: Implement concrete XFeat adapter without integrating it into search

**Owns:** new `src/xfeat.py`, new `tests/test_xfeat.py`, upstream dependency research notes.

Before code:

1. Select and review an immutable commit/tag for `verlab/accelerated_features`.
2. Inspect that revision’s `hubconf.py`, model constructor, weight download, tensor layout, device handling, output keys, and matching defaults.
3. GitHub was unreachable during planning, so these details are **not verified** and must not be guessed.
4. Verify forced `DEVICE=cpu`; a wrapper’s internal device attribute may not follow a normal `.to(device)` call.
5. Pin the reviewed revision and document the torch-hub cache/offline deployment requirement. `HF_HOME` must not be assumed to control torch-hub downloads; document `TORCH_HOME` as needed.

Implementation requirements:

- Lazy import/load through `torch.hub`, matching the existing MegaLoc deployment pattern.
- Accept query bytes plus an ordered sequence of candidate IDs/bytes, settings, cancellation state, and a monotonic deadline.
- Decode with `open_image`; convert to RGB.
- Downscale only when the longest side exceeds `XFEAT_MAX_IMAGE_SIDE`; preserve aspect ratio.
- Extract query features once per batch and candidate features once per candidate.
- Start with at most 4,096 keypoints per image.
- Form mutual-nearest-neighbor matches using the pinned upstream defaults.
- Require at least four matches before homography estimation.
- Use `opencv-python-headless`; prefer `USAC_MAGSAC` where available and a documented RANSAC fallback.
- Return one ordered result per candidate: status, matches, inliers, inlier ratio, local score inputs. Do not return tensors/coordinates/homographies to HTTP callers.
- Statuses: `verified`, `too_few_matches`, `not_verified`, `no_image`, `decode_error`, `error`.
- Isolate per-candidate decode/match errors and check cancellation/deadline between candidates.
- Do not import FastAPI or SurrealDB.

WP-2E exclusively owns `requirements.txt` and must add `opencv-python-headless` plus only dependencies required by the pinned upstream revision; WP-2D must not edit that file. Keep OpenCV/XFeat imports lazy so disabled reranking has no new startup requirement.

#### WP-2E: Add independent XFeat worker lifecycle and prioritized batch jobs

**Owns:** `src/worker.py`, `src/config.py`, `src/state.py`, `tests/test_worker.py`.

Settings:

| Env key                   |                       Default | Meaning                                                    |
| ------------------------- | ----------------------------: | ---------------------------------------------------------- |
| `XFEAT_ENABLED`           |                       `false` | Master opt-in; disabled means no import/download/load      |
| `XFEAT_REPO`              | `verlab/accelerated_features` | Upstream torch-hub repository                              |
| `XFEAT_REF`               |         required when enabled | Reviewed immutable commit/tag, preferably commit           |
| `XFEAT_CANDIDATE_K`       |                          `40` | Default MegaLoc candidate pool, raised to at least `top_k` |
| `XFEAT_MAX_KEYPOINTS`     |                        `4096` | Per-image feature cap                                      |
| `XFEAT_MAX_IMAGE_SIDE`    |                        `1024` | Aspect-preserving longest-side cap                         |
| `XFEAT_MIN_INLIERS`       |                           `8` | Minimum inliers for a local bonus                          |
| `XFEAT_INLIER_SCALE`      |                          `32` | Inlier-count saturation point                              |
| `XFEAT_FUSION_WEIGHT`     |                        `0.25` | Maximum additive local bonus                               |
| `XFEAT_RANSAC_THRESHOLD`  |                         `3.0` | Reprojection threshold in resized pixels                   |
| `XFEAT_TIMEOUT`           |                        `20.0` | Rerank-stage deadline in seconds                           |
| `WORKER_SHUTDOWN_TIMEOUT` |                        `30.0` | Grace before shutdown reports a live worker as an error    |

Validate `1 <= XFEAT_CANDIDATE_K <= 100` when settings load. This makes an omitted per-request override safe to resolve as `max(top_k, XFEAT_CANDIDATE_K)` without exceeding the global candidate cap.

Worker behavior:

- Load MegaLoc first and preserve existing `worker_status`, `model_error`, and `backend` semantics.
- If enabled, load XFeat afterward; track `disabled | loading | ready | error` independently.
- XFeat failure leaves MegaLoc operational.
- Add one batch query type containing query and all candidates; enqueue it on the same priority queue as encode queries.
- Return results aligned with input candidate order.
- Use a monotonic deadline covering queue wait, query extraction, and all candidates.
- On timeout, mark cancelled, skip an unstarted job, stop between candidates when running, and discard late results.
- A running torch/OpenCV call is not safely interruptible; response timeout does not imply immediate worker release.
- Wake pending XFeat waiters during shutdown.
- Change `ModelWorker.stop()` so it never returns normally while its OS thread is alive. Mark stopping, cancel queued work, notify waiters, and join. If `WORKER_SHUTDOWN_TIMEOUT` expires first, raise/report `WorkerShutdownError` and keep the runtime in a failed-shutdown state; do not pretend shutdown succeeded or kill the thread forcibly.
- Application shutdown is incomplete until the previous worker has terminated. Startup through the composition root must refuse to construct a replacement runtime while the previous runtime is still shutting down. A blocked native call can therefore delay/fail shutdown, but must never produce two active model workers.

Tests: disabled loader is never called, XFeat failure leaves MegaLoc ready, batch order/success, not-ready error, queue/running timeout, cancellation, shutdown wakeup, and query priority. Add worker-only blocked-inference tests proving `stop()` cannot return normally while the thread is alive, reports `WorkerShutdownError` after the grace period, and stops cleanly after the block is released. WP-3B owns the composition-root lifespan/replacement test.

**Phase gate:** full synthetic suite passes with XFeat disabled; public behavior remains unchanged; VPR and search services are tested independently; XFeat adapter/worker unit tests pass without search integration.

---

### Phase 3 — Finish HTTP/application decomposition

**Dependencies:** Phase 2 merged  
**Parallelism:** sequential integration; one agent owns the composition seam, another performs read-only review.

#### WP-3A: Extract HTTP handlers

**Owns:** `src/http.py`, route tests, coordinated `src/main.py` delegation by the integrator.

Move:

- Record-ID and transform HTTP validation.
- Encode response envelope.
- Generate/encode aliases.
- Search and target route shells.
- Health, tasks, file proxy, and queue stream shells.

Keep endpoint function names and registration order where practical to minimize OpenAPI operation-ID changes. Health gains XFeat fields only in Phase 4.

#### WP-3B: Extract composition root

**Owns:** `src/app.py`, final `src/main.py`, lifespan tests.

- Construct one settings/state/worker/connection/image loader/event bus/store/VPR/search runtime.
- Attach runtime to `app.state`; handlers resolve dependencies from the current app.
- Preserve startup/shutdown ordering from section 4. Wrap shutdown so background-task gathering and DB close run in `finally` even when worker stop raises; propagate `WorkerShutdownError` only after cleanup and retain a failed-runtime guard while the old thread is alive.
- Add a blocked-inference lifespan test proving cleanup completes, shutdown reports failure, and no replacement runtime/worker can start until the first thread exits; then release the block and verify eventual clean stop followed by a successful new lifespan.
- Leave `run.py` unchanged.
- Reduce `src/main.py` to the compatibility `app` import; remove temporary helper exports after tests are migrated.

#### WP-3C: Independent architecture review

No production edits. Verify:

- No import cycles or imports of `src.main` from extracted modules.
- One worker/state/connection/event bus per app lifespan.
- No test relies on rebinding a compatibility global.
- Route/OpenAPI parity except approved XFeat additions and bucket error fixes.
- Two sequential app lifespans do not duplicate workers/subscribers.
- Full synthetic suite passes.

**Phase gate:** `src/main.py` contains no queue, DB, worker, search, SSE, or route implementation; `src.main:app` starts and stops cleanly; all non-XFeat behavior is verified.

---

### Phase 4 — Integrate XFeat reranking

**Dependencies:** Phases 2 and 3  
**Parallelism:** pure ranking tests and endpoint tests can be written in parallel; one owner integrates `src/search_service.py`.

#### WP-4A: Extend request/target contracts

Add to `SearchRequest`:

```json
{
  "rerank": false,
  "rerank_candidate_k": null
}
```

Validation:

- `rerank=false`: exact legacy behavior; XFeat is never invoked.
- `rerank_candidate_k` with `rerank=false`: 400, not silently ignored.
- If `rerank_candidate_k` is omitted (`None`), effective candidate pool is exactly `max(top_k, XFEAT_CANDIDATE_K)`; settings validation guarantees this is `<= 100`.
- If `rerank_candidate_k` is explicitly supplied, require an integer satisfying `top_k <= rerank_candidate_k <= 100`. Do not use truthiness (`or`) to repair an explicit invalid value such as `0`; return 400.
- Candidate pool counts views, not parents.
- Support only targets declaring image projections; initially `markers` and `markers_vpr`.
- Unsupported target: 400.
- Disabled/loading/failed XFeat with `rerank=true`: 503.

Extend `SearchTarget` with optional `image_expr = "data.image_url"`; configure it in `_MARKERS_COMMON` at `src/search.py:86-99`. Do not add an unused hash projection in this iteration; a future feature cache can introduce `data.image_hash` with its consumer.

Add only this opt-in query projection:

```surql
data.image_url AS image_url
```

Non-rerank SQL must remain unchanged. Avoid a second metadata query and preserve native `File` values.

Expose rerank support in `/search/targets` and a nested health block such as:

```json
"reranker": {
  "backend": "xfeat",
  "enabled": true,
  "state": "ready",
  "error": null,
  "device": "cuda"
}
```

#### WP-4B: Implement two-stage search flow

When reranking is off, preserve the current sequence exactly.

When enabled:

1. Validate request, target support, and reranker readiness.
2. Load query bytes once and MegaLoc-encode them through `VprService.encode()`.
3. Start a monotonic rerank deadline budget that includes candidate image loading and worker time.
4. Retrieve the expanded candidate pool with existing filters and MegaLoc cosine ordering.
5. Apply `min_score` in SurrealQL before the candidate limit; do not reapply it to fused scores.
6. Load candidate images directly through `ImageLoader` using returned native `File` values; do not use the HTTP proxy internally.
7. Bound async candidate loads, initially **4 concurrent loads**.
8. Keep decode/tensor/model work on the model worker.
9. Submit one XFeat batch with the remaining timeout.
10. Fuse scores, deterministically reorder, then take final `top_k` views.
11. Aggregate only those final views by parent and hydrate parents using existing logic.
12. Return additive rerank metadata and diagnostics.

Do not call `filter_top_views` after fused sorting: its early break at `src/search.py:195-197` assumes cosine ordering. Use a pure fused-ranking function and direct top-k slice.

Tie ordering:

1. Fused score descending.
2. MegaLoc cosine descending.
3. Original MegaLoc candidate position ascending.

#### WP-4C: Implement score fusion and parent propagation

For each candidate:

- `g` = MegaLoc cosine.
- `m` = mutual matches available for geometric verification.
- `i` = geometric inliers, validated into `0 <= i <= m`.
- `I = XFEAT_MIN_INLIERS`.
- `S = XFEAT_INLIER_SCALE`.
- `w = XFEAT_FUSION_WEIGHT`.

```text
local = 0
        unless status = "verified" and m > 0 and i >= I

local = min(1, i / S) * (i / m)
        when status = "verified" and m > 0 and i >= I

fused = g + w * local
```

Properties:

- `local` stays in `[0, 1]`.
- Missing/broken candidates retain MegaLoc score instead of being discarded.
- Weak accidental matches below the inlier gate receive no bonus.
- `not_verified`, `too_few_matches`, `no_image`, `decode_error`, and `error` always receive zero local evidence, even if a malformed adapter result contains an inlier count/mask.
- Fused scores may exceed 1; parent scores already may because of multi-view boost.
- XFeat reranks; it does not reject candidates as a confidence gate.

Extend `aggregate_by_parent` to retain optional diagnostics only when present. Default views must still contain only `id` and `score`.

#### WP-4D: Response and failure contract

When rerank is off, response shape is unchanged. When enabled, retain existing fields and add:

```json
{
  "score_type": "megaloc+xfeat",
  "rerank": {
    "backend": "xfeat",
    "status": "applied",
    "candidate_k": 40,
    "candidates": 40,
    "verified": 27,
    "degraded": 2
  }
}
```

Each reranked view may additionally contain:

```json
{
  "megaloc_score": 0.71,
  "xfeat": {
    "status": "verified",
    "matches": 48,
    "inliers": 30,
    "inlier_ratio": 0.625,
    "score": 0.5859
  }
}
```

View `score` is fused only when reranking was requested. Parent `peak` and `score` use fused view scores and the existing multi-view formula. Do not expose keypoints, descriptors, homographies, or match coordinates.

Failure policy:

| Condition                                                 | Behavior                                                                             |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Individual candidate missing image/decode/match error     | Keep candidate with `local=0`; continue; response `rerank.status="degraded"`         |
| Too few matches / not verified                            | Normal local evidence of zero; not an infrastructure warning                         |
| All candidate images missing                              | 200 degraded MegaLoc ordering with explicit metadata/warning                         |
| Query feature extraction or whole-batch model failure     | 502; do not silently claim reranking                                                 |
| Rerank deadline exceeded                                  | 504; cooperatively cancel and discard late result                                    |
| Candidate metadata/search DB failure                      | Existing DB error handling; no unlabelled partial rerank                             |
| Candidate bucket DB readiness/auth/SDK/transport failure  | 503 backend unavailable for the whole request; do not return a mixed partial ranking |
| Isolated candidate remote HTTP 4xx/5xx or network failure | Keep candidate with `local=0`; continue with 200 degraded metadata/warning           |
| Partial degradation                                       | 200, degraded counts/status, append warning to existing `warnings` array             |

Per-candidate degradation is limited to absent/empty images, isolated remote HTTP 4xx/5xx/network failures, decode errors, and isolated matching errors. Shared candidate-backend unavailability fails the request as 503 even if other candidates loaded successfully. Never expose candidate image bodies, base64, or sensitive URLs in errors/logs.

#### WP-4E: XFeat tests and calibration

Extend `tests/test_search.py`:

- Default SQL has no image projections; rerank SQL does.
- Candidate pool is independent of final top-k.
- `min_score` applies before retrieval, not after fusion.
- Local formula, minimum-inlier gate, zero/invalid matches.
- Fused ordering and deterministic ties.
- Final top-k after fusion.
- Failed candidates retain MegaLoc score.
- Parent aggregation uses fused scores and preserves optional diagnostics.
- Default aggregation response remains unchanged.
- Both marker targets support reranking.

Extend `tests/test_xfeat.py`:

- Aspect preservation/downscale-only behavior; no square or ImageNet transform.
- Query extraction once per batch and ordered results.
- Fewer than four matches skips homography.
- Mask-derived inlier count/ratio.
- Empty/invalid homography becomes `not_verified`.
- One malformed candidate does not abort batch.
- Deadline checks between candidates.

Add endpoint tests with mocked MegaLoc/XFeat/DB/image loading:

- Omitted/false rerank gives exact legacy response and never invokes XFeat.
- Expanded candidate limit and final top-k.
- Invalid candidate counts and unsupported targets → 400.
- Unavailable reranker → 503; batch failure → 502; timeout → 504.
- Partial image failure and isolated candidate remote 4xx/5xx/network failure → 200 degraded metadata.
- Mixed missing images plus candidate bucket DB/auth/SDK failure → 503, never a partial ranking.
- `not_verified` with a nonzero inlier count/mask still gets `local=0`; only `verified` can receive a bonus.
- Explicit candidate counts `0`, below `top_k`, and above `100` → 400; omitted override resolves to `max(top_k, XFEAT_CANDIDATE_K)`.
- Existing and degradation warnings combine.
- Native candidate `File` reaches `ImageLoader` unchanged.

Add opt-in real-model tests under a separate `EMBED_REAL_XFEAT=1` gate. Fixtures should cover same scene under crop/viewpoint/illumination change, visually similar different scene, textureless image, and malformed candidate. Assert relative evidence/order, not exact keypoint counts.

Before production enablement, benchmark cold/warm CPU/GPU latency and recall with candidate pools 10/40/100. Calibrate inlier/fusion defaults on labeled same-marker/different-marker query pairs.

**Phase gate:** all synthetic tests pass with XFeat both disabled and mocked-enabled; real-image quality/latency results are recorded; documentation is updated; no schema changes were introduced.

## 6. Existing `src/main.py` destination map

| Current lines | Responsibility                                | Destination                                             |
| ------------: | --------------------------------------------- | ------------------------------------------------------- |
|       `45-83` | Setup, globals, runtime environment           | `src/app.py`                                            |
|       `55-72` | Queue item/queue/busy counters                | `src/vpr_service.py`                                    |
|      `86-183` | Image refs, file pointer parsing, path policy | `src/images.py`, `src/db.py`                            |
|     `190-394` | DB connection/recovery/file read              | `src/db.py`                                             |
|     `397-439` | Broadcaster                                   | `src/events.py`                                         |
|     `445-450` | HTTP RecordID validation                      | `src/http.py`                                           |
|     `453-591` | Queue info and embedding persistence          | `src/vpr_service.py`, `src/embedding_store.py`          |
|     `594-690` | Image decode/load and transform validation    | `src/images.py`, `src/vpr_service.py`, `src/http.py`    |
|     `693-990` | Dispatch/collect/poll pipeline                | `src/vpr_service.py`                                    |
|    `993-1028` | Lifespan/app creation                         | `src/app.py`                                            |
|   `1031-1095` | Request models                                | `src/contracts.py`                                      |
|   `1098-1214` | Encode/generate orchestration                 | `src/vpr_service.py`, `src/http.py`                     |
|   `1217-1505` | Routes, health, proxy, SSE                    | `src/http.py`, `src/search_service.py`, `src/events.py` |

## 7. Regression risks to guard explicitly

1. **Mutable test globals:** `tests/test_generate.py` and endpoint tests rebind `main` globals; passive aliases are not compatible.
2. **Duplicate runtime objects:** two workers/state objects split readiness, tasks, metrics, and model ownership.
3. **DB retry policy:** queue status and embedding UPSERT intentionally have different failure behavior.
4. **Record IDs:** keep `parse_record_id()` and `record_key()`; never reparse `str(RecordID)` blindly.
5. **SSE payloads:** preserve `kind`, `dim`, snapshot, heartbeat, shutdown, and headers.
6. **Accepted duplicates:** generate reports in-flight items as accepted even without a new queue item.
7. **Search score semantics:** rerank-off response and SQL must remain byte/structure compatible; rerank-on scores are explicitly fused.
8. **Worker blocking:** one XFeat batch can delay other work; candidate/image/keypoint caps and deadlines are required.
9. **Late worker results:** cancellation must discard them and shutdown must wake waiters.
10. **Startup downloads:** disabled XFeat must not import/download anything; enabled production deployments should pre-populate pinned caches.
11. **Image geometry:** MegaLoc preprocessing must not be reused for local-feature matching.
12. **Data isolation:** no XFeat vectors on `marker_views`; no new persistence in the initial reranker.

## 8. Swarm ownership and merge schedule

| Package          | Production ownership                                                                      | Must merge after                            |
| ---------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------- |
| Integrator       | `src/main.py` until it becomes thin; all delegation merges                                | Every phase’s owning packages               |
| WP-0A/0B         | New characterization tests only                                                           | None                                        |
| WP-1A            | `src/db.py`, DB tests, `src/config.py` (`DB_READY_TIMEOUT` only)                          | WP-0                                        |
| WP-1B            | `src/images.py`, image tests                                                              | WP-0; merge after WP-1A                     |
| WP-1D-events     | `src/events.py`, event tests                                                              | WP-0                                        |
| WP-1D-contracts  | `src/contracts.py`, schema tests                                                          | WP-0                                        |
| WP-2A            | `src/embedding_store.py`, store tests                                                     | WP-1A                                       |
| WP-2B            | `src/vpr_service.py`, VPR/generate tests                                                  | WP-1 and WP-2A interface                    |
| WP-2C            | `src/search_service.py`, search-service tests                                             | WP-0; integrate after WP-2B                 |
| WP-2D            | `src/xfeat.py`, `tests/test_xfeat.py`; no `requirements.txt` edits                        | WP-0; can run independently                 |
| WP-2E            | `src/worker.py`, `src/config.py`, `src/state.py`, `requirements.txt`, worker tests        | WP-0; coordinate XFeat interface with WP-2D |
| WP-3A/3B         | `src/http.py`, `src/app.py`, final `src/main.py`                                          | Phase 2; sequential                         |
| WP-4 integration | `src/search.py`, `src/search_service.py`, `src/contracts.py`, `src/http.py`, search tests | Phase 3 and Phase 2 XFeat packages          |
| Documentation    | `AGENTS.md`, settings/API notes                                                           | Final behavior merged                       |

Rules:

- Do not allow two agents to edit `src/main.py`, `src/search_service.py`, `src/worker.py`, or the same test file concurrently.
- Agents may build against frozen interfaces/fakes before dependencies merge, but the integrator performs actual delegation.
- Keep each phase’s behavioral change separate from its extraction commit/review where possible.
- Do not commit or branch unless separately requested by the user.

## 9. Validation and rollout

### Per-package

1. Run the new/changed module’s focused tests.
2. Run `tests.test_helpers`, `tests.test_generate`, `tests.test_search`, and `tests.test_worker` after integration changes.
3. Run the full synthetic suite with the Scoop interpreter:

```bat
C:\Users\5q\scoop\apps\python\current\python.exe -B -m unittest discover -s tests -v
```

4. Compare route list and OpenAPI baseline.
5. Run app startup/shutdown twice and the blocked-inference shutdown test; verify no replacement worker can start while the old thread is alive and no subscribers are duplicated.
6. Run real MegaLoc tests only with explicit `EMBED_REAL_MODEL=1` approval because they may download weights and consume substantial resources.
7. Run real XFeat tests only with `EMBED_REAL_XFEAT=1` after pinning and caching the reviewed revision.

### Optional live integration

Use a disposable test bucket/records only; never mutate production rows for tests.

Verify native record → SDK read → proxy response byte equality for:

- Ordinary key.
- Repeated-leading-slash key.
- Nested key.
- Unicode/space key internally; proxy remains subject to project path policy.
- Missing object and simulated unavailable DB.

### Rollout

1. Deploy bucket fix and refactor with `XFEAT_ENABLED=false`.
2. Confirm normal encode/generate/search, queue polling, SSE, health, and file proxy behavior.
3. Deploy/prefetch the pinned XFeat model and enable it without making rerank default.
4. Exercise explicit `rerank=true` requests and monitor candidate latency, timeouts, degradation, worker queue delay, and result quality.
5. Calibrate thresholds/fusion and choose production candidate/timeout defaults from measurements.
6. Consider default-on reranking, fallback policy, fundamental-matrix verification, or a hash-keyed feature cache only as separately approved follow-ups.

## 10. Acceptance criteria

### Bucket

- Exact native/string bucket keys survive parsing and SDK reads, including `//key`.
- Every bucket read uses connection-aware retry/reauth and bounded readiness.
- Backend failures are not reported as malformed images.
- Ordinary live object bytes remain identical through native, string, and proxy paths.
- Reproduce the original failure before the fix with native `File("b", "//a")` or string `b://a` resolving to key `/a`; after the fix assert key `//a` and byte-identical retrieval. This exact regression is required, not just a repeated-slash parser unit test.
- No payload bodies, signed URL query/userinfo, or base64 appear in logs/errors.

### Decomposition

- `src/main.py` is only the compatibility ASGI entry point.
- `run.py` and existing endpoint paths remain valid.
- Runtime ownership/lifespan order is explicit and singular.
- Existing non-rerank response shapes and core job semantics remain unchanged.
- Full synthetic suite and characterization tests pass.

### XFeat

- Disabled by default and fully inert when disabled.
- MegaLoc remains available if XFeat fails to load.
- Explicit rerank requests retrieve a larger pool, load native candidate images, run one prioritized batch, fuse/rerank, then apply final top-k and parent aggregation.
- Missing/decode/isolated match failures degrade explicitly; candidate backend unavailability, global model failures, and timeouts are not mislabelled as successful reranking.
- Diagnostics are additive and contain no large feature/match payloads.
- Real-data quality and latency are measured before production defaulting.
