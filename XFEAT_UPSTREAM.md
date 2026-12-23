# XFeat upstream review

## Reviewed immutable revision

Review date: 2026-11-27. The selected revision is the full commit
**`e92685f57f8318b18725c5c8c0bd28c7fe188d9a`** of
`verlab/accelerated_features` (commit date 2025-01-15 13:22:03 -0300,
subject `Update README.md`).

Evidence obtained over a direct network connection (the configured
`HTTPS_PROXY=http://127.0.0.1:18787` was unavailable):

```text
$ git ls-remote https://github.com/verlab/accelerated_features.git refs/heads/main "refs/tags/*"
e92685f57f8318b18725c5c8c0bd28c7fe188d9a  refs/heads/main
65ae30bedeefa0292ef1d6cc3bbe1695c3273f04  refs/tags/v0.1

$ git rev-parse HEAD  # detached source review at the selected main commit
e92685f57f8318b18725c5c8c0bd28c7fe188d9a
```

`v0.1` is a lightweight tag, but the newer full commit was selected. Production
`XFEAT_REF` should be the full commit above, not the moving `main` branch.
Reviewed source files at that commit: `hubconf.py`, `modules/xfeat.py`,
`modules/model.py`, `modules/interpolator.py`, `minimal_example.py`,
`realtime_demo.py`, `requirements.txt`, and `README.md`.

## Hub constructor and weights

`hubconf.py` declares `dependencies = ['torch']` and exports exactly:

```python
XFeat(pretrained=True, top_k=4096, detection_threshold=0.05)
```

With `pretrained=True`, it calls
`torch.hub.load_state_dict_from_url(...)` before constructing
`modules.xfeat.XFeat`. The adapter therefore loads:

```python
torch.hub.load(
    "verlab/accelerated_features:e92685f57f8318b18725c5c8c0bd28c7fe188d9a",
    "XFeat",
    pretrained=True,
    top_k=settings.xfeat_max_keypoints,
    trust_repo=True,
    skip_validation=True,
)
```

`skip_validation` only avoids torch-hub's fork-check RPC; the explicit full
commit still selects the source archive. `force_reload` remains false so an
existing cache works offline.

**Weight-pinning caveat:** the reviewed `hubconf.py` hardcodes
`https://github.com/verlab/accelerated_features/raw/main/weights/xfeat.pt`.
Thus pinning the source commit does **not** pin the weight URL, and torch-hub
uses `check_hash=False` with the unversioned filename `xfeat.pt`. The reviewed
commit's `weights/xfeat.pt` is 6,247,949 bytes, Git blob
`9da942e9c7406b8add3746bf98d4b1840233cd92`, with SHA-256:

```text
0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b
```

For reproducible/offline deployment, pre-populate and verify that cached file
against this digest. This is especially important because a moving-`main`
download could otherwise change independently of `XFEAT_REF`.

## Cache and offline deployment

The installed torch 2.8.0 implementation was inspected to confirm current
behavior:

- `TORCH_HOME` controls torch-hub. If unset, torch uses
  `$XDG_CACHE_HOME/torch`, falling back to `~/.cache/torch`.
  `torch.hub.set_dir()` can override the hub directory programmatically.
- Source is cached at `$TORCH_HOME/hub/verlab_accelerated_features_<ref>`.
  For the selected full ref, the directory is
  `$TORCH_HOME/hub/verlab_accelerated_features_e92685f57f8318b18725c5c8c0bd28c7fe188d9a`.
- The downloaded state dict is `$TORCH_HOME/hub/checkpoints/xfeat.pt`.
- With `force_reload=False`, an existing source directory is reused. Likewise,
  `load_state_dict_from_url` reuses an existing checkpoint instead of downloading.
  Both source and checkpoint must be pre-populated for a cold offline host.
- `HF_HOME` is a Hugging Face setting and is **not** consulted by this XFeat
  source/weight path. Set `TORCH_HOME` (or call `torch.hub.set_dir`) as needed.

## Tensor layout and feature output

The sparse path is `detectAndCompute(x, top_k=...)[0]`.

- Input is a `(B, C, H, W)` tensor (or an HWC/CHW numpy array accepted by
  `parse_input`). `parse_input` converts numpy input to BCHW and divides by 255. The adapter explicitly creates RGB BCHW float32 in `[0, 1]`, with batch
  size one, rather than relying on implicit input conversion.
- `modules/model.py` averages channels to grayscale and applies
  `InstanceNorm2d`; there is no ImageNet mean/std normalization.
- `preprocess_tensor` moves input to `self.dev`, converts to float, and internally
  resizes to `(H//32)*32` by `(W//32)*32` with bilinear interpolation. Keypoint
  coordinates are scaled back to the supplied image size. Inputs need both
  dimensions to be at least 32 for this upstream geometry to be valid.
- Output is a list with one dictionary per batch item. Sparse keys are
  `keypoints` `(N, 2)` in `(x, y)` order, `scores` `(N,)`, and L2-normalized
  `descriptors` `(N, 64)`.
- The hub default and the adapter default are `top_k=4096`; the hub default
  detection threshold is `0.05` and NMS uses kernel size 5.

The adapter performs only RGB conversion and aspect-preserving longest-side
**downscaling** before constructing the tensor. It does not upscale, square,
crop, pad, or apply MegaLoc/ImageNet normalization. Upstream's own multiple-of-32
geometry still applies inside `detectAndCompute`.

## Mutual nearest-neighbor defaults

The reviewed high-level sparse matcher is:

```python
match_xfeat(img1, img2, top_k=None, min_cossim=-1)
```

It calls `detectAndCompute` on both images, then
`match(out1['descriptors'], out2['descriptors'], min_cossim=-1)`. Calling it
directly would recompute query features for every candidate, so the adapter
calls `detectAndCompute` itself and then
`model.match(query_descriptors, candidate_descriptors, min_cossim=-1)`.

At the pinned revision, `match` computes both descriptor cosine-similarity
matrices, takes each row's maximum in both directions, and retains indices where
`match21[match12] == arange(...)`. A positive `min_cossim` also requires the
forward maximum cosine to be strictly greater than the threshold. The high-level
`match_xfeat` default `-1` therefore means MNN with **no cosine floor**.

There are two other relevant defaults that must not be confused with that path:
the standalone `match` method signature defaults to `min_cossim=0.82`, and
`realtime_demo.py` explicitly passes `0.82`. This adapter deliberately follows
`match_xfeat`, the upstream two-image sparse API, and records the choice here
rather than silently switching thresholds.

## Device handling, including forced CPU

`modules/xfeat.py:23-35` sets:

```python
self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
self.net = XFeatModel().to(self.dev).eval()
```

and uses `map_location=self.dev` for string weight paths. `preprocess_tensor`
later uses `self.dev`, not the module's ordinary parameter device. Consequently,
`model.to('cpu')` alone leaves `model.dev` pointing at CUDA after construction on
a CUDA host.

`load_xfeat` handles both phases:

1. When the requested device is CPU, it temporarily replaces
   `torch.cuda.is_available` with a false-returning function **only around the
   hub constructor**, restoring it in `finally`. This makes upstream construct
   its network and load weights on CPU rather than briefly allocating on CUDA.
2. It then calls `model.to(device).eval()` and explicitly sets
   `model.dev = torch.device(device)` so preprocessing follows the requested
   device.

The temporary CUDA probe override is process-global and is appropriate here only
because model construction is serialized on the service's single model worker;
do not construct XFeat concurrently with another torch model loader.

## OpenCV verification and dependencies

The adapter requires at least four MNN pairs before calling `findHomography`.
It selects `cv2.USAC_MAGSAC` when that attribute exists, otherwise `cv2.RANSAC`,
and passes `XFEAT_RANSAC_THRESHOLD` (default 3.0 resized pixels). It counts
inliers solely from the returned mask. Empty, non-finite, or non-3x3 homographies
and empty/malformed masks produce `not_verified`; OpenCV/matcher exceptions are
isolated as candidate `error` results.

Packages for the requirements owner (WP-2E), **not added here**:

- `opencv-python-headless` for homography verification. A current release with
  `USAC_MAGSAC` is preferred; the RANSAC fallback supports releases without it.
- `tqdm`, because pinned `modules/xfeat.py` imports it unconditionally even for
  sparse inference.
- `numpy`, `torch`, and Pillow are already project requirements.

The sparse hub path does not require `kornia` (its import is optional and only
LighterGlue needs it), `poselib`, `gdown`, training/dataset dependencies, the
ALIKE submodule, or `opencv-contrib-python-headless`. In particular, do not copy
all of upstream's demo/training `requirements.txt` into this service.

## Rollout evidence still required

No deployment-image quality or latency benchmark was recorded during
implementation, and the real-weight integration test remains opt-in. Keep
`XFEAT_ENABLED=false` until the deployment owner has reviewed real evidence.

On a host with the reviewed source and verified weights cached (or with network
access for the first download), run:

```sh
EMBED_REAL_XFEAT=1 python -m unittest tests.test_xfeat.RealXFeatIntegrationTest -v
```

Then evaluate representative same-place, different-place, near-duplicate,
textureless, malformed, and large-image pairs. Record at least candidate-pool
size, retrieval/rerank recall@1 and recall@5, p50/p95 rerank latency, timeout
and degraded-result counts, and identity-versus-different-place ordering. Any
change to the candidate cap, keypoint cap, inlier threshold, or fusion weight
should be justified by those measurements rather than enabled by default.
