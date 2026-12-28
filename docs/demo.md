# SkeletonGait++ Video Demo

An end-to-end video-based gait recognition demo built on the existing OpenGait
**SkeletonGait++** implementation, configs, preprocessing and checkpoints.

Given one or more gallery videos and a probe video, the demo:

1. Detects people with **YOLOX** (ONNX Runtime, CPU) and tracks them with
   **ByteTrack**, assigning persistent per-person tracking IDs.
2. Estimates body pose/landmarks with **YOLO11 Pose** and extracts human
   silhouettes with **PaddleSeg PP-HumanSegV2-Lite**, associating both to the
   same ByteTrack IDs.
3. Builds SkeletonGait++ inputs (COCO-17 pose heatmaps + aligned silhouettes)
   for each track.
4. Extracts embeddings with the unmodified `SkeletonGaitPP` network and a
   matching SkeletonGait++ checkpoint.
5. Turns reliable gallery tracks into distinct gallery identities (optionally
   merging duplicate/fragmented tracks by embedding distance).
6. Matches each probe track against the gallery, reporting Top-K identities,
   distances, scores and reliability status.
7. Saves three annotated videos: a **gallery** video (per-person Gallery IDs and
   the Re-ID target), an all-persons **probe** video, and a **Top-K matched
   probe** video containing only the target's Top-K probe tracks. It also writes
   a **per-person Top-K frame gallery** (each tracked person gets its own entry
   with only its K best frames) and a JSON summary.

OpenGait model, architecture and evaluator code are **not** modified.

**CPU-only:** the entire pipeline runs on CPU. YOLOX runs through ONNX
Runtime's `CPUExecutionProvider`, PaddleSeg through `paddle.set_device("cpu")`,
and Ultralytics (YOLO11 Pose + ByteTrack) and PyTorch (SkeletonGait++) are
forced to CPU. No CUDA libraries are required.

## Setup

### 1. Python dependencies

The demo adds dependencies beyond core OpenGait (ONNX Runtime, PaddlePaddle,
PaddleSeg, Ultralytics, OpenCV, torchvision, `lap`, etc.). They are documented
in [requirements.txt](../requirements.txt).

```bash
# Install CPU-only PyTorch wheels first so no CUDA libraries are pulled in.
pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The tested CPU environment uses Python 3.9, PyTorch 2.5.1+cpu, torchvision
0.20.1+cpu, NumPy 1.26.4, OpenCV 4.10, Ultralytics 8.3.200, ONNX Runtime
1.19.2, PaddlePaddle 2.6.2, PaddleSeg 2.8.0, `einops`, `lap`, `tensorboard`
(required by OpenGait's imports) and `scikit-learn` (OpenGait's KNN keypoint
padding). NumPy is pinned below 2.0 because PaddlePaddle 2.6.x is built against
NumPy 1.x.

### 2. Pretrained weights

The demo supports two OpenGait gait architectures and auto-detects which one a
checkpoint uses:

- **SkeletonGait++** (`model_cfg.model: SkeletonGaitPP`): fuses 2 pose-heatmap
  channels + 1 silhouette channel (3-channel input).
- **SkeletonGait / DeepGaitV2** (`model_cfg.model: DeepGaitV2`): heatmap-only
  (2-channel input).

The demo defaults to the GREW checkpoint when it is present, and otherwise
falls back to the SUSTech1K SkeletonGait++ checkpoint:

| File | Source | Matching config |
| --- | --- | --- |
| `weights/SkeletonGaitPP-180000.pt` (default when present; GREW SkeletonGait++, 3-channel heatmap + silhouette) | [OpenGait model zoo GREW SkeletonGait++ checkpoint](https://huggingface.co/opengait/OpenGait/resolve/main/GREW/SkeletonGaitPP/SkeletonGaitPP/checkpoints/SkeletonGaitPP-180000.pt) | auto-selected `configs/skeletongait/skeletongait++_GREW.yaml` |
| `weights/SkeletonGaitPP_30_DA-50000.pt` | [OpenGait model zoo SUSTech1K checkpoint](https://huggingface.co/opengait/OpenGait/resolve/main/SUSTech1K/SkeletonGaitPP/SkeletonGaitPP/checkpoints/SkeletonGaitPP_30_DA-50000.pt) | auto-selected `configs/skeletongait/skeletongait++_SUSTech1K.yaml` |
| `weights/yolox_tiny.onnx` (default detector) | [YOLOX 0.1.1rc0 release](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx) | — |
| `weights/yolo11n-pose.pt` (default pose) | Ultralytics YOLO11n pose release asset | — |
| `weights/paddleseg_pp_humansegv2_lite/human_pp_humansegv2_lite_192x192_pretrained/model.pdparams` (default silhouette) | [PaddleSeg PP-HumanSegV2-Lite](https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2/human_pp_humansegv2_lite_192x192_pretrained.zip) | — |

Model weights are cached in `weights/` (ignored by git via `*.pt`; ONNX and
PaddleSeg files are also kept out of git). Download or verify all assets with:

```bash
# Default preset is GREW (SkeletonGaitPP-180000.pt).
python scripts/download_demo_assets.py --preset grew

# Or explicitly request the SUSTech1K checkpoint.
python scripts/download_demo_assets.py --preset sustech1k

# Skip the SkeletonGait++ checkpoint and only fetch detector/pose/segmentation.
python scripts/download_demo_assets.py --skip-checkpoint
```

`--checkpoint` can point to any local checkpoint path. `--config` is optional:
when omitted, the demo inspects the checkpoint architecture and auto-selects
the matching config from `configs/skeletongait/`
(`SkeletonGaitPP-180000.pt` selects `skeletongait++_GREW.yaml`;
`SkeletonGaitPP_30_DA-50000.pt` selects `skeletongait++_SUSTech1K.yaml`).
If auto-selection fails, pass `--config` explicitly with a config that matches
the checkpoint.

## Usage

CPU-only command (uses `weights/SkeletonGaitPP-180000.pt` and auto-selects
`skeletongait++_GREW.yaml` when available; falls back to
`SkeletonGaitPP_30_DA-50000.pt` + `skeletongait++_SUSTech1K.yaml`):

```bash
python demo.py \
  --gallery gallery.mp4 \
  --probe probe3.mp4 \
  --top_k 3 \
  --person-top-k 5 \
  --output output/demo_result.mp4
```

The pipeline always runs on CPU. `--device cpu` is the default; passing
`--device auto` or `--device cuda` logs a warning and still runs on CPU. Use
`--num-threads` to bound CPU threads and `--resize`/`--frame-stride` to trade
speed for accuracy on slower machines:

```bash
python demo.py \
  --gallery gallery.mp4 \
  --probe probe.mp4 \
  --person-top-k 5 \
  --num-threads 4 \
  --resize 640 \
  --frame-stride 1 \
  --output output/demo_result.mp4
```

Explicit config/checkpoint pair:

```bash
python demo.py \
  --gallery path/to/gallery.mp4 \
  --probe path/to/probe.mp4 \
  --top_k 3 \
  --config configs/skeletongait/skeletongait++_GREW.yaml \
  --checkpoint weights/SkeletonGaitPP-180000.pt \
  --output output/demo_result.mp4
```

Multiple gallery videos or a directory are also accepted:

```bash
python demo.py \
  --gallery gallery_alice.mp4 gallery_bob.mp4 \
  --probe probe_multi_person.mp4 \
  --top_k 3 \
  --gallery-output output/gallery_annotated \
  --output output/probe_annotated.mp4
```

Example with optional display/keypoints and a rejection threshold:

```bash
python demo.py \
  --gallery gallery/ \
  --probe probe.mp4 \
  --top_k 3 \
  --display --show-keypoints \
  --match-threshold 2.0 \
  --output output/probe_annotated.mp4
```

Run `python demo.py --help` for every option.

### What the gallery produces

- Each **reliable** gallery track becomes a gallery identity. A gallery video
  with one reliable track is named after the video stem (`gallery_single`); a
  video with multiple reliable tracks gets names like
  `gallery_multi-track1`, `gallery_multi-track2`.
- Tracks that are too short, have too few valid poses/silhouettes, or fail
  preprocessing/embedding are logged and recorded in `rejected_tracks`; they do
  not become gallery identities.
- Gallery deduplication is **disabled by default** (`--gallery-dedup-threshold`
  is unset), so simultaneous distinct people always remain separate gallery
  identities. If a threshold is supplied, only non-overlapping tracks from the
  same video can be merged, preventing two people visible at the same time from
  being collapsed into one identity. The longer track is kept as the template
  and merged names are recorded as aliases.

### Annotated videos

The demo saves **three** annotated videos, all derived from `--output`:

- **Gallery video**: shows each gallery track with its assigned
  `Gallery ID N: <name>` and a separate `gallery track <id>` label. Rejected or
  insufficient tracks are marked as such. The first enrolled gallery identity is
  marked as the Re-ID target person.
- Annotations are resolution-adaptive (font size, box thickness, label cards,
  panel dimensions and spacing scale with the frame's short side) and use
  bold duplex fonts, dark semi-transparent cards with colored accents, and
  collision-avoiding label placement. Use `--annotation-scale` to tune all
  visualization sizes together.
- **Probe video** (`<output_stem>_probe.mp4`): shows every detected probe track
  with its persistent tracker ID and its closest gallery match, distance and
  score. No Top-K filtering is applied to the boxes or people shown.
- **Top-K matched probe video** (`<output_stem>_probe_topk.mp4`): shows only the
  probe tracks ranked in the target gallery identity's Top-K list, using
  `--person-top-k` as K. Each box displays the matching rank, probe track ID,
  similarity score and distance; all other people and the background remain
  visible without annotations.

Labels deliberately distinguish gallery identity IDs from probe tracker IDs.
The probe video always renders the finalized full-track match (recomputed by
temporally averaging overlapping windows over the full track), not an earlier
online partial result.

Probe reliability statuses:

- **Collecting**: online tracking has not collected enough frames yet.
- **Reliable**: enough valid pose/silhouette frames were collected and an
  embedding was produced (and, if `--match-threshold` is set, the best
  distance is within the threshold).
- **Unknown**: the sequence is reliable, but the best distance exceeds
  `--match-threshold`; the closest candidate is still shown for reference.
- **Insufficient**: the track ended before it produced a reliable embedding;
  it is not used for matching.
- **Error**: sequence construction or embedding failed for that track.

Tracks with fewer than `--min-track-frames` frames, too few valid pose frames,
or too few valid silhouettes never produce embeddings.

### Per-person Top-K frame gallery

In addition to the annotated videos, the demo writes a **per-person Top-K
gallery** under `<probe_output_stem>_gallery_topk/` (override with
`--gallery-top-k-dir`). Every tracked person — from both gallery and probe
videos — gets its own folder and its own logical gallery entry. Results from
different tracking IDs are never mixed.

For each person the collector keeps only the **K highest-ranked frames**
(`--person-top-k`, default `5`) and writes:

```
<probe_output_stem>_gallery_topk/
├── manifest.json                       # index of all persons + criterion
├── person_001_<source>_track_<id>/
│   ├── top_01_frame_000045.jpg         # rank 1 (best) crop + label
│   ├── top_02_frame_000044.jpg
│   ├── ...
│   ├── contact_sheet.jpg               # all selected Top-K crops in one sheet
│   └── manifest.json                   # ranks, frames, quality, bbox, paths
└── person_002_<source>_track_<id>/
    └── ...
```

Ranking is deterministic and computed independently per tracking ID:

```
quality = 0.45 * detector_confidence
        + 0.35 * (valid_keypoints / 17) * mean_visible_keypoint_confidence
        + 0.20 * min(1, silhouette_coverage / 0.35)
```

Ties are broken by lower frame index first. If a person has fewer than K valid
observations, all of them are kept and `selected_count < top_k_limit` is
recorded explicitly. This is distinct from `--top_k`, which controls how many
gallery **identities** are shown per probe track.

## Outputs

- Annotated gallery video(s): by default saved next to `--output` as
  `<output_stem>_gallery<ext>` (for example `output/demo_result_gallery.mp4`).
  Use `--gallery-output` to override the path; with multiple gallery source
  videos, pass a directory (one annotated video is written per source).
- Annotated all-persons probe video at `<output_stem>_probe<ext>` (for example
  `output/demo_result_probe.mp4`).
- Top-K matched probe video at `<output_stem>_probe_topk<ext>` (for example
  `output/demo_result_probe_topk.mp4`).
- Per-person Top-K frame gallery under `<probe_output_stem>_gallery_topk/`
  (override with `--gallery-top-k-dir`): one folder per tracked person with its
  K best crops, a contact sheet and a manifest, plus a top-level `manifest.json`
  indexing every person. See
  [Per-person Top-K frame gallery](#per-person-top-k-frame-gallery).
- Summary JSON next to the probe video (`<output_stem>_summary.json`) or at
  `--json`. It contains:
  - `gallery.identities` with source/track/frame statistics,
  - `gallery.rejected_tracks` with rejection reasons,
  - `gallery.top_k_persons` / `probe.top_k_persons` with the per-person Top-K
    selection (ranks, frames, quality, bbox, crop paths),
  - `gallery.annotated_videos` / `outputs.annotated_gallery_videos` with the
    written gallery video path(s),
  - `outputs.per_person_top_k_gallery_dir` / `outputs.per_person_top_k_manifest`,
  - `probe.tracks` with final status, reliability, validity counts, best match,
    distance, score and Top-K candidates for every probe track,
  - metric/config/checkpoint/model paths and settings.

Distances use OpenGait's evaluator metric (`cuda_dist`): `euc` (average
per-bin Euclidean distance; lower is better) or `cos` (`1 - mean per-bin
cosine similarity`; lower is better). The exact formulas and display-score
mappings are in
[Distance and score formulas](#distance-and-score-formulas).

## How skeleton and silhouette are combined

Every track is converted into a **three-channel image sequence** before it is
sent to `SkeletonGaitPP`:

```text
per frame:
  channel 0 = skeleton limb heatmap    (64 x 64)
  channel 1 = skeleton joint heatmap   (64 x 64)
  channel 2 = aligned silhouette       (64 x 64)
```

### 1. Skeleton -> limb + joint heatmaps

For each frame, YOLO11 Pose provides 17 COCO keypoints `(x, y, confidence)`
(matched to the ByteTrack box by IoU).

1. `GaitSequencePreprocessor.build_sequence` cleans the pose: missing or
   invalid joints are zeroed and every valid joint gets visibility `1.0` (the
   GREW checkpoint was trained with binary joint visibility).
2. OpenGait's `GenerateHeatmapTransform` is called once per sequence
   (`datasets/pretreatment_heatmap.py`, settings from
   `configs/skeletongait/pretreatment_heatmap.yaml`):
   - `PadKeypoints` fills missing coordinates with KNN imputation;
   - `CenterAndScaleNormalizer` centers the pose on the hip midpoint (joints 11
     and 12) and scales the body to a `128 x 128` canvas;
   - `GeneratePoseTarget` draws Gaussian maps with `sigma = 8.0`:
     - **limb heatmap**: 17 COCO-17 skeleton bones, reduced to one map by a
       per-pixel maximum;
     - **joint heatmap**: 17 joint Gaussians, reduced to one map by a per-pixel
       maximum;
   - `HeatmapToImage` converts the maps to uint8 images and `HeatmapAlignment`
     crops/resizes each map to `64 x 64`.
3. The result is two skeleton channels `[limb, joint]`, shape `[2, 64, 64]`
   per frame.

### 2. Silhouette -> aligned silhouette channel

1. PaddleSeg PP-HumanSegV2-Lite predicts a per-frame human foreground mask.
   Each ByteTrack box crops its own region from that mask (falling back to a
   pose-derived silhouette when the crop is empty or `--no-segmentation` is
   set).
2. `align_silhouette` converts the cropped mask to binary (`0/255`), crops it
   vertically to the non-empty person rows, resizes it to height `64` while
   preserving aspect ratio (`INTER_CUBIC`), recenters it horizontally from the
   cumulative column mass, and crops/pads to `64 x 64`. This mirrors OpenGait's
   silhouette alignment in `datasets/pretreatment.py`.
3. If segmentation is disabled or fails, `silhouette_from_pose` draws a coarse
   silhouette from the pose keypoints/bones/box and aligns it the same way.
4. The result is one silhouette channel, shape `[1, 64, 64]` per frame.

### 3. Stacking the three channels and final preprocessing

For each frame, the skeleton maps and silhouette are concatenated on the
channel axis:

```text
limb map   [64 x 64] ┐
joint map  [64 x 64] ├─> [3 x 64 x 64] per frame -> [T x 3 x 64 x 64] per track
silhouette [64 x 64] ┘
```

`GaitSequencePreprocessor.build_sequence` concatenates them with
`np.concatenate([heatmaps.astype(np.uint8), silhouettes[:, None]], axis=1)` and
then applies the configured evaluator transform (`BaseSilCuttingTransform` in
the GREW/SUSTech1K configs):

- crop 10 pixels from both the left and right of the `64`-pixel width ->
  height `64`, width `44`;
- divide all three channels by `255` -> values in `[0, 1]`.

The prepared sequence is `[T, 3, 64, 44]` (float32), where `T` is the sequence
length in frames.

### 4. How SkeletonGait++ splits and fuses the channels

`SkeletonGaitPPInference.embed` adds a batch dimension and calls the original
unmodified `SkeletonGaitPP.forward` with `x` of shape `[1, T, 3, 64, 44]` and
`seqL = [[T]]`.

Inside `SkeletonGaitPP.forward`
(`opengait/modeling/models/skeletongait++.py`):

1. `x` is transposed from `[N, T, 3, 64, 44]` to `[N, 3, T, 64, 44]`.
2. The tensor is split into:
   - `maps = pose[:, :2]` — the two skeleton heatmap channels
     (`[N, 2, T, 64, 44]`);
   - `sils = pose[:, -1, ...].unsqueeze(1)` — the silhouette channel
     (`[N, 1, T, 64, 44]`).
3. Two parallel branches process them frame-by-frame:
   - skeleton branch: `map_layer0` -> `map_layer1`;
   - silhouette branch: `sil_layer0` -> `sil_layer1`.
4. `AttentionFusion(sil1, map1)` learns soft attention weights for the two
   branches at every location/channel and blends them:
   `fused = w_sil * sil1 + w_map * map1`, where `w_sil + w_map = 1`.
5. The fused representation passes through P3D spatio-temporal stages
   (`layer2` -> `layer3` -> `layer4`).

In OpenGait's standard test loader, `SkeletonGaitPP.inputs_pretreament` performs
the same stacking (`pose [T, 2, H, W]` + `sil [T, 1, H, W]` ->
`[T, 3, H, W]`; it also horizontally crops pose if the silhouette is non-square
while pose is square). The demo already stacks the prepared channels and passes
them directly to `forward`, so the original network is reused unchanged.

The checkpoint is loaded strictly from the unmodified
`opengait/modeling/models/skeletongait++.py`. The adapter bypasses
`BaseModel.__init__` (which expects DDP/dataset setup) and only calls the
original `build_network` and `load_state_dict`.

## How SkeletonGait++ embeddings are derived

The forward pass keeps the entire sequence together until pooling:

1. **Fused spatio-temporal feature map**: `layer4` outputs
   `[N, C_f, T, H', W']`. For the default GREW config
   (`C = 2`, blocks `[1, 4, 4, 1]`), `C_f = 512` and two spatial stride-2
   stages reduce `64 x 44` to `16 x 11`.
2. **Temporal max pooling (`TP`)**: for each channel and spatial location, take
   the maximum over all `T` frames:
   `z[n, c, h, w] = max_t out4[n, c, t, h, w]`, shape `[N, 512, 16, 11]`.
   `PackSequenceWrapper` uses `seqL` to pool each sequence separately.
3. **Horizontal pyramid pooling (`HPP`)**: split the `16 x 11` map into `16`
   horizontal bins and summarize each bin with mean + max pooling:
   `part[n, c, p]` for `p = 1..16`, shape `[N, 512, 16]`.
4. **Per-part linear projection (`SeparateFCs`)**: apply one linear layer per
   bin, mapping `512 -> 256`, producing `embed_1` with shape `[N, 256, 16]`.

Therefore, for one gait sequence/track the demo's embedding is a
**`[256, 16]` float array**:

- `16` columns = one vector per horizontal body part/bin;
- `256` rows = feature channels for each part.

`SeparateBNNecks` also runs in `forward` for training-time classification, but
the GREW config does not set `use_emb2`, so `forward` returns `embed_1` from
`SeparateFCs` as `inference_feat["embeddings"]`.

```mermaid
flowchart LR
    A["input 1 x T x 3 x 64 x 44"] --> B["transpose to 1 x 3 x T x 64 x 44"]
    B --> C["split: maps 1 x 2 x T x 64 x 44 + sils 1 x 1 x T x 64 x 44"]
    C --> M["map_layer0 → map_layer1"]
    C --> S["sil_layer0 → sil_layer1"]
    M --> F["AttentionFusion<br/>softmax blend of skeleton + silhouette features"]
    S --> F
    F --> L["P3D layers: layer2 → layer3 → layer4"]
    L --> TP["TP: max pool over T"]
    TP --> HPP["HPP: 16 horizontal bins<br/>mean + max per bin"]
    HPP --> FC["SeparateFCs: 512 → 256 per bin"]
    FC --> E["embedding 256 x 16"]
```

Long tracks are split into overlapping windows:

- **Gallery track**: each window is embedded; the identity stores both the list
  of window embeddings and their mean.
- **Probe track (final)**: each window is embedded and the final probe embedding
  is the mean of its window embeddings.
- **Probe track (online updates)**: a rolling `--max-embed-frames` window is
  embedded every `--embed-interval` frames, the last `--embedding-history`
  embeddings are averaged, and the resulting distances are EMA-smoothed.

## Distance and score formulas

Let a probe embedding be `x ∈ R^{C×P}` and a gallery embedding be
`y ∈ R^{C×P}`, with `C = 256` channels and `P = 16` horizontal parts/bins.
For bin `p`, write `x_{c,p}` and `y_{c,p}` for channel `c`.

Both metrics compare **bin by bin** and average the 16 bin results. Lower
distance always means a closer match. OpenGait's `cuda_dist`
(`opengait/evaluation/metric.py`) is reimplemented for the demo's inference
device in `SkeletonGaitPPInference.compute_distances`
(`gait_demo/opengait_adapter.py`).

### Euclidean metric (`euc`, default for GREW and SUSTech1K)

For each bin `p`, compute the standard Euclidean distance between the two
256-dimensional part vectors:

```text
d_p(x, y) = sqrt( Σ_{c=1..C} (x_{c,p} - y_{c,p})^2 )

D_euc(x, y) = (1 / P) * Σ_{p=1..P} d_p(x, y)
```

The demo displays a bounded, higher-is-better score:

```text
score_euc = 1 / (1 + max(0, D_euc))
```

Example: `D_euc = 0.50` -> `score_euc = 1 / 1.50 = 0.667`; `D_euc = 1.00` ->
`score_euc = 0.500`; `D_euc = 0` -> `score_euc = 1.0`.

### Cosine metric (`cos`)

First L2-normalize the 256-channel vector of each bin:

```text
x̂_p = x_p / ||x_p||_2        ŷ_p = y_p / ||y_p||_2
```

Then average the per-bin cosine similarities:

```text
sim_p(x, y) = Σ_{c=1..C} x̂_{c,p} * ŷ_{c,p}

D_cos(x, y) = 1 - (1 / P) * Σ_{p=1..P} sim_p(x, y)
```

OpenGait's `cuda_dist` returns `D_cos` (lower is better). The demo's display
score is the mean cosine similarity itself:

```text
score_cos = 1 - D_cos = (1 / P) * Σ_{p=1..P} sim_p(x, y)
```

Higher is better; for typical embeddings this lies in `[0, 1]`.

> `score_euc` and `score_cos` are display-friendly mappings, not calibrated
> probabilities. Ranking is always by ascending distance (equivalently
> descending score for these two monotonic mappings).

### Temporal-window matching and Top-K

When a gallery identity has multiple window embeddings, the distance to that
identity is the **minimum distance across its windows**:

```text
D(x, identity_g) = min_{w ∈ windows(g)} D(x, y_{g,w})
```

The gallery identities for a probe track are sorted by `D` ascending; the
first `--top_k` values become the Top-K list. `--match-threshold` (if set)
checks only the best distance: if `D_best > threshold`, status becomes `Unknown`
(the closest candidate is still displayed); otherwise status is
`Reliable`/`Matched`.

## Inference flowchart

The flowchart below follows the actual code path (classes and functions in
`gait_demo/`).

```mermaid
flowchart TD
    A["demo.py → cli.main()<br/>parse args + _validate_args()"] --> B["cli.run()"]

    subgraph LOAD [Load models, preprocessor and detectors]
        B --> C["SkeletonGaitPPInference.__init__()"]
        C --> C1["load_checkpoint_state_dict()"]
        C1 --> C2["no --config:<br/>find_matching_config()<br/>then load_config()"]
        C2 --> C3["_load_skeletongaitpp_class()<br/>build_network() + load_state_dict(strict)<br/>to(device) + eval()"]
        C3 --> C4["build_evaluator_transform()"]
        B --> P["GaitSequencePreprocessor.__init__()<br/>load_heatmap_preprocessing_module()<br/>_load_heatmap_cfg()"]
        B --> T["VideoPersonTracker.__init__()<br/>YOLOX ONNX + ByteTrack + YOLO11 Pose + PaddleSeg"]
        B --> S["DemoSettings"]
        C4 --> READY["model, preprocessor, tracker and settings ready"]
        P --> READY
        T --> READY
        S --> READY
    end

    subgraph GAL [1. Gallery enrollment - GalleryBuilder.build]
        READY --> G0["expand_video_sources()<br/>resolve_gallery_video_paths()"]
        G0 --> G1["for each gallery video:<br/>tracker.process_video(source)"]
        G1 --> G1a["detect_frame() per frame:<br/>YOLOX detect() → ByteTrack update()<br/>YOLO11 Pose detect() → IoU match to tracks<br/>PaddleSeg predict_mask() → _crop_silhouette()<br/>align_silhouette() or silhouette_from_pose()"]
        G1a --> G2["for each track: _extract_candidate()"]
        G2 --> G2a{"is_reliable_track()?"}
        G2a -->|No| G2r["record rejected_track"]
        G2a -->|Yes| G2b["build_sequence()<br/>heatmaps + silhouette → T x 3 x 64 x 44<br/>BaseSilCuttingTransform"]
        G2b --> G2c["trim_sequence_edges()"]
        G2c --> G2d["embed_window_embeddings()<br/>overlapping windows of at most max_embed_frames"]
        G2d --> G2e{"dedup threshold set and<br/>non-overlapping match?"}
        G2e -->|Yes| G2f["merge into existing Gallery ID<br/>keep longer template + alias"]
        G2e -->|No| G2g["new Gallery ID<br/>window embeddings + mean"]
        G2f --> G3["after all videos:<br/>AnnotationRenderer.render_gallery()<br/>write gallery MP4 + per-person Top-K gallery"]
        G2g --> G3
        G2r --> G3
    end

    subgraph MATCH [2. Matcher setup]
        G3 --> M0["GaitMatcher.__init__()<br/>flatten gallery window embeddings<br/>metric = euc or cos"]
    end

    subgraph PROBE [3. Probe processing - ProbeProcessor.process]
        M0 --> P0["open probe video; for each frame:<br/>tracker.detect_frame() + Top-K collector"]
        P0 --> P1["add observation to Track state"]
        P1 --> P2{"_update_state() due?<br/>first result or embed_interval elapsed"}
        P2 -->|No| P7{"more frames?"}
        P2 -->|Yes| P4{"is_reliable_track() on rolling<br/>max_embed_frames window?"}
        P4 -->|No| P3a["status = Collecting<br/>keep previous result if any"]
        P4 -->|Yes| P5["build_sequence() → trim_sequence_edges()<br/>inference.embed()"]
        P5 --> P6["append to embedding_history → mean<br/>GaitMatcher.distances()<br/>EMA smooth → result_from_distances()"]
        P3a --> P7
        P6 --> P7
        P7 -->|Yes| P0
        P7 -->|No| P8["after last frame: _finalize_state() per track<br/>full-track build_sequence() → trim<br/>inference.embed_windows() → match_embedding()"]
        P8 --> P9["_render_probe_video_outputs()<br/>all-persons probe + target Top-K probe<br/>write _probe and _probe_topk MP4s<br/>finalize per-person Top-K gallery"]
    end

    P9 --> OUT["write_summary_json()<br/>summary JSON next to probe video"]
    OUT --> DONE["log final Top-K results<br/>return exit code 0"]
```

For a quick text version of the same flow:

```text
demo.py -> cli.run()
  -> load checkpoint + auto config + evaluator transform
  -> load heatmap preprocessing config
  -> load YOLOX ONNX + YOLO11 Pose + PaddleSeg PP-HumanSegV2-Lite (CPU)
  -> gallery: track videos -> per-track quality gate -> build [T,3,64,44]
             -> trim -> embed windows -> Gallery IDs -> render gallery video
             -> per-person Top-K frame gallery (independent per track ID)
  -> GaitMatcher (gallery windows + metric)
  -> probe: track frame-by-frame -> online rolling embed + EMA matching
           -> finalize every track with full-track window embeddings
           -> render all-persons _probe and target Top-K _probe_topk videos
           -> per-person Top-K frame gallery (independent per track ID)
  -> write per-person Top-K gallery manifest + summary JSON
```

## Robustness and temporal aggregation

- **Occlusions / missed detections**: observations are stored per frame. Gaps
  longer than `--max-gap` split a track into segments and the best segment is
  used; short internal gaps are filled by imputing the temporally nearest
  observation of the same track (pose + silhouette) so timing is preserved.
- **Short tracks**: quality gating (`--min-track-frames`,
  `--min-valid-pose-frames`, `--min-valid-silhouette-frames`,
  `--min-keypoints`) prevents embeddings from insufficient sequences.
- **Edge trimming**: by default 10% of frames are trimmed from both track ends
  (`--edge-trim-ratio 0.1`) to reduce entry/exit and partial-occlusion noise;
  set it to `0` to disable.
- **Long tracks / memory**: embeddings are computed over overlapping windows of
  at most `--max-embed-frames` frames. Gallery identities keep their per-window
  embeddings and a probe is scored against the closest gallery temporal window
  per identity (using the averaged probe embedding), while the finalized probe
  embedding itself is averaged over its overlapping windows.
- **Temporal stability online**: probe tracks update every
  `--embed-interval` frames using a rolling window, average recent window
  embeddings (`--embedding-history`), and smooth distance vectors with EMA
  (`--score-smoothing`). If a previously reliable track briefly loses valid
  observations during occlusion, its previous result is retained until it can
  be updated again.
- **Duplicate gallery identities**: optional deduplication via
  `--gallery-dedup-threshold` (disabled by default), never merging tracks that
  overlap in time.

## Module overview

| File | Responsibility |
| --- | --- |
| `demo.py` | CLI entry point. |
| `gait_demo/cli.py` | Argument parsing, validation, orchestration and final logging. |
| `gait_demo/opengait_adapter.py` | Unmodified OpenGait model loading/inference (SkeletonGait++ and DeepGaitV2/SkeletonGait), architecture detection + config auto-selection, heatmap module loading, OpenGait metric computation. |
| `gait_demo/preprocessing.py` | Silhouette alignment and pose-heatmap + silhouette sequence construction using OpenGait preprocessing classes. |
| `gait_demo/detection.py` | CPU-only person stack: YOLOX ONNX detector, ByteTrack tracker, YOLO11 Pose landmarks, PaddleSeg PP-HumanSegV2-Lite silhouettes, pose/box association, track data structures. |
| `gait_demo/gallery_topk.py` | Per-person Top-K frame gallery: bounded per-track selection, deterministic quality ranking, crop/contact-sheet/manifest writing. |
| `gait_demo/matching.py` | Gallery identity / candidate data classes, Top-K matching, score mapping. |
| `gait_demo/pipeline.py` | Gallery enrollment/dedup, gallery/probe video rendering, online probe tracking/aggregation, finalization, summary JSON writing. |
| `gait_demo/visualization.py` | OpenCV annotation rendering (boxes, Gallery IDs, tracker IDs, skeletons, Top-K panel, status). |
| `gait_demo/utils.py` | Logging, path resolution, weight downloads (YOLOX/YOLO11/PaddleSeg), CPU runtime/threading setup, frame resize helpers. |
| `scripts/download_demo_assets.py` | Downloads the SkeletonGait++ checkpoint plus YOLOX, YOLO11 Pose and PaddleSeg weights. |

The pipeline classes (`GalleryBuilder`, `GaitMatcher`, `ProbeProcessor`,
`AnnotationRenderer`) are independent of argparse and return structured results
and frames, so a web/GUI front end can reuse them without the CLI.

## Useful options

| Option | Default | Notes |
| --- | --- | --- |
| `--top_k` | `3` | Top-K gallery **identities** shown per probe track; clamped to gallery size with a warning. |
| `--person-top-k` | `5` | K for the per-person Top-K **frame** gallery and the target's Top-K matched probe video. |
| `--gallery-top-k-dir` | `<probe_stem>_gallery_topk/` | Output directory for the per-person Top-K frame gallery. |
| `--config` | auto | Auto-selected from checkpoint architecture; supports `SkeletonGaitPP` and `DeepGaitV2` (SkeletonGait). |
| `--checkpoint` | `weights/SkeletonGaitPP-180000.pt` if present, else `weights/SkeletonGaitPP_30_DA-50000.pt` | Must match the config architecture. |
| `--device` | `cpu` | CPU-only pipeline; `auto`/`cuda` are ignored with a warning. |
| `--det-model` | `weights/yolox_tiny.onnx` | YOLOX ONNX person detector (COCO class 0); pass `yolox_s.onnx` for higher accuracy. |
| `--pose-model` | `weights/yolo11n-pose.pt` | YOLO11 Pose landmarks; pass a larger `yolo11*-pose.pt` for accuracy. |
| `--seg-model` | `weights/paddleseg_pp_humansegv2_lite/.../model.pdparams` | PaddleSeg PP-HumanSegV2-Lite checkpoint. |
| `--det-conf` / `--det-iou` | `0.25` / `0.45` | YOLOX person detection score and NMS IoU thresholds. |
| `--no-segmentation` | off | Use pose-derived silhouette fallback. |
| `--pose-conf` / `--seg-conf` | `0.25` / `0.5` | YOLO11 Pose confidence and PaddleSeg foreground probability thresholds. |
| `--tracker` | `bytetrack.yaml` | ByteTrack config (Ultralytics tracker YAML or local path). |
| `--imgsz` | `640` | YOLO11 Pose inference size. |
| `--frame-stride` | `1` | Run detection every Nth frame (`1` = every frame). |
| `--resize` | unset | Optional frame resize: max side (e.g. `640`) or `WxH` (e.g. `960x540`). |
| `--num-threads` | `0` (auto) | CPU threads for torch / ONNX Runtime / PaddlePaddle. |
| `--min-track-frames` | `16` | Minimum sequence span before embedding. |
| `--min-valid-pose-frames` | `8` | Minimum frames with >= `--min-keypoints` valid keypoints. |
| `--min-valid-silhouette-frames` | `8` | Minimum frames with non-empty silhouette. |
| `--max-gap` | `15` | Internal gap split/imputation threshold. |
| `--edge-trim-ratio` | `0.1` | Fraction trimmed from each track end before embedding (`0` disables). |
| `--max-embed-frames` | `120` | Max frames per embedding window; reduce if CPU memory is tight. |
| `--embed-interval` | `10` | Online probe update interval. |
| `--score-smoothing` | `0.5` | Distance EMA factor (`1.0` disables smoothing). |
| `--match-threshold` | unset | Optional distance cutoff; larger best distances become `Unknown`. Calibrate for your data/config. |
| `--gallery-dedup-threshold` | unset (disabled) | Optional gallery duplicate merge distance; `<= 0` also disables. Overlapping tracks are never merged. |
| `--display` | off | Show annotated frames (press `q`/Esc). Falls back gracefully in headless environments. |
| `--show-keypoints` | off | Draw skeletons. |
| `--annotation-scale` | `1.0` | Multiplier for resolution-adaptive fonts, boxes, labels, and Top-K panel. |
| `--output` | `output/demo_result.mp4` | Base output path; derives `_gallery`, `_probe`, and `_probe_topk` video paths. |
| `--gallery-output` | auto (`<output_stem>_gallery<ext>`) | Annotated gallery video path, or directory for multiple gallery sources. |
| `--json` | auto (`<probe_stem>_summary.json`) | Summary JSON path. |
| `--max-frames` | unset | Limit probe frames for quick testing. |

## Notes and limitations

- **CPU-only by design.** All models run on CPU (ONNX Runtime CPU provider,
  PaddlePaddle CPU, Ultralytics CPU, PyTorch CPU). Expect roughly 1.5–3 FPS
  end-to-end on a modest multi-core CPU at 768×432 with the default tiny
  models (detection+tracking only is faster than the full probe stage, which
  also embeds sequences and renders the annotated video). Use `--resize`,
  `--frame-stride`, or `--num-threads` to tune speed.
- YOLOX (`yolox_tiny.onnx`), YOLO11 Pose (`yolo11n-pose.pt`) and PaddleSeg
  PP-HumanSegV2-Lite are lightweight generic models, not fine-tuned for gait
  datasets; accuracy depends on clear, reasonably large person crops and good
  masks. Pass larger variants (`--det-model weights/yolox_s.onnx`,
  `--pose-model weights/yolo11s-pose.pt`, etc.) if accuracy matters more than
  speed.
- Silhouettes come from a single per-frame PaddleSeg foreground mask; each
  tracked box gets an aligned crop. Overlapping people share the same
  foreground mask and may bleed into each other's crop. If segmentation fails
  or is disabled, the pipeline falls back to pose-derived silhouettes and
  records `from_segmentation=false`.
- Pose keypoints are matched to ByteTrack boxes by IoU (plus optional
  containment), so a missed pose detection yields a zero-keypoint observation
  for that frame rather than a new identity.
- The GREW checkpoint is a heatmap-only SkeletonGait (DeepGaitV2) model, so it
  uses only the two pose-heatmap channels; the SUSTech1K SkeletonGait++
  checkpoint additionally fuses the silhouette channel. On in-the-wild
  videos with strong side views, bags/backpacks, partial frame-edge crops or
  poor segmentation masks, gallery matching can be less reliable than on clean
  front/back views. Use clean gallery/probe views and inspect the annotated
  output and Top-K candidates.
- `--match-threshold` is optional and dataset/config dependent. Without it,
  every reliable probe track shows its closest gallery identity as Reliable;
  with it, distances above the threshold are reported as Unknown while the
  closest candidates remain visible.
- Tracker IDs are persistent within a video, but a very long disappearance can
  cause ByteTrack to create a new ID. Probe tracks are matched independently;
  gallery tracks can optionally be deduplicated by embedding distance.
- Heatmap preprocessing follows `configs/skeletongait/pretreatment_heatmap.yaml`
  exactly. If you use a different SkeletonGait++ checkpoint that requires
  different preprocessing, pass `--heatmap-config` and a matching `--config`.
