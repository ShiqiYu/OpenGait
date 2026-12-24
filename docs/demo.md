# SkeletonGait++ Video Demo

An end-to-end video-based gait recognition demo built on the existing OpenGait
**SkeletonGait++** implementation, configs, preprocessing and checkpoints.

Given one or more gallery videos and a probe video, the demo:

1. Detects and tracks people in every video (YOLO11x pose + ByteTrack, plus YOLO11x
   segmentation for silhouettes).
2. Builds SkeletonGait++ inputs (COCO-17 pose heatmaps + aligned silhouettes)
   for each track.
3. Extracts embeddings with the unmodified `SkeletonGaitPP` network and a
   matching SkeletonGait++ checkpoint.
4. Turns reliable gallery tracks into distinct gallery identities (optionally
   merging duplicate/fragmented tracks by embedding distance).
5. Matches each probe track against the gallery, reporting Top-K identities,
   distances, scores and reliability status.
6. Saves an annotated **gallery** video (per-person Gallery IDs) and an
   annotated **probe** video (matched Gallery IDs), plus a JSON summary.

OpenGait model, architecture and evaluator code are **not** modified.

## Setup

### 1. Python dependencies

The demo adds dependencies beyond core OpenGait (Ultralytics, OpenCV,
torchvision, `lap`, etc.). They are documented in [requirements.txt](../requirements.txt).

```bash
# If needed, install the PyTorch build matching your CUDA environment first.
pip install -r requirements.txt
```

The tested environment uses Python 3.10, PyTorch 2.12.1+cu130, torchvision
0.27.1+cu130, OpenCV 5.1, Ultralytics 8.4.x, `einops`, `lap`, and `tensorboard`
(required by OpenGait's imports). `tensorboard` was added because OpenGait's
`BaseModel` imports it even though the demo does not train or use TensorBoard.
`scikit-learn` is required by OpenGait's KNN keypoint padding.

### 2. Pretrained weights

The demo defaults to the official SkeletonGait++ GREW checkpoint when it is
present, and otherwise falls back to the SUSTech1K checkpoint:

| File | Source | Matching config |
| --- | --- | --- |
| `weights/SkeletonGaitPP-180000.pt` (default when present) | [OpenGait model zoo GREW checkpoint](https://huggingface.co/opengait/OpenGait/resolve/main/GREW/DeepGaitV2/SkeletonGait/checkpoints/SkeletonGait-180000.pt) | auto-selected `configs/skeletongait/skeletongait++_GREW.yaml` |
| `weights/SkeletonGaitPP_30_DA-50000.pt` | [OpenGait model zoo SUSTech1K checkpoint](https://huggingface.co/opengait/OpenGait/resolve/main/SUSTech1K/SkeletonGaitPP/SkeletonGaitPP/checkpoints/SkeletonGaitPP_30_DA-50000.pt) | auto-selected `configs/skeletongait/skeletongait++_SUSTech1K.yaml` |
| `weights/yolo11x-pose.pt` (default) | Ultralytics YOLO11x pose release asset | — |
| `weights/yolo11x-seg.pt` (default) | Ultralytics YOLO11x segmentation release asset | — |

YOLO weights are downloaded and are cached in `weights/` (ignored by git via
`*.pt`). Download or verify all assets with:

```bash
# Default preset is GREW (SkeletonGaitPP-180000.pt).
python scripts/download_demo_assets.py --preset grew

# Or explicitly request the SUSTech1K checkpoint.
python scripts/download_demo_assets.py --preset sustech1k
```

`--checkpoint` can point to any local checkpoint path. `--config` is optional:
when omitted, the demo inspects the checkpoint architecture and auto-selects
the matching SkeletonGait++ config from `configs/skeletongait/`
(`SkeletonGaitPP-180000.pt` selects `skeletongait++_GREW.yaml`;
`SkeletonGaitPP_30_DA-50000.pt` selects `skeletongait++_SUSTech1K.yaml`).
If auto-selection fails, pass `--config` explicitly with a SkeletonGait++
config that matches the checkpoint.

## Usage

Default command (uses `weights/SkeletonGaitPP-180000.pt` and auto-selects the
GREW config when available):

```bash
python demo.py \
  --gallery gallery.mp4 \
  --probe probe3.mp4 \
  --top_k 3 \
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

The demo saves **two** annotated videos:

- **Gallery video**: shows each gallery track with its assigned
  `Gallery ID N: <name>` and a separate `gallery track <id>` label. Rejected or
  insufficient tracks are marked as such.
- Annotations are resolution-adaptive (font size, box thickness, label cards,
  panel dimensions and spacing scale with the frame's short side) and use
  bold duplex fonts, dark semi-transparent cards with colored accents, and
  collision-avoiding label placement. Use `--annotation-scale` to tune all
  visualization sizes together.
- **Probe video**: shows each probe track's persistent tracker ID
  (`probe track <id>`) and, once reliable, the matched
  `Gallery ID N: <name>` with distance/score. A side panel lists the full
  **Top-K** candidate list and per-track status.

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

## Outputs

- Annotated probe video at `--output` (default `output/demo_result.mp4`).
- Annotated gallery video(s): by default saved next to the probe output as
  `<probe_output_stem>_gallery.mp4` (for example
  `output/demo_result_gallery.mp4`). Use `--gallery-output` to override the
  path; with multiple gallery source videos, pass a directory (one annotated
  video is written per source).
- Summary JSON next to the probe video (`<output_stem>_summary.json`) or at
  `--json`. It contains:
  - `gallery.identities` with source/track/frame statistics,
  - `gallery.rejected_tracks` with rejection reasons,
  - `gallery.annotated_videos` / `outputs.annotated_gallery_videos` with the
    written gallery video path(s),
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

For each frame, YOLO pose provides 17 COCO keypoints `(x, y, confidence)`.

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

1. YOLO11x segmentation predicts a person mask; `match_boxes_to_masks` matches
   it to each pose box by IoU (with a containment fallback).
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
        B --> T["VideoPersonTracker.__init__()<br/>YOLO pose + optional YOLO seg"]
        B --> S["DemoSettings"]
        C4 --> READY["model, preprocessor, tracker and settings ready"]
        P --> READY
        T --> READY
        S --> READY
    end

    subgraph GAL [1. Gallery enrollment - GalleryBuilder.build]
        READY --> G0["expand_video_sources()<br/>resolve_gallery_video_paths()"]
        G0 --> G1["for each gallery video:<br/>tracker.process_video(source)"]
        G1 --> G1a["detect_frame() per frame:<br/>YOLO pose track() + optional seg predict()<br/>match_boxes_to_masks() → _crop_silhouette()<br/>align_silhouette() or silhouette_from_pose()"]
        G1a --> G2["for each track: _extract_candidate()"]
        G2 --> G2a{"is_reliable_track()?"}
        G2a -->|No| G2r["record rejected_track"]
        G2a -->|Yes| G2b["build_sequence()<br/>heatmaps + silhouette → T x 3 x 64 x 44<br/>BaseSilCuttingTransform"]
        G2b --> G2c["trim_sequence_edges()"]
        G2c --> G2d["embed_window_embeddings()<br/>overlapping windows of at most max_embed_frames"]
        G2d --> G2e{"dedup threshold set and<br/>non-overlapping match?"}
        G2e -->|Yes| G2f["merge into existing Gallery ID<br/>keep longer template + alias"]
        G2e -->|No| G2g["new Gallery ID<br/>window embeddings + mean"]
        G2f --> G3["after all videos:<br/>AnnotationRenderer.render_gallery()<br/>write gallery MP4"]
        G2g --> G3
        G2r --> G3
    end

    subgraph MATCH [2. Matcher setup]
        G3 --> M0["GaitMatcher.__init__()<br/>flatten gallery window embeddings<br/>metric = euc or cos"]
    end

    subgraph PROBE [3. Probe processing - ProbeProcessor.process]
        M0 --> P0["open probe video; for each frame:<br/>tracker.detect_frame()"]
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
        P8 --> P9["_render_final_probe_video()<br/>AnnotationRenderer.render()<br/>boxes, track IDs, Gallery IDs, Top-K panel<br/>write probe MP4"]
    end

    P9 --> OUT["write_summary_json()<br/>summary JSON next to probe video"]
    OUT --> DONE["log final Top-K results<br/>return exit code 0"]
```

For a quick text version of the same flow:

```text
demo.py -> cli.run()
  -> load checkpoint + auto config + evaluator transform
  -> load heatmap preprocessing config
  -> load YOLO pose/seg models
  -> gallery: track videos -> per-track quality gate -> build [T,3,64,44]
             -> trim -> embed windows -> Gallery IDs -> render gallery video
  -> GaitMatcher (gallery windows + metric)
  -> probe: track frame-by-frame -> online rolling embed + EMA matching
           -> finalize every track with full-track window embeddings
           -> render probe video with Top-K panel
  -> write summary JSON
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
| `gait_demo/opengait_adapter.py` | Unmodified SkeletonGait++ network loading/inference, config auto-selection/loading, heatmap module loading, OpenGait metric computation. |
| `gait_demo/preprocessing.py` | Silhouette alignment and pose-heatmap + silhouette sequence construction using OpenGait preprocessing classes. |
| `gait_demo/detection.py` | YOLO pose tracking (ByteTrack), YOLO segmentation masks, pose-mask matching, track data structures. |
| `gait_demo/matching.py` | Gallery identity / candidate data classes, Top-K matching, score mapping. |
| `gait_demo/pipeline.py` | Gallery enrollment/dedup, gallery/probe video rendering, online probe tracking/aggregation, finalization, summary JSON writing. |
| `gait_demo/visualization.py` | OpenCV annotation rendering (boxes, Gallery IDs, tracker IDs, skeletons, Top-K panel, status). |
| `gait_demo/utils.py` | Logging, path resolution, weight downloads. |
| `scripts/download_demo_assets.py` | Downloads checkpoint and YOLO weights. |

The pipeline classes (`GalleryBuilder`, `GaitMatcher`, `ProbeProcessor`,
`AnnotationRenderer`) are independent of argparse and return structured results
and frames, so a web/GUI front end can reuse them without the CLI.

## Useful options

| Option | Default | Notes |
| --- | --- | --- |
| `--top_k` | `3` | Clamped to gallery size with a warning. |
| `--config` | auto | Auto-selected from checkpoint architecture; must have `model_cfg.model: SkeletonGaitPP`. |
| `--checkpoint` | `weights/SkeletonGaitPP-180000.pt` if present, else `weights/SkeletonGaitPP_30_DA-50000.pt` | Must match the config architecture. |
| `--device` | `auto` | Uses CUDA when available, else CPU. |
| `--pose-model` / `--seg-model` | `weights/yolo11x-pose.pt` / `weights/yolo11x-seg.pt` | Missing known YOLO weights auto-download unless `--no-auto-download-weights`; pass `yolo11n-*` for faster CPU runs. |
| `--no-segmentation` | off | Use pose-derived silhouette fallback. |
| `--pose-conf` / `--seg-conf` | `0.25` | Detection thresholds. |
| `--tracker` | `bytetrack.yaml` | Ultralytics tracker config. |
| `--imgsz` | `640` | YOLO inference size. |
| `--min-track-frames` | `16` | Minimum sequence span before embedding. |
| `--min-valid-pose-frames` | `8` | Minimum frames with >= `--min-keypoints` valid keypoints. |
| `--min-valid-silhouette-frames` | `8` | Minimum frames with non-empty silhouette. |
| `--max-gap` | `15` | Internal gap split/imputation threshold. |
| `--edge-trim-ratio` | `0.1` | Fraction trimmed from each track end before embedding (`0` disables). |
| `--max-embed-frames` | `120` | Max frames per embedding window; reduce if GPU OOM. |
| `--embed-interval` | `10` | Online probe update interval. |
| `--score-smoothing` | `0.5` | Distance EMA factor (`1.0` disables smoothing). |
| `--match-threshold` | unset | Optional distance cutoff; larger best distances become `Unknown`. Calibrate for your data/config. |
| `--gallery-dedup-threshold` | unset (disabled) | Optional gallery duplicate merge distance; `<= 0` also disables. Overlapping tracks are never merged. |
| `--display` | off | Show annotated frames (press `q`/Esc). Falls back gracefully in headless environments. |
| `--show-keypoints` | off | Draw skeletons. |
| `--annotation-scale` | `1.0` | Multiplier for resolution-adaptive fonts, boxes, labels, and Top-K panel. |
| `--output` | `output/demo_result.mp4` | Annotated probe video path or directory. |
| `--gallery-output` | auto (`<probe_stem>_gallery.mp4`) | Annotated gallery video path, or directory for multiple gallery sources. |
| `--json` | auto (`<probe_stem>_summary.json`) | Summary JSON path. |
| `--max-frames` | unset | Limit probe frames for quick testing. |

## Notes and limitations

- The detector/segmenter are generic YOLO11 models, not fine-tuned for gait
  datasets; accuracy depends on clear, reasonably large person crops and good
  masks. Use larger YOLO variants by passing `--pose-model` / `--seg-model` if
  needed.
- The GREW checkpoint is trained on GREW-style silhouettes. On in-the-wild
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
