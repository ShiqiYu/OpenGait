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

Distances use OpenGait's evaluator metric (`cuda_dist`):

- `euc` (GREW and SUSTech1K configs): per-HPM-bin Euclidean distance averaged
  over the 16 bins. Lower is better. Display score is `1 / (1 + distance)`.
- `cos`: `1 - mean cosine similarity` per bin. Lower is better. Display score
  is the mean cosine similarity.

## How SkeletonGait++ inputs are built

The demo reuses OpenGait code directly without editing it:

- `datasets/pretreatment_heatmap.py` and
  `configs/skeletongait/pretreatment_heatmap.yaml`:
  COCO-17 keypoints -> KNN padding (`PadKeypoints`) ->
  hip-centered, height-scaled normalization (`CenterAndScaleNormalizer`,
  128px heatmap canvas) -> limb and joint Gaussian heatmaps
  (`GeneratePoseTarget`) -> aligned 64x64 image (`HeatmapAlignment`).
  The GREW SkeletonGait++ checkpoint was trained with binary joint visibility,
  so valid keypoints are given confidence `1.0` (and invalid/missing joints
  `0.0`) before OpenGait's transform is called once per sequence.
- Person segmentation masks (YOLO11x segmentation matched to each pose box by
  IoU) are converted to binary silhouettes and cropped/aligned to the person
  box using the same vertical crop, aspect-preserving resize (`INTER_CUBIC`)
  and horizontal cumulative-sum centering as OpenGait's silhouette
  preprocessing. If segmentation is disabled or unavailable, a coarse
  silhouette is drawn from the pose keypoints as a fallback.
- The configured evaluator transform (`BaseSilCuttingTransform` for GREW and
  SUSTech1K) crops 64x64 frames to 64x44 and scales to `[0, 1]`.
- Per-frame channels are `[limb heatmap, joint heatmap, silhouette]`; the
  sequence is passed directly to the original `SkeletonGaitPP.forward` as
  `[1, T, 3, 64, 44]` with the correct sequence length. The embedding comes
  from the existing `SeparateFCs` output (`[256, 16]`).

The model checkpoint is loaded strictly with
`opengait/modeling/models/skeletongait++.py` unmodified. The adapter bypasses
`BaseModel.__init__` (which expects DDP/dataset setup) and only calls the
original `build_network` and `load_state_dict`.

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
