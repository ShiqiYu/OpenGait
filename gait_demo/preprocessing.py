"""Build SkeletonGait++ inputs from tracked person observations.

The pose-map branch reuses the exact preprocessing classes from
``datasets/pretreatment_heatmap.py`` and the existing config
``configs/skeletongait/pretreatment_heatmap.yaml``.  Silhouettes are aligned
with the same procedure OpenGait uses for silhouette datasets before applying
the configured ``evaluator_cfg.transform`` (``BaseSilCuttingTransform`` for the
SUSTech1K SkeletonGait++ checkpoint).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from .opengait_adapter import (
    DEFAULT_HEATMAP_CONFIG,
    REPO_ROOT,
    load_heatmap_preprocessing_module,
)

logger = logging.getLogger(__name__)

# COCO-17 skeleton edges used for the pose fallback silhouette.
COCO17_EDGES = (
    (0, 1), (0,2), (1,3), (2,4), (0,5), (5,7), (7,9),
    (0,6), (6,8), (8,10), (5,11), (11,13), (13,15),
    (6,12), (12,14), (14,16), (11,12),
)


def align_silhouette(mask: np.ndarray, img_size: int = 64) -> np.ndarray:
    """Align a person mask the OpenGait way and return ``[img_size, img_size]``.

    This mirrors the vertical crop / aspect-preserving resize / horizontal
    centering in ``datasets/pretreatment.py``.  The silhouette is returned as
    uint8 values in ``{0..255}``; the evaluator transform later crops it to
    64x44 (for ``BaseSilCuttingTransform``) and divides by 255.
    """
    if mask is None:
        return np.zeros((img_size, img_size), dtype=np.uint8)
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.ndim != 2 or mask.size == 0:
        return np.zeros((img_size, img_size), dtype=np.uint8)

    binary = (mask > 0).astype(np.uint8) * 255
    y_sum = binary.sum(axis=1)
    ys = np.where(y_sum > 0)[0]
    if ys.size == 0:
        return np.zeros((img_size, img_size), dtype=np.uint8)

    y_top, y_btm = int(ys[0]), int(ys[-1])
    img = binary[y_top:y_btm + 1, :]
    height, width = img.shape[:2]
    if height <= 0 or width <= 0:
        return np.zeros((img_size, img_size), dtype=np.uint8)

    ratio = width / float(height)
    resized_width = max(1, int(img_size * ratio))
    img = cv2.resize(img, (resized_width, img_size), interpolation=cv2.INTER_CUBIC)

    x_sum = img.sum(axis=0).astype(np.float64)
    total = float(x_sum.sum())
    if total <= 0:
        return np.zeros((img_size, img_size), dtype=np.uint8)
    above_half = np.nonzero(x_sum.cumsum() > total / 2.0)[0]
    x_center = int(above_half[0]) if above_half.size > 0 else 0
    x_center = min(max(x_center, 0), img.shape[1] - 1)

    half_width = img_size // 2
    left = x_center - half_width
    right = x_center + half_width
    if left < 0 or right > img.shape[1]:
        pad = np.zeros((img.shape[0], half_width), dtype=img.dtype)
        img = np.concatenate([pad, img, pad], axis=1)
        left += half_width
        right += half_width

    if right - left < img_size:
        right = left + img_size
    if right > img.shape[1]:
        pad_right = right - img.shape[1]
        img = np.concatenate(
            [img, np.zeros((img.shape[0], pad_right), dtype=img.dtype)], axis=1
        )
    if left < 0:
        pad_left = -left
        img = np.concatenate(
            [np.zeros((img.shape[0], pad_left), dtype=img.dtype), img], axis=1
        )
        right += pad_left
        left = 0

    crop = img[:, left:right]
    if crop.shape[0] != img_size or crop.shape[1] != img_size:
        out = np.zeros((img_size, img_size), dtype=img.dtype)
        h = min(img_size, crop.shape[0])
        w = min(img_size, crop.shape[1])
        out[:h, :w] = crop[:h, :w]
        crop = out
    return np.ascontiguousarray(crop.astype(np.uint8))


def silhouette_from_pose(
    keypoints: np.ndarray, bbox: np.ndarray, frame_shape: Tuple[int, int]
) -> np.ndarray:
    """Rough silhouette fallback drawn from pose keypoints/box.

    Used only when the segmentation model is disabled or fails to produce a
    mask for a detection.  The normal path uses real person masks from YOLO
    segmentation.
    """
    height, width = int(frame_shape[0]), int(frame_shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = [float(v) for v in bbox]
    box_h = max(1.0, y2 - y1)
    valid = []
    if keypoints is not None and keypoints.shape[0] == 17:
        for index in range(17):
            x, y, conf = keypoints[index]
            if np.isfinite([x, y, conf]).all() and conf > 0:
                valid.append((int(round(min(max(x, 0), width - 1))),
                              int(round(min(max(y, 0), height - 1)))))

    if len(valid) >= 3:
        hull = cv2.convexHull(np.asarray(valid, dtype=np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
    if len(valid) >= 2:
        thickness = max(3, int(round(box_h * 0.07)))
        for start, end in COCO17_EDGES:
            if keypoints[start, 2] > 0 and keypoints[end, 2] > 0:
                p1 = (int(round(min(max(keypoints[start, 0], 0), width - 1))),
                      int(round(min(max(keypoints[start, 1], 0), height - 1))))
                p2 = (int(round(min(max(keypoints[end, 0], 0), width - 1))),
                      int(round(min(max(keypoints[end, 1], 0), height - 1))))
                cv2.line(mask, p1, p2, 255, thickness, cv2.LINE_AA)
        radius = max(2, int(round(box_h * 0.03)))
        for point in valid:
            cv2.circle(mask, point, radius, 255, -1, cv2.LINE_AA)
    if not np.any(mask):
        bx1 = int(round(min(max(x1, 0), width - 1)))
        by1 = int(round(min(max(y1, 0), height - 1)))
        bx2 = int(round(min(max(x2, 0), width - 1)))
        by2 = int(round(min(max(y2, 0), height - 1)))
        cv2.rectangle(mask, (bx1, by1), (bx2, by2), 255, -1)
    return mask


def _load_heatmap_cfg(heatmap_config_path: Optional[str | Path]) -> Tuple[Any, Dict[str, Any]]:
    module = load_heatmap_preprocessing_module()
    path = Path(heatmap_config_path) if heatmap_config_path else DEFAULT_HEATMAP_CONFIG
    if not path.is_absolute():
        candidate = REPO_ROOT / path
        path = candidate if candidate.is_file() else path
    if not path.is_file():
        raise FileNotFoundError(f"Heatmap preprocessing config not found: {path}")
    with open(path, "r") as stream:
        raw_cfg = yaml.safe_load(stream) or {}
    if hasattr(module, "replace_variables"):
        cfg = module.replace_variables(raw_cfg, raw_cfg)
    else:
        cfg = raw_cfg
    return module, cfg


@dataclass
class SequenceBuildInfo:
    num_frames: int = 0
    num_observations: int = 0
    selected_segment_frames: int = 0
    discarded_observations: int = 0
    valid_pose_frames: int = 0
    valid_silhouette_frames: int = 0
    frame_span: Tuple[int, int] = (0, 0)
    reason: Optional[str] = None


class GaitSequencePreprocessor:
    """Convert a tracked skeleton+silhouette sequence into SkeletonGait++ input."""

    def __init__(
        self,
        evaluator_transform=None,
        heatmap_config_path: Optional[str | Path] = None,
        input_channels: int = 3,
    ) -> None:
        self.heatmap_config_path = heatmap_config_path
        module, cfg = _load_heatmap_cfg(heatmap_config_path)
        self.module = module
        self.heatmap_cfg = cfg
        self.padkeypoints_args = cfg.get("padkeypoints_args", {"pad_method": "knn", "use_conf": True})
        self.norm_args = cfg.get(
            "norm_args",
            {"pose_format": "coco", "use_conf": True, "heatmap_image_height": 128},
        )
        self.heatmap_transform = module.GenerateHeatmapTransform(**cfg)
        # Heatmap-only stages used as a robust fallback when the combined
        # OpenGait transform (KNN padding + normalization + heatmap generation)
        # raises on a degenerate sequence.  The normal path calls
        # ``heatmap_transform`` exactly once, mirroring OpenGait's pipeline.
        self._heatmap_generator_args = dict(cfg.get("heatmap_generator_args", {}))
        self._align_args = dict(cfg.get("align_args", {}))
        self.evaluator_transform = evaluator_transform
        self.input_channels = int(input_channels)
        self.silhouette_size = int(cfg.get("align_args", {}).get("final_img_size", 64))
        self.min_keypoints_default = 6
        logger.info(
            "Loaded SkeletonGait++ heatmap preprocessing config: %s",
            Path(heatmap_config_path) if heatmap_config_path else DEFAULT_HEATMAP_CONFIG,
        )

    def _pad_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Pad missing (confidence=0) keypoints using OpenGait's PadKeypoints."""
        kp = np.asarray(keypoints, dtype=np.float32).copy()
        # OpenGait's PadKeypoints detects missing values as coordinate 0.0.
        conf = kp[..., 2]
        invalid = (~np.isfinite(kp).all(axis=-1)) | (conf <= 0.0) | (
            (np.abs(kp[..., 0]) < 1e-6) & (np.abs(kp[..., 1]) < 1e-6)
        )
        kp[invalid] = 0.0
        kp[..., 2] = np.clip(np.where(invalid, 0.0, kp[..., 2]), 0.0, 1.0)

        try:
            padder = self.module.PadKeypoints(**self.padkeypoints_args)
            padded = padder(kp.copy())
        except Exception as exc:
            logger.warning(
                "OpenGait KNN keypoint padding failed (%s); trying simple imputation.", exc
            )
            padded = None
            try:
                fallback_args = dict(self.padkeypoints_args)
                fallback_args["pad_method"] = "simple"
                padded = self.module.PadKeypoints(**fallback_args)(kp.copy())
            except Exception as exc2:
                logger.warning(
                    "Simple keypoint imputation also failed (%s); using temporal nearest fill.", exc2
                )
                padded = self._fallback_pad_keypoints(kp)
        return np.asarray(padded, dtype=np.float32)

    @staticmethod
    def _fallback_pad_keypoints(kp: np.ndarray) -> np.ndarray:
        """Fill missing joint coordinates from nearest valid frame of that joint."""
        out = kp.copy()
        num_frames, num_joints, _ = out.shape
        data = out[..., :2]
        conf = out[..., 2]
        valid = (conf > 0.0) & np.isfinite(data).all(axis=-1)
        valid &= (np.abs(data[..., 0]) > 1e-6) | (np.abs(data[..., 1]) > 1e-6)
        for joint in range(num_joints):
            valid_frames = np.where(valid[:, joint])[0]
            if valid_frames.size == 0:
                continue
            for frame in range(num_frames):
                if valid[frame, joint]:
                    continue
                nearest = valid_frames[np.argmin(np.abs(valid_frames - frame))]
                data[frame, joint] = data[nearest, joint]
        # If a joint was never observed, leave coordinates at zero.  Its score
        # remains zero, so GeneratePoseTarget skips it.
        out[..., :2] = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def _center_and_scale(self, padded: np.ndarray) -> np.ndarray:
        norm_args = dict(self.norm_args)
        try:
            normalizer = self.module.CenterAndScaleNormalizer(**norm_args)
            normalized = normalizer(padded.copy())
        except Exception as exc:
            logger.warning("CenterAndScaleNormalizer failed (%s); using fallback normalizer.", exc)
            normalized = self._fallback_normalize(padded, int(norm_args.get("heatmap_image_height", 128)))
        normalized = np.asarray(normalized, dtype=np.float32)
        # Guard against a degenerate all-zero frame (division by zero in the
        # original normalizer).  Blank keypoints are ignored by confidence=0.
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        normalized[..., :2] = np.clip(normalized[..., :2], -512.0, 640.0)
        normalized[..., 2] = np.clip(normalized[..., 2], 0.0, 1.0)
        return normalized

    @staticmethod
    def _fallback_normalize(padded: np.ndarray, height: int) -> np.ndarray:
        pose = padded[..., :2].copy()
        score = padded[..., 2]
        hip = (pose[:, 11] + pose[:, 12]) / 2.0
        pose = pose - hip[:, None, :]
        y_max = np.max(pose[:, :, 1], axis=-1)
        y_min = np.min(pose[:, :, 1], axis=-1)
        span = np.maximum(y_max - y_min, 1e-6)
        pose *= ((height / 1.5) / span)[:, None, None]
        pose += height // 2
        return np.concatenate([pose, score[..., None]], axis=-1).astype(np.float32)

    def _generate_heatmaps(self, normalized: np.ndarray) -> np.ndarray:
        """Run the OpenGait heatmap stages on already-normalized keypoints."""
        bone_args = dict(self._heatmap_generator_args)
        bone_args["with_limb"] = True
        bone_args["with_kp"] = False
        joint_args = dict(self._heatmap_generator_args)
        joint_args["with_limb"] = False
        joint_args["with_kp"] = True
        bone = self.module.HeatmapAlignment(**self._align_args)(
            self.module.HeatmapToImage()(
                self.module.GeneratePoseTarget(**bone_args)(normalized.copy())
            )
        )
        joint = self.module.HeatmapAlignment(**self._align_args)(
            self.module.HeatmapToImage()(
                self.module.GeneratePoseTarget(**joint_args)(normalized.copy())
            )
        )
        return np.concatenate([np.asarray(bone), np.asarray(joint)], axis=1)

    def analyze_track(
        self,
        track,
        max_internal_gap: int = 15,
        min_keypoints: int = 6,
        max_span_frames: Optional[int] = None,
    ) -> Tuple[Optional[List[int]], List[int], SequenceBuildInfo]:
        """Select the best contiguous segment of a track and compute quality stats.

        Returns ``(selected_observation_frames, filled_frames, info)``.  When
        ``max_span_frames`` is given only the most recent observations within
        that frame span are considered (used for online rolling updates).
        """
        info = SequenceBuildInfo()
        if track is None or not getattr(track, "observations", None):
            info.reason = "empty track"
            return None, [], info

        frame_indices = sorted(int(f) for f in track.observations.keys())
        info.num_observations = len(frame_indices)
        info.frame_span = (frame_indices[0], frame_indices[-1])

        if max_span_frames is not None and max_span_frames > 0:
            start = frame_indices[-1] - int(max_span_frames) + 1
            frame_indices = [f for f in frame_indices if f >= start]
            if not frame_indices:
                info.reason = "empty track window"
                return None, [], info

        # Split on long gaps so a long-disappearance track does not become a
        # mostly-empty sequence.  Gaps <= max_internal_gap are filled with the
        # nearest observation to preserve timing.
        segments = [[frame_indices[0]]]
        for frame in frame_indices[1:]:
            if frame - segments[-1][-1] > max(1, max_internal_gap):
                segments.append([frame])
            else:
                segments[-1].append(frame)

        def _segment_score(segment):
            valid_pose = 0
            valid_sil = 0
            for frame in segment:
                obs = track.observations[frame]
                kp = getattr(obs, "keypoints", None)
                if kp is not None and kp.shape[0] == 17:
                    valid = np.isfinite(kp).all(axis=-1) & (kp[:, 2] > 0.0)
                    valid &= (np.abs(kp[:, 0]) > 1e-6) | (np.abs(kp[:, 1]) > 1e-6)
                    if int(np.sum(valid)) >= min_keypoints:
                        valid_pose += 1
                sil = getattr(obs, "silhouette", None)
                if sil is not None and np.any(np.asarray(sil) > 0):
                    valid_sil += 1
            return (valid_pose + valid_sil, valid_pose, len(segment))

        best_segment = max(segments, key=_segment_score)
        info.selected_segment_frames = len(best_segment)
        info.discarded_observations = info.num_observations - len(best_segment)

        first_frame, last_frame = best_segment[0], best_segment[-1]
        filled_frames = list(range(first_frame, last_frame + 1))
        info.num_frames = len(filled_frames)

        valid_pose_frames = 0
        valid_silhouette_frames = 0
        for frame in best_segment:
            obs = track.observations[frame]
            kp = getattr(obs, "keypoints", None)
            if kp is not None and kp.shape[0] == 17:
                valid = np.isfinite(kp).all(axis=-1) & (kp[:, 2] > 0.0)
                valid &= (np.abs(kp[:, 0]) > 1e-6) | (np.abs(kp[:, 1]) > 1e-6)
                if int(np.sum(valid)) >= min_keypoints:
                    valid_pose_frames += 1
            sil = getattr(obs, "silhouette", None)
            if sil is not None and np.any(np.asarray(sil) > 0):
                valid_silhouette_frames += 1

        info.valid_pose_frames = valid_pose_frames
        info.valid_silhouette_frames = valid_silhouette_frames
        if valid_pose_frames == 0:
            info.reason = "no frames with enough valid pose keypoints"
        elif valid_silhouette_frames == 0:
            info.reason = "no valid silhouettes"
        return best_segment, filled_frames, info

    def is_reliable_track(
        self,
        track,
        min_track_frames: int,
        min_valid_pose_frames: int,
        min_valid_silhouette_frames: int,
        max_internal_gap: int = 15,
        min_keypoints: int = 6,
        max_span_frames: Optional[int] = None,
    ) -> Tuple[bool, SequenceBuildInfo]:
        """Cheap quality gate run before generating heatmaps/embeddings."""
        _, _, info = self.analyze_track(
            track,
            max_internal_gap=max_internal_gap,
            min_keypoints=min_keypoints,
            max_span_frames=max_span_frames,
        )
        if info.num_frames <= 0:
            return False, info
        # SkeletonGaitPP fuses heatmap + silhouette (3 channels) and therefore
        # needs valid silhouettes.  Heatmap-only models (DeepGaitV2 / SkeletonGait,
        # 2 channels) do not depend on the silhouette channel.
        needs_silhouette = self.input_channels == 3
        silhouette_ok = (
            info.valid_silhouette_frames >= int(min_valid_silhouette_frames)
            if needs_silhouette
            else True
        )
        ok = (
            info.num_frames >= int(min_track_frames)
            and info.valid_pose_frames >= int(min_valid_pose_frames)
            and silhouette_ok
        )
        if not ok and info.reason is None:
            silhouette_part = (
                f", valid_silhouette={info.valid_silhouette_frames}/"
                f"{min_valid_silhouette_frames}"
                if needs_silhouette
                else ""
            )
            info.reason = (
                f"insufficient sequence (frames={info.num_frames}/"
                f"{min_track_frames}, valid_pose={info.valid_pose_frames}/"
                f"{min_valid_pose_frames}{silhouette_part})"
            )
        return ok, info

    def build_sequence(
        self,
        track,
        max_internal_gap: int = 15,
        min_keypoints: int = 6,
        max_span_frames: Optional[int] = None,
    ) -> Tuple[Optional[np.ndarray], SequenceBuildInfo]:
        """Build a ``[T, C, H, W]`` input tensor from a ``Track``.

        ``C`` equals ``self.input_channels``: 3 for SkeletonGait++ (2 heatmap +
        1 silhouette) or 2 for heatmap-only DeepGaitV2/SkeletonGait models.
        """
        best_segment, filled_frames, info = self.analyze_track(
            track,
            max_internal_gap=max_internal_gap,
            min_keypoints=min_keypoints,
            max_span_frames=max_span_frames,
        )
        if best_segment is None:
            return None, info
        if info.valid_pose_frames == 0:
            info.reason = info.reason or "no frames with enough valid pose keypoints"
            return None, info
        if self.input_channels == 3 and info.valid_silhouette_frames == 0:
            info.reason = info.reason or "no valid silhouettes"
            return None, info

        num_frames = len(filled_frames)
        keypoints_seq = np.zeros((num_frames, 17, 3), dtype=np.float32)
        silhouettes = np.zeros(
            (num_frames, self.silhouette_size, self.silhouette_size), dtype=np.uint8
        )

        selected_array = np.asarray(best_segment, dtype=np.int64)
        for index, frame in enumerate(filled_frames):
            obs = track.observations.get(frame)
            if obs is None:
                # Preserve timing across short occlusions/missed detections by
                # imputing the temporally nearest observation of this track.
                pos = int(np.searchsorted(selected_array, frame))
                left = selected_array[max(0, pos - 1)] if pos > 0 else None
                right = selected_array[pos] if pos < selected_array.size else None
                if left is None:
                    nearest = int(right)
                elif right is None:
                    nearest = int(left)
                else:
                    nearest = int(left if frame - left <= right - frame else right)
                obs = track.observations[nearest]

            kp = np.asarray(obs.keypoints, dtype=np.float32)
            if kp.shape != (17, 3):
                kp = np.zeros((17, 3), dtype=np.float32)
            else:
                kp = kp.copy()
                invalid = (~np.isfinite(kp).all(axis=-1)) | (kp[..., 2] <= 0.0)
                invalid |= (np.abs(kp[..., 0]) < 1e-6) & (np.abs(kp[..., 1]) < 1e-6)
                kp[invalid] = 0.0
                # The GREW SkeletonGait++ checkpoint was trained on poses with
                # binary visibility scores, so use 1.0 for every valid joint
                # instead of raw detector confidence.
                kp[..., 2] = np.where(~invalid, 1.0, 0.0)
            keypoints_seq[index] = kp

            sil = getattr(obs, "silhouette", None)
            if sil is not None:
                sil = np.asarray(sil)
                if sil.shape != (self.silhouette_size, self.silhouette_size):
                    sil = cv2.resize(
                        sil, (self.silhouette_size, self.silhouette_size),
                        interpolation=cv2.INTER_NEAREST,
                    )
                silhouettes[index] = sil.astype(np.uint8)

        try:
            # OpenGait's GenerateHeatmapTransform already runs COCO18->17,
            # PadKeypoints, CenterAndScaleNormalizer and heatmap generation.
            # Call it once on the raw sanitized keypoints; pre-applying the
            # normalizer here would normalize twice.
            heatmaps = self.heatmap_transform(keypoints_seq.copy())
            heatmaps = np.asarray(heatmaps)
            if heatmaps.ndim != 4 or heatmaps.shape[0] != num_frames or heatmaps.shape[1] != 2:
                raise ValueError(f"Unexpected heatmap shape {heatmaps.shape}")
        except Exception as exc:
            logger.debug(
                "Combined OpenGait heatmap transform failed for track %s (%s); "
                "retrying with explicit fallback normalizer.",
                getattr(track, "track_id", "?"), exc,
            )
            try:
                padded = self._pad_keypoints(keypoints_seq)
                normalized = self._center_and_scale(padded)
                heatmaps = self._generate_heatmaps(normalized)
                heatmaps = np.asarray(heatmaps)
                if heatmaps.ndim != 4 or heatmaps.shape[0] != num_frames or heatmaps.shape[1] != 2:
                    raise ValueError(f"Unexpected heatmap shape {heatmaps.shape}")
            except Exception as exc2:
                info.reason = f"pose heatmap preprocessing failed: {exc2}"
                logger.debug("Heatmap preprocessing failure for track %s", getattr(track, "track_id", "?"), exc_info=True)
                return None, info

        # Channels: [limb heatmap, joint heatmap, silhouette] per frame.
        combined = np.concatenate(
            [heatmaps.astype(np.uint8), silhouettes[:, None, :, :]], axis=1
        )

        if self.evaluator_transform is not None:
            try:
                prepared = self.evaluator_transform(combined)
            except Exception as exc:
                info.reason = f"evaluator transform failed: {exc}"
                return None, info
        else:
            prepared = combined.astype(np.float32) / 255.0

        prepared = np.asarray(prepared, dtype=np.float32)
        if prepared.ndim == 5 and prepared.shape[0] == 1:
            prepared = prepared[0]
        if prepared.ndim != 4 or prepared.shape[1] != 3:
            info.reason = f"unexpected prepared sequence shape {prepared.shape}"
            return None, info
        if self.input_channels == 2:
            # Heatmap-only model (SkeletonGait / DeepGaitV2): keep [limb, joint].
            prepared = prepared[:, :2]
        elif self.input_channels == 1:
            # Silhouette-only model: keep the silhouette channel.
            prepared = prepared[:, 2:3]
        elif self.input_channels != 3:
            info.reason = f"unsupported input_channels={self.input_channels}"
            return None, info
        if prepared.size == 0:
            info.reason = "empty prepared sequence"
            return None, info
        if float(np.nanmax(prepared)) > 1.5:
            prepared = prepared / 255.0

        height, width = int(prepared.shape[-2]), int(prepared.shape[-1])
        allowed_widths = (44, 48, 88, 96)
        if width not in allowed_widths:
            if width == 64 and height == 64:
                # Some configs (e.g. Gait3D) use BaseSilTransform instead of
                # BaseSilCuttingTransform.  The model itself requires width 44
                # for 64px inputs, so apply the standard 10px side crop.
                logger.warning(
                    "Evaluator transform left width=64 (config uses a non-cutting "
                    "transform); applying the standard center crop to 44."
                )
                prepared = np.ascontiguousarray(prepared[..., 10:-10])
            else:
                info.reason = (
                    f"prepared width {width} is unsupported by SkeletonGait++ "
                    f"(expected one of {allowed_widths})"
                )
                return None, info

        if not np.isfinite(prepared).all():
            info.reason = "non-finite values after preprocessing"
            return None, info
        return np.ascontiguousarray(prepared, dtype=np.float32), info
