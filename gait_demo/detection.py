"""CPU person detection, ByteTrack tracking, pose landmarks and human segmentation.

Pipeline per processed frame:
1. YOLOX ONNX (ONNX Runtime CPU) detects people (COCO class 0).
2. ByteTrack (Ultralytics tracker implementation, CPU) assigns persistent IDs
   to the YOLOX detections.
3. YOLO11 Pose (Ultralytics, CPU) predicts COCO-17 landmarks which are matched
   to the tracked boxes by IoU so every track keeps one consistent ID.
4. PaddleSeg PP-HumanSegV2-Lite (PaddlePaddle CPU) predicts a human foreground
   mask; each tracked box gets its own aligned silhouette crop.
"""

from __future__ import annotations

import logging
import math
import os
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from .preprocessing import align_silhouette, silhouette_from_pose
from .utils import (
    configure_cpu_runtime,
    ensure_paddleseg_weight,
    ensure_yolo_weight,
    ensure_yolox_weight,
    restore_logging_level,
    resize_frame,
    resolve_ultralytics_device,
)

logger = logging.getLogger(__name__)


@dataclass
class TrackObservation:
    frame_index: int
    bbox: np.ndarray  # xyxy in processed frame pixels
    confidence: float  # YOLOX person detection score (after NMS)
    keypoints: np.ndarray  # (17, 3) pixels + confidence
    silhouette: np.ndarray  # (S, S) uint8
    from_segmentation: bool = False
    appearance: Optional[np.ndarray] = None  # colour descriptor for re-linking


@dataclass
class Track:
    track_id: int
    source: str = ""
    observations: Dict[int, TrackObservation] = field(default_factory=dict)

    def add_observation(self, observation: TrackObservation) -> None:
        self.observations[int(observation.frame_index)] = observation

    @property
    def frame_indices(self) -> List[int]:
        return sorted(self.observations.keys())

    @property
    def first_frame(self) -> int:
        if not self.observations:
            return 0
        return min(self.observations.keys())

    @property
    def last_frame(self) -> int:
        if not self.observations:
            return 0
        return max(self.observations.keys())

    @property
    def num_frames(self) -> int:
        if not self.observations:
            return 0
        return self.last_frame - self.first_frame + 1

    def copy_window(self, max_span_frames: int) -> "Track":
        """Return a track containing only observations from the recent window."""
        if not self.observations or max_span_frames <= 0:
            return self
        last = self.last_frame
        start = last - int(max_span_frames) + 1
        observations = {
            frame: obs
            for frame, obs in self.observations.items()
            if frame >= start
        }
        return Track(track_id=self.track_id, source=self.source, observations=observations)


@dataclass
class VideoInfo:
    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    processed_frames: int = 0
    inference_frames: int = 0


@dataclass
class VideoTracks:
    info: VideoInfo
    tracks: Dict[int, Track] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Detection / association helpers
# ---------------------------------------------------------------------------

def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = [boxes_a[:, i][:, None] for i in range(4)]
    bx1, by1, bx2, by2 = [boxes_b[:, i][None, :] for i in range(4)]
    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / np.maximum(union, 1e-6)).astype(np.float32)


def match_boxes_to_masks(
    pose_boxes: np.ndarray,
    seg_boxes: np.ndarray,
    iou_threshold: float = 0.3,
    containment_threshold: float = 0.5,
) -> List[int]:
    """Greedily match primary boxes to secondary boxes by IoU (+ containment fallback).

    Returns a list mapping each primary box index to a secondary index or -1.
    Used here to associate independent YOLO11 Pose detections to the
    ByteTrack/YOLOX tracked boxes (and kept name-compatible with the earlier
    detection helper).
    """
    num_primary = len(pose_boxes)
    matches = [-1] * num_primary
    if num_primary == 0 or len(seg_boxes) == 0:
        return matches

    iou = _box_iou_matrix(pose_boxes, seg_boxes)
    used_primary = set()
    used_secondary = set()
    pairs = [
        (round(float(iou[i, j]), 7), i, j)
        for i in range(num_primary)
        for j in range(len(seg_boxes))
        if iou[i, j] >= float(iou_threshold)
    ]
    # Deterministic: highest IoU, then primary/pose index order.
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    for _, i, j in pairs:
        if i in used_primary or j in used_secondary:
            continue
        matches[i] = j
        used_primary.add(i)
        used_secondary.add(j)

    if len(used_primary) < num_primary and containment_threshold > 0:
        primary_areas = np.maximum(
            0.0,
            (pose_boxes[:, 2] - pose_boxes[:, 0]) * (pose_boxes[:, 3] - pose_boxes[:, 1]),
        )
        remaining = []
        for i in range(num_primary):
            if i in used_primary or primary_areas[i] <= 1e-6:
                continue
            ax1, ay1, ax2, ay2 = pose_boxes[i]
            for j in range(len(seg_boxes)):
                if j in used_secondary:
                    continue
                bx1, by1, bx2, by2 = seg_boxes[j]
                inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
                inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
                containment = (inter_w * inter_h) / float(primary_areas[i])
                if containment >= float(containment_threshold):
                    remaining.append((round(float(containment), 7), i, j))
        remaining.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _, i, j in remaining:
            if i in used_primary or j in used_secondary:
                continue
            matches[i] = j
            used_primary.add(i)
            used_secondary.add(j)
    return matches


def _nms_xyxy(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """Deterministic greedy NMS: score descending, then original index."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.lexsort((np.arange(len(scores)), -scores.astype(np.float64)))
    keep: List[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_current = max(0.0, boxes[current, 2] - boxes[current, 0]) * max(
            0.0, boxes[current, 3] - boxes[current, 1]
        )
        area_rest = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(
            0.0, boxes[rest, 3] - boxes[rest, 1]
        )
        union = area_current + area_rest - inter
        iou = inter / np.maximum(union, 1e-6)
        order = rest[iou <= float(iou_threshold)]
    return np.asarray(keep, dtype=np.int64)


def _int_box(bbox: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
    return (
        max(0, int(math.floor(float(bbox[0])))),
        max(0, int(math.floor(float(bbox[1])))),
        min(width, int(math.ceil(float(bbox[2])))),
        min(height, int(math.ceil(float(bbox[3])))),
    )


def _tile_windows(
    width: int, height: int, tiles: int, overlap: float
) -> List[Tuple[int, int, int, int]]:
    """``tiles x tiles`` overlapping windows covering the frame."""
    denom = tiles - (tiles - 1) * overlap
    tile_w = min(width, int(math.ceil(width / denom)))
    tile_h = min(height, int(math.ceil(height / denom)))
    xs = [min(int(round(i * tile_w * (1 - overlap))), width - tile_w) for i in range(tiles)]
    ys = [min(int(round(i * tile_h * (1 - overlap))), height - tile_h) for i in range(tiles)]
    return [(x, y, x + tile_w, y + tile_h) for y in ys for x in xs]


def appearance_descriptor(
    frame: np.ndarray, bbox: np.ndarray, mask_roi: Optional[np.ndarray] = None
) -> Optional[np.ndarray]:
    """HSV histogram of torso and legs; dot product of two = colour similarity."""
    x1, y1, x2, y2 = _int_box(bbox, frame.shape[1], frame.shape[0])
    if x2 - x1 < 4 or y2 - y1 < 8:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    if mask_roi is not None and mask_roi.shape == (height, width):
        mask = mask_roi
    else:
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[:, width // 5 : width - width // 5] = 255
    parts = []
    for low, high in ((0.15, 0.5), (0.5, 0.9)):
        top = int(height * low)
        bottom = max(top + 1, int(height * high))
        hist = cv2.calcHist(
            [hsv[top:bottom]], [0, 1, 2], mask[top:bottom],
            [8, 4, 4], [0, 180, 0, 256, 0, 256],
        ).flatten()
        total = float(hist.sum())
        if total <= 0:
            return None
        parts.append(np.sqrt(hist / total))
    return (np.concatenate(parts) / math.sqrt(2.0)).astype(np.float32)


# ---------------------------------------------------------------------------
# YOLOX ONNX detector (CPU)
# ---------------------------------------------------------------------------

class YOLOXDetector:
    """YOLOX ONNX person detector using ONNX Runtime's CPU provider."""

    def __init__(
        self,
        model_path: str | Path,
        weights_dir: str | Path = "weights",
        auto_download: bool = True,
        conf_threshold: float = 0.25,
        nms_iou: float = 0.45,
        num_threads: int = 0,
        tiles: int = 1,
        tile_overlap: float = 0.25,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "onnxruntime is required for YOLOX detection; install with "
                "`pip install onnxruntime==1.19.2`."
            ) from exc

        path = ensure_yolox_weight(model_path, weights_dir, auto_download)
        self.model_path = str(path)
        self.conf_threshold = float(conf_threshold)
        self.nms_iou = float(nms_iou)
        self.tiles = max(1, int(tiles))
        self.tile_overlap = float(tile_overlap)

        options = ort.SessionOptions()
        threads = int(num_threads or 0)
        if threads <= 0:
            threads = max(1, min(8, os.cpu_count() or 4))
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        try:
            import onnxruntime

            self.session = onnxruntime.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to load YOLOX ONNX model {path}: {exc}") from exc

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError(f"YOLOX model {path} has no inputs/outputs.")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        shape = list(inputs[0].shape)
        if len(shape) != 4 or not all(isinstance(v, int) and v > 0 for v in shape[2:4]):
            raise RuntimeError(
                f"YOLOX model {path} must have a static [N,3,H,W] input; got {shape}."
            )
        self.input_height = int(shape[2])
        self.input_width = int(shape[3])
        self.strides = (8, 16, 32)
        self.grid_sizes = [
            (self.input_height // stride, self.input_width // stride)
            for stride in self.strides
        ]
        expected_anchors = sum(gh * gw for gh, gw in self.grid_sizes)
        output_shape = list(outputs[0].shape)
        self.output_is_decoded = False
        if len(output_shape) >= 2 and isinstance(output_shape[-1], int):
            if int(output_shape[-1]) < 6:
                raise RuntimeError(
                    f"Unexpected YOLOX output shape {output_shape} for {path}."
                )
            self.num_classes = int(output_shape[-1]) - 5
            if (
                len(output_shape) == 3
                and isinstance(output_shape[1], int)
                and int(output_shape[1]) != expected_anchors
                and int(output_shape[-1]) != expected_anchors
            ):
                logger.warning(
                    "YOLOX anchor count %s differs from expected %d for %dx%d input; "
                    "trying grid decode anyway.",
                    output_shape[1], expected_anchors,
                    self.input_width, self.input_height,
                )
        else:
            self.num_classes = 80

        grids = []
        expanded_strides = []
        for stride, (gh, gw) in zip(self.strides, self.grid_sizes):
            xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
            grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
            grids.append(grid)
            expanded_strides.append(np.full_like(grid, stride, dtype=np.float32))
        self._grids = np.concatenate(grids, axis=0).astype(np.float32)
        self._strides = np.concatenate(expanded_strides, axis=0).astype(np.float32)

        # Validate/warm up on a blank image once.
        try:
            self.detect(np.zeros((self.input_height, self.input_width, 3), dtype=np.uint8))
        except Exception as exc:
            raise RuntimeError(
                f"YOLOX warmup failed for {path}: {exc}"
            ) from exc
        logger.info(
            "YOLOX detector ready: %s (input=%dx%d, CPUExecutionProvider, threads=%d)",
            path, self.input_width, self.input_height, threads,
        )

    def _preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        height, width = int(frame.shape[0]), int(frame.shape[1])
        ratio = min(self.input_height / float(height), self.input_width / float(width))
        new_w = max(1, int(width * ratio))
        new_h = max(1, int(height * ratio))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
        return tensor[None, ...], float(ratio)

    def _decode(self, raw: np.ndarray) -> np.ndarray:
        output = np.asarray(raw, dtype=np.float32)
        if output.ndim == 3:
            output = output[0]
        if output.ndim != 2 or output.shape[1] < 6:
            raise RuntimeError(f"Unexpected YOLOX output shape {raw.shape}.")
        if output.shape[0] == self._grids.shape[0]:
            decoded = output.copy()
            decoded[:, :2] = (decoded[:, :2] + self._grids) * self._strides
            decoded[:, 2:4] = (
                np.exp(np.clip(decoded[:, 2:4], -20.0, 20.0)) * self._strides
            )
            return decoded
        if output.shape[1] == self._grids.shape[0]:
            output = output.T
            decoded = output.copy()
            decoded[:, :2] = (decoded[:, :2] + self._grids) * self._strides
            decoded[:, 2:4] = (
                np.exp(np.clip(decoded[:, 2:4], -20.0, 20.0)) * self._strides
            )
            return decoded
        raise RuntimeError(
            f"YOLOX output has {output.shape[0]} anchors but model decode expects "
            f"{self._grids.shape[0]}; input shape may not match the ONNX export."
        )

    def _candidates(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """One forward pass; person boxes above threshold, before NMS."""
        height, width = int(image.shape[0]), int(image.shape[1])
        tensor, ratio = self._preprocess(image)
        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        predictions = self._decode(outputs[0])
        # Person class is COCO class 0 -> column 5 in YOLOX output.
        scores = predictions[:, 4] * predictions[:, 5]
        mask = np.isfinite(scores) & (scores >= self.conf_threshold)
        selected = predictions[mask]
        boxes = np.empty((len(selected), 4), dtype=np.float32)
        half = selected[:, 2:4] / 2.0
        boxes[:, :2] = selected[:, :2] - half
        boxes[:, 2:] = selected[:, :2] + half
        boxes /= float(ratio)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))
        return boxes, scores[mask].astype(np.float32)

    def detect(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detect people; returns ``(boxes_xyxy, scores, class_ids)``.

        With ``tiles > 1`` the frame is also scanned in overlapping tiles so
        that distant (small) people survive the resize to the model input.
        """
        if frame is None or frame.size == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        boxes, scores = self._candidates(frame)
        if self.tiles > 1:
            all_boxes, all_scores = [boxes], [scores]
            for x0, y0, x1, y1 in _tile_windows(width, height, self.tiles, self.tile_overlap):
                part, part_scores = self._candidates(frame[y0:y1, x0:x1])
                # A box cut by an inner tile edge is a partial person; another
                # tile or the full-frame pass sees that person whole.
                cut = np.zeros(len(part), dtype=bool)
                if x0 > 0:
                    cut |= part[:, 0] <= 2
                if y0 > 0:
                    cut |= part[:, 1] <= 2
                if x1 < width:
                    cut |= part[:, 2] >= (x1 - x0) - 2
                if y1 < height:
                    cut |= part[:, 3] >= (y1 - y0) - 2
                all_boxes.append(part[~cut] + np.array([x0, y0, x0, y0], dtype=np.float32))
                all_scores.append(part_scores[~cut])
            boxes = np.concatenate(all_boxes, axis=0)
            scores = np.concatenate(all_scores, axis=0)

        keep = _nms_xyxy(boxes, scores, self.nms_iou)
        return (
            boxes[keep].astype(np.float32),
            scores[keep].astype(np.float32),
            np.zeros((len(keep),), dtype=np.int64),
        )


# ---------------------------------------------------------------------------
# YOLO11 Pose landmark model (CPU)
# ---------------------------------------------------------------------------

class PoseLandmarkModel:
    """YOLO11 Pose keypoint detector (no internal tracker; ByteTrack is separate)."""

    def __init__(
        self,
        model_path: str | Path,
        weights_dir: str | Path = "weights",
        auto_download: bool = True,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        imgsz: int = 640,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "ultralytics is required for YOLO11 Pose; install with "
                "`pip install ultralytics==8.3.200`."
            ) from exc

        path = ensure_yolo_weight(model_path, weights_dir, auto_download)
        self.model_path = str(path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = resolve_ultralytics_device("cpu")
        try:
            self.model = YOLO(str(path))
        except Exception as exc:
            raise RuntimeError(f"Failed to load YOLO11 pose model {path}: {exc}") from exc
        logger.info("YOLO11 pose model ready: %s (device=cpu, imgsz=%d)", path, self.imgsz)

    def estimate_crops(
        self,
        frame: np.ndarray,
        boxes: np.ndarray,
        crop_size: int = 320,
        padding: float = 0.15,
        min_iou: float = 0.3,
    ) -> np.ndarray:
        """Top-down pose on an upscaled crop of every person: ``(N, 17, 3)``."""
        height, width = int(frame.shape[0]), int(frame.shape[1])
        keypoints = np.zeros((len(boxes), 17, 3), dtype=np.float32)
        crops, meta = [], []
        for index, box in enumerate(boxes):
            x1, y1, x2, y2 = [float(v) for v in box]
            pad_x, pad_y = padding * (x2 - x1), padding * (y2 - y1)
            left, top, right, bottom = _int_box(
                (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height
            )
            if right - left < 4 or bottom - top < 4:
                continue
            crops.append(frame[top:bottom, left:right])
            local = np.array([x1 - left, y1 - top, x2 - left, y2 - top], dtype=np.float32)
            meta.append((index, left, top, local))
        if not crops:
            return keypoints
        results = self.model.predict(
            crops,
            classes=[0],
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=int(crop_size),
            device=self.device,
            verbose=False,
        )
        for result, (index, left, top, local) in zip(results, meta):
            if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
                continue
            found = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            overlap = _box_iou_matrix(local[None, :], found)[0]
            best = int(np.argmax(overlap))
            if overlap[best] < min_iou:
                continue
            kp = result.keypoints.data[best].detach().cpu().numpy().astype(np.float32).copy()
            kp[:, 0] += left
            kp[:, 1] += top
            keypoints[index] = kp
        return keypoints

    def detect(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        empty = (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 17, 3), dtype=np.float32),
        )
        if frame is None or frame.size == 0:
            return empty
        results = self.model.predict(
            frame,
            classes=[0],
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return empty
        result = results[0]
        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return empty
        boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
        if boxes_obj.conf is not None:
            confs = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
        else:
            confs = np.ones((len(boxes),), dtype=np.float32)
        keypoints_obj = getattr(result, "keypoints", None)
        if (
            keypoints_obj is not None
            and getattr(keypoints_obj, "data", None) is not None
        ):
            keypoints = (
                keypoints_obj.data.detach().cpu().numpy().astype(np.float32)
            )
        else:
            keypoints = np.zeros((len(boxes), 17, 3), dtype=np.float32)
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3) or len(keypoints) != len(boxes):
            fixed = np.zeros((len(boxes), 17, 3), dtype=np.float32)
            count = min(len(boxes), len(keypoints)) if keypoints.ndim >= 1 else 0
            if count:
                fixed[:count] = keypoints[:count]
            keypoints = fixed
        return boxes, confs, keypoints


# ---------------------------------------------------------------------------
# PaddleSeg PP-HumanSegV2-Lite segmentation (CPU)
# ---------------------------------------------------------------------------

class PaddleHumanSegmenter:
    """PaddleSeg MobileSeg / PP-HumanSegV2-Lite human foreground segmentation."""

    def __init__(
        self,
        model_path: str | Path,
        weights_dir: str | Path = "weights",
        auto_download: bool = True,
        threshold: float = 0.5,
        input_size: Tuple[int, int] = (192, 192),
    ) -> None:
        try:
            import paddle
            from paddleseg.models import MobileSeg
            from paddleseg.models.backbones import MobileNetV3_large_x1_0
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "PaddlePaddle/PaddleSeg are required for PP-HumanSeg silhouettes; "
                "install paddlepaddle==2.6.2 and paddleseg==2.8.0 (CPU)."
            ) from exc
        # PaddlePaddle resets the root logger to WARNING on import.
        restore_logging_level()

        path = ensure_paddleseg_weight(model_path, weights_dir, auto_download)
        self.model_path = str(path)
        self.threshold = float(threshold)
        self.input_width = int(input_size[0])
        self.input_height = int(input_size[1])

        try:
            paddle.set_device("cpu")
        except Exception as exc:
            logger.debug("paddle.set_device('cpu') failed: %s", exc)
        restore_logging_level()

        try:
            model = MobileSeg(
                num_classes=2,
                backbone=MobileNetV3_large_x1_0(),
                cm_bin_sizes=[1, 2, 4],
                backbone_indices=[0, 1, 2, 3],
                cm_out_ch=128,
                arm_out_chs=[32, 64, 96, 128],
                seg_head_inter_chs=[16, 32, 32, 32],
                use_last_fuse=True,
            )
            state_dict = paddle.load(str(path))
            missing = model.set_state_dict(state_dict)
            model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load PaddleSeg PP-HumanSeg weights {path}: {exc}"
            ) from exc

        logger.info(
            "PaddleSeg PP-HumanSegV2-Lite ready: %s (input=%dx%d, device=cpu, missing=%s)",
            path, self.input_width, self.input_height, missing,
        )
        self._paddle = paddle
        self._model = model

    def predict_mask(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Return a full-frame uint8 foreground mask in ``{0, 255}``."""
        if frame is None or frame.size == 0:
            return None
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        resized = cv2.resize(
            frame, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
        )
        # PaddleSeg's own pipeline feeds RGB; OpenCV frames are BGR.
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        x = resized.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        tensor = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        paddle = self._paddle
        try:
            with paddle.no_grad():
                output = self._model(paddle.to_tensor(tensor))
            logits = output[0] if isinstance(output, (list, tuple)) else output
            logits = logits.numpy()
        except Exception as exc:
            logger.warning("PaddleSeg inference failed on a frame: %s", exc)
            return None
        if logits.ndim == 4:
            logits = logits[0]
        if logits.ndim != 3 or logits.shape[0] < 2:
            logger.warning("Unexpected PaddleSeg output shape: %s", logits.shape)
            return None
        diff = logits[1] - logits[0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(diff, -30.0, 30.0)))
        if (self.input_width, self.input_height) != (width, height):
            prob = cv2.resize(
                prob.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR
            )
        return ((prob >= self.threshold).astype(np.uint8) * 255)


# ---------------------------------------------------------------------------
# ByteTrack integration
# ---------------------------------------------------------------------------

class _DetectionBatch:
    """Small numpy container compatible with Ultralytics' BYTETracker input."""

    def __init__(
        self,
        boxes_xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xyxy = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    @property
    def xywh(self) -> np.ndarray:
        result = np.empty_like(self.xyxy)
        result[:, 0] = (self.xyxy[:, 0] + self.xyxy[:, 2]) * 0.5
        result[:, 1] = (self.xyxy[:, 1] + self.xyxy[:, 3]) * 0.5
        result[:, 2] = self.xyxy[:, 2] - self.xyxy[:, 0]
        result[:, 3] = self.xyxy[:, 3] - self.xyxy[:, 1]
        return result

    def __getitem__(self, key: Any) -> "_DetectionBatch":
        if isinstance(key, (int, np.integer)):
            return _DetectionBatch(
                self.xyxy[int(key)][None, :],
                self.conf[int(key)][None],
                self.cls[int(key)][None],
            )
        mask = np.asarray(key)
        if mask.dtype == bool:
            return _DetectionBatch(self.xyxy[mask], self.conf[mask], self.cls[mask])
        indices = mask.astype(np.int64).reshape(-1)
        return _DetectionBatch(
            self.xyxy[indices], self.conf[indices], self.cls[indices]
        )


_DEFAULT_BYTETRACK_CFG: Dict[str, Any] = {
    "tracker_type": "bytetrack",
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.25,
    "track_buffer": 30,
    "match_thresh": 0.8,
    "fuse_score": True,
}


def load_bytetrack_config(
    tracker_cfg: str | Path, overrides: Optional[Dict[str, Any]] = None
) -> types.SimpleNamespace:
    """Load ByteTrack YAML (name from Ultralytics or a local path) and overrides."""
    cfg = dict(_DEFAULT_BYTETRACK_CFG)
    raw = str(tracker_cfg)
    path = Path(raw).expanduser()
    if not path.is_file() and len(path.parts) == 1:
        try:
            import ultralytics

            candidate = (
                Path(ultralytics.__file__).resolve().parent
                / "cfg"
                / "trackers"
                / path.name
            )
            if candidate.is_file():
                path = candidate
        except Exception:
            pass
    if path.is_file():
        try:
            with open(path, "r") as stream:
                loaded = yaml.safe_load(stream) or {}
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception as exc:
            raise ValueError(f"Could not read tracker config {path}: {exc}") from exc
    elif raw not in ("bytetrack.yaml", "bytetrack.yml"):
        raise FileNotFoundError(
            f"Tracker config not found: {tracker_cfg}. Use 'bytetrack.yaml' or a "
            "local ByteTrack YAML path."
        )

    tracker_type = str(cfg.get("tracker_type", "bytetrack")).lower()
    if tracker_type not in ("bytetrack", "byte_track"):
        raise ValueError(
            f"Only ByteTrack is supported by this pipeline; got tracker_type={tracker_type!r}."
        )
    cfg["tracker_type"] = "bytetrack"
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                cfg[key] = value
    # Coerce expected numeric fields.
    cfg["track_high_thresh"] = float(cfg["track_high_thresh"])
    cfg["track_low_thresh"] = float(cfg["track_low_thresh"])
    cfg["new_track_thresh"] = float(cfg["new_track_thresh"])
    cfg["track_buffer"] = int(cfg["track_buffer"])
    cfg["match_thresh"] = float(cfg["match_thresh"])
    cfg["fuse_score"] = bool(cfg["fuse_score"])
    if cfg["track_low_thresh"] > cfg["track_high_thresh"]:
        raise ValueError("ByteTrack track_low_thresh must be <= track_high_thresh.")
    return types.SimpleNamespace(**cfg)


# ---------------------------------------------------------------------------
# Orchestrating tracker
# ---------------------------------------------------------------------------

class VideoPersonTracker:
    """YOLOX + ByteTrack + YOLO11 Pose + PaddleSeg PP-HumanSeg, CPU-only."""

    def __init__(
        self,
        det_model_path: str | Path = "weights/yolox_tiny.onnx",
        pose_model_path: str | Path = "weights/yolo11n-pose.pt",
        seg_model_path: Optional[str | Path] = (
            "weights/paddleseg_pp_humansegv2_lite/"
            "human_pp_humansegv2_lite_192x192_pretrained/model.pdparams"
        ),
        device: str = "cpu",
        det_conf: float = 0.3,
        det_iou: float = 0.45,
        pose_conf: float = 0.25,
        pose_iou: float = 0.5,
        seg_conf: float = 0.5,
        imgsz: int = 640,
        tracker_cfg: str | Path = "bytetrack.yaml",
        tracker_overrides: Optional[Dict[str, Any]] = None,
        weights_dir: str | Path = "weights",
        auto_download: bool = True,
        use_segmentation: bool = True,
        min_person_height: int = 24,
        pose_match_iou: float = 0.3,
        mask_match_iou: Optional[float] = None,
        silhouette_size: int = 64,
        num_threads: int = 0,
        new_track_conf: float = 0.35,
        track_low_conf: float = 0.1,
        track_buffer: int = 90,
        track_match_thresh: float = 0.85,
        det_tiles: int = 2,
        pose_crop_size: int = 320,
        keypoint_conf: float = 0.3,
    ) -> None:
        if device is not None and str(device).strip().lower() not in ("", "auto", "cpu"):
            logger.warning(
                "Requested device '%s' ignored: all models in this pipeline run on CPU.",
                device,
            )
        self.threads = configure_cpu_runtime(num_threads)
        self.device_arg = "cpu"
        self.det_conf = float(det_conf)
        self.det_iou = float(det_iou)
        self.pose_conf = float(pose_conf)
        self.pose_iou = float(pose_iou)
        self.seg_conf = float(seg_conf)
        self.imgsz = int(imgsz)
        self.tracker_cfg = str(tracker_cfg)
        self.min_person_height = int(min_person_height)
        self.pose_match_iou = float(
            pose_match_iou if mask_match_iou is None else mask_match_iou
        )
        self.silhouette_size = int(silhouette_size)
        self.pose_crop_size = int(pose_crop_size)
        self.keypoint_conf = float(keypoint_conf)
        # ByteTrack needs the LOW-score boxes too (second association), so the
        # detector keeps them and the tracker does the thresholding.
        low_conf = min(float(track_low_conf), self.det_conf)
        overrides = {
            "track_high_thresh": self.det_conf,
            "track_low_thresh": low_conf,
            "new_track_thresh": max(float(new_track_conf), self.det_conf),
            "track_buffer": int(track_buffer),
            "match_thresh": float(track_match_thresh),
            # Score fusion demands IoU*score, which drops low-score (far) people.
            "fuse_score": False,
        }
        overrides.update(tracker_overrides or {})
        self.tracker_args = load_bytetrack_config(tracker_cfg, overrides)
        self.tracker: Optional[Any] = None
        self._tracker_fps = 30.0

        self.detector = YOLOXDetector(
            det_model_path,
            weights_dir=weights_dir,
            auto_download=auto_download,
            conf_threshold=low_conf,
            nms_iou=det_iou,
            num_threads=self.threads,
            tiles=det_tiles,
        )
        self.det_model_path = self.detector.model_path

        self.pose_model = PoseLandmarkModel(
            pose_model_path,
            weights_dir=weights_dir,
            auto_download=auto_download,
            conf_threshold=pose_conf,
            iou_threshold=pose_iou,
            imgsz=imgsz,
        )
        self.pose_model_path = self.pose_model.model_path

        self.segmenter: Optional[PaddleHumanSegmenter] = None
        self.seg_model_path = None
        self.use_segmentation = bool(use_segmentation and seg_model_path)
        if self.use_segmentation:
            try:
                self.segmenter = PaddleHumanSegmenter(
                    seg_model_path,  # type: ignore[arg-type]
                    weights_dir=weights_dir,
                    auto_download=auto_download,
                    threshold=seg_conf,
                )
                self.seg_model_path = self.segmenter.model_path
            except Exception as exc:
                logger.warning(
                    "PaddleSeg segmentation unavailable (%s); using pose-derived "
                    "silhouettes as fallback.",
                    exc,
                )
                self.segmenter = None
                self.use_segmentation = False

    def reset_tracking(self, frame_rate: Optional[float] = None) -> None:
        """Reinitialize ByteTrack (and its ID counter) for a new video."""
        if frame_rate is not None:
            try:
                fps = float(frame_rate)
                if np.isfinite(fps) and fps > 0:
                    self._tracker_fps = fps
            except (TypeError, ValueError):
                pass
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Could not import Ultralytics ByteTrack tracker: {exc}"
            ) from exc
        tracker_args = types.SimpleNamespace(**vars(self.tracker_args))
        tracker_args.track_buffer = int(self._tracker_fps / 30.0 * tracker_args.track_buffer)
        self.tracker = BYTETracker(tracker_args)

    def _parse_tracks(
        self,
        rows: Any,
        raw_boxes: np.ndarray,
        raw_scores: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> List[Tuple[int, np.ndarray, float]]:
        if rows is None:
            return []
        arr = np.asarray(rows, dtype=np.float32)
        if arr.size == 0:
            return []
        if arr.ndim == 1:
            if arr.size == 8:
                arr = arr[None, :]
            else:
                return []
        height, width = int(frame_shape[0]), int(frame_shape[1])
        parsed: List[Tuple[int, np.ndarray, float]] = []
        for row in arr:
            if row.size < 6:
                continue
            track_id = int(round(float(row[4])))
            score = float(row[5])
            bbox = np.asarray(row[:4], dtype=np.float32).copy()
            # row[7] indexes ByteTrack's filtered (high/low score) subset, not
            # raw_boxes, so find the source detection by overlap instead.
            if len(raw_boxes):
                overlap = _box_iou_matrix(bbox[None, :], raw_boxes)[0]
                best = int(np.argmax(overlap))
                if overlap[best] >= 0.5:
                    bbox = np.asarray(raw_boxes[best], dtype=np.float32).copy()
                    score = float(raw_scores[best])
            bbox[[0, 2]] = np.clip(bbox[[0, 2]], 0.0, float(width))
            bbox[[1, 3]] = np.clip(bbox[[1, 3]], 0.0, float(height))
            if bbox[2] - bbox[0] <= 1.0 or bbox[3] - bbox[1] <= 1.0:
                continue
            parsed.append((track_id, bbox, score))
        return parsed

    def _segment_person(self, frame: np.ndarray, bbox: np.ndarray) -> Optional[np.ndarray]:
        """PP-HumanSeg on a square crop around ONE person; returns a box-sized mask.

        Running it on the whole frame at 192x192 leaves a distant person only a
        few pixels tall.
        """
        if self.segmenter is None:
            return None
        height, width = int(frame.shape[0]), int(frame.shape[1])
        x1, y1, x2, y2 = _int_box(bbox, width, height)
        if x2 <= x1 or y2 <= y1:
            return None
        side = int(math.ceil(max(x2 - x1, y2 - y1) * 1.1)) + 2
        left = (x1 + x2 - side) // 2
        top = (y1 + y2 - side) // 2
        canvas = np.full((side, side, 3), 127, dtype=np.uint8)
        sx1, sy1 = max(0, left), max(0, top)
        sx2, sy2 = min(width, left + side), min(height, top + side)
        canvas[sy1 - top : sy2 - top, sx1 - left : sx2 - left] = frame[sy1:sy2, sx1:sx2]
        mask = self.segmenter.predict_mask(canvas)
        if mask is None:
            return None
        person = (mask[y1 - top : y2 - top, x1 - left : x2 - left] > 0).astype(np.uint8)
        # Keep the largest blob: neighbours inside the box are not this person.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(person, 8)
        if count <= 1:
            return None
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        person = (labels == biggest).astype(np.uint8) * 255
        if float(np.mean(person > 0)) < 0.08:
            return None
        return person

    def _crop_silhouette(
        self,
        mask_roi: Optional[np.ndarray],
        bbox: np.ndarray,
        keypoints: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, bool]:
        if mask_roi is not None:
            aligned = align_silhouette(mask_roi, self.silhouette_size)
            if np.any(aligned > 0):
                return aligned, True
        # Pose fallback. Without a pose, never fabricate a solid rectangle.
        height, width = int(frame_shape[0]), int(frame_shape[1])
        x1, y1, x2, y2 = _int_box(bbox, width, height)
        if x2 > x1 and y2 > y1 and int(np.sum(keypoints[:, 2] > 0)) >= 6:
            pose_mask = silhouette_from_pose(keypoints, bbox, (height, width))
            aligned = align_silhouette(pose_mask[y1:y2, x1:x2], self.silhouette_size)
            if np.any(aligned > 0):
                return aligned, False
        return (
            np.zeros((self.silhouette_size, self.silhouette_size), dtype=np.uint8),
            False,
        )

    def detect_frame(
        self, frame: np.ndarray, frame_index: int
    ) -> List[Tuple[int, TrackObservation]]:
        """Run detection, ByteTrack, pose matching and segmentation on one frame."""
        if frame is None or frame.size == 0:
            return []
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if self.tracker is None:
            self.reset_tracking(self._tracker_fps)

        boxes, scores, classes = self.detector.detect(frame)
        if len(boxes) > 0:
            heights = boxes[:, 3] - boxes[:, 1]
            keep = np.isfinite(boxes).all(axis=1) & (heights >= self.min_person_height)
            boxes = boxes[keep]
            scores = scores[keep]
            classes = classes[keep]

        detections = _DetectionBatch(boxes, scores, classes)
        rows = self.tracker.update(detections, None, None)
        tracked = self._parse_tracks(rows, boxes, scores, (height, width))
        if not tracked:
            return []

        track_boxes = np.stack([item[1] for item in tracked], axis=0).astype(np.float32)
        if self.pose_crop_size > 0:
            all_keypoints = self.pose_model.estimate_crops(
                frame, track_boxes, self.pose_crop_size
            )
        else:  # old behaviour: one full-frame pose pass matched by IoU
            pose_boxes, _pose_scores, pose_keypoints = self.pose_model.detect(frame)
            matches = match_boxes_to_masks(
                track_boxes, pose_boxes,
                iou_threshold=self.pose_match_iou,
                containment_threshold=0.0,
            )
            all_keypoints = np.zeros((len(tracked), 17, 3), dtype=np.float32)
            for row, match in enumerate(matches):
                if match >= 0:
                    all_keypoints[row] = pose_keypoints[match]

        per_id: Dict[int, TrackObservation] = {}
        for index, (track_id, bbox, score) in enumerate(tracked):
            kp = np.asarray(all_keypoints[index], dtype=np.float32).copy()
            # Hidden joints are still predicted; drop the unreliable ones.
            kp[kp[:, 2] < self.keypoint_conf] = 0.0

            mask_roi = self._segment_person(frame, bbox)
            silhouette, from_segmentation = self._crop_silhouette(
                mask_roi, bbox, kp, (height, width)
            )
            observation = TrackObservation(
                frame_index=int(frame_index),
                bbox=bbox.astype(np.float32),
                confidence=float(score),
                keypoints=kp,
                silhouette=silhouette,
                from_segmentation=bool(from_segmentation),
                appearance=appearance_descriptor(frame, bbox, mask_roi),
            )
            previous = per_id.get(track_id)
            if previous is None or observation.confidence > previous.confidence:
                per_id[track_id] = observation

        return [(track_id, per_id[track_id]) for track_id in sorted(per_id.keys())]

    def process_video(
        self,
        video_path: str | Path,
        reset: bool = True,
        progress_label: Optional[str] = None,
        max_frames: Optional[int] = None,
        frame_stride: int = 1,
        resize: Optional[str] = None,
        on_frame: Optional[
            Callable[[int, np.ndarray, List[Tuple[int, TrackObservation]]], None]
        ] = None,
    ) -> VideoTracks:
        """Track all people in a video with memory-efficient streaming I/O."""
        path = Path(video_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")
        frame_stride = max(1, int(frame_stride))
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open video: {path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if reset:
            self.reset_tracking(frame_rate=fps)
        info = VideoInfo(
            path=str(path),
            fps=fps,
            width=width,
            height=height,
            frame_count=total_frames,
            processed_frames=0,
            inference_frames=0,
        )
        tracks: Dict[int, Track] = {}
        frame_index = 0
        label = progress_label or path.name
        log_interval = max(1, total_frames // 10) if total_frames > 0 else 100

        try:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if max_frames is not None and frame_index >= int(max_frames):
                    break
                frame = resize_frame(frame, resize)
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                if frame_index == 0:
                    info.height, info.width = int(frame.shape[0]), int(frame.shape[1])
                detections: List[Tuple[int, TrackObservation]] = []
                if frame_index % frame_stride == 0:
                    detections = self.detect_frame(frame, frame_index)
                    info.inference_frames += 1
                    for track_id, observation in detections:
                        track = tracks.get(track_id)
                        if track is None:
                            track = Track(track_id=track_id, source=str(path))
                            tracks[track_id] = track
                        track.add_observation(observation)
                if on_frame is not None:
                    on_frame(frame_index, frame, detections)
                frame_index += 1
                info.processed_frames = frame_index
                if frame_index % log_interval == 0:
                    if total_frames > 0:
                        logger.info(
                            "[%s] processed %d/%d frames (%d active tracks, stride=%d)",
                            label, frame_index, total_frames, len(detections), frame_stride,
                        )
                    else:
                        logger.info(
                            "[%s] processed %d frames (%d active tracks, stride=%d)",
                            label, frame_index, len(detections), frame_stride,
                        )
        finally:
            capture.release()

        if frame_index == 0:
            raise RuntimeError(f"Video has no readable frames: {path}")
        logger.info(
            "[%s] done: %d frames (%d inference frames), %d tracks, output %dx%d",
            label, frame_index, info.inference_frames, len(tracks),
            info.width, info.height,
        )
        return VideoTracks(info=info, tracks=tracks)