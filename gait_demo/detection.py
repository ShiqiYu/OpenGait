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

    def detect(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detect people; returns ``(boxes_xyxy, scores, class_ids)``."""
        if frame is None or frame.size == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        tensor, ratio = self._preprocess(frame)
        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        predictions = self._decode(outputs[0])

        # Person class is COCO class 0 -> column 5 in YOLOX output.
        objectness = predictions[:, 4]
        scores = objectness * predictions[:, 5]
        mask = np.isfinite(scores) & (scores >= self.conf_threshold)
        if not np.any(mask):
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )

        selected = predictions[mask]
        selected_scores = scores[mask].astype(np.float32)
        boxes_cxcywh = selected[:, :4]
        boxes = np.empty((len(selected), 4), dtype=np.float32)
        boxes[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0
        boxes[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0
        boxes[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0
        boxes[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0
        boxes /= float(ratio)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))

        keep = _nms_xyxy(boxes, selected_scores, self.nms_iou)
        if keep.size == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        return (
            boxes[keep].astype(np.float32),
            selected_scores[keep].astype(np.float32),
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
        det_conf: float = 0.25,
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
        self.tracker_args = load_bytetrack_config(tracker_cfg, tracker_overrides)
        self.tracker: Optional[Any] = None
        self._tracker_fps = 30.0

        self.detector = YOLOXDetector(
            det_model_path,
            weights_dir=weights_dir,
            auto_download=auto_download,
            conf_threshold=det_conf,
            nms_iou=det_iou,
            num_threads=self.threads,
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
        self.tracker = BYTETracker(self.tracker_args, frame_rate=self._tracker_fps)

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
            det_index = int(round(float(row[7]))) if row.size >= 8 else -1
            if 0 <= det_index < len(raw_boxes):
                bbox = np.asarray(raw_boxes[det_index], dtype=np.float32).copy()
                score = float(raw_scores[det_index])
            bbox[[0, 2]] = np.clip(bbox[[0, 2]], 0.0, float(width))
            bbox[[1, 3]] = np.clip(bbox[[1, 3]], 0.0, float(height))
            if bbox[2] - bbox[0] <= 1.0 or bbox[3] - bbox[1] <= 1.0:
                continue
            parsed.append((track_id, bbox, score))
        return parsed

    def _crop_silhouette(
        self,
        mask: Optional[np.ndarray],
        bbox: np.ndarray,
        keypoints: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, bool]:
        height, width = int(frame_shape[0]), int(frame_shape[1])
        x1 = max(0, int(math.floor(float(bbox[0]))))
        y1 = max(0, int(math.floor(float(bbox[1]))))
        x2 = min(width, int(math.ceil(float(bbox[2]))))
        y2 = min(height, int(math.ceil(float(bbox[3]))))
        if x2 <= x1 or y2 <= y1:
            return (
                np.zeros((self.silhouette_size, self.silhouette_size), dtype=np.uint8),
                False,
            )

        if mask is not None:
            crop = mask[y1:y2, x1:x2]
            if crop.size and np.any(crop > 0):
                aligned = align_silhouette(crop, self.silhouette_size)
                if np.any(aligned > 0):
                    return aligned, True

        pose_mask = silhouette_from_pose(keypoints, bbox, (height, width))
        crop = pose_mask[y1:y2, x1:x2]
        if crop.size and np.any(crop > 0):
            aligned = align_silhouette(crop, self.silhouette_size)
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

        # Match independent YOLO11 Pose predictions to the ByteTrack boxes.
        pose_boxes, _pose_scores, pose_keypoints = self.pose_model.detect(frame)
        pose_matches = match_boxes_to_masks(
            np.stack([item[1] for item in tracked], axis=0).astype(np.float32),
            pose_boxes,
            iou_threshold=self.pose_match_iou,
            containment_threshold=0.0,
        )

        # Run semantic human segmentation once per frame if there are people.
        human_mask = None
        if self.segmenter is not None:
            human_mask = self.segmenter.predict_mask(frame)

        per_id: Dict[int, TrackObservation] = {}
        for index, (track_id, bbox, score) in enumerate(tracked):
            pose_index = pose_matches[index] if index < len(pose_matches) else -1
            if 0 <= pose_index < len(pose_keypoints):
                kp = np.asarray(pose_keypoints[pose_index], dtype=np.float32).copy()
                if kp.shape != (17, 3):
                    kp = np.zeros((17, 3), dtype=np.float32)
            else:
                kp = np.zeros((17, 3), dtype=np.float32)

            silhouette, from_segmentation = self._crop_silhouette(
                human_mask, bbox, kp, (height, width)
            )
            observation = TrackObservation(
                frame_index=int(frame_index),
                bbox=bbox.astype(np.float32),
                confidence=float(score),
                keypoints=kp,
                silhouette=silhouette,
                from_segmentation=bool(from_segmentation),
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
