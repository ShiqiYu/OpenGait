"""Person detection, pose extraction, multi-object tracking and silhouettes.

Ultralytics YOLO11 pose provides COCO-17 keypoints; its built-in ByteTrack
integration provides persistent track IDs.  A YOLO11 segmentation model supplies
per-person masks which are matched to the pose boxes by IoU and aligned into
64x64 silhouettes using OpenGait's preprocessing geometry.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .preprocessing import align_silhouette, silhouette_from_pose
from .utils import ensure_yolo_weight, resolve_ultralytics_device

logger = logging.getLogger(__name__)


@dataclass
class TrackObservation:
    frame_index: int
    bbox: np.ndarray  # xyxy in original frame pixels
    confidence: float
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


@dataclass
class VideoTracks:
    info: VideoInfo
    tracks: Dict[int, Track] = field(default_factory=dict)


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
    """Greedily match pose boxes to independently detected segmentation boxes."""
    num_pose = len(pose_boxes)
    matches = [-1] * num_pose
    if num_pose == 0 or len(seg_boxes) == 0:
        return matches

    iou = _box_iou_matrix(pose_boxes, seg_boxes)
    used_pose = set()
    used_seg = set()

    pairs = [
        (float(iou[i, j]), i, j)
        for i in range(num_pose)
        for j in range(len(seg_boxes))
        if iou[i, j] >= float(iou_threshold)
    ]
    pairs.sort(reverse=True)
    for _, i, j in pairs:
        if i in used_pose or j in used_seg:
            continue
        matches[i] = j
        used_pose.add(i)
        used_seg.add(j)

    # Fallback for partial boxes: assign by containment of the pose box within
    # the segmentation box (e.g. differently padded detector boxes).
    if len(used_pose) < num_pose:
        pose_areas = np.maximum(
            0.0,
            (pose_boxes[:, 2] - pose_boxes[:, 0]) * (pose_boxes[:, 3] - pose_boxes[:, 1]),
        )
        containment = np.zeros((num_pose, len(seg_boxes)), dtype=np.float32)
        for i in range(num_pose):
            if pose_areas[i] <= 1e-6:
                continue
            ax1, ay1, ax2, ay2 = pose_boxes[i]
            for j in range(len(seg_boxes)):
                bx1, by1, bx2, by2 = seg_boxes[j]
                inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
                inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
                containment[i, j] = (inter_w * inter_h) / pose_areas[i]

        remaining_pairs = [
            (float(containment[i, j]), i, j)
            for i in range(num_pose)
            for j in range(len(seg_boxes))
            if i not in used_pose and j not in used_seg
            and containment[i, j] >= float(containment_threshold)
        ]
        remaining_pairs.sort(reverse=True)
        for _, i, j in remaining_pairs:
            if i in used_pose or j in used_seg:
                continue
            matches[i] = j
            used_pose.add(i)
            used_seg.add(j)

    return matches


class VideoPersonTracker:
    """Run YOLO pose tracking and optional YOLO segmentation on video frames."""

    def __init__(
        self,
        pose_model_path: str | Path = "weights/yolo11x-pose.pt",
        seg_model_path: Optional[str | Path] = "weights/yolo11x-seg.pt",
        device: str = "auto",
        pose_conf: float = 0.25,
        pose_iou: float = 0.5,
        seg_conf: float = 0.25,
        seg_iou: float = 0.5,
        tracker_cfg: str = "bytetrack.yaml",
        imgsz: int = 640,
        weights_dir: str | Path = "weights",
        auto_download: bool = True,
        use_segmentation: bool = True,
        min_person_height: int = 24,
        mask_match_iou: float = 0.3,
        silhouette_size: int = 64,
    ) -> None:
        from ultralytics import YOLO  # imported lazily for a friendly error path

        self.device_arg = resolve_ultralytics_device(device)
        self.pose_conf = float(pose_conf)
        self.pose_iou = float(pose_iou)
        self.seg_conf = float(seg_conf)
        self.seg_iou = float(seg_iou)
        self.tracker_cfg = str(tracker_cfg)
        self.imgsz = int(imgsz)
        self.min_person_height = int(min_person_height)
        self.mask_match_iou = float(mask_match_iou)
        self.silhouette_size = int(silhouette_size)
        self.use_segmentation = bool(use_segmentation and seg_model_path)

        try:
            pose_path = ensure_yolo_weight(pose_model_path, weights_dir, auto_download)
            self.pose_model = YOLO(str(pose_path))
            self.pose_model_path = str(pose_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load pose model: {exc}") from exc
        logger.info("Pose model: %s (device=%s)", pose_path, self.device_arg)

        self.seg_model = None
        self.seg_model_path = None
        if self.use_segmentation:
            try:
                seg_path = ensure_yolo_weight(seg_model_path, weights_dir, auto_download)
                self.seg_model = YOLO(str(seg_path))
                self.seg_model_path = str(seg_path)
                logger.info("Segmentation model: %s", seg_path)
            except Exception as exc:
                logger.warning(
                    "Segmentation model unavailable (%s); using pose-derived silhouettes.",
                    exc,
                )
                self.seg_model = None
                self.use_segmentation = False

    def reset_tracking(self) -> None:
        """Reset ByteTrack state so every video starts with clean IDs."""
        predictor = getattr(self.pose_model, "predictor", None)
        if predictor is None:
            return
        trackers = getattr(predictor, "trackers", None)
        if not trackers:
            return
        for tracker in trackers:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()

    def _extract_pose_detections(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        results = self.pose_model.track(
            frame,
            persist=True,
            classes=[0],
            conf=self.pose_conf,
            iou=self.pose_iou,
            tracker=self.tracker_cfg,
            verbose=False,
            device=self.device_arg,
            imgsz=self.imgsz,
        )
        empty = (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 17, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
        if not results:
            return empty
        result = results[0]
        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return empty

        boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
        confs = (
            boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
            if boxes_obj.conf is not None
            else np.ones((len(boxes),), dtype=np.float32)
        )
        ids_obj = getattr(boxes_obj, "id", None)
        if ids_obj is None:
            return empty
        ids = ids_obj.detach().cpu().numpy().astype(np.int64)

        keypoints_obj = getattr(result, "keypoints", None)
        if keypoints_obj is not None and getattr(keypoints_obj, "data", None) is not None:
            keypoints = keypoints_obj.data.detach().cpu().numpy().astype(np.float32)
        else:
            keypoints = np.zeros((len(boxes), 17, 3), dtype=np.float32)
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
            keypoints = np.zeros((len(boxes), 17, 3), dtype=np.float32)

        return boxes, confs, keypoints, ids

    def _run_segmentation(
        self, frame: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[object]]:
        if self.seg_model is None:
            return None, None
        try:
            results = self.seg_model.predict(
                frame,
                classes=[0],
                conf=self.seg_conf,
                iou=self.seg_iou,
                verbose=False,
                device=self.device_arg,
                imgsz=self.imgsz,
            )
        except Exception as exc:
            logger.warning("Segmentation inference failed on a frame: %s", exc)
            return None, None
        if not results:
            return None, None
        result = results[0]
        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return None, result
        boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
        return boxes, result

    @staticmethod
    def _extract_mask(result: object, mask_index: int, frame_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        masks_obj = getattr(result, "masks", None)
        if masks_obj is None or getattr(masks_obj, "data", None) is None:
            return None
        data = masks_obj.data
        try:
            mask_tensor = data[mask_index]
        except Exception:
            return None
        if hasattr(mask_tensor, "detach"):
            mask = mask_tensor.detach().cpu().float().numpy()
        else:
            mask = np.asarray(mask_tensor, dtype=np.float32)
        while mask.ndim > 2:
            mask = mask[0]
        if mask.size == 0:
            return None
        if float(np.nanmax(mask)) > 1.5:
            mask = mask / 255.0
        mask = (mask > 0.5).astype(np.uint8) * 255
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        return mask

    def _crop_silhouette(
        self,
        mask: Optional[np.ndarray],
        bbox: np.ndarray,
        keypoints: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> np.ndarray:
        height, width = int(frame_shape[0]), int(frame_shape[1])
        x1 = max(0, int(math.floor(float(bbox[0]))))
        y1 = max(0, int(math.floor(float(bbox[1]))))
        x2 = min(width, int(math.ceil(float(bbox[2]))))
        y2 = min(height, int(math.ceil(float(bbox[3]))))
        if x2 <= x1 or y2 <= y1:
            return np.zeros((self.silhouette_size, self.silhouette_size), dtype=np.uint8)

        if mask is not None:
            crop = mask[y1:y2, x1:x2]
            if np.any(crop > 0):
                aligned = align_silhouette(crop, self.silhouette_size)
                if np.any(aligned > 0):
                    return aligned

        pose_mask = silhouette_from_pose(keypoints, bbox, (height, width))
        crop = pose_mask[y1:y2, x1:x2]
        if np.any(crop > 0):
            return align_silhouette(crop, self.silhouette_size)
        return np.zeros((self.silhouette_size, self.silhouette_size), dtype=np.uint8)

    def detect_frame(
        self, frame: np.ndarray, frame_index: int
    ) -> List[Tuple[int, TrackObservation]]:
        """Run tracking + segmentation for one BGR frame."""
        if frame is None or frame.size == 0:
            return []
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        boxes, confs, keypoints, ids = self._extract_pose_detections(frame)
        if len(boxes) == 0:
            return []

        height, width = int(frame.shape[0]), int(frame.shape[1])
        heights = boxes[:, 3] - boxes[:, 1]
        valid = np.isfinite(boxes).all(axis=1) & (heights >= self.min_person_height)
        boxes = boxes[valid]
        confs = confs[valid]
        keypoints = keypoints[valid]
        ids = ids[valid]
        if len(boxes) == 0:
            return []

        seg_boxes = None
        seg_result = None
        if self.seg_model is not None:
            seg_boxes, seg_result = self._run_segmentation(frame)
        matches = (
            match_boxes_to_masks(
                boxes,
                seg_boxes if seg_boxes is not None else np.zeros((0, 4), dtype=np.float32),
                iou_threshold=self.mask_match_iou,
            )
            if seg_result is not None
            else [-1] * len(boxes)
        )

        per_id: Dict[int, TrackObservation] = {}
        for index in range(len(boxes)):
            track_id = int(ids[index])
            bbox = boxes[index].astype(np.float32)
            kp = keypoints[index].astype(np.float32).copy()
            mask = None
            seg_index = matches[index]
            if seg_result is not None and seg_index >= 0:
                mask = self._extract_mask(seg_result, seg_index, (height, width))
            silhouette = self._crop_silhouette(mask, bbox, kp, (height, width))
            obs = TrackObservation(
                frame_index=int(frame_index),
                bbox=bbox,
                confidence=float(confs[index]),
                keypoints=kp,
                silhouette=silhouette,
                from_segmentation=mask is not None and bool(np.any(silhouette > 0)),
            )
            previous = per_id.get(track_id)
            if previous is None or obs.confidence > previous.confidence:
                per_id[track_id] = obs

        return [(track_id, per_id[track_id]) for track_id in sorted(per_id.keys())]

    def process_video(
        self,
        video_path: str | Path,
        reset: bool = True,
        progress_label: Optional[str] = None,
        max_frames: Optional[int] = None,
        on_frame: Optional[
            Callable[[int, np.ndarray, List[Tuple[int, TrackObservation]]], None]
        ] = None,
    ) -> VideoTracks:
        """Track all people in a video and return per-track observations."""
        path = Path(video_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")
        if reset:
            self.reset_tracking()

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
        info = VideoInfo(
            path=str(path),
            fps=fps,
            width=width,
            height=height,
            frame_count=total_frames,
            processed_frames=0,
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
                detections = self.detect_frame(frame, frame_index)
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
                            "[%s] processed %d/%d frames (%d active tracks)",
                            label, frame_index, total_frames, len(detections),
                        )
                    else:
                        logger.info(
                            "[%s] processed %d frames (%d active tracks)",
                            label, frame_index, len(detections),
                        )
        finally:
            capture.release()

        if frame_index == 0:
            raise RuntimeError(f"Video has no readable frames: {path}")
        if width <= 0 or height <= 0:
            # Should not happen for readable frames; kept as a safeguard.
            raise RuntimeError(f"Could not determine video dimensions: {path}")
        logger.info(
            "[%s] done: %d frames, %d tracks",
            label, frame_index, len(tracks),
        )
        return VideoTracks(info=info, tracks=tracks)
