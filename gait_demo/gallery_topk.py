"""Per-person Top-K frame gallery with deterministic independent ranking.
 
Each gallery tracking ID is a separate logical person entry.  While a gallery
video streams, only the best K crops per track are kept in memory (a bounded
top-K heap per person), so results from different tracker IDs are never mixed.
The ranking criterion is deterministic:
 
    quality = 0.45 * detector_confidence
            + 0.35 * (valid_keypoints / 17) * mean_visible_keypoint_confidence
            + 0.20 * min(1, silhouette_coverage / 0.35)
 
Ties are broken by lower frame index first.  At most K frames are rendered and
written per person; if a person has fewer than K valid observations, all of
them are kept and ``selected_count < K`` is recorded explicitly.
"""
 
from __future__ import annotations
 
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
 
import cv2
import numpy as np
 
from .utils import safe_slug
 
logger = logging.getLogger(__name__)
 
GALLERY_TOP_K_CRITERION = (
    "quality = 0.45*detector_confidence + 0.35*(valid_keypoints/17)*"
    "mean_visible_keypoint_confidence + 0.20*min(1, silhouette_coverage/0.35); "
    "sort by rounded quality descending, then lower frame_index first"
)
 
 
def observation_quality(observation: Any) -> Tuple[float, Dict[str, Any]]:
    """Compute the deterministic per-frame quality score and its components."""
    keypoints = getattr(observation, "keypoints", None)
    if keypoints is None:
        kp = np.zeros((0, 3), dtype=np.float32)
    else:
        kp = np.asarray(keypoints, dtype=np.float32)
 
    if kp.ndim == 2 and kp.shape[1] >= 3 and kp.shape[0] == 17:
        finite = np.isfinite(kp).all(axis=-1)
        valid = (
            finite
            & (kp[:, 2] > 0.0)
            & ((np.abs(kp[:, 0]) > 1e-6) | (np.abs(kp[:, 1]) > 1e-6))
        )
        valid_count = int(np.sum(valid))
        if valid_count > 0:
            pose_conf_mean = float(np.clip(kp[valid, 2], 0.0, 1.0).mean())
        else:
            pose_conf_mean = 0.0
    else:
        valid_count = 0
        pose_conf_mean = 0.0
 
    pose_quality = (valid_count / 17.0) * pose_conf_mean
    silhouette = getattr(observation, "silhouette", None)
    if silhouette is None:
        silhouette_coverage = 0.0
    else:
        sil = np.asarray(silhouette)
        silhouette_coverage = float(np.mean(sil > 0)) if sil.size else 0.0
    silhouette_quality = min(1.0, silhouette_coverage / 0.35)
    detection_conf = float(np.clip(float(getattr(observation, "confidence", 0.0)), 0.0, 1.0))
    quality = (
        0.45 * detection_conf
        + 0.35 * pose_quality
        + 0.20 * silhouette_quality
    )
    quality_rounded = round(float(quality), 6)
    components = {
        "detector_confidence": round(detection_conf, 6),
        "valid_keypoints": int(valid_count),
        "mean_visible_keypoint_confidence": round(pose_conf_mean, 6),
        "pose_quality": round(float(pose_quality), 6),
        "silhouette_coverage": round(silhouette_coverage, 6),
        "silhouette_quality": round(float(silhouette_quality), 6),
        "from_segmentation": bool(getattr(observation, "from_segmentation", False)),
    }
    return quality_rounded, components
 
 
def _crop_person(
    frame: np.ndarray, bbox: np.ndarray, max_height: int = 360
) -> np.ndarray:
    height, width = int(frame.shape[0]), int(frame.shape[1])
    x1f, y1f, x2f, y2f = [float(v) for v in bbox[:4]]
    box_w = max(1.0, x2f - x1f)
    box_h = max(1.0, y2f - y1f)
    margin_x = 0.10 * box_w
    margin_y = 0.10 * box_h
    x1 = max(0, int(math.floor(x1f - margin_x)))
    y1 = max(0, int(math.floor(y1f - margin_y)))
    x2 = min(width, int(math.ceil(x2f + margin_x)))
    y2 = min(height, int(math.ceil(y2f + margin_y)))
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = 0, 0, width, height
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = np.zeros((64, 64, 3), dtype=np.uint8)
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    crop = crop.copy()
    crop_h, crop_w = crop.shape[:2]
    if max_height > 0 and crop_h > max_height:
        scale = max_height / float(crop_h)
        crop = cv2.resize(
            crop,
            (max(1, int(round(crop_w * scale))), int(max_height)),
            interpolation=cv2.INTER_AREA,
        )
    return crop
 
 
@dataclass
class _TopKFrame:
    frame_index: int
    quality: float
    components: Dict[str, Any]
    bbox: List[float]
    crop: np.ndarray
 
    @property
    def order_key(self) -> Tuple[float, int]:
        # Higher quality first; ties: lower frame_index first.
        return (-self.quality, int(self.frame_index))
 
 
@dataclass
class _PersonEntry:
    track_id: int
    total_observations: int = 0
    frames: List[_TopKFrame] = field(default_factory=list)
 
 
class VideoTopKGalleryCollector:
    """Collect bounded per-track Top-K crops while a gallery video streams."""
 
    def __init__(
        self,
        source_path: str | Path,
        source_index: int,
        gallery_root: str | Path,
        top_k: int,
        person_index_start: int = 1,
        crop_max_height: int = 360,
    ) -> None:
        if int(top_k) < 1:
            raise ValueError("gallery top_k must be >= 1")
        self.source_path = str(Path(source_path).expanduser())
        self.source_stem = Path(self.source_path).stem or "video"
        self.source_index = int(source_index)
        self.gallery_root = Path(gallery_root).expanduser().resolve()
        self.gallery_root.mkdir(parents=True, exist_ok=True)
        self.top_k = int(top_k)
        self.person_index_start = int(person_index_start)
        self.crop_max_height = int(crop_max_height)
        self._entries: Dict[int, _PersonEntry] = {}
 
    def __call__(
        self,
        frame_index: int,
        frame: np.ndarray,
        detections: List[Tuple[int, Any]],
    ) -> None:
        if not detections:
            return
        for track_id, observation in detections:
            track_id = int(track_id)
            entry = self._entries.get(track_id)
            if entry is None:
                entry = _PersonEntry(track_id=track_id)
                self._entries[track_id] = entry
            entry.total_observations += 1
            quality, components = observation_quality(observation)
            candidate = _TopKFrame(
                frame_index=int(frame_index),
                quality=float(quality),
                components=components,
                bbox=[float(v) for v in np.asarray(observation.bbox, dtype=np.float32).tolist()],
                crop=_crop_person(frame, np.asarray(observation.bbox), self.crop_max_height),
            )
            if len(entry.frames) < self.top_k:
                entry.frames.append(candidate)
            else:
                worst_index = max(
                    range(len(entry.frames)),
                    key=lambda index: (
                        -entry.frames[index].quality,
                        entry.frames[index].frame_index,
                    ),
                )
                worst = entry.frames[worst_index]
                if candidate.order_key < worst.order_key:
                    entry.frames[worst_index] = candidate
            entry.frames.sort(key=lambda item: item.order_key)
 
    def apply_id_map(self, id_map: Dict[int, int]) -> None:
        """Merge stitched tracker IDs and drop rejected (non-person) ones."""
        merged: Dict[int, _PersonEntry] = {}
        for old_id, entry in self._entries.items():
            new_id = id_map.get(old_id)
            if new_id is None:
                continue
            target = merged.setdefault(new_id, _PersonEntry(track_id=new_id))
            target.total_observations += entry.total_observations
            target.frames.extend(entry.frames)
        for entry in merged.values():
            entry.frames.sort(key=lambda item: item.order_key)
            del entry.frames[self.top_k :]
        self._entries = merged
 
    def _annotate_crop(self, crop: np.ndarray, lines: List[str]) -> np.ndarray:
        crop_h, crop_w = crop.shape[:2]
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.52
        thickness = 1
        line_metrics = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
        max_text_w = max((w for w, _ in line_metrics), default=0)
        line_heights = [max(18, h + 8) for _, h in line_metrics]
        bar_h = sum(line_heights) + 14
        canvas_w = max(crop_w, max_text_w + 20, 360)
        canvas = np.zeros((crop_h + bar_h, canvas_w, 3), dtype=np.uint8)
        canvas[:bar_h] = (28, 28, 32)
        canvas[bar_h:] = (18, 18, 20)
        x_offset = (canvas_w - crop_w) // 2
        canvas[bar_h:bar_h + crop_h, x_offset:x_offset + crop_w] = crop
        y = 8
        for index, (line, (_, text_h)) in enumerate(zip(lines, line_metrics)):
            color = (255, 255, 255) if index == 0 else (205, 225, 240)
            cv2.putText(
                canvas, line, (10, y + text_h), font, font_scale, color, thickness, cv2.LINE_AA
            )
            y += line_heights[index]
        return canvas
 
    def _write_contact_sheet(self, images: List[np.ndarray], destination: Path, title: str) -> None:
        if not images:
            return
        target_h = 300
        cell_w = 0
        resized: List[np.ndarray] = []
        for image in images:
            h, w = image.shape[:2]
            scale = target_h / float(max(1, h))
            new_w = max(1, int(round(w * scale)))
            resized.append(cv2.resize(image, (new_w, target_h), interpolation=cv2.INTER_AREA))
            cell_w = max(cell_w, new_w)
        cell_w = max(cell_w, 180)
        columns = min(max(1, len(resized)), 3)
        rows = int(math.ceil(len(resized) / float(columns)))
        gap = 10
        header_h = 38
        sheet_w = columns * cell_w + (columns + 1) * gap
        sheet_h = header_h + rows * target_h + (rows + 1) * gap
        sheet = np.full((sheet_h, sheet_w, 3), 24, dtype=np.uint8)
        cv2.putText(
            sheet, title, (gap, 26), cv2.FONT_HERSHEY_DUPLEX, 0.62,
            (245, 245, 245), 1, cv2.LINE_AA,
        )
        for index, image in enumerate(resized):
            row = index // columns
            col = index % columns
            x = gap + col * (cell_w + gap)
            y = header_h + gap + row * (target_h + gap)
            h, w = image.shape[:2]
            x_offset = x + (cell_w - w) // 2
            sheet[y:y + h, x_offset:x_offset + w] = image
        cv2.imwrite(str(destination), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
 
    def finalize(
        self,
        track_status: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Write only the selected Top-K crops/contact sheets and manifests."""
        track_status = track_status or {}
        records: List[Dict[str, Any]] = []
        next_person_index = self.person_index_start
        for track_id in sorted(self._entries.keys()):
            entry = self._entries[track_id]
            status = dict(track_status.get(track_id, {}))
            frames = sorted(entry.frames, key=lambda item: item.order_key)[: self.top_k]
            person_index = next_person_index
            next_person_index += 1
            folder_name = (
                f"person_{person_index:03d}_{safe_slug(self.source_stem)}_track_{track_id}"
            )
            person_dir = self.gallery_root / folder_name
            person_dir.mkdir(parents=True, exist_ok=True)
            frame_records: List[Dict[str, Any]] = []
            annotated_images: List[np.ndarray] = []
            for rank, frame_entry in enumerate(frames, start=1):
                filename = f"top_{rank:02d}_frame_{frame_entry.frame_index:06d}.jpg"
                destination = person_dir / filename
                title_lines = [
                    (
                        f"Person {person_index} | track {track_id} | rank {rank}/"
                        f"{len(frames)} (K={self.top_k})"
                    ),
                    (
                        f"frame {frame_entry.frame_index} | quality "
                        f"{frame_entry.quality:.6f} | {Path(self.source_path).name}"
                    ),
                ]
                annotated = self._annotate_crop(frame_entry.crop, title_lines)
                cv2.imwrite(
                    str(destination), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
                )
                annotated_images.append(annotated)
                frame_records.append(
                    {
                        "rank": rank,
                        "frame_index": int(frame_entry.frame_index),
                        "quality": float(frame_entry.quality),
                        "quality_components": frame_entry.components,
                        "bbox_xyxy": frame_entry.bbox,
                        "crop_path": str(destination),
                    }
                )
            contact_path = person_dir / "contact_sheet.jpg"
            if annotated_images:
                self._write_contact_sheet(
                    annotated_images,
                    contact_path,
                    f"Track {track_id} | {self.source_stem} | Top-{len(frames)} of K={self.top_k}",
                )
            else:
                contact_path = None  # type: ignore[assignment]
 
            record: Dict[str, Any] = {
                "person_index": person_index,
                "source": self.source_path,
                "source_index": self.source_index,
                "track_id": int(track_id),
                "enrolled": bool(status.get("enrolled", False)),
                "identity_id": status.get("identity_id"),
                "identity_name": status.get("identity_name"),
                "status": status.get("status", "rejected"),
                "reason": status.get("reason"),
                "total_observations": int(entry.total_observations),
                "top_k_limit": int(self.top_k),
                "selected_count": int(len(frames)),
                "top_k_frames": frame_records,
                "directory": str(person_dir),
                "contact_sheet": str(contact_path) if contact_path else None,
                "criterion": GALLERY_TOP_K_CRITERION,
            }
            manifest = {
                **record,
                "manifest_path": str(person_dir / "manifest.json"),
            }
            (person_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            records.append(manifest)
        return records, next_person_index
 
 
def write_gallery_index(
    gallery_root: str | Path, persons: List[Dict[str, Any]], top_k: int
) -> Path:
    root = Path(gallery_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / "manifest.json"
    payload = {
        "description": "Per-person Top-K gallery: one logical entry per tracked person ID",
        "gallery_top_k": int(top_k),
        "criterion": GALLERY_TOP_K_CRITERION,
        "persons": persons,
    }
    index_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return index_path
 