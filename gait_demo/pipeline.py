"""Gallery enrollment and probe matching pipeline for the SkeletonGait++ demo."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .detection import Track, VideoPersonTracker, VideoTracks
from .gallery_topk import VideoTopKGalleryCollector, write_gallery_index
from .matching import GalleryIdentity, GaitMatcher, MatchResult
from .preprocessing import GaitSequencePreprocessor, SequenceBuildInfo
from .utils import (
    open_video_writer,
    path_stem,
    resize_frame,
    resolve_output_video_path,
)
from .visualization import (
    AnnotationRenderer,
    AnnotationStyle,
    GalleryTrackView,
    TrackRenderInfo,
)

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg",
}


@dataclass
class DemoSettings:
    top_k: int = 3
    person_top_k: int = 5
    min_track_frames: int = 16
    min_valid_pose_frames: int = 8
    min_valid_silhouette_frames: int = 8
    min_keypoints: int = 6
    max_internal_gap: int = 15
    edge_trim_ratio: float = 0.1
    max_embed_frames: int = 120
    embed_interval: int = 10
    score_smoothing: float = 0.5
    embedding_history: int = 8
    match_threshold: Optional[float] = None
    gallery_dedup_threshold: Optional[float] = None
    show_keypoints: bool = False
    annotation_scale: float = 1.0
    display: bool = False
    max_frames: Optional[int] = None
    frame_stride: int = 1
    resize: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "top_k": int(self.top_k),
            "person_top_k": int(self.person_top_k),
            "min_track_frames": int(self.min_track_frames),
            "min_valid_pose_frames": int(self.min_valid_pose_frames),
            "min_valid_silhouette_frames": int(self.min_valid_silhouette_frames),
            "min_keypoints": int(self.min_keypoints),
            "max_internal_gap": int(self.max_internal_gap),
            "edge_trim_ratio": float(self.edge_trim_ratio),
            "max_embed_frames": int(self.max_embed_frames),
            "embed_interval": int(self.embed_interval),
            "score_smoothing": float(self.score_smoothing),
            "embedding_history": int(self.embedding_history),
            "match_threshold": self.match_threshold,
            "gallery_dedup_threshold": self.gallery_dedup_threshold,
            "show_keypoints": bool(self.show_keypoints),
            "annotation_scale": float(self.annotation_scale),
            "display": bool(self.display),
            "frame_stride": int(self.frame_stride),
            "resize": self.resize,
        }


def resolve_top_k_gallery_dir(
    arg: Optional[str | Path], default_output_video: Path
) -> Path:
    """Resolve the per-person Top-K gallery root directory.

    Defaults to ``<output_video_stem>_gallery_topk`` next to the annotated probe
    video so gallery and probe Top-K entries live under one manifest.
    """
    if arg is None:
        path = default_output_video.with_name(
            default_output_video.stem + "_gallery_topk"
        )
    else:
        path = Path(arg).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def trim_sequence_edges(sequence: np.ndarray, ratio: float) -> np.ndarray:
    """Drop a fraction of frames from both track ends (entry/exit noise)."""
    total = int(sequence.shape[0])
    ratio = float(max(0.0, ratio))
    if ratio <= 0.0 or total <= 2:
        return sequence
    cut = int(round(total * ratio))
    start = cut
    end = total - cut
    if end - start < 8:
        return sequence
    return sequence[start:end]


def info_to_dict(info: Optional[SequenceBuildInfo]) -> Dict[str, Any]:
    if info is None:
        return {}
    return {
        "num_frames": int(info.num_frames),
        "num_observations": int(info.num_observations),
        "selected_segment_frames": int(info.selected_segment_frames),
        "discarded_observations": int(info.discarded_observations),
        "valid_pose_frames": int(info.valid_pose_frames),
        "valid_silhouette_frames": int(info.valid_silhouette_frames),
        "frame_span": [int(info.frame_span[0]), int(info.frame_span[1])],
        "reason": info.reason,
    }


def expand_video_sources(paths: List[str | Path]) -> List[Path]:
    expanded: List[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Gallery source not found: {path}")
        if path.is_dir():
            videos = sorted(
                child
                for child in path.rglob("*")
                if child.is_file() and child.suffix.lower() in VIDEO_EXTENSIONS
            )
            if not videos:
                raise FileNotFoundError(
                    f"No video files ({', '.join(sorted(VIDEO_EXTENSIONS))}) found in {path}"
                )
            expanded.extend(videos)
        elif path.is_file():
            expanded.append(path)
        else:
            raise FileNotFoundError(f"Unsupported gallery source: {path}")
    # Preserve order while removing exact duplicates.
    unique: List[Path] = []
    seen = set()
    for path in expanded:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    if not unique:
        raise ValueError("No gallery videos were provided.")
    return unique


def _is_directory_like(raw: str, path: Path) -> bool:
    return raw.endswith(("/", os.sep)) or path.is_dir()


def resolve_gallery_video_paths(
    sources: List[Path],
    gallery_output: Optional[str | Path],
    probe_output: Optional[str | Path],
) -> List[Path]:
    """Resolve annotated gallery video path(s) for the gallery source videos."""
    if not sources:
        raise ValueError("No gallery videos were provided.")

    if gallery_output is not None:
        raw = str(gallery_output)
        base_path = Path(gallery_output).expanduser()
        dir_like = _is_directory_like(raw, base_path)
        if len(sources) > 1 and base_path.suffix and not dir_like:
            raise ValueError(
                "--gallery-output must be a directory when multiple gallery videos "
                "are provided."
            )
        if len(sources) == 1 and not dir_like and base_path.suffix:
            path = base_path
            if not path.is_absolute():
                path = (Path.cwd() / path).resolve()
            if path.resolve() == sources[0].expanduser().resolve():
                raise ValueError(
                    "Gallery output video path must differ from the input gallery video."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            return [path]
        output_dir = base_path if base_path.is_absolute() else (Path.cwd() / base_path)
        output_dir = output_dir.resolve()
        prefix = ""
    else:
        probe = Path(probe_output or "output/demo_result.mp4").expanduser()
        if _is_directory_like(str(probe_output or ""), probe) or not probe.suffix:
            output_dir = (probe if probe.is_absolute() else (Path.cwd() / probe)).resolve()
            probe_stem = None
        else:
            output_dir = (
                probe.parent if probe.parent.is_absolute()
                else (Path.cwd() / probe.parent)
            ).resolve()
            probe_stem = path_stem(probe)
        prefix = f"{probe_stem}_" if (len(sources) > 1 and probe_stem) else ""
        if len(sources) == 1:
            filename = f"{probe_stem}_gallery.mp4" if probe_stem else (
                f"{path_stem(sources[0])}_gallery.mp4"
            )
            target = output_dir / filename
            if target.resolve() == sources[0].expanduser().resolve():
                raise ValueError(
                    "Gallery output video path must differ from the input gallery video."
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            return [target]

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    used_stems: Dict[str, int] = {}
    for index, source in enumerate(sources, start=1):
        stem = path_stem(source)
        count = used_stems.get(stem, 0) + 1
        used_stems[stem] = count
        unique_stem = stem if count == 1 else f"{stem}_{count}"
        if gallery_output is None:
            filename = f"{prefix}{unique_stem}_gallery.mp4"
        else:
            filename = f"{unique_stem}_gallery.mp4"
        target = output_dir / filename
        if target.resolve() == source.expanduser().resolve():
            target = output_dir / f"{unique_stem}_gallery_{index}.mp4"
        paths.append(target)
    return paths


@dataclass
class GalleryBuildResult:
    sources: List[str]
    identities: List[GalleryIdentity]
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    videos: List[Dict[str, Any]] = field(default_factory=list)
    top_k_gallery_dir: Optional[str] = None
    top_k_persons: List[Dict[str, Any]] = field(default_factory=list)


class GalleryBuilder:
    """Process gallery videos and build deduplicated gallery identities."""

    def __init__(
        self,
        inference,
        preprocessor: GaitSequencePreprocessor,
        tracker: VideoPersonTracker,
        settings: DemoSettings,
    ) -> None:
        self.inference = inference
        self.preprocessor = preprocessor
        self.tracker = tracker
        self.settings = settings
        self.renderer = AnnotationRenderer(
            show_keypoints=settings.show_keypoints,
            style=AnnotationStyle(scale_multiplier=settings.annotation_scale),
        )

    @staticmethod
    def _tracks_overlap_in_time(identity: GalleryIdentity, track: Track) -> bool:
        if identity.source != str(track.source):
            return False
        existing_first = identity.extra.get("first_frame")
        existing_last = identity.extra.get("last_frame")
        if existing_first is None or existing_last is None:
            return False
        return not (
            int(track.last_frame) < int(existing_first)
            or int(existing_last) < int(track.first_frame)
        )

    def _render_gallery_video(
        self,
        source_path: Path,
        video_tracks: VideoTracks,
        track_to_identity: Dict[int, GalleryIdentity],
        rejection_reasons: Dict[int, str],
        output_path: Path,
        num_identities: int,
    ) -> Path:
        frame_to_tracks: Dict[int, List[Tuple[int, Any]]] = {}
        for track_id, track in video_tracks.tracks.items():
            for frame_index, observation in track.observations.items():
                frame_to_tracks.setdefault(int(frame_index), []).append(
                    (int(track_id), observation)
                )

        capture = cv2.VideoCapture(str(source_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open gallery video for annotation: {source_path}")
        fps = float(video_tracks.info.fps or 0.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        width = int(video_tracks.info.width or capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(video_tracks.info.height or capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(
            video_tracks.info.processed_frames
            or video_tracks.info.frame_count
            or capture.get(cv2.CAP_PROP_FRAME_COUNT)
            or 0
        )
        writer = None
        frame_index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                frame = resize_frame(frame, self.settings.resize)
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                frame_height, frame_width = frame.shape[:2]
                if writer is None:
                    if width <= 0 or height <= 0:
                        width, height = frame_width, frame_height
                    writer = open_video_writer(output_path, fps, width, height)

                views: List[GalleryTrackView] = []
                for track_id, observation in sorted(
                    frame_to_tracks.get(frame_index, []),
                    key=lambda item: item[0],
                ):
                    identity = track_to_identity.get(track_id)
                    if identity is not None:
                        views.append(
                            GalleryTrackView(
                                track_id=track_id,
                                bbox=observation.bbox,
                                keypoints=observation.keypoints,
                                identity_id=identity.identity_id,
                                identity_name=identity.name,
                                status="identity",
                            )
                        )
                    else:
                        reason = rejection_reasons.get(track_id, "not enrolled")
                        status = (
                            "insufficient"
                            if "insufficient" in reason or "no frames" in reason
                            or "no valid" in reason
                            else "error"
                        )
                        views.append(
                            GalleryTrackView(
                                track_id=track_id,
                                bbox=observation.bbox,
                                keypoints=observation.keypoints,
                                identity_id=None,
                                identity_name=None,
                                status=status,
                                message=reason,
                            )
                        )
                annotated = self.renderer.render_gallery(
                    frame,
                    views,
                    frame_index=frame_index,
                    total_frames=total_frames,
                    num_identities=num_identities,
                    fps=fps,
                )
                writer.write(annotated)
                frame_index += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if frame_index == 0:
            raise RuntimeError(
                f"Gallery video has no readable frames for annotation: {source_path}"
            )
        logger.info(
            "Saved annotated gallery video: %s (%d frames, %d identities shown)",
            output_path, frame_index, num_identities,
        )
        return output_path

    def _extract_candidate(
        self, track: Track, source: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[SequenceBuildInfo], Optional[str]]:
        eligible, info = self.preprocessor.is_reliable_track(
            track,
            min_track_frames=self.settings.min_track_frames,
            min_valid_pose_frames=self.settings.min_valid_pose_frames,
            min_valid_silhouette_frames=self.settings.min_valid_silhouette_frames,
            max_internal_gap=self.settings.max_internal_gap,
            min_keypoints=self.settings.min_keypoints,
        )
        if not eligible:
            return None, info, info.reason or "insufficient sequence"
        sequence, info = self.preprocessor.build_sequence(
            track,
            max_internal_gap=self.settings.max_internal_gap,
            min_keypoints=self.settings.min_keypoints,
        )
        if sequence is None:
            return None, info, info.reason or "failed to build sequence"
        sequence = trim_sequence_edges(sequence, self.settings.edge_trim_ratio)
        try:
            window_embeddings, windows = self.inference.embed_window_embeddings(
                sequence, max_frames=self.settings.max_embed_frames
            )
            if len(window_embeddings) == 1:
                embedding = window_embeddings[0]
            else:
                embedding = np.mean(
                    np.stack(window_embeddings, axis=0), axis=0
                ).astype(np.float32)
        except Exception as exc:
            logger.warning(
                "Embedding failed for gallery track %d in %s: %s",
                track.track_id, source, exc,
            )
            return None, info, f"embedding failed: {exc}"
        candidate = {
            "track": track,
            "track_id": track.track_id,
            "source": source,
            "embedding": embedding,
            "window_embeddings": window_embeddings,
            "info": info,
            "windows": windows,
            "sequence_frames": int(sequence.shape[0]),
        }
        return candidate, info, None

    def build(
        self,
        gallery_paths: List[str | Path],
        auto_expand: bool = True,
        gallery_output: Optional[str | Path] = None,
        probe_output: Optional[str | Path] = None,
        top_k_gallery_dir: Optional[str | Path] = None,
    ) -> GalleryBuildResult:
        sources = (
            expand_video_sources(gallery_paths)
            if auto_expand
            else [Path(p) for p in gallery_paths]
        )
        gallery_output_paths = resolve_gallery_video_paths(
            sources, gallery_output, probe_output
        )
        if top_k_gallery_dir is None:
            anchor = (
                Path(probe_output).expanduser()
                if probe_output is not None
                else gallery_output_paths[0]
            )
            top_k_root = resolve_top_k_gallery_dir(None, anchor)
        else:
            top_k_root = resolve_top_k_gallery_dir(top_k_gallery_dir, gallery_output_paths[0])
        top_k_persons: List[Dict[str, Any]] = []
        next_person_index = 1
        identities: List[GalleryIdentity] = []
        rejected: List[Dict[str, Any]] = []
        video_records: List[Dict[str, Any]] = []
        used_names: set[str] = set()
        next_identity_id = 1

        for video_index, source_path in enumerate(sources, start=1):
            logger.info("Processing gallery video %d/%d: %s", video_index, len(sources), source_path)
            collector = VideoTopKGalleryCollector(
                source_path=source_path,
                source_index=video_index,
                gallery_root=top_k_root,
                top_k=self.settings.person_top_k,
                person_index_start=next_person_index,
            )
            video_tracks = self.tracker.process_video(
                source_path,
                reset=True,
                progress_label=f"gallery:{source_path.name}",
                frame_stride=self.settings.frame_stride,
                resize=self.settings.resize,
                on_frame=collector,
            )
            video_record: Dict[str, Any] = {
                "path": str(source_path),
                "fps": video_tracks.info.fps,
                "width": video_tracks.info.width,
                "height": video_tracks.info.height,
                "processed_frames": video_tracks.info.processed_frames,
                "tracks_total": len(video_tracks.tracks),
                "identities": [],
                "rejected_tracks": [],
            }

            candidates: List[Dict[str, Any]] = []
            rejection_reasons: Dict[int, str] = {}
            for track_id in sorted(video_tracks.tracks.keys()):
                track = video_tracks.tracks[track_id]
                candidate, info, reason = self._extract_candidate(track, str(source_path))
                if candidate is None:
                    rejection_reasons[int(track_id)] = reason
                    rejected_record = {
                        "source": str(source_path),
                        "track_id": track_id,
                        "reason": reason,
                        "info": info_to_dict(info),
                    }
                    rejected.append(rejected_record)
                    video_record["rejected_tracks"].append(rejected_record)
                    logger.info(
                        "Rejected gallery track %d in %s: %s",
                        track_id, source_path.name, reason,
                    )
                else:
                    candidates.append(candidate)

            # Name reliable tracks clearly for single- vs multi-person gallery videos.
            stem = path_stem(source_path)
            for candidate in candidates:
                if len(candidates) == 1:
                    base_name = stem
                else:
                    base_name = f"{stem}-track{candidate['track_id']}"
                candidate["base_name"] = base_name

            track_to_identity: Dict[int, GalleryIdentity] = {}
            for candidate in candidates:
                base_name = candidate["base_name"]
                info: SequenceBuildInfo = candidate["info"]
                track: Track = candidate["track"]
                embedding: np.ndarray = candidate["embedding"]

                duplicate_index = None
                duplicate_distance = None
                threshold = self.settings.gallery_dedup_threshold
                if (
                    identities
                    and threshold is not None
                    and float(threshold) > 0.0
                ):
                    # Two tracks active at the same time in the same video are
                    # different people; never merge overlapping tracks.
                    eligible_indices = [
                        index
                        for index, identity in enumerate(identities)
                        if not self._tracks_overlap_in_time(identity, track)
                    ]
                    if eligible_indices:
                        existing_embeddings = np.stack(
                            [identities[index].embedding for index in eligible_indices],
                            axis=0,
                        ).astype(np.float32)
                        distances = self.inference.compute_distances(
                            embedding, existing_embeddings
                        )[0]
                        if distances.size > 0:
                            best_local = int(np.argmin(distances))
                            if float(distances[best_local]) <= float(threshold):
                                duplicate_index = eligible_indices[best_local]
                                duplicate_distance = float(distances[best_local])

                if duplicate_index is not None:
                    existing = identities[duplicate_index]
                    track_to_identity[int(track.track_id)] = existing
                    if base_name != existing.name and base_name not in existing.aliases:
                        existing.aliases.append(base_name)
                    # Keep the higher-quality (longer) track as the identity template.
                    if info.num_frames > existing.num_frames:
                        existing.embedding = embedding
                        existing.window_embeddings = candidate.get("window_embeddings")
                        existing.source = candidate["source"]
                        existing.track_id = int(track.track_id)
                        existing.num_frames = int(info.num_frames)
                        existing.valid_pose_frames = int(info.valid_pose_frames)
                        existing.valid_silhouette_frames = int(info.valid_silhouette_frames)
                        existing.extra["sequence_frames"] = candidate["sequence_frames"]
                        existing.extra["first_frame"] = int(track.first_frame)
                        existing.extra["last_frame"] = int(track.last_frame)
                    video_record["identities"].append(
                        {
                            "identity_id": existing.identity_id,
                            "name": existing.name,
                            "merged_alias": base_name,
                            "distance": duplicate_distance,
                            "source": candidate["source"],
                            "track_id": int(track.track_id),
                        }
                    )
                    logger.info(
                        "Merged duplicate gallery track %s into Gallery ID %d '%s' (distance=%.4f)",
                        base_name, existing.identity_id, existing.name, duplicate_distance,
                    )
                    continue

                name = base_name
                suffix = 2
                while name in used_names:
                    name = f"{base_name}-{suffix}"
                    suffix += 1
                used_names.add(name)
                identity = GalleryIdentity(
                    identity_id=next_identity_id,
                    name=name,
                    embedding=np.asarray(embedding, dtype=np.float32),
                    source=candidate["source"],
                    track_id=int(track.track_id),
                    num_frames=int(info.num_frames),
                    valid_pose_frames=int(info.valid_pose_frames),
                    valid_silhouette_frames=int(info.valid_silhouette_frames),
                    extra={
                        "sequence_frames": candidate["sequence_frames"],
                        "first_frame": int(track.first_frame),
                        "last_frame": int(track.last_frame),
                    },
                    window_embeddings=candidate.get("window_embeddings"),
                )
                track_to_identity[int(track.track_id)] = identity
                next_identity_id += 1
                identities.append(identity)
                video_record["identities"].append(
                    {
                        "identity_id": identity.identity_id,
                        "name": identity.name,
                        "source": identity.source,
                        "track_id": identity.track_id,
                        "num_frames": identity.num_frames,
                        "valid_pose_frames": identity.valid_pose_frames,
                        "valid_silhouette_frames": identity.valid_silhouette_frames,
                    }
                )
                logger.info(
                    "Gallery identity %d: %s (track=%d, frames=%d, valid_pose=%d, valid_sil=%d)",
                    identity.identity_id,
                    identity.name,
                    identity.track_id,
                    identity.num_frames,
                    identity.valid_pose_frames,
                    identity.valid_silhouette_frames,
                )

            annotated_path = self._render_gallery_video(
                source_path,
                video_tracks,
                track_to_identity,
                rejection_reasons,
                gallery_output_paths[video_index - 1],
                num_identities=len(identities),
            )
            video_record["annotated_video"] = str(annotated_path)

            track_status: Dict[int, Dict[str, Any]] = {}
            for track_id in video_tracks.tracks:
                identity = track_to_identity.get(int(track_id))
                if identity is not None:
                    track_status[int(track_id)] = {
                        "enrolled": True,
                        "identity_id": identity.identity_id,
                        "identity_name": identity.name,
                        "status": "identity",
                        "reason": None,
                    }
                else:
                    track_status[int(track_id)] = {
                        "enrolled": False,
                        "identity_id": None,
                        "identity_name": None,
                        "status": "rejected",
                        "reason": rejection_reasons.get(int(track_id)),
                    }
            persons, next_person_index = collector.finalize(track_status)
            top_k_persons.extend(persons)
            video_record["top_k_gallery"] = {
                "directory": str(top_k_root),
                "persons": [person["directory"] for person in persons],
            }
            video_records.append(video_record)

        if not identities:
            details = "; ".join(
                f"{item['source']}#track{item['track_id']}: {item['reason']}"
                for item in rejected[:5]
            )
            raise RuntimeError(
                "No reliable gallery identities could be built. "
                "Ensure gallery videos contain clearly visible walking people and "
                "tracks long enough for the configured min_track_frames thresholds. "
                f"Rejected tracks: {details or 'none'}"
            )
        return GalleryBuildResult(
            sources=[str(path) for path in sources],
            identities=identities,
            rejected=rejected,
            videos=video_records,
            top_k_gallery_dir=str(top_k_root),
            top_k_persons=top_k_persons,
        )


@dataclass
class ProbeTrackState:
    track_id: int
    track: Track
    embedding_history: List[np.ndarray] = field(default_factory=list)
    distances_smoothed: Optional[np.ndarray] = None
    match_result: Optional[MatchResult] = None
    status: str = "collecting"
    message: Optional[str] = None
    collected_frames: int = 0
    last_embed_frame: Optional[int] = None
    last_embed_obs_count: int = 0
    last_info: Optional[SequenceBuildInfo] = None
    last_error: Optional[str] = None


@dataclass
class ProbeTrackSummary:
    track_id: int
    status: str
    reliable: bool
    matched: bool
    first_frame: int
    last_frame: int
    num_frames: int
    num_observations: int
    valid_pose_frames: int
    valid_silhouette_frames: int
    best_match: Optional[str]
    best_distance: Optional[float]
    best_score: Optional[float]
    frames_used: Optional[int]
    top_k: List[Dict[str, Any]]
    reason: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "status": self.status,
            "reliable": bool(self.reliable),
            "matched": bool(self.matched),
            "first_frame": int(self.first_frame),
            "last_frame": int(self.last_frame),
            "num_frames": int(self.num_frames),
            "num_observations": int(self.num_observations),
            "valid_pose_frames": int(self.valid_pose_frames),
            "valid_silhouette_frames": int(self.valid_silhouette_frames),
            "frames_used": self.frames_used,
            "best_match": self.best_match,
            "best_distance": self.best_distance,
            "best_score": self.best_score,
            "top_k": self.top_k,
            "reason": self.reason,
        }


@dataclass
class ProbeOutcome:
    video_path: Path
    json_path: Optional[Path]
    probe_path: Path
    fps: float
    width: int
    height: int
    frames_processed: int
    tracks: List[ProbeTrackSummary]
    duration_seconds: float
    top_k_gallery_dir: Optional[str] = None
    top_k_persons: List[Dict[str, Any]] = field(default_factory=list)


class ProbeProcessor:
    """Track probe video online, aggregate identities temporally and annotate."""

    def __init__(
        self,
        inference,
        preprocessor: GaitSequencePreprocessor,
        tracker: VideoPersonTracker,
        matcher: GaitMatcher,
        settings: DemoSettings,
    ) -> None:
        self.inference = inference
        self.preprocessor = preprocessor
        self.tracker = tracker
        self.matcher = matcher
        self.settings = settings
        self.renderer = AnnotationRenderer(
            show_keypoints=settings.show_keypoints,
            style=AnnotationStyle(scale_multiplier=settings.annotation_scale),
        )

    def _collecting_message(self, info: SequenceBuildInfo) -> str:
        if info.num_frames < self.settings.min_track_frames:
            return (
                f"{info.num_frames}/{self.settings.min_track_frames} frames "
                f"(valid pose {info.valid_pose_frames}, silhouettes {info.valid_silhouette_frames})"
            )
        if info.valid_pose_frames < self.settings.min_valid_pose_frames:
            return (
                f"valid pose {info.valid_pose_frames}/"
                f"{self.settings.min_valid_pose_frames} frames"
            )
        if info.valid_silhouette_frames < self.settings.min_valid_silhouette_frames:
            return (
                f"valid silhouettes {info.valid_silhouette_frames}/"
                f"{self.settings.min_valid_silhouette_frames} frames"
            )
        return info.reason or "not enough reliable frames yet"

    def _update_state(self, state: ProbeTrackState, frame_index: int) -> None:
        settings = self.settings
        if (
            state.match_result is not None
            and state.last_embed_frame is not None
            and frame_index - state.last_embed_frame < int(settings.embed_interval)
        ):
            return

        ok, info = self.preprocessor.is_reliable_track(
            state.track,
            min_track_frames=settings.min_track_frames,
            min_valid_pose_frames=settings.min_valid_pose_frames,
            min_valid_silhouette_frames=settings.min_valid_silhouette_frames,
            max_internal_gap=settings.max_internal_gap,
            min_keypoints=settings.min_keypoints,
            max_span_frames=settings.max_embed_frames,
        )
        state.collected_frames = int(info.num_frames)
        if not ok:
            if state.match_result is None:
                state.status = "collecting"
                state.message = self._collecting_message(info)
                state.last_info = info
            return

        if (
            state.match_result is not None
            and state.last_embed_obs_count == len(state.track.observations)
        ):
            return

        sequence, info = self.preprocessor.build_sequence(
            state.track,
            max_internal_gap=settings.max_internal_gap,
            min_keypoints=settings.min_keypoints,
            max_span_frames=settings.max_embed_frames,
        )
        if sequence is None:
            state.last_error = info.reason or "sequence construction failed"
            state.last_embed_frame = frame_index
            state.last_embed_obs_count = len(state.track.observations)
            if state.match_result is None:
                state.status = "error"
                state.message = info.reason or "sequence construction failed"
            return

        sequence = trim_sequence_edges(sequence, settings.edge_trim_ratio)
        try:
            embedding = self.inference.embed(sequence)
        except Exception as exc:
            state.last_error = f"embedding failed: {exc}"
            state.last_embed_frame = frame_index
            state.last_embed_obs_count = len(state.track.observations)
            if state.match_result is None:
                state.status = "error"
                state.message = f"embedding failed: {exc}"
            logger.warning("Probe track %d embedding failed: %s", state.track_id, exc)
            return

        state.last_error = None
        state.last_info = info
        state.embedding_history.append(embedding)
        if len(state.embedding_history) > int(settings.embedding_history):
            state.embedding_history = state.embedding_history[
                -int(settings.embedding_history):
            ]
        aggregated = np.mean(
            np.stack(state.embedding_history, axis=0), axis=0
        ).astype(np.float32)
        try:
            distances = self.matcher.distances(aggregated)
        except Exception as exc:
            state.last_error = f"matching failed: {exc}"
            state.last_embed_frame = frame_index
            state.last_embed_obs_count = len(state.track.observations)
            if state.match_result is None:
                state.status = "error"
                state.message = f"matching failed: {exc}"
            logger.warning("Probe track %d matching failed: %s", state.track_id, exc)
            return

        alpha = float(settings.score_smoothing)
        if state.distances_smoothed is not None and 0.0 < alpha < 1.0:
            state.distances_smoothed = (
                alpha * distances + (1.0 - alpha) * state.distances_smoothed
            ).astype(np.float32)
        else:
            state.distances_smoothed = distances.astype(np.float32)

        try:
            result = self.matcher.result_from_distances(
                state.distances_smoothed, frames_used=int(info.num_frames)
            )
        except Exception as exc:
            state.last_error = f"matching failed: {exc}"
            state.last_embed_frame = frame_index
            state.last_embed_obs_count = len(state.track.observations)
            if state.match_result is None:
                state.status = "error"
                state.message = f"matching failed: {exc}"
            return

        state.match_result = result
        state.status = result.status
        state.message = None
        state.last_embed_frame = frame_index
        state.last_embed_obs_count = len(state.track.observations)
        state.collected_frames = int(info.num_frames)

    def _finalize_state(self, state: ProbeTrackState) -> ProbeTrackSummary:
        settings = self.settings
        best_match = None
        best_distance = None
        best_score = None
        frames_used = None
        top_k: List[Dict[str, Any]] = []
        reason = None
        matched = False
        reliable = False

        # Always recompute the final track match using the full observed track
        # (temporally averaged windows), which is more accurate than a single
        # short online rolling window.
        ok, info = self.preprocessor.is_reliable_track(
            state.track,
            min_track_frames=settings.min_track_frames,
            min_valid_pose_frames=settings.min_valid_pose_frames,
            min_valid_silhouette_frames=settings.min_valid_silhouette_frames,
            max_internal_gap=settings.max_internal_gap,
            min_keypoints=settings.min_keypoints,
        )
        if info.num_frames > 0:
            state.last_info = info
        if ok:
            sequence, seq_info = self.preprocessor.build_sequence(
                state.track,
                max_internal_gap=settings.max_internal_gap,
                min_keypoints=settings.min_keypoints,
            )
            if seq_info.num_frames > 0:
                state.last_info = seq_info
            if sequence is not None:
                try:
                    sequence = trim_sequence_edges(
                        sequence, settings.edge_trim_ratio
                    )
                    embedding, _ = self.inference.embed_windows(
                        sequence, max_frames=settings.max_embed_frames
                    )
                    result = self.matcher.match_embedding(
                        embedding, frames_used=int(sequence.shape[0])
                    )
                    state.match_result = result
                    state.status = result.status
                    state.message = None
                    state.last_error = None
                except Exception as exc:
                    if state.match_result is not None:
                        logger.warning(
                            "Final full-track embedding failed for probe track %d (%s); "
                            "keeping the online result.",
                            state.track_id, exc,
                        )
                    else:
                        state.last_error = f"embedding failed: {exc}"
                        state.status = "error"
                        reason = state.last_error
            elif state.match_result is None:
                state.status = "error" if seq_info.reason else "insufficient"
                reason = seq_info.reason
        elif state.match_result is None:
            state.status = "insufficient"
            reason = info.reason or "track ended before enough reliable frames"

        result = state.match_result
        if result is not None:
            reliable = True
            matched = result.matched
            frame_used_value = (
                frames_used if frames_used is not None else result.frames_used
            )
            best_match = result.best_name
            best_distance = result.best_distance
            best_score = result.best_score
            frames_used = frame_used_value
            top_k = [candidate.to_dict() for candidate in result.top_k]
            status = result.status
            reason = state.last_error if state.last_error else None
        else:
            status = state.status if state.status in ("insufficient", "error") else "insufficient"
            reason = reason or state.last_error or state.message
        info = state.last_info
        return ProbeTrackSummary(
            track_id=state.track_id,
            status=status,
            reliable=reliable,
            matched=matched,
            first_frame=state.track.first_frame,
            last_frame=state.track.last_frame,
            num_frames=state.track.num_frames,
            num_observations=len(state.track.observations),
            valid_pose_frames=int(info.valid_pose_frames) if info else 0,
            valid_silhouette_frames=int(info.valid_silhouette_frames) if info else 0,
            best_match=best_match,
            best_distance=best_distance,
            best_score=best_score,
            frames_used=frames_used,
            top_k=top_k,
            reason=reason,
        )

    @staticmethod
    def _resolve_output_video_path(output: str | Path, probe_path: Path) -> Path:
        return resolve_output_video_path(output, probe_path)

    @staticmethod
    def _open_writer(path: Path, fps: float, width: int, height: int):
        return open_video_writer(path, fps, width, height)

    def _render_final_probe_video(
        self,
        probe_path: Path,
        states: Dict[int, ProbeTrackState],
        summaries: List[ProbeTrackSummary],
        output_path: Path,
        fps: float,
        width: int,
        height: int,
        frames_limit: int,
    ) -> bool:
        summary_by_id = {summary.track_id: summary for summary in summaries}
        frame_to_tracks: Dict[int, List[Tuple[int, Any]]] = {}
        for track_id, state in states.items():
            for frame_index, observation in state.track.observations.items():
                frame_to_tracks.setdefault(int(frame_index), []).append(
                    (int(track_id), observation)
                )

        capture = cv2.VideoCapture(str(probe_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not reopen probe video for annotation: {probe_path}")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            total_frames = int(frames_limit)
        settings = self.settings
        display_enabled = bool(settings.display)
        window_name = "SkeletonGait++ Demo (press q to stop)"
        if display_enabled:
            try:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            except Exception as exc:
                logger.warning("Display unavailable (%s); continuing without display.", exc)
                display_enabled = False

        writer = None
        frame_index = 0
        stop_requested = False
        try:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if frames_limit is not None and frame_index >= int(frames_limit):
                    break
                frame = resize_frame(frame, settings.resize)
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                frame_height, frame_width = frame.shape[:2]
                if writer is None:
                    if width <= 0 or height <= 0:
                        width, height = frame_width, frame_height
                    writer = self._open_writer(output_path, fps, width, height)

                active_views: List[TrackRenderInfo] = []
                for track_id, observation in sorted(
                    frame_to_tracks.get(frame_index, []),
                    key=lambda item: item[0],
                ):
                    state = states[track_id]
                    summary = summary_by_id.get(track_id)
                    result = state.match_result
                    if result is not None:
                        status = result.status
                        message = None
                    else:
                        status = summary.status if summary else state.status
                        message = (
                            (summary.reason if summary else None)
                            or state.message
                        )
                    collected = (
                        summary.num_frames if summary else state.collected_frames
                    )
                    active_views.append(
                        TrackRenderInfo(
                            track_id=track_id,
                            bbox=observation.bbox,
                            keypoints=observation.keypoints,
                            status=status,
                            match_result=result,
                            collected_frames=collected,
                            min_track_frames=settings.min_track_frames,
                            message=message,
                        )
                    )

                annotated = self.renderer.render(
                    frame,
                    active_views,
                    frame_index=frame_index,
                    total_frames=total_frames,
                    fps=fps,
                    metric=self.matcher.metric,
                    gallery_size=self.matcher.num_identities,
                )
                writer.write(annotated)

                if display_enabled:
                    try:
                        cv2.imshow(window_name, annotated)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord("q")):
                            logger.info(
                                "Display quit requested; stopping probe video rendering early."
                            )
                            stop_requested = True
                            frame_index += 1
                            break
                    except Exception as exc:
                        logger.warning("Display failed (%s); continuing without display.", exc)
                        display_enabled = False
                frame_index += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if display_enabled:
                try:
                    cv2.destroyWindow(window_name)
                    cv2.waitKey(1)
                except Exception:
                    pass
        if frame_index == 0:
            raise RuntimeError(f"Probe video has no readable frames: {probe_path}")
        logger.info(
            "Saved annotated probe video: %s (%d frames)", output_path, frame_index
        )
        return stop_requested

    def process(
        self,
        probe_path: str | Path,
        output_video: str | Path,
        progress_label: Optional[str] = None,
        top_k_gallery_dir: Optional[str | Path] = None,
        person_index_start: int = 1,
    ) -> ProbeOutcome:
        start_time = time.time()
        settings = self.settings
        probe_path = Path(probe_path).expanduser()
        if not probe_path.is_file():
            raise FileNotFoundError(f"Probe video not found: {probe_path}")
        output_path = self._resolve_output_video_path(output_video, probe_path)
        top_k_root = resolve_top_k_gallery_dir(top_k_gallery_dir, output_path)
        collector = VideoTopKGalleryCollector(
            source_path=probe_path,
            source_index=0,
            gallery_root=top_k_root,
            top_k=settings.person_top_k,
            person_index_start=person_index_start,
        )

        self.tracker.reset_tracking()
        capture = cv2.VideoCapture(str(probe_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open probe video: {probe_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        label = progress_label or probe_path.name

        states: Dict[int, ProbeTrackState] = {}
        frame_index = 0
        frame_stride = max(1, int(settings.frame_stride))
        log_interval = max(1, total_frames // 10) if total_frames > 0 else 100

        try:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if settings.max_frames is not None and frame_index >= int(settings.max_frames):
                    break
                frame = resize_frame(frame, settings.resize)
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                if frame_index == 0 or width <= 0 or height <= 0:
                    height, width = frame.shape[:2]

                detections: List[Tuple[int, Any]] = []
                if frame_index % frame_stride == 0:
                    detections = self.tracker.detect_frame(frame, frame_index)
                    collector(frame_index, frame, detections)
                    for track_id, observation in detections:
                        state = states.get(track_id)
                        if state is None:
                            state = ProbeTrackState(
                                track_id=track_id,
                                track=Track(track_id=track_id, source=str(probe_path)),
                            )
                            states[track_id] = state
                        state.track.add_observation(observation)
                        self._update_state(state, frame_index)

                frame_index += 1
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
            raise RuntimeError(f"Probe video has no readable frames: {probe_path}")
        logger.info(
            "[%s] processed %d frames; finalizing %d track(s)",
            label, frame_index, len(states),
        )

        summaries: List[ProbeTrackSummary] = []
        for track_id in sorted(states.keys()):
            summaries.append(self._finalize_state(states[track_id]))

        track_status: Dict[int, Dict[str, Any]] = {}
        for summary in summaries:
            track_status[int(summary.track_id)] = {
                "enrolled": False,
                "identity_id": None,
                "identity_name": summary.best_match,
                "status": summary.status,
                "reason": summary.reason,
                "matched": bool(summary.matched),
            }
        top_k_persons, _ = collector.finalize(track_status)

        stop_requested = self._render_final_probe_video(
            probe_path,
            states,
            summaries,
            output_path,
            fps,
            width,
            height,
            frames_limit=frame_index,
        )
        if stop_requested:
            logger.info(
                "Probe rendering stopped early by user; summary includes all processed frames."
            )

        duration = time.time() - start_time
        logger.info(
            "Probe finished in %.1fs | output video: %s",
            duration, output_path,
        )
        return ProbeOutcome(
            video_path=output_path,
            json_path=None,
            probe_path=probe_path,
            fps=fps,
            width=width,
            height=height,
            frames_processed=frame_index,
            tracks=summaries,
            duration_seconds=duration,
            top_k_gallery_dir=str(top_k_root),
            top_k_persons=top_k_persons,
        )


def resolve_output_json_path(
    json_arg: Optional[str | Path], output_video: Path
) -> Path:
    if json_arg is None:
        path = output_video.with_name(output_video.stem + "_summary.json")
    else:
        raw = str(json_arg)
        path = Path(json_arg).expanduser()
        if raw.endswith(("/", os.sep)) or path.is_dir():
            path = path / f"{output_video.stem}_summary.json"
        if not path.suffix:
            path = path.with_suffix(".json")
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_summary_json(
    path: Path,
    gallery_result: GalleryBuildResult,
    matcher: GaitMatcher,
    outcome: ProbeOutcome,
    settings: DemoSettings,
    config_path: Path,
    checkpoint_path: Path,
    tracker_info: Optional[Dict[str, Any]] = None,
) -> Path:
    payload: Dict[str, Any] = {
        "demo": "SkeletonGait++ video-based gait recognition",
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "metric": matcher.metric,
        "top_k_requested": int(settings.top_k),
        "top_k_effective": int(matcher.effective_top_k),
        "person_top_k": int(settings.person_top_k),
        "match_threshold": settings.match_threshold,
        "gallery": {
            "sources": gallery_result.sources,
            "num_identities": len(gallery_result.identities),
            "identities": [identity.to_dict() for identity in gallery_result.identities],
            "rejected_tracks": gallery_result.rejected,
            "videos": gallery_result.videos,
            "top_k_persons": gallery_result.top_k_persons,
            "annotated_videos": [
                video["annotated_video"]
                for video in gallery_result.videos
                if video.get("annotated_video")
            ],
        },
        "probe": {
            "path": str(outcome.probe_path),
            "fps": outcome.fps,
            "width": outcome.width,
            "height": outcome.height,
            "frames_processed": outcome.frames_processed,
            "duration_seconds": round(outcome.duration_seconds, 3),
            "tracks": [track.to_dict() for track in outcome.tracks],
            "top_k_persons": outcome.top_k_persons,
        },
        "outputs": {
            "annotated_video": str(outcome.video_path),
            "annotated_probe_video": str(outcome.video_path),
            "annotated_gallery_videos": [
                video["annotated_video"]
                for video in gallery_result.videos
                if video.get("annotated_video")
            ],
            "per_person_top_k_gallery_dir": outcome.top_k_gallery_dir,
            "per_person_top_k_manifest": (
                str(Path(outcome.top_k_gallery_dir) / "manifest.json")
                if outcome.top_k_gallery_dir
                else None
            ),
            "summary_json": str(path),
        },
        "settings": settings.to_dict(),
    }
    if tracker_info:
        payload["models"] = tracker_info
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved summary JSON: %s", path)
    return path
