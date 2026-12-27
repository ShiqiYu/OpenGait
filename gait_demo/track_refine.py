"""Offline clean-up of raw tracker output.

1. Drop tracks that almost never have a body pose (hydrants, poles, signs).
2. Stitch fragments of one person that ByteTrack gave different IDs.
3. Drop tracks that are too short, have too few pose frames, or never move.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RefineSettings:
    min_keypoints: int = 6
    min_pose_ratio: float = 0.3      # fraction of frames that must show a body pose
    min_observations: int = 8
    stitch: bool = True
    stitch_max_gap_seconds: float = 3.0
    stitch_min_similarity: float = 0.7
    remove_static: bool = True
    static_motion_ratio: float = 0.3  # total movement, in body heights
    static_min_seconds: float = 2.0


def pose_ratio(track: Any, min_keypoints: int) -> float:
    if not track.observations:
        return 0.0
    good = 0
    for obs in track.observations.values():
        kp = np.asarray(obs.keypoints)
        if kp.shape == (17, 3) and int(np.sum(kp[:, 2] > 0.0)) >= min_keypoints:
            good += 1
    return good / float(len(track.observations))


def _geometry(track: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames = np.asarray(sorted(track.observations), dtype=np.float64)
    boxes = np.asarray(
        [track.observations[int(f)].bbox for f in frames], dtype=np.float64
    )
    centers = np.stack(
        [(boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0], axis=1
    )
    heights = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    return frames, centers, heights


def is_static(track: Any, fps: float, settings: RefineSettings) -> bool:
    frames, centers, heights = _geometry(track)
    if (frames[-1] - frames[0]) / fps < settings.static_min_seconds:
        return False
    spread = np.percentile(centers, 95, axis=0) - np.percentile(centers, 5, axis=0)
    motion = float(np.hypot(*spread)) / float(np.median(heights))
    # A person walking straight towards the camera barely moves but grows.
    growth = float(np.percentile(heights, 95) / np.percentile(heights, 5))
    return motion < settings.static_motion_ratio and growth < 1.15


def _mean_appearance(track: Any, frames: List[int]) -> Optional[np.ndarray]:
    descriptors = [
        track.observations[f].appearance
        for f in frames
        if getattr(track.observations[f], "appearance", None) is not None
    ]
    if not descriptors:
        return None
    mean = np.mean(np.stack(descriptors), axis=0)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 0 else None


def _link_cost(
    first: Any, second: Any, fps: float, settings: RefineSettings
) -> Optional[float]:
    """Cost of ``second`` continuing ``first``; ``None`` if implausible."""
    gap = second.first_frame - first.last_frame
    if gap <= 0 or gap > settings.stitch_max_gap_seconds * fps:
        return None
    frames_a, centers_a, heights_a = _geometry(first)
    _, centers_b, heights_b = _geometry(second)
    height_a = float(np.median(heights_a[-10:]))
    height_b = float(np.median(heights_b[:10]))
    if not 0.65 <= height_b / height_a <= 1.55:
        return None

    velocity = np.zeros(2)
    tail = min(15, len(frames_a))
    if tail >= 5:
        velocity = (centers_a[-1] - centers_a[-tail]) / max(
            1.0, frames_a[-1] - frames_a[-tail]
        )
    predicted = centers_a[-1] + velocity * min(float(gap), fps)
    distance = float(np.linalg.norm(predicted - centers_b[0])) / (
        (height_a + height_b) / 2.0
    )
    gap_seconds = gap / fps
    if distance > min(3.0, 0.6 + gap_seconds):
        return None

    look_a = _mean_appearance(first, first.frame_indices[-10:])
    look_b = _mean_appearance(second, second.frame_indices[:10])
    if look_a is None or look_b is None:
        return None
    similarity = float(np.dot(look_a, look_b))
    if similarity < settings.stitch_min_similarity:
        return None
    return (1.0 - similarity) + 0.3 * distance + 0.05 * gap_seconds


def _stitch(
    tracks: Dict[int, Any], fps: float, settings: RefineSettings
) -> Dict[int, List[int]]:
    """Return ``{root_id: [ids in time order]}``."""
    links = []
    for a, first in tracks.items():
        for b, second in tracks.items():
            if a == b:
                continue
            cost = _link_cost(first, second, fps, settings)
            if cost is not None:
                links.append((cost, a, b))
    successor: Dict[int, int] = {}
    has_predecessor = set()
    for _, a, b in sorted(links):
        if a not in successor and b not in has_predecessor:
            successor[a] = b
            has_predecessor.add(b)
    chains: Dict[int, List[int]] = {}
    for root in sorted(tracks):
        if root in has_predecessor:
            continue
        chain = [root]
        while chain[-1] in successor:
            chain.append(successor[chain[-1]])
        chains[root] = chain
    return chains


def refine_tracks(
    tracks: Dict[int, Any],
    fps: float,
    settings: RefineSettings,
    label: str = "",
) -> Tuple[Dict[int, Any], Dict[int, int]]:
    """Return ``(clean_tracks, {raw_id: clean_id})``; rejected IDs are absent."""
    fps = float(fps) if fps and fps > 0 else 30.0

    # Fragment-level gate first, so non-person blobs cannot be stitched to people.
    humans = {
        tid: track
        for tid, track in tracks.items()
        if track.observations
        and pose_ratio(track, settings.min_keypoints) >= settings.min_pose_ratio / 2.0
    }
    no_pose = len(tracks) - len(humans)

    if settings.stitch:
        chains = _stitch(humans, fps, settings)
    else:
        chains = {tid: [tid] for tid in sorted(humans)}

    clean: Dict[int, Any] = {}
    id_map: Dict[int, int] = {}
    short = static = weak = merged = 0
    for root, chain in chains.items():
        observations: Dict[int, Any] = {}
        for tid in chain:
            observations.update(humans[tid].observations)
        track = type(humans[root])(
            track_id=root, source=humans[root].source, observations=observations
        )
        if len(observations) < settings.min_observations:
            short += 1
        elif pose_ratio(track, settings.min_keypoints) < settings.min_pose_ratio:
            weak += 1
        elif settings.remove_static and is_static(track, fps, settings):
            static += 1
        else:
            clean[root] = track
            merged += len(chain) - 1
            for tid in chain:
                id_map[tid] = root

    logger.info(
        "[%s] tracks: %d raw -> %d people (merged=%d, no_pose=%d, static=%d, short=%d)",
        label, len(tracks), len(clean), merged, no_pose + weak, static, short,
    )
    return clean, id_map