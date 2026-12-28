"""Gallery-centric ranking: for each gallery ID, rank all probe tracks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

_COLORS = [
    (0, 220, 0), (0, 165, 255), (255, 120, 0), (220, 0, 220),
    (0, 230, 230), (60, 60, 255), (255, 200, 0), (180, 105, 255),
]


def rank_probe_tracks(
    distances_by_track: Dict[int, np.ndarray],
    identities: Sequence[Any],
    probe_name: str = "probe1",
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for column, identity in enumerate(identities):
        scored = sorted(
            (float(distances[column]), track_id)
            for track_id, distances in distances_by_track.items()
            if np.isfinite(distances[column])
        )
        for rank, (distance, track_id) in enumerate(scored, start=1):
            rows.append(
                {
                    "rank": rank,
                    "probe_id": f"{probe_name}-{track_id:03d}",
                    "gallery_id": f"gallery-{identity.identity_id:03d}",
                    "distance": distance,
                    "track_id": track_id,
                    "identity_id": identity.identity_id,
                }
            )
    return rows


def write_ranking_csv(path: str | Path, rows: List[Dict[str, Any]]) -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["rank", "probe_id", "gallery_id", "distance"])
        for row in rows:
            writer.writerow(
                [row["rank"], row["probe_id"], row["gallery_id"], f"{row['distance']:.6f}"]
            )
    return path


def select_top_k(
    rows: List[Dict[str, Any]], top_k: int, threshold: Optional[float] = None
) -> Dict[int, List[Dict[str, Any]]]:
    """``{probe_track_id: [rows]}`` for tracks in some gallery ID's Top-K."""
    selected: Dict[int, List[Dict[str, Any]]] = {}
    for row in rows:
        if row["rank"] > top_k:
            continue
        if threshold is not None and row["distance"] > threshold:
            continue
        selected.setdefault(row["track_id"], []).append(row)
    for matches in selected.values():
        matches.sort(key=lambda item: (item["rank"], item["distance"]))
    return selected


def boxes_by_frame(
    tracks: Dict[int, Any], track_ids, max_gap: int = 30
) -> Dict[int, list]:
    """Per-frame ``(track_id, bbox, keypoints)``, interpolating short misses."""
    frames: Dict[int, list] = {}
    for track_id in sorted(track_ids):
        observations = tracks[track_id].observations
        previous = None
        for frame in sorted(observations):
            obs = observations[frame]
            if previous is not None and 1 < frame - previous <= max_gap:
                start = observations[previous].bbox
                for between in range(previous + 1, frame):
                    w = (between - previous) / float(frame - previous)
                    frames.setdefault(between, []).append(
                        (track_id, start * (1 - w) + obs.bbox * w, None)
                    )
            frames.setdefault(frame, []).append((track_id, obs.bbox, obs.keypoints))
            previous = frame
    return frames


def _label(image, text, x, y, color, scale, thickness):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(text, font, scale, thickness)
    x = int(max(0, min(x, image.shape[1] - w - 6)))
    y = int(max(h + base + 6, y))
    cv2.rectangle(image, (x, y - h - base - 6), (x + w + 6, y), color, -1)
    cv2.putText(image, text, (x + 3, y - base - 3), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _match_text(match: Dict[str, Any]) -> str:
    score = (
        f" score={float(match['score']):.3f}"
        if "score" in match
        else ""
    )
    return (
        f"G{int(match['identity_id']):03d} #{int(match['rank'])}"
        f"{score} d={float(match['distance']):.2f}"
    )


def _legend_title(identity_id: int, top_k: Optional[int]) -> str:
    if top_k is None:
        return f"Gallery-{identity_id:03d}:"
    return f"Gallery-{identity_id:03d} Top-{top_k}:"


def _legend_entry(match: Dict[str, Any]) -> str:
    score = (
        f" score={float(match['score']):.3f}"
        if "score" in match
        else ""
    )
    return (
        f"#{int(match['rank'])} P{int(match['track_id']):03d}"
        f"{score} ({float(match['distance']):.2f})"
    )


def draw_matches(
    frame: np.ndarray,
    boxes: list,
    selected: Dict[int, List[Dict[str, Any]]],
    top_k: int,
    scale_multiplier: float = 1.0,
    show_keypoints: bool = False,
) -> np.ndarray:
    """Draw only the Top-K probe tracks, plus a small ranking legend."""
    image = frame.copy()
    scale = max(0.4, image.shape[0] / 1400.0) * scale_multiplier
    thickness = max(1, int(round(scale * 1.8)))
    for track_id, bbox, keypoints in boxes:
        matches = selected.get(track_id)
        if not matches:
            continue
        color = _COLORS[(matches[0]["identity_id"] - 1) % len(_COLORS)]
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness + 1)
        text = " | ".join(_match_text(m) for m in matches)
        _label(image, f"P{track_id:03d}  {text}", x1, y1, color, scale, thickness)
        if show_keypoints and keypoints is not None:
            for x, y, conf in keypoints:
                if conf > 0:
                    cv2.circle(image, (int(x), int(y)), thickness + 1, color, -1)

    legend: Dict[int, List[str]] = {}
    for matches in selected.values():
        for m in matches:
            legend.setdefault(m["identity_id"], []).append(
                (m["rank"], _legend_entry(m))
            )
    line_height = int(34 * scale) + 8
    for row, identity_id in enumerate(sorted(legend), start=1):
        entries = "  ".join(text for _, text in sorted(legend[identity_id]))
        _label(
            image, f"{_legend_title(identity_id, top_k)} {entries}", 10,
            row * line_height, _COLORS[(identity_id - 1) % len(_COLORS)], scale, thickness,
        )
    return image


_UNMATCHED_COLOR = (160, 160, 160)


def draw_all_persons(
    frame: np.ndarray,
    boxes: list,
    selected: Dict[int, List[Dict[str, Any]]],
    top_k: Optional[int],
    scale_multiplier: float = 1.0,
    show_keypoints: bool = False,
) -> np.ndarray:
    """Draw every tracked person, labelling matched tracks with their gallery hits."""
    image = frame.copy()
    scale = max(0.4, image.shape[0] / 1400.0) * scale_multiplier
    thickness = max(1, int(round(scale * 1.8)))
    for track_id, bbox, keypoints in boxes:
        matches = selected.get(track_id) or []
        if matches:
            color = _COLORS[(matches[0]["identity_id"] - 1) % len(_COLORS)]
            text = " | ".join(_match_text(m) for m in matches)
            label = f"P{track_id:03d}  {text}"
        else:
            color = _UNMATCHED_COLOR
            label = f"P{track_id:03d}  (unmatched)"
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness + 1)
        _label(image, label, x1, y1, color, scale, thickness)
        if show_keypoints and keypoints is not None:
            for x, y, conf in keypoints:
                if conf > 0:
                    cv2.circle(image, (int(x), int(y)), thickness + 1, color, -1)

    legend: Dict[int, List[str]] = {}
    for matches in selected.values():
        for m in matches:
            legend.setdefault(m["identity_id"], []).append(
                (m["rank"], _legend_entry(m))
            )
    line_height = int(34 * scale) + 8
    for row, identity_id in enumerate(sorted(legend), start=1):
        entries = "  ".join(text for _, text in sorted(legend[identity_id]))
        _label(
            image, f"{_legend_title(identity_id, top_k)} {entries}", 10,
            row * line_height, _COLORS[(identity_id - 1) % len(_COLORS)], scale, thickness,
        )
    return image
