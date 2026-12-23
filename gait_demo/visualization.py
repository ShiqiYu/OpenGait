"""OpenCV annotations for the probe video."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .matching import MatchResult

COCO17_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (5, 7), (7, 9),
    (0, 6), (6, 8), (8, 10), (5, 11), (11, 13), (13, 15),
    (6, 12), (12, 14), (14, 16), (11, 12),
)

STATUS_LABELS = {
    "reliable": "Reliable",
    "unknown": "Unknown",
    "collecting": "Collecting",
    "insufficient": "Insufficient",
    "error": "Error",
}

STATUS_COLORS = {
    "reliable": (80, 230, 80),
    "unknown": (0, 170, 255),
    "collecting": (0, 220, 255),
    "insufficient": (80, 80, 240),
    "error": (60, 60, 240),
}

PALETTE = (
    (0, 220, 120),
    (255, 140, 0),
    (0, 200, 255),
    (255, 90, 200),
    (255, 220, 0),
    (60, 220, 255),
    (180, 105, 255),
    (0, 120, 255),
    (120, 255, 120),
    (255, 160, 100),
)


@dataclass
class TrackRenderInfo:
    track_id: int
    bbox: np.ndarray
    keypoints: Optional[np.ndarray]
    status: str
    match_result: Optional[MatchResult]
    collected_frames: int = 0
    min_track_frames: int = 16
    message: Optional[str] = None


@dataclass
class GalleryTrackView:
    track_id: int
    bbox: np.ndarray
    keypoints: Optional[np.ndarray]
    identity_id: Optional[int]
    identity_name: Optional[str]
    status: str = "identity"
    message: Optional[str] = None


class AnnotationRenderer:
    """Draw boxes, persistent IDs, skeletons, Top-K matches and status."""

    def __init__(
        self,
        show_keypoints: bool = False,
        keypoint_conf: float = 0.15,
        max_panel_tracks: int = 6,
    ) -> None:
        self.show_keypoints = bool(show_keypoints)
        self.keypoint_conf = float(keypoint_conf)
        self.max_panel_tracks = int(max_panel_tracks)
        self._identity_colors: Dict[int, Tuple[int, int, int]] = {}

    def _identity_color(self, identity_id: int) -> Tuple[int, int, int]:
        color = self._identity_colors.get(identity_id)
        if color is None:
            color = PALETTE[len(self._identity_colors) % len(PALETTE)]
            self._identity_colors[identity_id] = color
        return color

    def _color_for_view(self, view: TrackRenderInfo) -> Tuple[int, int, int]:
        result = view.match_result
        if result is not None and result.top_k:
            if result.status == "reliable":
                return self._identity_color(result.top_k[0].identity_id)
            return STATUS_COLORS.get(result.status, (0, 200, 255))
        if view.status in ("collecting", "unknown"):
            return STATUS_COLORS.get(view.status, (0, 220, 255))
        if view.status in ("insufficient", "error"):
            return STATUS_COLORS.get(view.status, (60, 60, 240))
        return PALETTE[view.track_id % len(PALETTE)]

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max(0, max_chars - 1)] + "…"

    def _draw_label(
        self,
        canvas: np.ndarray,
        lines: List[str],
        origin_x: int,
        origin_y: int,
        color: Tuple[int, int, int],
        scale: float,
    ) -> None:
        if not lines:
            return
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48 * scale
        thickness = max(1, int(round(1.4 * scale)))
        line_height = max(14, int(round(19 * scale)))
        pad = max(4, int(round(5 * scale)))
        sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
        box_w = max(size[0] for size in sizes) + 2 * pad
        box_h = line_height * len(lines) + pad
        height, width = canvas.shape[:2]
        x1 = max(0, min(int(origin_x), width - 1))
        y2 = max(box_h + 2, min(int(origin_y), height - 2))
        y1 = y2 - box_h
        x2 = min(width - 1, x1 + box_w)
        if x2 - x1 < box_w:
            x1 = max(0, x2 - box_w)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(1, int(round(scale))))
        for index, line in enumerate(lines):
            text_y = y1 + pad + (index + 1) * line_height - int(round(4 * scale))
            cv2.putText(
                canvas,
                line,
                (x1 + pad, text_y),
                font,
                font_scale,
                (240, 240, 240),
                thickness,
                cv2.LINE_AA,
            )

    def _draw_skeleton(
        self,
        canvas: np.ndarray,
        keypoints: np.ndarray,
        color: Tuple[int, int, int],
        scale: float,
    ) -> None:
        if keypoints is None or keypoints.shape[0] != 17:
            return
        height, width = canvas.shape[:2]
        points: Dict[int, Tuple[int, int]] = {}
        for index in range(17):
            x, y, conf = keypoints[index]
            if (
                np.isfinite([x, y, conf]).all()
                and conf >= self.keypoint_conf
                and 0 <= x < width
                and 0 <= y < height
            ):
                points[index] = (int(round(float(x))), int(round(float(y))))
        line_thickness = max(1, int(round(2 * scale)))
        for start, end in COCO17_EDGES:
            if start in points and end in points:
                cv2.line(
                    canvas,
                    points[start],
                    points[end],
                    color,
                    line_thickness,
                    cv2.LINE_AA,
                )
        radius = max(2, int(round(2.5 * scale)))
        for point in points.values():
            cv2.circle(canvas, point, radius, color, -1, cv2.LINE_AA)

    def _bounding_label_lines(self, view: TrackRenderInfo) -> List[str]:
        result = view.match_result
        if result is not None and result.top_k:
            best = result.top_k[0]
            label = STATUS_LABELS.get(result.status, result.status.title())
            if result.status == "reliable":
                first = (
                    f"Gallery ID {best.identity_id}: {best.identity_name}  [{label}]"
                )
            else:
                first = (
                    f"Unknown (closest Gallery ID {best.identity_id}: "
                    f"{best.identity_name})  [{label}]"
                )
            second = (
                f"probe track {view.track_id}  "
                f"distance={best.distance:.3f}  score={best.score:.3f}"
            )
            return [self._truncate(first, 64), second]
        message = view.message or (
            f"Collecting {view.collected_frames}/{view.min_track_frames} frames"
        )
        label = STATUS_LABELS.get(view.status, view.status.title())
        return [
            self._truncate(f"Probe track {view.track_id}: {label}", 48),
            self._truncate(message, 64),
        ]

    def _color_for_gallery_view(self, view: GalleryTrackView) -> Tuple[int, int, int]:
        if view.identity_id is not None:
            return self._identity_color(int(view.identity_id))
        if view.status in ("insufficient", "error"):
            return STATUS_COLORS.get(view.status, (60, 60, 240))
        return (150, 150, 150)

    @staticmethod
    def _gallery_label_lines(view: GalleryTrackView) -> List[str]:
        if view.identity_id is not None:
            first = f"Gallery ID {view.identity_id}: {view.identity_name}"
            second = f"gallery track {view.track_id}"
            return [AnnotationRenderer._truncate(first, 64), second]
        label = STATUS_LABELS.get(view.status, "Not enrolled")
        if view.message:
            return [
                AnnotationRenderer._truncate(
                    f"Track {view.track_id}: {label}", 48
                ),
                AnnotationRenderer._truncate(view.message, 64),
            ]
        return [AnnotationRenderer._truncate(f"Track {view.track_id}: {label}", 48)]

    @staticmethod
    def _draw_panel(
        canvas: np.ndarray,
        panel_lines: List[Tuple[str, Tuple[int, int, int]]],
        scale: float,
    ) -> None:
        height, width = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5 * scale
        text_thickness = max(1, int(round(1.3 * scale)))
        pad = max(6, int(round(8 * scale)))
        line_height = max(14, int(round(19 * scale)))
        max_lines = max(3, int((height - 2 * pad) / line_height))
        if len(panel_lines) > max_lines:
            panel_lines = panel_lines[: max_lines - 1]
            panel_lines.append(("...", (215, 215, 215)))

        sizes = [
            cv2.getTextSize(text, font, font_scale, text_thickness)[0]
            for text, _ in panel_lines
        ]
        panel_w = max((size[0] for size in sizes), default=10) + 2 * pad
        panel_h = len(panel_lines) * line_height + 2 * pad
        panel_w = min(panel_w, width - 2 * pad)
        x1 = pad
        y1 = pad
        x2 = min(width - 1, x1 + panel_w)
        y2 = min(height - 1, y1 + panel_h)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.68, canvas, 0.32, 0, canvas)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (90, 90, 90), 1)
        for index, (text, color) in enumerate(panel_lines):
            text_y = y1 + pad + (index + 1) * line_height - int(round(4 * scale))
            cv2.putText(
                canvas,
                text,
                (x1 + pad, text_y),
                font,
                font_scale,
                color,
                text_thickness,
                cv2.LINE_AA,
            )

    def render(
        self,
        frame: np.ndarray,
        views: List[TrackRenderInfo],
        frame_index: int,
        total_frames: int,
        fps: float,
        metric: str,
        gallery_size: int,
    ) -> np.ndarray:
        canvas = frame
        height, width = canvas.shape[:2]
        scale = float(max(0.55, min(1.35, width / 1280.0)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        box_thickness = max(2, int(round(2.5 * scale)))
        font_scale = 0.5 * scale
        text_thickness = max(1, int(round(1.3 * scale)))

        ordered_views = sorted(views, key=lambda item: item.track_id)
        for view in ordered_views:
            color = self._color_for_view(view)
            x1, y1, x2, y2 = [
                int(round(float(v))) for v in view.bbox[:4]
            ]
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)
            if self.show_keypoints and view.keypoints is not None:
                self._draw_skeleton(canvas, view.keypoints, color, scale)

            lines = self._bounding_label_lines(view)
            label_y = y1
            if y1 < int(round(55 * scale)):
                label_y = min(height - 2, y2 + int(round(52 * scale)))
            self._draw_label(canvas, lines, x1, label_y, color, scale)

        # Side panel with detailed Top-K candidates for each active track.
        panel_views = ordered_views[: self.max_panel_tracks]
        hidden = len(ordered_views) - len(panel_views)
        panel_lines: List[Tuple[str, Tuple[int, int, int]]] = []
        time_text = (
            f"frame {frame_index + 1}/{total_frames}" if total_frames > 0
            else f"frame {frame_index + 1}"
        )
        panel_lines.append(
            (f"SkeletonGait++ Probe | {metric} | {gallery_size} gallery IDs | {time_text}", (245, 245, 245))
        )
        if not ordered_views:
            panel_lines.append(("No tracked people in this frame", (200, 200, 200)))
        for view in panel_views:
            color = self._color_for_view(view)
            result = view.match_result
            label = STATUS_LABELS.get(view.status, view.status.title())
            if result is not None and result.top_k:
                frame_note = (
                    f"frames={result.frames_used}" if result.frames_used else ""
                )
                title = (
                    f"Probe track {view.track_id} [{label}] {frame_note}"
                ).rstrip()
                panel_lines.append((self._truncate(title, 64), color))
                for candidate in result.top_k:
                    panel_lines.append(
                        (
                            self._truncate(
                                f"  {candidate.rank}. ID {candidate.identity_id} "
                                f"{candidate.identity_name} "
                                f"d={candidate.distance:.3f} s={candidate.score:.3f}",
                                64,
                            ),
                            (235, 235, 235),
                        )
                    )
            else:
                message = view.message or (
                    f"Collecting {view.collected_frames}/{view.min_track_frames} frames"
                )
                panel_lines.append(
                    (self._truncate(f"Probe track {view.track_id} [{label}]", 64), color)
                )
                panel_lines.append(("  " + self._truncate(message, 56), (215, 215, 215)))
        if hidden > 0:
            panel_lines.append((f"... and {hidden} more active track(s)", (215, 215, 215)))

        self._draw_panel(canvas, panel_lines, scale)
        return canvas

    def render_gallery(
        self,
        frame: np.ndarray,
        views: List[GalleryTrackView],
        frame_index: int,
        total_frames: int,
        num_identities: int,
        fps: float,
    ) -> np.ndarray:
        """Annotate a gallery frame with stable gallery identity IDs/names."""
        canvas = frame
        height, width = canvas.shape[:2]
        scale = float(max(0.55, min(1.35, width / 1280.0)))
        box_thickness = max(2, int(round(2.5 * scale)))

        ordered_views = sorted(views, key=lambda item: item.track_id)
        for view in ordered_views:
            color = self._color_for_gallery_view(view)
            x1, y1, x2, y2 = [
                int(round(float(v))) for v in view.bbox[:4]
            ]
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)
            if self.show_keypoints and view.keypoints is not None:
                self._draw_skeleton(canvas, view.keypoints, color, scale)
            lines = self._gallery_label_lines(view)
            label_y = y1
            if y1 < int(round(55 * scale)):
                label_y = min(height - 2, y2 + int(round(52 * scale)))
            self._draw_label(canvas, lines, x1, label_y, color, scale)

        panel_views = ordered_views[: self.max_panel_tracks]
        hidden = len(ordered_views) - len(panel_views)
        panel_lines: List[Tuple[str, Tuple[int, int, int]]] = []
        time_text = (
            f"frame {frame_index + 1}/{total_frames}" if total_frames > 0
            else f"frame {frame_index + 1}"
        )
        panel_lines.append(
            (
                f"SkeletonGait++ Gallery | {num_identities} identities | {time_text}",
                (245, 245, 245),
            )
        )
        if not ordered_views:
            panel_lines.append(("No tracked people in this frame", (200, 200, 200)))
        for view in panel_views:
            color = self._color_for_gallery_view(view)
            if view.identity_id is not None:
                panel_lines.append(
                    (
                        self._truncate(
                            f"Gallery ID {view.identity_id}: {view.identity_name} "
                            f"(track {view.track_id})",
                            64,
                        ),
                        color,
                    )
                )
            else:
                label = STATUS_LABELS.get(view.status, "Not enrolled")
                message = f" - {view.message}" if view.message else ""
                panel_lines.append(
                    (
                        self._truncate(
                            f"Track {view.track_id} [{label}]{message}", 64
                        ),
                        color,
                    )
                )
        if hidden > 0:
            panel_lines.append((f"... and {hidden} more active track(s)", (215, 215, 215)))
        self._draw_panel(canvas, panel_lines, scale)
        return canvas
