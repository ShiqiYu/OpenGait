"""OpenCV annotations for the probe and gallery videos.

All sizes are derived from the output frame resolution through
:class:`AnnotationStyle` so annotations stay readable from 480p up to 4K.
"""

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
    "reliable": "Matched",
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
class AnnotationStyle:
    """Tunable visualization parameters.

    Sizes are expressed in units relative to an adaptive scale computed from
    ``min(frame_width, frame_height) / reference_min_dim``. Change these
    values (or pass ``annotation_scale`` via the CLI) to tune all annotation
    elements consistently.
    """

    reference_min_dim: float = 720.0
    min_scale: float = 0.72
    max_scale: float = 2.40
    scale_multiplier: float = 1.0
    # Font sizes (multiplied by the adaptive scale).
    box_label_font_scale: float = 0.82
    panel_title_font_scale: float = 0.88
    panel_section_font_scale: float = 0.74
    panel_font_scale: float = 0.66
    # Line thicknesses and geometry (multiplied by adaptive scale).
    box_thickness: float = 4.5
    box_outline_extra: float = 2.5
    text_thickness: float = 1.9
    title_text_thickness: float = 2.3
    label_padding_x: float = 9.0
    label_padding_y: float = 7.0
    label_line_spacing: float = 1.22
    panel_padding: float = 13.0
    panel_alpha: float = 0.84
    label_alpha: float = 0.84
    margin: float = 10.0
    skeleton_thickness: float = 2.6
    keypoint_radius: float = 3.0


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
    is_target: bool = False


# A panel/label row is (text, bgr_color, kind); kind is one of title/section/
# normal/muted/separator.
Row = Tuple[str, Tuple[int, int, int], str]


class AnnotationRenderer:
    """Draw boxes, persistent IDs, skeletons, Top-K matches and status."""

    FONT = cv2.FONT_HERSHEY_DUPLEX

    def __init__(
        self,
        show_keypoints: bool = False,
        keypoint_conf: float = 0.15,
        max_panel_tracks: int = 6,
        style: Optional[AnnotationStyle] = None,
    ) -> None:
        self.show_keypoints = bool(show_keypoints)
        self.keypoint_conf = float(keypoint_conf)
        self.max_panel_tracks = int(max_panel_tracks)
        self.style = style or AnnotationStyle()
        self._identity_colors: Dict[int, Tuple[int, int, int]] = {}
        self._track_colors: Dict[int, Tuple[int, int, int]] = {}
        self._skeleton_color: Optional[Tuple[int, int, int]] = None
        self._skeleton_scale: float = 1.0

    def _adaptive_scale(self, frame: np.ndarray) -> float:
        height, width = frame.shape[:2]
        short_side = float(min(height, width))
        base = short_side / max(1.0, self.style.reference_min_dim)
        scale = max(self.style.min_scale, min(self.style.max_scale, base))
        return max(0.4, scale * self.style.scale_multiplier)

    def _identity_color(self, identity_id: int) -> Tuple[int, int, int]:
        color = self._identity_colors.get(identity_id)
        if color is None:
            color = PALETTE[len(self._identity_colors) % len(PALETTE)]
            self._identity_colors[identity_id] = color
        return color

    def _track_color(self, track_id: int) -> Tuple[int, int, int]:
        """Deterministic color per tracker ID so colors stay stable in-video."""
        color = self._track_colors.get(track_id)
        if color is None:
            color = PALETTE[len(self._track_colors) % len(PALETTE)]
            self._track_colors[track_id] = color
        return color

    def _color_for_view(self, view: TrackRenderInfo) -> Tuple[int, int, int]:
        # Probe boxes are colored by tracking ID (stable across frames) so
        # different tracked people are instantly distinguishable.
        return self._track_color(int(view.track_id))

    def _color_for_gallery_view(self, view: GalleryTrackView) -> Tuple[int, int, int]:
        if view.identity_id is not None:
            return self._identity_color(int(view.identity_id))
        if view.status in ("insufficient", "error"):
            return STATUS_COLORS.get(view.status, (60, 60, 240))
        return (150, 150, 150)

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max(0, max_chars - 1)] + "…"

    def _fit_text(
        self,
        text: str,
        max_width: int,
        font_scale: float,
        thickness: int,
    ) -> str:
        if max_width <= 0:
            return ""
        size = cv2.getTextSize(text, self.FONT, font_scale, thickness)[0]
        if size[0] <= max_width:
            return text
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            candidate = text[:mid].rstrip() + "…"
            width = cv2.getTextSize(candidate, self.FONT, font_scale, thickness)[0][0]
            if width <= max_width:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + "…"

    def _text_thickness(
        self, scale: float, factor: Optional[float] = None
    ) -> int:
        value = (factor if factor is not None else self.style.text_thickness) * scale
        return max(2, int(round(value)))

    def _put_text(
        self,
        canvas: np.ndarray,
        text: str,
        origin: Tuple[int, int],
        font_scale: float,
        color: Tuple[int, int, int],
        thickness: int,
    ) -> None:
        shadow = max(1, int(round(font_scale * 1.5)))
        cv2.putText(
            canvas,
            text,
            (origin[0] + shadow, origin[1] + shadow),
            self.FONT,
            font_scale,
            (0, 0, 0),
            thickness + 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            origin,
            self.FONT,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _box_rect(bbox: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return x1, y1, x2, y2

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
        line_thickness = max(2, int(round(self.style.skeleton_thickness * scale)))
        for start, end in COCO17_EDGES:
            if start in points and end in points:
                cv2.line(
                    canvas,
                    points[start],
                    points[end],
                    (0, 0, 0),
                    line_thickness + max(2, int(round(1.5 * scale))),
                    cv2.LINE_AA,
                )
                cv2.line(
                    canvas,
                    points[start],
                    points[end],
                    color,
                    line_thickness,
                    cv2.LINE_AA,
                )
        radius = max(3, int(round(self.style.keypoint_radius * scale)))
        for point in points.values():
            cv2.circle(canvas, point, radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, point, radius, color, -1, cv2.LINE_AA)

    @staticmethod
    def _rect_overlap_area(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
        dx = min(a[2], b[2]) - max(a[0], b[0])
        dy = min(a[3], b[3]) - max(a[1], b[1])
        if dx <= 0 or dy <= 0:
            return 0
        return int(dx * dy)

    def _choose_label_rect(
        self,
        box_rect: Tuple[int, int, int, int],
        label_w: int,
        label_h: int,
        width: int,
        height: int,
        scale: float,
        obstacles: List[Tuple[int, int, int, int]],
    ) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = box_rect
        margin = max(4, int(round(self.style.margin * scale)))
        gap = max(4, int(round(6 * scale)))
        max_x = max(margin, width - margin - label_w)
        max_y = max(margin, height - margin - label_h)
        mid_y = ((y1 + y2) // 2) - label_h // 2
        center_x = x1 + (x2 - x1 - label_w) // 2

        x_candidates = [
            x1, x2 - label_w, center_x, margin, max_x,
            x2 + gap, x1 - gap - label_w,
        ]
        y_candidates = [
            y1 - gap - label_h, y2 + gap, y1, mid_y,
            y1 - gap - 2 * label_h - gap,
            y2 + gap + label_h + gap,
            margin, max_y,
        ]
        for ox1, oy1, ox2, oy2 in obstacles:
            x_candidates.extend([
                ox2 + gap, ox1 - gap - label_w,
                ox1, ox2 - label_w,
            ])
            y_candidates.extend([
                oy2 + gap, oy1 - gap - label_h,
                oy1, oy2 - label_h,
            ])

        # Coarse full-frame grid so a free spot is still found in crowded
        # scenes where all box-adjacent anchors conflict.
        for gy in range(9):
            y_candidates.append(
                margin + (max_y - margin) * gy // 8
            )
        for gx in range(13):
            x_candidates.append(
                margin + (max_x - margin) * gx // 12
            )

        best_rect = None
        best_score = None
        seen = set()
        for cy in y_candidates:
            cy = max(margin, min(int(cy), int(max_y)))
            for cx in x_candidates:
                cx = max(margin, min(int(cx), int(max_x)))
                key = (cx, cy)
                if key in seen:
                    continue
                seen.add(key)
                rect = (cx, cy, cx + label_w, cy + label_h)
                overlap = sum(
                    self._rect_overlap_area(rect, obstacle) for obstacle in obstacles
                )
                # Prefer zero-overlap spots nearest to the box, then above/below.
                near = (
                    abs(cx - x1)
                    + abs(cy - (y1 - gap - label_h))
                    + abs(cy - y1) * 0.25
                )
                score = (overlap, near, abs(cy - (y1 - gap - label_h)))
                if best_score is None or score < best_score:
                    best_score = score
                    best_rect = rect
        assert best_rect is not None
        return best_rect

    def _draw_card(
        self,
        canvas: np.ndarray,
        rows: List[Row],
        rect: Tuple[int, int, int, int],
        accent: Tuple[int, int, int],
        scale: float,
        font_scale: float,
        thickness: int,
        alpha: float,
        line_spacing: float,
        pad_x: int,
        pad_y: int,
        fill: Tuple[int, int, int] = (16, 16, 20),
    ) -> None:
        if not rows:
            return
        x1, y1, x2, y2 = rect
        height, width = canvas.shape[:2]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width - 1))
        y2 = max(y1 + 1, min(y2, height - 1))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), fill, -1)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
        border = max(1, int(round(1.8 * scale)))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), accent, border, cv2.LINE_AA)
        accent_w = max(4, int(round(5.5 * scale)))
        cv2.rectangle(
            canvas,
            (x1 + border, y1 + border),
            (min(x2 - border, x1 + border + accent_w), y2 - border),
            accent,
            -1,
        )
        text_x = x1 + border + accent_w + pad_x
        cursor_y = y1 + pad_y
        for text, color, kind in rows:
            if kind == "separator":
                line_y = cursor_y + max(2, int(round(3 * scale)))
                cv2.line(
                    canvas,
                    (x1 + pad_x, line_y),
                    (x2 - pad_x, line_y),
                    (95, 95, 105),
                    max(1, int(round(1.2 * scale))),
                    cv2.LINE_AA,
                )
                cursor_y += max(4, int(round(6 * scale)))
                continue
            (text_w, text_h), baseline = cv2.getTextSize(
                text, self.FONT, font_scale, thickness
            )
            line_height = max(
                text_h + baseline + max(3, int(round(4 * scale))),
                int(round((text_h + baseline) * line_spacing)),
            )
            self._put_text(
                canvas,
                text,
                (text_x, cursor_y + text_h),
                font_scale,
                color,
                thickness,
            )
            cursor_y += line_height
        _ = pad_y

    # ------------------------------------------------------------------ labels
    def _bounding_rows(self, view: TrackRenderInfo) -> List[Row]:
        result = view.match_result
        if result is not None and result.top_k:
            best = result.top_k[0]
            matched = result.status == "reliable"
            status = "MATCHED" if matched else STATUS_LABELS.get(
                result.status, result.status.title()
            ).upper()
            rows: List[Row] = [
                (
                    f"TRACK ID: {view.track_id}  |  {status}",
                    (255, 255, 255),
                    "title",
                )
            ]
            if matched:
                rows.append(
                    (
                        f"Gallery ID {best.identity_id}: {best.identity_name}",
                        (245, 245, 245),
                        "normal",
                    )
                )
            else:
                rows.append(
                    (
                        f"Closest: Gallery ID {best.identity_id}: {best.identity_name}",
                        (245, 245, 245),
                        "normal",
                    )
                )
            rows.append(
                (
                    f"score {best.score:.3f}  |  dist {best.distance:.3f}",
                    (225, 225, 225),
                    "normal",
                )
            )
            return rows
        message = view.message or (
            f"Collecting {view.collected_frames}/{view.min_track_frames} frames"
        )
        label = STATUS_LABELS.get(view.status, view.status.title()).upper()
        rows = [
            (f"TRACK ID: {view.track_id}  |  {label}", (255, 255, 255), "title"),
            (self._truncate(message, 48), (230, 230, 230), "normal"),
        ]
        return rows

    def _gallery_rows(self, view: GalleryTrackView) -> List[Row]:
        if view.identity_id is not None:
            rows: List[Row] = [
                (
                    (
                        f"GALLERY ID: {view.identity_id}  [TARGET]"
                        if view.is_target
                        else f"GALLERY ID: {view.identity_id}"
                    ),
                    (255, 255, 255),
                    "title",
                ),
                (view.identity_name or "", (245, 245, 245), "normal"),
            ]
            if view.is_target:
                rows.append(
                    (
                        "TARGET PERSON (Re-ID)",
                        (0, 220, 255),
                        "normal",
                    )
                )
            rows.append(
                (
                    f"gallery track {view.track_id}",
                    (220, 220, 220),
                    "normal",
                )
            )
            return rows
        label = STATUS_LABELS.get(view.status, "Not enrolled").upper()
        rows: List[Row] = [
            (f"TRACK ID: {view.track_id}  |  {label}", (255, 255, 255), "title")
        ]
        if view.message:
            rows.append((self._truncate(view.message, 48), (230, 230, 230), "normal"))
        return rows

    def _label_metrics(
        self, rows: List[Row], scale: float
    ) -> Tuple[float, int, int, int, int, int, List[int]]:
        font_scale = max(0.35, self.style.box_label_font_scale * scale)
        thickness = self._text_thickness(scale)
        pad_x = max(7, int(round(self.style.label_padding_x * scale)))
        pad_y = max(5, int(round(self.style.label_padding_y * scale)))
        accent_w = max(4, int(round(5.5 * scale)))
        gap = max(3, int(round(4 * scale)))
        line_heights: List[int] = []
        max_text_w = 0
        for text, _, kind in rows:
            if kind == "separator":
                line_heights.append(max(4, int(round(6 * scale))))
                continue
            (text_w, text_h), baseline = cv2.getTextSize(
                text, self.FONT, font_scale, thickness
            )
            max_text_w = max(max_text_w, text_w)
            line_height = max(
                text_h + baseline + gap,
                int(round((text_h + baseline) * self.style.label_line_spacing)),
            )
            line_heights.append(line_height)
        border = max(1, int(round(1.8 * scale)))
        card_w = (
            max_text_w
            + 2 * (pad_x + border + accent_w)
            + max(2, int(round(4 * scale)))
        )
        card_h = sum(line_heights) + 2 * (pad_y + border)
        return (
            font_scale,
            thickness,
            pad_x,
            pad_y,
            card_w,
            card_h,
            line_heights,
        )

    # ------------------------------------------------------------------- panel
    def _panel_entries(
        self,
        views: List[TrackRenderInfo],
        frame_index: int,
        total_frames: int,
        fps: float,
        metric: str,
        gallery_size: int,
    ) -> Tuple[List[Row], int]:
        rows: List[Row] = []
        time_text = (
            f"Frame {frame_index + 1}/{total_frames}"
            if total_frames > 0
            else f"Frame {frame_index + 1}"
        )
        rows.append(("SkeletonGait++ | PROBE", (245, 245, 245), "title"))
        rows.append(
            (
                f"{metric.upper()} | gallery IDs: {gallery_size} | {time_text}",
                (205, 225, 240),
                "normal",
            )
        )
        header_count = len(rows)
        ordered = sorted(views, key=lambda item: item.track_id)
        if not ordered:
            rows.append(("No tracked people in this frame", (205, 205, 205), "muted"))
            return rows, header_count
        panel_views = ordered[: self.max_panel_tracks]
        hidden = len(ordered) - len(panel_views)
        for index, view in enumerate(panel_views):
            color = self._color_for_view(view)
            if index > 0:
                rows.append(("", (90, 90, 100), "separator"))
            result = view.match_result
            label = STATUS_LABELS.get(view.status, view.status.title()).upper()
            if result is not None and result.top_k:
                matched = result.status == "reliable"
                status = "MATCHED" if matched else label
                frame_note = (
                    f" | {result.frames_used}f" if result.frames_used else ""
                )
                rows.append(
                    (
                        f"TRACK ID: {view.track_id} | STATUS: {status}{frame_note}",
                        color,
                        "section",
                    )
                )
                for candidate in result.top_k:
                    rows.append(
                        (
                            f"{candidate.rank}. Gallery ID {candidate.identity_id} "
                            f"{candidate.identity_name} | {candidate.score:.3f} "
                            f"| d={candidate.distance:.3f}",
                            (240, 240, 240),
                            "normal",
                        )
                    )
            else:
                message = view.message or (
                    f"Collecting {view.collected_frames}/{view.min_track_frames} frames"
                )
                rows.append(
                    (
                        f"TRACK ID: {view.track_id} | STATUS: {label}",
                        color,
                        "section",
                    )
                )
                rows.append(
                    (
                        self._truncate(message, 48),
                        (220, 220, 220),
                        "muted",
                    )
                )
        if hidden > 0:
            rows.append(("", (90, 90, 100), "separator"))
            rows.append(
                (f"... and {hidden} more active track(s)", (215, 215, 215), "muted")
            )
        return rows, header_count

    def _gallery_panel_entries(
        self,
        views: List[GalleryTrackView],
        frame_index: int,
        total_frames: int,
        num_identities: int,
        fps: float,
    ) -> Tuple[List[Row], int]:
        rows: List[Row] = []
        time_text = (
            f"Frame {frame_index + 1}/{total_frames}"
            if total_frames > 0
            else f"Frame {frame_index + 1}"
        )
        rows.append(("SkeletonGait++ | GALLERY", (245, 245, 245), "title"))
        rows.append(
            (
                f"identities: {num_identities} | {time_text}",
                (205, 225, 240),
                "normal",
            )
        )
        header_count = len(rows)
        ordered = sorted(views, key=lambda item: item.track_id)
        if not ordered:
            rows.append(("No tracked people in this frame", (205, 205, 205), "muted"))
            return rows, header_count
        panel_views = ordered[: self.max_panel_tracks]
        hidden = len(ordered) - len(panel_views)
        for index, view in enumerate(panel_views):
            color = self._color_for_gallery_view(view)
            if index > 0:
                rows.append(("", (90, 90, 100), "separator"))
            if view.identity_id is not None:
                rows.append(
                    (
                        (
                            f"Gallery ID {view.identity_id}: {view.identity_name} "
                            "[TARGET]"
                            if view.is_target
                            else f"Gallery ID {view.identity_id}: {view.identity_name}"
                        ),
                        color,
                        "section",
                    )
                )
                rows.append(
                    (
                        f"gallery track {view.track_id}",
                        (225, 225, 225),
                        "normal",
                    )
                )
            else:
                label = STATUS_LABELS.get(view.status, "Not enrolled").upper()
                message = f" - {view.message}" if view.message else ""
                rows.append(
                    (
                        self._truncate(
                            f"TRACK ID: {view.track_id} | {label}{message}", 52
                        ),
                        color,
                        "section",
                    )
                )
        if hidden > 0:
            rows.append(("", (90, 90, 100), "separator"))
            rows.append(
                (f"... and {hidden} more active track(s)", (215, 215, 215), "muted")
            )
        return rows, header_count

    def _panel_font(self, scale: float, kind: str) -> Tuple[float, int]:
        if kind == "title":
            font_scale = self.style.panel_title_font_scale * scale
            thickness = self._text_thickness(scale, self.style.title_text_thickness)
        elif kind == "section":
            font_scale = self.style.panel_section_font_scale * scale
            thickness = self._text_thickness(scale)
        else:
            font_scale = self.style.panel_font_scale * scale
            thickness = self._text_thickness(scale)
        return max(0.35, font_scale), thickness

    def _layout_panel(
        self,
        canvas: np.ndarray,
        rows: List[Row],
        header_count: int,
        ordered_views,
        scale: float,
    ) -> Tuple[Tuple[int, int, int, int], List[Row], List[Tuple[int, int, float, int, int]]]:
        height, width = canvas.shape[:2]
        margin = max(5, int(round(self.style.margin * scale)))
        pad = max(8, int(round(self.style.panel_padding * scale)))
        max_panel_w_frac = 0.62 if width < height else 0.46
        max_panel_w = min(
            width - 2 * margin,
            max(int(round(300 * scale)), int(round(width * max_panel_w_frac))),
        )
        max_panel_w = max(120, max_panel_w)
        max_text_w = max(60, max_panel_w - 2 * pad - max(4, int(round(6 * scale))))

        def prepare_rows(source: List[Row], max_height: int):
            prepared: List[Tuple[str, Tuple[int, int, int], str, float, int, int]] = []
            total_h = 2 * pad
            for text, color, kind in source:
                if kind == "separator":
                    row_h = max(4, int(round(10 * scale)))
                    prepared.append((text, color, kind, 0.0, 0, row_h))
                    total_h += row_h
                    continue
                font_scale, thickness = self._panel_font(scale, kind)
                fitted = self._fit_text(text, max_text_w, font_scale, thickness)
                (text_w, text_h), baseline = cv2.getTextSize(
                    fitted, self.FONT, font_scale, thickness
                )
                row_h = max(
                    text_h + baseline + max(3, int(round(4 * scale))),
                    int(round((text_h + baseline) * 1.18)),
                )
                prepared.append(
                    (fitted, color, kind, font_scale, thickness, row_h)
                )
                total_h += row_h
            return prepared, total_h

        max_panel_h = height - 2 * margin
        prepared, total_h = prepare_rows(rows, max_panel_h)
        if total_h > max_panel_h and len(prepared) > 2:
            # Drop rows from the tail until the panel fits, then add ellipsis.
            budget = max_panel_h - 2 * pad - max(6, int(round(16 * scale)))
            kept: List[Tuple[str, Tuple[int, int, int], str, float, int, int]] = []
            used = 0
            for row in prepared:
                if used + row[5] > budget:
                    break
                kept.append(row)
                used += row[5]
            ellipsis_scale, ellipsis_th = self._panel_font(scale, "muted")
            ellipsis_text = self._fit_text("... (more info in JSON)", max_text_w, ellipsis_scale, ellipsis_th)
            ellipsis_h = max(12, int(round(18 * scale)))
            while len(kept) > 1 and used + ellipsis_h > budget:
                removed = kept.pop()
                used -= removed[5]
            kept.append(
                (
                    ellipsis_text,
                    (215, 215, 215),
                    "muted",
                    ellipsis_scale,
                    ellipsis_th,
                    ellipsis_h,
                )
            )
            prepared = kept
            total_h = known_h = 2 * pad + used + ellipsis_h
        else:
            known_h = total_h

        max_text_width = 0
        for text, _, kind, font_scale, thickness, _ in prepared:
            if kind == "separator":
                continue
            max_text_width = max(
                max_text_width,
                cv2.getTextSize(text, self.FONT, font_scale, thickness)[0][0],
            )
        border = max(2, int(round(2 * scale)))
        panel_w = max_text_width + 2 * pad + border * 2 + max(2, int(round(4 * scale)))
        panel_w = max(160, min(panel_w, max_panel_w))
        panel_h = max(80, min(known_h, max_panel_h))

        box_rects = [
            self._box_rect(view.bbox, width, height) for view in ordered_views
        ]
        left_rect = (margin, margin, margin + panel_w, margin + panel_h)
        right_rect = (
            width - margin - panel_w,
            margin,
            width - margin,
            margin + panel_h,
        )
        left_overlap = sum(
            self._rect_overlap_area(left_rect, box) for box in box_rects
        )
        right_overlap = sum(
            self._rect_overlap_area(right_rect, box) for box in box_rects
        )
        rect = right_rect if right_overlap <= left_overlap else left_rect
        return rect, [
            (text, color, kind) for text, color, kind, _, _, _ in prepared
        ], prepared

    def _draw_panel(
        self,
        canvas: np.ndarray,
        rect: Tuple[int, int, int, int],
        prepared: List[Tuple[str, Tuple[int, int, int], str, float, int, int]],
        scale: float,
    ) -> None:
        x1, y1, x2, y2 = rect
        height, width = canvas.shape[:2]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width - 1))
        y2 = max(y1 + 1, min(y2, height - 1))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (13, 14, 18), -1)
        cv2.addWeighted(
            overlay,
            self.style.panel_alpha,
            canvas,
            1.0 - self.style.panel_alpha,
            0,
            canvas,
        )
        border = max(2, int(round(2 * scale)))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (110, 120, 135), border, cv2.LINE_AA)
        top_accent = max(3, int(round(5 * scale)))
        cv2.rectangle(
            canvas,
            (x1 + border, y1 + border),
            (x2 - border, min(y2 - border, y1 + border + top_accent)),
            (0, 200, 255),
            -1,
        )
        pad = max(8, int(round(self.style.panel_padding * scale)))
        cursor_y = y1 + pad + top_accent
        for text, color, kind, font_scale, thickness, row_h in prepared:
            if kind == "separator":
                line_y = cursor_y + row_h // 2
                cv2.line(
                    canvas,
                    (x1 + pad, line_y),
                    (x2 - pad, line_y),
                    (95, 95, 105),
                    max(1, int(round(1.2 * scale))),
                    cv2.LINE_AA,
                )
                cursor_y += row_h
                continue
            (_, text_h), baseline = cv2.getTextSize(
                text, self.FONT, font_scale, thickness
            )
            self._put_text(
                canvas,
                text,
                (x1 + pad, cursor_y + text_h),
                font_scale,
                color,
                thickness,
            )
            cursor_y += row_h

    # ------------------------------------------------------------------- render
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
        scale = self._adaptive_scale(canvas)
        box_thickness = max(
            3, int(round(self.style.box_thickness * scale))
        )
        outline_extra = max(
            2, int(round(self.style.box_outline_extra * scale))
        )
        margin = max(4, int(round(self.style.margin * scale)))

        ordered_views = sorted(views, key=lambda item: item.track_id)
        box_rects = {
            view.track_id: self._box_rect(view.bbox, width, height)
            for view in ordered_views
        }

        # Build/layout side panel first so labels can avoid overlapping it.
        panel_rows, header_count = self._panel_entries(
            views, frame_index, total_frames, fps, metric, gallery_size
        )
        panel_rect, _, prepared = self._layout_panel(
            canvas, panel_rows, header_count, ordered_views, scale
        )

        # Skeletons first, then boxes, then labels, then the side panel.
        if self.show_keypoints:
            for view in ordered_views:
                if view.keypoints is not None:
                    self._draw_skeleton(
                        canvas,
                        view.keypoints,
                        self._color_for_view(view),
                        scale,
                    )
        for view in ordered_views:
            color = self._color_for_view(view)
            x1, y1, x2, y2 = box_rects[view.track_id]
            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                (0, 0, 0),
                box_thickness + 2 * outline_extra,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                color,
                box_thickness,
                cv2.LINE_AA,
            )

        obstacles: List[Tuple[int, int, int, int]] = [panel_rect]
        obstacles.extend(box_rects.values())
        for view in ordered_views:
            color = self._color_for_view(view)
            rows = self._bounding_rows(view)
            (
                font_scale,
                thickness,
                pad_x,
                pad_y,
                card_w,
                card_h,
                _,
            ) = self._label_metrics(rows, scale)
            if card_w > width - 2 * margin:
                max_text_w = max(40, width - 2 * margin - 2 * pad_x - 20)
                rows = [
                    (
                        self._fit_text(text, max_text_w, font_scale, thickness),
                        color_,
                        kind_,
                    )
                    for text, color_, kind_ in rows
                ]
                (
                    font_scale,
                    thickness,
                    pad_x,
                    pad_y,
                    card_w,
                    card_h,
                    _,
                ) = self._label_metrics(rows, scale)
            rect = self._choose_label_rect(
                box_rects[view.track_id],
                card_w,
                card_h,
                width,
                height,
                scale,
                obstacles,
            )
            self._draw_card(
                canvas,
                rows,
                rect,
                color,
                scale,
                font_scale,
                thickness,
                self.style.label_alpha,
                self.style.label_line_spacing,
                pad_x,
                pad_y,
            )
            obstacles.append(
                (
                    rect[0] - max(2, margin // 2),
                    rect[1] - max(2, margin // 2),
                    rect[2] + max(2, margin // 2),
                    rect[3] + max(2, margin // 2),
                )
            )

        self._draw_panel(canvas, panel_rect, prepared, scale)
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
        scale = self._adaptive_scale(canvas)
        box_thickness = max(3, int(round(self.style.box_thickness * scale)))
        outline_extra = max(2, int(round(self.style.box_outline_extra * scale)))
        margin = max(4, int(round(self.style.margin * scale)))

        ordered_views = sorted(views, key=lambda item: item.track_id)
        box_rects = {
            view.track_id: self._box_rect(view.bbox, width, height)
            for view in ordered_views
        }

        panel_rows, header_count = self._gallery_panel_entries(
            views, frame_index, total_frames, num_identities, fps
        )
        panel_rect, _, prepared = self._layout_panel(
            canvas, panel_rows, header_count, ordered_views, scale
        )

        if self.show_keypoints:
            for view in ordered_views:
                if view.keypoints is not None:
                    self._draw_skeleton(
                        canvas,
                        view.keypoints,
                        self._color_for_gallery_view(view),
                        scale,
                    )
        for view in ordered_views:
            color = self._color_for_gallery_view(view)
            x1, y1, x2, y2 = box_rects[view.track_id]
            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                (0, 0, 0),
                box_thickness + 2 * outline_extra,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                color,
                box_thickness,
                cv2.LINE_AA,
            )

        obstacles: List[Tuple[int, int, int, int]] = [panel_rect]
        obstacles.extend(box_rects.values())
        for view in ordered_views:
            color = self._color_for_gallery_view(view)
            rows = self._gallery_rows(view)
            (
                font_scale,
                thickness,
                pad_x,
                pad_y,
                card_w,
                card_h,
                _,
            ) = self._label_metrics(rows, scale)
            if card_w > width - 2 * margin:
                max_text_w = max(40, width - 2 * margin - 2 * pad_x - 20)
                rows = [
                    (
                        self._fit_text(text, max_text_w, font_scale, thickness),
                        color_,
                        kind_,
                    )
                    for text, color_, kind_ in rows
                ]
                (
                    font_scale,
                    thickness,
                    pad_x,
                    pad_y,
                    card_w,
                    card_h,
                    _,
                ) = self._label_metrics(rows, scale)
            rect = self._choose_label_rect(
                box_rects[view.track_id],
                card_w,
                card_h,
                width,
                height,
                scale,
                obstacles,
            )
            self._draw_card(
                canvas,
                rows,
                rect,
                color,
                scale,
                font_scale,
                thickness,
                self.style.label_alpha,
                self.style.label_line_spacing,
                pad_x,
                pad_y,
            )
            obstacles.append(
                (
                    rect[0] - max(2, margin // 2),
                    rect[1] - max(2, margin // 2),
                    rect[2] + max(2, margin // 2),
                    rect[3] + max(2, margin // 2),
                )
            )

        self._draw_panel(canvas, panel_rect, prepared, scale)
        return canvas
