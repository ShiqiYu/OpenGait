"""Command-line interface for the SkeletonGait++ video demo."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from .detection import VideoPersonTracker
from .matching import GaitMatcher
from .opengait_adapter import (
    DEFAULT_HEATMAP_CONFIG,
    REPO_ROOT,
    SkeletonGaitPPInference,
)
from .pipeline import (
    DemoSettings,
    GalleryBuilder,
    ProbeProcessor,
    resolve_output_json_path,
    write_summary_json,
)
from .preprocessing import GaitSequencePreprocessor
from .utils import resolve_repo_path, setup_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="demo.py",
        description=(
            "SkeletonGait++ video-based gait recognition demo: enroll identities from "
            "gallery video(s), track people in a probe video, match each probe track "
            "against gallery IDs, and save two annotated videos (gallery with "
            "per-person IDs and probe with matched gallery IDs) plus a summary JSON."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--gallery",
        nargs="+",
        required=True,
        help="Gallery video file(s) or directory/directories. A video can contain one or multiple people.",
    )
    parser.add_argument("--probe", required=True, help="Probe video path (can contain multiple people).")
    parser.add_argument(
        "--top_k", "--top-k", dest="top_k", type=int, default=3,
        help="Number of Top-K gallery identities to show for each probe track.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "SkeletonGait++ YAML config (must use model_cfg.model: SkeletonGaitPP). "
            "Default: auto-selected from the checkpoint architecture "
            "(e.g. skeletongait++_GREW.yaml for SkeletonGaitPP-180000.pt)."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "SkeletonGait++ pretrained checkpoint matching the config. "
            "Default: weights/SkeletonGaitPP-180000.pt if present, otherwise "
            "weights/SkeletonGaitPP_30_DA-50000.pt."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "output" / "demo_result.mp4"),
        help="Annotated probe video output path (or directory).",
    )
    parser.add_argument(
        "--gallery-output",
        default=None,
        help=(
            "Annotated gallery video output path or directory. Default: alongside "
            "--output as <probe_output_stem>_gallery.mp4; with multiple gallery "
            "videos one annotated video is saved per source."
        ),
    )
    parser.add_argument(
        "--json",
        default=None,
        help="Summary JSON path (default: alongside output video as <stem>_summary.json).",
    )

    model_group = parser.add_argument_group("Models and device")
    model_group.add_argument("--device", default="auto", help="Inference device: auto, cuda:0, cpu.")
    model_group.add_argument(
        "--pose-model",
        default=str(REPO_ROOT / "weights" / "yolo11x-pose.pt"),
        help="YOLO pose model used for detection/keypoints/tracking.",
    )
    model_group.add_argument(
        "--seg-model",
        default=str(REPO_ROOT / "weights" / "yolo11x-seg.pt"),
        help="YOLO segmentation model used for silhouettes.",
    )
    model_group.add_argument(
        "--no-segmentation", "--disable-segmentation",
        dest="no_segmentation", action="store_true",
        help="Disable segmentation; derive coarse silhouettes from pose keypoints instead.",
    )
    model_group.add_argument(
        "--weights-dir",
        default=str(REPO_ROOT / "weights"),
        help="Directory for auto-downloaded YOLO weights.",
    )
    model_group.add_argument(
        "--no-auto-download-weights",
        dest="auto_download_weights", action="store_false",
        help="Do not automatically download missing YOLO weights.",
    )
    model_group.add_argument("--heatmap-config", default=None, help="Optional pose heatmap preprocessing YAML override.")

    detect_group = parser.add_argument_group("Detection, pose, tracking")
    detect_group.add_argument("--pose-conf", type=float, default=0.25, help="Pose detection confidence threshold.")
    detect_group.add_argument("--seg-conf", type=float, default=0.25, help="Segmentation confidence threshold.")
    detect_group.add_argument("--pose-iou", type=float, default=0.5, help="Pose NMS IoU threshold.")
    detect_group.add_argument("--seg-iou", type=float, default=0.5, help="Segmentation NMS IoU threshold.")
    detect_group.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config (e.g. bytetrack.yaml, botsort.yaml).")
    detect_group.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    detect_group.add_argument("--mask-match-iou", type=float, default=0.3, help="Pose-to-mask matching IoU threshold.")
    detect_group.add_argument("--min-person-height", type=int, default=24, help="Ignore person boxes shorter than this (pixels).")

    seq_group = parser.add_argument_group("Gait sequence and reliability")
    seq_group.add_argument("--min-track-frames", type=int, default=16, help="Minimum sequence span (frames) before embedding.")
    seq_group.add_argument("--min-valid-pose-frames", type=int, default=8, help="Minimum frames with enough valid pose keypoints.")
    seq_group.add_argument("--min-valid-silhouette-frames", type=int, default=8, help="Minimum frames with a valid silhouette.")
    seq_group.add_argument("--min-keypoints", type=int, default=6, help="Minimum visible COCO-17 keypoints for a valid pose frame.")
    seq_group.add_argument("--max-gap", type=int, default=15, help="Maximum internal gap (frames) filled by temporal imputation.")
    seq_group.add_argument(
        "--edge-trim-ratio", type=float, default=0.1,
        help="Fraction of frames trimmed from each track end before embedding (0 disables).",
    )
    seq_group.add_argument("--max-embed-frames", type=int, default=120, help="Maximum frames per SkeletonGait++ embedding window.")
    seq_group.add_argument("--embed-interval", type=int, default=10, help="Frames between online probe embedding updates.")
    seq_group.add_argument("--embedding-history", type=int, default=8, help="Number of recent probe window embeddings averaged online.")
    seq_group.add_argument("--score-smoothing", type=float, default=0.5, help="EMA factor for probe distances (1.0 = no smoothing).")
    seq_group.add_argument("--match-threshold", type=float, default=None, help="Optional maximum distance for accepting a match; larger distances become Unknown.")
    seq_group.add_argument(
        "--gallery-dedup-threshold", type=float, default=None,
        help=(
            "Optional distance threshold to merge fragmented duplicate gallery "
            "tracks (disabled by default; <= 0 also disables). Tracks active at "
            "the same time in the same video are never merged."
        ),
    )

    output_group = parser.add_argument_group("Output and debugging")
    output_group.add_argument("--display", action="store_true", help="Show annotated frames in a window while processing.")
    output_group.add_argument("--show-keypoints", action="store_true", help="Draw COCO-17 skeletons on the annotated video.")
    output_group.add_argument(
        "--annotation-scale", type=float, default=1.0,
        help="Multiplier for all resolution-adaptive annotation sizes (fonts, boxes, panels).",
    )
    output_group.add_argument("--max-frames", type=int, default=None, help="Optional probe frame limit for quick tests.")
    output_group.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    output_group.add_argument("--debug", action="store_true", help="Print full traceback on errors.")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.top_k < 1:
        raise ValueError("--top_k must be >= 1")
    if args.min_track_frames < 1:
        raise ValueError("--min-track-frames must be >= 1")
    if args.min_valid_pose_frames < 1:
        raise ValueError("--min-valid-pose-frames must be >= 1")
    if args.min_valid_silhouette_frames < 1:
        raise ValueError("--min-valid-silhouette-frames must be >= 1")
    if args.min_valid_pose_frames > args.min_track_frames:
        raise ValueError("--min-valid-pose-frames cannot exceed --min-track-frames")
    if args.min_valid_silhouette_frames > args.min_track_frames:
        raise ValueError("--min-valid-silhouette-frames cannot exceed --min-track-frames")
    if not 0 <= args.min_keypoints <= 17:
        raise ValueError("--min-keypoints must be between 0 and 17")
    if args.max_embed_frames < args.min_track_frames:
        raise ValueError("--max-embed-frames must be >= --min-track-frames")
    if not 0.0 <= args.edge_trim_ratio <= 0.4:
        raise ValueError("--edge-trim-ratio must be between 0 and 0.4")
    if args.embed_interval < 1:
        raise ValueError("--embed-interval must be >= 1")
    if args.embedding_history < 1:
        raise ValueError("--embedding-history must be >= 1")
    if not 0.0 < args.score_smoothing <= 1.0:
        raise ValueError("--score-smoothing must be in (0, 1]")
    if args.max_gap < 0:
        raise ValueError("--max-gap must be >= 0")
    for name in ("pose_conf", "seg_conf", "pose_iou", "seg_iou", "mask_match_iou"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1]")
    if args.imgsz < 32:
        raise ValueError("--imgsz must be >= 32")
    if args.match_threshold is not None and args.match_threshold <= 0:
        raise ValueError("--match-threshold must be positive (distance threshold)")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be >= 1")
    if not 0.5 <= args.annotation_scale <= 2.5:
        raise ValueError("--annotation-scale must be between 0.5 and 2.5")


def _default_checkpoint_path():
    candidates = [
        REPO_ROOT / "weights" / "SkeletonGaitPP-180000.pt",
        REPO_ROOT / "weights" / "SkeletonGaitPP_30_DA-50000.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def run(args: argparse.Namespace) -> int:
    config_path = resolve_repo_path(args.config) if args.config else None
    checkpoint_path = (
        resolve_repo_path(args.checkpoint)
        if args.checkpoint
        else _default_checkpoint_path()
    )
    heatmap_config = (
        resolve_repo_path(args.heatmap_config) if args.heatmap_config else None
    )

    logger.info("Loading SkeletonGait++ model and preprocessing...")
    inference = SkeletonGaitPPInference(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        device=args.device,
    )
    config_path = inference.config_path
    preprocessor = GaitSequencePreprocessor(
        evaluator_transform=inference.transform,
        heatmap_config_path=heatmap_config,
    )

    logger.info("Loading YOLO pose/segmentation models...")
    tracker = VideoPersonTracker(
        pose_model_path=args.pose_model,
        seg_model_path=None if args.no_segmentation else args.seg_model,
        device=args.device,
        pose_conf=args.pose_conf,
        pose_iou=args.pose_iou,
        seg_conf=args.seg_conf,
        seg_iou=args.seg_iou,
        tracker_cfg=args.tracker,
        imgsz=args.imgsz,
        weights_dir=args.weights_dir,
        auto_download=args.auto_download_weights,
        use_segmentation=not args.no_segmentation,
        min_person_height=args.min_person_height,
        mask_match_iou=args.mask_match_iou,
        silhouette_size=preprocessor.silhouette_size,
    )

    settings = DemoSettings(
        top_k=args.top_k,
        min_track_frames=args.min_track_frames,
        min_valid_pose_frames=args.min_valid_pose_frames,
        min_valid_silhouette_frames=args.min_valid_silhouette_frames,
        min_keypoints=args.min_keypoints,
        max_internal_gap=args.max_gap,
        edge_trim_ratio=args.edge_trim_ratio,
        max_embed_frames=args.max_embed_frames,
        embed_interval=args.embed_interval,
        score_smoothing=args.score_smoothing,
        embedding_history=args.embedding_history,
        match_threshold=args.match_threshold,
        gallery_dedup_threshold=args.gallery_dedup_threshold,
        show_keypoints=args.show_keypoints,
        annotation_scale=args.annotation_scale,
        display=args.display,
        max_frames=args.max_frames,
    )

    logger.info("========== Gallery enrollment ==========")
    gallery_result = GalleryBuilder(
        inference, preprocessor, tracker, settings
    ).build(
        args.gallery,
        gallery_output=args.gallery_output,
        probe_output=args.output,
    )
    logger.info(
        "Gallery ready: %d identities from %d video(s)",
        len(gallery_result.identities), len(gallery_result.sources),
    )
    for identity in gallery_result.identities:
        logger.info(
            "  - ID %d: %s (frames=%d, source=%s)",
            identity.identity_id, identity.name, identity.num_frames, identity.source,
        )

    matcher = GaitMatcher(
        inference,
        gallery_result.identities,
        top_k=settings.top_k,
        match_threshold=settings.match_threshold,
    )
    logger.info(
        "Matcher ready: metric=%s, gallery_size=%d, top_k=%d%s",
        matcher.metric,
        matcher.num_identities,
        matcher.effective_top_k,
        (
            f", match_threshold={matcher.match_threshold}"
            if matcher.match_threshold is not None
            else ", match_threshold=not set (closest match always shown as Reliable)"
        ),
    )

    logger.info("========== Probe processing ==========")
    processor = ProbeProcessor(
        inference, preprocessor, tracker, matcher, settings
    )
    outcome = processor.process(args.probe, args.output)

    json_path = resolve_output_json_path(args.json, outcome.video_path)
    outcome.json_path = json_path
    tracker_info = {
        "pose_model": getattr(tracker, "pose_model_path", None),
        "segmentation_model": getattr(tracker, "seg_model_path", None),
        "torch_device": str(inference.device),
        "yolo_device": tracker.device_arg,
        "heatmap_config": str(
            heatmap_config if heatmap_config is not None else DEFAULT_HEATMAP_CONFIG
        ),
        "tracker": args.tracker,
    }
    write_summary_json(
        path=json_path,
        gallery_result=gallery_result,
        matcher=matcher,
        outcome=outcome,
        settings=settings,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        tracker_info=tracker_info,
    )

    logger.info("========== Results ==========")
    for track in outcome.tracks:
        if track.reliable:
            logger.info(
                "Probe track %d: %s%s | best=%s distance=%.4f score=%.4f",
                track.track_id,
                track.status.upper(),
                " (matched)" if track.matched else " (closest shown)",
                track.best_match,
                track.best_distance if track.best_distance is not None else float("nan"),
                track.best_score if track.best_score is not None else float("nan"),
            )
            if track.top_k:
                for candidate in track.top_k:
                    logger.info(
                        "    #%d %s  distance=%.4f  score=%.4f",
                        candidate["rank"], candidate["identity"],
                        candidate["distance"], candidate["score"],
                    )
        else:
            logger.info(
                "Probe track %d: %s (no reliable embedding; frames=%d, valid_pose=%d, valid_sil=%d) %s",
                track.track_id,
                track.status.upper(),
                track.num_frames,
                track.valid_pose_frames,
                track.valid_silhouette_frames,
                track.reason or "",
            )
    for video in gallery_result.videos:
        if video.get("annotated_video"):
            logger.info(
                "Annotated gallery video saved to: %s", video["annotated_video"]
            )
    logger.info("Annotated probe video saved to: %s", outcome.video_path)
    logger.info("Summary JSON saved to: %s", json_path)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    try:
        _validate_args(args)
        return run(args)
    except KeyboardInterrupt:
        logger.error("Interrupted by user.")
        return 130
    except Exception as exc:
        logger.error("%s", exc)
        if args.debug:
            logger.exception("Full traceback:")
        return 1


if __name__ == "__main__":
    sys.exit(main())
