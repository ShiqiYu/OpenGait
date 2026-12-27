#!/usr/bin/env python3
"""Download the pretrained SkeletonGait++ checkpoint and YOLO11 weights.

Weights are cached in ``weights/`` (ignored by git via ``*.pt``).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gait_demo.opengait_adapter import GREW_CHECKPOINT_URL, SUSTECH1K_CHECKPOINT_URL
from gait_demo.utils import (
    DEFAULT_PADDLESEG_MODEL,
    DEFAULT_POSE_MODEL,
    DEFAULT_YOLOX_MODEL,
    download_file,
    ensure_paddleseg_weight,
    ensure_yolo_weight,
    ensure_yolox_weight,
    setup_logging,
)

logger = logging.getLogger(__name__)

PRESET_URLS = {
    "grew": GREW_CHECKPOINT_URL,
    "sustech1k": SUSTECH1K_CHECKPOINT_URL,
}
PRESET_DEFAULT_CHECKPOINTS = {
    "grew": REPO_ROOT / "weights" / "SkeletonGaitPP-180000.pt",
    "sustech1k": REPO_ROOT / "weights" / "SkeletonGaitPP_30_DA-50000.pt",
}
def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def _download_named(path: Path, url: str, force: bool) -> Path:
    if path.is_file() and path.stat().st_size > 0 and not force:
        logger.info("Already exists: %s (%.1f MB)", path, path.stat().st_size / 1e6)
        return path
    return download_file(url, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_URLS),
        default="sustech1k",
        help=(
            "SkeletonGait++ checkpoint preset: 'grew' (180000 iterations; auto "
            "selects skeletongait++_GREW.yaml) or 'sustech1k' (50000)."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "SkeletonGait++ checkpoint destination (default: "
            "weights/SkeletonGaitPP-180000.pt for grew, "
            "weights/SkeletonGaitPP_30_DA-50000.pt for sustech1k)."
        ),
    )
    parser.add_argument("--det-model", default=str(DEFAULT_YOLOX_MODEL), help="YOLOX ONNX weights destination.")
    parser.add_argument("--pose-model", default=str(DEFAULT_POSE_MODEL), help="YOLO11 pose weights destination.")
    parser.add_argument("--seg-model", default=str(DEFAULT_PADDLESEG_MODEL), help="PaddleSeg PP-HumanSegV2-Lite model.pdparams destination.")
    parser.add_argument("--skip-checkpoint", action="store_true", help="Do not download the SkeletonGait++ checkpoint.")
    parser.add_argument("--skip-yolo", action="store_true", help="Do not download any YOLOX/YOLO11/PaddleSeg weights.")
    parser.add_argument("--skip-det", action="store_true", help="Do not download the YOLOX detector.")
    parser.add_argument("--skip-pose", action="store_true", help="Do not download the YOLO11 pose model.")
    parser.add_argument("--skip-seg", action="store_true", help="Do not download the PaddleSeg model.")
    parser.add_argument("--force", action="store_true", help="Re-download files even if they already exist.")
    args = parser.parse_args()
    setup_logging("INFO")

    try:
        checkpoint_destination = (
            args.checkpoint
            if args.checkpoint is not None
            else PRESET_DEFAULT_CHECKPOINTS[args.preset]
        )
        checkpoint_path = _resolve(checkpoint_destination)
        det_path = _resolve(args.det_model)
        pose_path = _resolve(args.pose_model)
        seg_path = _resolve(args.seg_model)

        if not args.skip_checkpoint:
            _download_named(checkpoint_path, PRESET_URLS[args.preset], args.force)

        if not args.skip_yolo:
            if not args.skip_det:
                ensure_yolox_weight(det_path, weights_dir=det_path.parent, auto_download=True)
            if not args.skip_pose:
                ensure_yolo_weight(pose_path, weights_dir=pose_path.parent, auto_download=True)
            if not args.skip_seg:
                ensure_paddleseg_weight(seg_path, weights_dir=seg_path.parent, auto_download=True)

        logger.info("All requested demo assets are available:")
        for label, path in (
            ("checkpoint", checkpoint_path),
            ("detector", det_path),
            ("pose model", pose_path),
            ("seg model", seg_path),
        ):
            if path.is_file():
                logger.info("  %-11s %s", label + ":", path)
        return 0
    except Exception as exc:
        logger.error("Asset download failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
