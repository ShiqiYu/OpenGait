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
from gait_demo.utils import KNOWN_YOLO_WEIGHTS, download_file, setup_logging

logger = logging.getLogger(__name__)

PRESET_URLS = {
    "grew": GREW_CHECKPOINT_URL,
    "sustech1k": SUSTECH1K_CHECKPOINT_URL,
}
PRESET_DEFAULT_CHECKPOINTS = {
    "grew": REPO_ROOT / "weights" / "SkeletonGaitPP-180000.pt",
    "sustech1k": REPO_ROOT / "weights" / "SkeletonGaitPP_30_DA-50000.pt",
}
DEFAULT_POSE = REPO_ROOT / "weights" / "yolo11x-pose.pt"
DEFAULT_SEG = REPO_ROOT / "weights" / "yolo11x-seg.pt"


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
    parser.add_argument("--pose-model", default=str(DEFAULT_POSE), help="YOLO pose weights destination.")
    parser.add_argument("--seg-model", default=str(DEFAULT_SEG), help="YOLO segmentation weights destination.")
    parser.add_argument("--skip-checkpoint", action="store_true", help="Do not download the SkeletonGait++ checkpoint.")
    parser.add_argument("--skip-yolo", action="store_true", help="Do not download YOLO weights.")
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
        pose_path = _resolve(args.pose_model)
        seg_path = _resolve(args.seg_model)

        if not args.skip_checkpoint:
            _download_named(checkpoint_path, PRESET_URLS[args.preset], args.force)

        if not args.skip_yolo:
            for label, path in (("pose", pose_path), ("seg", seg_path)):
                url = KNOWN_YOLO_WEIGHTS.get(path.name)
                if url is None:
                    raise ValueError(
                        f"Unknown YOLO weight name for {label} model: {path.name}. "
                        f"Known names: {', '.join(sorted(KNOWN_YOLO_WEIGHTS))}"
                    )
                _download_named(path, url, args.force)

        logger.info("All requested demo assets are available:")
        if checkpoint_path.is_file():
            logger.info("  checkpoint: %s", checkpoint_path)
        if pose_path.is_file():
            logger.info("  pose model: %s", pose_path)
        if seg_path.is_file():
            logger.info("  seg model:  %s", seg_path)
        return 0
    except Exception as exc:
        logger.error("Asset download failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
