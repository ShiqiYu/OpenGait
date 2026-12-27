"""Shared helpers for the gait demo (logging, path resolution, downloads)."""

from __future__ import annotations

import logging
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Official Ultralytics YOLO11 weights used for pose and person segmentation.
KNOWN_YOLO_WEIGHTS: Dict[str, str] = {
    "yolo11x-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11x-pose.pt"
    ),
    "yolo11x-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11x-seg.pt"
    ),
    "yolo11n-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11n-pose.pt"
    ),
    "yolo11n-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11n-seg.pt"
    ),
    "yolov8n-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolov8n-pose.pt"
    ),
    "yolov8n-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolov8n-seg.pt"
    ),
}


def setup_logging(level: str = "INFO") -> None:
    numeric = getattr(logging, str(level).upper(), None)
    if not isinstance(numeric, int):
        numeric = logging.INFO
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    # Ultralytics logs every download/settings change at INFO; keep our output
    # readable while preserving warnings/errors.
    logging.getLogger("ultralytics").setLevel(logging.WARNING)


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve a path against the current directory first, then the repo root."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    candidate = REPO_ROOT / path
    if candidate.exists():
        return candidate.resolve()
    return (Path.cwd() / path).resolve()


def download_file(url: str, destination: str | Path, timeout: float = 120.0) -> Path:
    """Download ``url`` to ``destination`` with clear errors and progress logs."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(destination.name + ".part")
    logger.info("Downloading %s -> %s", url, destination)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "OpenGait-gait-demo/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            total_header = response.headers.get("Content-Length")
            total = int(total_header) if total_header and total_header.isdigit() else 0
            downloaded = 0
            last_logged = -1
            with open(tmp_path, "wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        percent = int(100 * downloaded / total)
                        if percent >= last_logged + 20:
                            last_logged = percent
                            logger.info("  %3d%% (%d / %d bytes)", percent, downloaded, total)
        if tmp_path.stat().st_size == 0:
            raise RuntimeError("Downloaded file is empty")
        os.replace(tmp_path, destination)
    except Exception as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise RuntimeError(
            f"Failed to download {url} to {destination}: {exc}"
        ) from exc
    logger.info("Saved %s (%.1f MB)", destination, destination.stat().st_size / 1e6)
    return destination


def ensure_yolo_weight(
    model_path: str | Path,
    weights_dir: str | Path = "weights",
    auto_download: bool = True,
) -> Path:
    """Return a local path for a YOLO weight, downloading known weights if needed."""
    requested = Path(model_path).expanduser()
    weights_dir = Path(weights_dir).expanduser()

    if requested.is_file():
        return requested

    candidate = weights_dir / requested.name
    if candidate.is_file():
        return candidate

    if not requested.is_absolute() and len(requested.parts) == 1:
        target = candidate
    else:
        target = requested

    url = KNOWN_YOLO_WEIGHTS.get(requested.name)
    if auto_download and url is not None:
        try:
            return download_file(url, target)
        except Exception as exc:
            raise FileNotFoundError(
                f"Could not obtain YOLO weights '{requested.name}' automatically: {exc}. "
                f"Download it manually and pass the path via the CLI, or run "
                f"`python scripts/download_demo_assets.py`."
            ) from exc

    raise FileNotFoundError(
        f"YOLO weights not found: {requested} (also checked {candidate}). "
        "Pass an existing checkpoint via --pose-model / --seg-model or run "
        "`python scripts/download_demo_assets.py`."
    )


def resolve_ultralytics_device(device: Optional[str]) -> str | int:
    """Translate a torch-like device string into what Ultralytics expects."""
    if device is None or str(device).strip().lower() in ("", "auto", "cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return 0
        except Exception:
            pass
        return "cpu"

    name = str(device).strip()
    if name.lower().startswith("cuda"):
        if name == "cuda":
            return 0
        suffix = name.split(":", 1)[1] if ":" in name else "0"
        try:
            import torch

            if not torch.cuda.is_available():
                logger.warning("CUDA requested for YOLO but not available; using CPU.")
                return "cpu"
            return int(suffix)
        except Exception:
            return 0
    if name.isdigit():
        return int(name)
    return name


def path_stem(path: str | Path) -> str:
    return Path(path).stem or "video"


def resolve_output_video_path(
    output: str | Path,
    source_path: str | Path,
    default_suffix: str = "_annotated.mp4",
) -> Path:
    """Resolve an annotated-video output path (file or directory argument)."""
    raw = str(output)
    path = Path(output).expanduser()
    source = Path(source_path)
    if raw.endswith(("/", os.sep)) or path.is_dir():
        path = path / f"{path_stem(source)}{default_suffix}"
    if not path.suffix:
        path = path.with_suffix(".mp4")
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if path.resolve() == source.expanduser().resolve():
        raise ValueError(
            f"Output video path must differ from the input video path: {source}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def open_video_writer(path: str | Path, fps: float, width: int, height: int):
    """Open an OpenCV VideoWriter with sensible codec fallbacks."""
    import cv2

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".avi":
        codecs = ["XVID", "MJPG", "mp4v"]
    else:
        codecs = ["mp4v", "avc1", "H264", "XVID", "MJPG"]
    last_error = None
    for codec in codecs:
        try:
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*codec),
                float(fps),
                (int(width), int(height)),
            )
            if writer.isOpened():
                logger.info("Writing annotated video with codec %s", codec)
                return writer
            writer.release()
        except Exception as exc:
            last_error = exc
    raise RuntimeError(
        f"Could not open video writer for {path} with codecs {codecs}"
        + (f": {last_error}" if last_error else "")
    )
