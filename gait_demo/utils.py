"""Shared helpers for the CPU-only gait demo (logging, paths, downloads, CPU/runtime setup)."""

from __future__ import annotations

import logging
import os
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

logger = logging.getLogger(__name__)

_CONFIGURED_LOG_LEVEL: Optional[int] = None

REPO_ROOT = Path(__file__).resolve().parent.parent

# Keep Ultralytics from writing settings/caches into a read-only home directory
# (e.g. sandboxed or shared CPU machines).  Must be set before ultralytics import.
def _configure_ultralytics_dir() -> None:
    import tempfile

    candidates = [
        REPO_ROOT / ".cache" / "ultralytics",
        Path(tempfile.gettempdir()) / "ultralytics_config",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            os.environ.setdefault("YOLO_CONFIG_DIR", str(candidate))
            return
        except OSError:
            continue


_configure_ultralytics_dir()

_YOLOX_RELEASE_BASE = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
)

# Official YOLOX ONNX release assets (person class is COCO class 0).
KNOWN_YOLOX_WEIGHTS: Dict[str, str] = {
    f"{name}.onnx": f"{_YOLOX_RELEASE_BASE}{name}.onnx"
    for name in (
        "yolox_nano",
        "yolox_tiny",
        "yolox_s",
        "yolox_m",
        "yolox_l",
        "yolox_x",
    )
}

# Official Ultralytics YOLO11 pose weights (COCO-17 keypoints, person class 0).
KNOWN_YOLO_WEIGHTS: Dict[str, str] = {
    "yolo11x-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11x-pose.pt"
    ),
    "yolo11l-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11l-pose.pt"
    ),
    "yolo11m-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11m-pose.pt"
    ),
    "yolo11s-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11s-pose.pt"
    ),
    "yolo11n-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolo11n-pose.pt"
    ),
    "yolov8n-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yolov8n-pose.pt"
    ),
}

# PaddleSeg PP-HumanSegV2-Lite (MobileSeg / MobileNetV3) pretrained checkpoint.
PP_HUMANSEG_LITE_URL = (
    "https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2/"
    "human_pp_humansegv2_lite_192x192_pretrained.zip"
)
PP_HUMANSEG_LITE_DIR = "paddleseg_pp_humansegv2_lite"
PP_HUMANSEG_LITE_SUBDIR = "human_pp_humansegv2_lite_192x192_pretrained"
PP_HUMANSEG_LITE_FILENAME = "model.pdparams"
DEFAULT_PADDLESEG_MODEL = (
    REPO_ROOT
    / "weights"
    / PP_HUMANSEG_LITE_DIR
    / PP_HUMANSEG_LITE_SUBDIR
    / PP_HUMANSEG_LITE_FILENAME
)

DEFAULT_YOLOX_MODEL = REPO_ROOT / "weights" / "yolox_tiny.onnx"
DEFAULT_POSE_MODEL = REPO_ROOT / "weights" / "yolo11n-pose.pt"


def setup_logging(level: str = "INFO") -> None:
    global _CONFIGURED_LOG_LEVEL
    numeric = getattr(logging, str(level).upper(), None)
    if not isinstance(numeric, int):
        numeric = logging.INFO
    _CONFIGURED_LOG_LEVEL = numeric
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    # Ultralytics logs every settings/download change at INFO; keep our output
    # readable while preserving warnings/errors.
    logging.getLogger("ultralytics").setLevel(logging.WARNING)


def restore_logging_level() -> None:
    """Re-apply the configured root log level.

    Some third-party libraries (notably PaddlePaddle) reset the root logger to
    WARNING when imported, which silently suppresses the demo's INFO progress
    logs.  Call this after importing them.
    """
    if _CONFIGURED_LOG_LEVEL is not None:
        logging.getLogger().setLevel(_CONFIGURED_LOG_LEVEL)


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
        request = urllib.request.Request(
            url, headers={"User-Agent": "OpenGait-gait-demo/1.0"}
        )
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
                            logger.info(
                                "  %3d%% (%d / %d bytes)", percent, downloaded, total
                            )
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


def _existing_candidate(requested: Path, weights_dir: Path) -> Optional[Path]:
    if requested.is_file():
        return requested
    candidate = weights_dir / requested.name
    if candidate.is_file():
        return candidate
    return None


def ensure_yolox_weight(
    model_path: str | Path,
    weights_dir: str | Path = "weights",
    auto_download: bool = True,
) -> Path:
    """Return a local YOLOX ONNX path, downloading official weights if needed."""
    requested = Path(model_path).expanduser()
    weights_dir = Path(weights_dir).expanduser()
    existing = _existing_candidate(requested, weights_dir)
    if existing is not None:
        return existing

    target = (
        weights_dir / requested.name
        if not requested.is_absolute() and len(requested.parts) == 1
        else requested
    )
    url = KNOWN_YOLOX_WEIGHTS.get(requested.name)
    if auto_download and url is not None:
        try:
            return download_file(url, target)
        except Exception as exc:
            raise FileNotFoundError(
                f"Could not obtain YOLOX weights '{requested.name}': {exc}. "
                "Download it manually and pass --det-model, or run "
                "`python scripts/download_demo_assets.py`."
            ) from exc
    raise FileNotFoundError(
        f"YOLOX ONNX model not found: {requested} (also checked {weights_dir / requested.name}). "
        "Pass an existing checkpoint via --det-model or run "
        "`python scripts/download_demo_assets.py`."
    )


def ensure_yolo_weight(
    model_path: str | Path,
    weights_dir: str | Path = "weights",
    auto_download: bool = True,
) -> Path:
    """Return a local YOLO pose weight, downloading known weights if needed."""
    requested = Path(model_path).expanduser()
    weights_dir = Path(weights_dir).expanduser()
    existing = _existing_candidate(requested, weights_dir)
    if existing is not None:
        return existing

    target = (
        weights_dir / requested.name
        if not requested.is_absolute() and len(requested.parts) == 1
        else requested
    )
    url = KNOWN_YOLO_WEIGHTS.get(requested.name)
    if auto_download and url is not None:
        try:
            return download_file(url, target)
        except Exception as exc:
            raise FileNotFoundError(
                f"Could not obtain YOLO pose weights '{requested.name}': {exc}. "
                "Download it manually and pass --pose-model, or run "
                "`python scripts/download_demo_assets.py`."
            ) from exc
    raise FileNotFoundError(
        f"YOLO pose weights not found: {requested} (also checked {weights_dir / requested.name}). "
        "Pass an existing checkpoint via --pose-model or run "
        "`python scripts/download_demo_assets.py`."
    )


def _extract_zip_safely(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            if name.startswith("__MACOSX/") or Path(name).name.startswith("._"):
                continue
            target = (destination / name).resolve()
            try:
                target.relative_to(destination.resolve())
            except ValueError as exc:
                raise RuntimeError(f"Unsafe path in zip archive {archive}: {name}") from exc
            zf.extract(member, destination)


def ensure_paddleseg_weight(
    model_path: str | Path,
    weights_dir: str | Path = "weights",
    auto_download: bool = True,
) -> Path:
    """Return the PP-HumanSegV2-Lite ``model.pdparams``, downloading/extracting if needed."""
    requested = Path(model_path).expanduser()
    weights_dir = Path(weights_dir).expanduser()
    if requested.is_file():
        return requested

    known = (
        weights_dir
        / PP_HUMANSEG_LITE_DIR
        / PP_HUMANSEG_LITE_SUBDIR
        / PP_HUMANSEG_LITE_FILENAME
    )
    if known.is_file():
        return known
    if not requested.is_absolute() and requested.is_file():
        return requested

    # Only auto-download into the standard weights location when the requested
    # path is the default-style path (or plain model.pdparams).
    standard_requested = (
        requested.name == PP_HUMANSEG_LITE_FILENAME
        and (
            PP_HUMANSEG_LITE_SUBDIR in requested.parts
            or len(requested.parts) == 1
        )
    )
    if auto_download and standard_requested:
        root = weights_dir / PP_HUMANSEG_LITE_DIR
        archive = root / "pp_humansegv2_lite_pretrained.zip"
        try:
            if not archive.is_file():
                download_file(PP_HUMANSEG_LITE_URL, archive)
            _extract_zip_safely(archive, root)
        except Exception as exc:
            raise FileNotFoundError(
                f"Could not obtain PP-HumanSegV2-Lite weights: {exc}. "
                "Download the archive manually and pass its extracted model.pdparams "
                "via --seg-model."
            ) from exc
        if known.is_file():
            return known
        found = sorted(root.rglob(PP_HUMANSEG_LITE_FILENAME))
        if found:
            return found[0]
        raise FileNotFoundError(
            f"Extracted {archive} but did not find {PP_HUMANSEG_LITE_FILENAME}."
        )

    raise FileNotFoundError(
        f"PaddleSeg PP-HumanSeg weights not found: {requested} "
        f"(also checked {known}). Download {PP_HUMANSEG_LITE_URL}, unzip it, and "
        "pass the extracted model.pdparams via --seg-model, or run "
        "`python scripts/download_demo_assets.py`."
    )


def resolve_ultralytics_device(device: Optional[str] = None) -> str:
    """This demo is CPU-only; always return Ultralytics' CPU device."""
    if device is not None:
        name = str(device).strip().lower()
        if name.startswith("cuda") or (name != "" and name.isdigit()):
            logger.warning(
                "Requested device '%s' ignored: this pipeline is CPU-only.", device
            )
    return "cpu"


def configure_cpu_runtime(threads: int = 0) -> int:
    """Configure CPU threading for PyTorch/OpenCV and return the thread count."""
    threads = int(threads or 0)
    if threads <= 0:
        threads = max(1, min(8, os.cpu_count() or 4))
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    try:
        import torch

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not set torch CPU threads: %s", exc)
    try:
        import cv2

        # OpenCV's internal thread pool is rarely useful for single-frame ops
        # and can oversubscribe alongside torch/onnxruntime/paddle.
        cv2.setNumThreads(1)
    except Exception:
        pass
    return threads


def parse_resize_spec(
    spec: Optional[str],
) -> Optional[Tuple[str, Union[int, Tuple[int, int]]]]:
    """Parse ``None``, ``640`` (max side) or ``960x540`` (exact W x H)."""
    if spec is None:
        return None
    text = str(spec).strip().lower()
    if text in ("", "none", "off", "native", "original", "0"):
        return None
    if "x" in text:
        parts = text.split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid --resize value {spec!r}; expected e.g. 960x540.")
        try:
            width, height = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"Invalid --resize value {spec!r}; expected e.g. 960x540."
            ) from exc
        if width < 16 or height < 16:
            raise ValueError("--resize width and height must be >= 16.")
        return ("exact", (width, height))
    try:
        max_side = int(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --resize value {spec!r}; use an integer max side or WxH."
        ) from exc
    if max_side < 16:
        raise ValueError("--resize max side must be >= 16.")
    return ("max_side", max_side)


def normalize_resize_spec(spec: Optional[str]) -> Optional[str]:
    parsed = parse_resize_spec(spec)
    if parsed is None:
        return None
    mode, value = parsed
    if mode == "exact":
        width, height = value  # type: ignore[misc]
        return f"{width}x{height}"
    return str(value)


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def resize_frame(frame: Any, spec: Optional[str]) -> Any:
    """Resize a BGR/grayscale frame according to :func:`parse_resize_spec`."""
    parsed = parse_resize_spec(spec)
    if parsed is None or frame is None:
        return frame
    import cv2

    height, width = int(frame.shape[0]), int(frame.shape[1])
    mode, value = parsed
    if mode == "exact":
        target_w, target_h = value  # type: ignore[misc]
    else:
        max_side = int(value)  # type: ignore[arg-type]
        scale = min(1.0, max_side / float(max(width, height)))
        if scale >= 1.0:
            return frame
        target_w, target_h = _even(width * scale), _even(height * scale)
    if (target_w, target_h) == (width, height):
        return frame
    interpolation = cv2.INTER_AREA if target_w * target_h < width * height else cv2.INTER_LINEAR
    return cv2.resize(frame, (int(target_w), int(target_h)), interpolation=interpolation)


def path_stem(path: str | Path) -> str:
    return Path(path).stem or "video"


def append_output_video_suffix(path: str | Path, suffix: str) -> Path:
    """Append ``suffix`` before the extension of an output video path."""
    path = Path(path)
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


def safe_slug(value: str | Path, max_length: int = 48) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    if not text:
        text = "item"
    return text[:max_length]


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
