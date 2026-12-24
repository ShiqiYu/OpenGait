"""Reuse OpenGait's SkeletonGait++ model, configs, preprocessing and metric.

OpenGait's normal entry point initializes DDP and builds a dataset loader in
``BaseModel.__init__``.  The demo does not need any of that: it only needs the
network architecture, the evaluator transform, and the documented embedding
distance.  This module creates the existing ``SkeletonGaitPP`` class without
touching the original OpenGait source files.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
OPANGAIT_DIR = REPO_ROOT / "opengait"
HEATMAP_PRETREATMENT_PATH = REPO_ROOT / "datasets" / "pretreatment_heatmap.py"
DEFAULT_HEATMAP_CONFIG = REPO_ROOT / "configs" / "skeletongait" / "pretreatment_heatmap.yaml"

# Official SUSTech1K SkeletonGait++ checkpoint linked from docs/1.model_zoo.md.
SUSTECH1K_CHECKPOINT_URL = (
    "https://huggingface.co/opengait/OpenGait/resolve/main/"
    "SUSTech1K/SkeletonGaitPP/SkeletonGaitPP/checkpoints/"
    "SkeletonGaitPP_30_DA-50000.pt"
)

# Official GREW SkeletonGait++ checkpoint linked from docs/1.1.skeleton_model_zoo.md.
# It is commonly saved locally as ``SkeletonGaitPP-180000.pt``.
GREW_CHECKPOINT_URL = (
    "https://huggingface.co/opengait/OpenGait/resolve/main/"
    "GREW/DeepGaitV2/SkeletonGait/checkpoints/"
    "SkeletonGait-180000.pt"
)

_SKELETON_GAIT_PP_CLASS = None
_HEATMAP_MODULE = None


def ensure_opengait_on_path() -> None:
    """Make OpenGait's top-level imports (``utils``, ``data``, ``modeling``) work."""
    path = str(OPANGAIT_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a SkeletonGait++ YAML config, filling in OpenGait defaults."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as stream:
        user_cfg = yaml.safe_load(stream) or {}

    default_path = REPO_ROOT / "configs" / "default.yaml"
    default_cfg: Dict[str, Any] = {}
    if default_path.is_file():
        with open(default_path, "r") as stream:
            default_cfg = yaml.safe_load(stream) or {}

    return _deep_merge(default_cfg, user_cfg)


def load_heatmap_preprocessing_module():
    """Load ``datasets/pretreatment_heatmap.py`` exactly as OpenGait uses it."""
    global _HEATMAP_MODULE
    if _HEATMAP_MODULE is not None:
        return _HEATMAP_MODULE

    path = HEATMAP_PRETREATMENT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Heatmap preprocessing module not found: {path}")

    module_name = "gait_demo_opengait_pretreatment_heatmap"
    if module_name in sys.modules:
        _HEATMAP_MODULE = sys.modules[module_name]
        return _HEATMAP_MODULE

    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load heatmap preprocessing module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _HEATMAP_MODULE = module
    return module


def _load_skeletongaitpp_class():
    """Import SkeletonGait++ without executing ``models/__init__.py``.

    ``models/__init__.py`` eagerly imports every model in OpenGait, including
    optional ones with extra dependencies.  The demo only needs SkeletonGait++,
    so we register a lightweight ``modeling.models`` package and load just
    ``skeletongait++.py``.  The loaded class is the unmodified OpenGait class.
    """
    global _SKELETON_GAIT_PP_CLASS
    if _SKELETON_GAIT_PP_CLASS is not None:
        return _SKELETON_GAIT_PP_CLASS

    ensure_opengait_on_path()
    import modeling  # noqa: F401  (OpenGait namespace package)

    if "modeling.models" not in sys.modules:
        models_pkg = types.ModuleType("modeling.models")
        models_pkg.__path__ = [str(OPANGAIT_DIR / "modeling" / "models")]
        sys.modules["modeling.models"] = models_pkg
        setattr(modeling, "models", models_pkg)

    module_name = "modeling.models.skeletongaitpp"
    module = sys.modules.get(module_name)
    if module is None:
        file_path = OPANGAIT_DIR / "modeling" / "models" / "skeletongait++.py"
        if not file_path.is_file():
            raise FileNotFoundError(f"SkeletonGait++ model file not found: {file_path}")
        spec = importlib.util.spec_from_file_location(module_name, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load SkeletonGait++ model from {file_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    _SKELETON_GAIT_PP_CLASS = module.SkeletonGaitPP
    return _SKELETON_GAIT_PP_CLASS


def build_evaluator_transform(config: Dict[str, Any]):
    """Build the transform configured in ``evaluator_cfg.transform``."""
    ensure_opengait_on_path()
    from data.transform import BaseSilCuttingTransform, get_transform

    trf_cfg = config.get("evaluator_cfg", {}).get("transform")
    if trf_cfg is None:
        return BaseSilCuttingTransform()

    if isinstance(trf_cfg, list):
        transforms = [get_transform(cfg) for cfg in trf_cfg]
        if not transforms:
            return BaseSilCuttingTransform()
        if len(transforms) == 1:
            return transforms[0]

        def _composed(x):
            for trf in transforms:
                x = trf(x)
            return x

        return _composed

    return get_transform(trf_cfg)


def _extract_state_dict(checkpoint: Any, checkpoint_path: Path) -> Dict[str, Any]:
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unexpected checkpoint format in {checkpoint_path}")
    if state_dict and all(k.startswith("module.") for k in state_dict):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def load_checkpoint_state_dict(checkpoint_path: str | Path) -> Dict[str, Any]:
    path = Path(checkpoint_path)
    try:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        # Older torch versions do not support weights_only.
        checkpoint = torch.load(str(path), map_location="cpu")
    return _extract_state_dict(checkpoint, path)


def _count_blocks(state_dict: Dict[str, Any], pattern: str) -> int:
    indices = set()
    regex = re.compile(pattern)
    for key in state_dict:
        match = regex.match(key)
        if match:
            indices.add(int(match.group(1)))
    return (max(indices) + 1) if indices else 0


def infer_checkpoint_architecture(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Infer SkeletonGait++ model_cfg fields from checkpoint tensor shapes/keys."""
    if "FCs.fc_bin" not in state_dict or "BNNecks.fc_bin" not in state_dict:
        raise ValueError(
            "Checkpoint does not look like a SkeletonGait++ checkpoint "
            "(missing FCs.fc_bin / BNNecks.fc_bin)."
        )
    fcs_shape = state_dict["FCs.fc_bin"].shape
    bn_shape = state_dict["BNNecks.fc_bin"].shape
    if len(fcs_shape) != 3 or len(bn_shape) != 3:
        raise ValueError("Unexpected SkeletonGait++ checkpoint parameter shapes.")
    in_channels = int(fcs_shape[1])
    if in_channels % 256 != 0:
        raise ValueError(f"Unexpected FCs.fc_bin shape: {tuple(fcs_shape)}")
    backbone_c = in_channels // 256
    blocks = [
        _count_blocks(state_dict, r"^sil_layer1\.forward_block\.(\d+)\."),
        _count_blocks(state_dict, r"^layer2\.(\d+)\."),
        _count_blocks(state_dict, r"^layer3\.(\d+)\."),
        _count_blocks(state_dict, r"^layer4\.(\d+)\."),
    ]
    return {
        "backbone_c": backbone_c,
        "blocks": blocks,
        "class_num": int(bn_shape[2]),
    }


def find_matching_config(state_dict: Dict[str, Any]) -> Optional[Path]:
    """Find the SkeletonGait++ YAML config whose architecture matches a checkpoint."""
    try:
        signature = infer_checkpoint_architecture(state_dict)
    except ValueError:
        return None
    config_dir = REPO_ROOT / "configs" / "skeletongait"
    matches: List[Path] = []
    for path in sorted(config_dir.glob("skeletongait++_*.yaml")):
        try:
            with open(path, "r") as stream:
                cfg = yaml.safe_load(stream) or {}
        except Exception:
            continue
        model_cfg = cfg.get("model_cfg", {})
        if model_cfg.get("model") != "SkeletonGaitPP":
            continue
        backbone = model_cfg.get("Backbone", {})
        blocks = [int(value) for value in backbone.get("blocks", [])]
        backbone_c = int(backbone.get("C", 0))
        class_num = int(
            model_cfg.get("SeparateBNNecks", {}).get("class_num", 0)
        )
        if (
            blocks == signature["blocks"]
            and backbone_c == signature["backbone_c"]
            and class_num == signature["class_num"]
        ):
            matches.append(path)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        logger.warning(
            "Multiple SkeletonGait++ configs match the checkpoint architecture: %s",
            ", ".join(str(path.name) for path in matches),
        )
        return matches[0]
    return None


def resolve_torch_device(device: Optional[str]) -> torch.device:
    name = "auto" if device is None else str(device).strip()
    if name.lower() in ("", "auto"):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if name.lower().startswith("cuda"):
        if not torch.cuda.is_available():
            logger.warning("CUDA requested but is not available; falling back to CPU.")
            return torch.device("cpu")
        return torch.device(name)
    return torch.device(name)


class SkeletonGaitPPInference:
    """Thin inference wrapper around the original OpenGait SkeletonGaitPP."""

    def __init__(
        self,
        config_path: Optional[str | Path],
        checkpoint_path: str | Path,
        device: Optional[str] = "auto",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}\n"
                "Download the SkeletonGait++ checkpoint (see docs/demo.md), for example:\n"
                f"  python scripts/download_demo_assets.py --preset grew --checkpoint {self.checkpoint_path}"
            )

        state_dict = load_checkpoint_state_dict(self.checkpoint_path)
        if config_path is None:
            matched = find_matching_config(state_dict)
            if matched is None:
                signature = infer_checkpoint_architecture(state_dict)
                raise ValueError(
                    "Could not infer a matching SkeletonGait++ config for "
                    f"{self.checkpoint_path} (architecture: {signature}). "
                    "Pass --config with a matching configs/skeletongait/*.yaml file."
                )
            self.config_path = matched
            logger.info(
                "Auto-selected config matching checkpoint architecture: %s",
                self.config_path,
            )
        else:
            self.config_path = Path(config_path)
        self.config = load_config(self.config_path)

        model_cfg = self.config.get("model_cfg", {})
        model_name = model_cfg.get("model")
        if model_name != "SkeletonGaitPP":
            raise ValueError(
                "The demo expects a SkeletonGait++ config with "
                f"model_cfg.model == 'SkeletonGaitPP', got {model_name!r} "
                f"in {self.config_path}."
            )

        evaluator_cfg = self.config.get("evaluator_cfg", {})
        self.metric = str(evaluator_cfg.get("metric", "euc")).lower()
        if self.metric not in ("euc", "cos"):
            raise ValueError(f"Unsupported evaluator metric {self.metric!r}; expected 'euc' or 'cos'.")

        self.device = resolve_torch_device(device)
        logger.info("Loading SkeletonGait++ from %s", self.config_path)
        logger.info("Checkpoint: %s", self.checkpoint_path)
        logger.info("Inference device: %s | metric: %s", self.device, self.metric)

        model_cls = _load_skeletongaitpp_class()
        # BaseModel.__init__ is tied to DDP and dataset loading.  Initialize only
        # the nn.Module state and call the original build_network() instead.
        model = model_cls.__new__(model_cls)
        nn.Module.__init__(model)
        model.build_network(model_cfg)

        strict = bool(evaluator_cfg.get("restore_ckpt_strict", True))
        try:
            model.load_state_dict(state_dict, strict=strict)
        except RuntimeError as exc:
            suggestion = find_matching_config(state_dict)
            hint = (
                f" Matching config for this checkpoint: {suggestion}."
                if suggestion is not None
                else ""
            )
            raise RuntimeError(
                "Failed to load the checkpoint into SkeletonGaitPP.  Make sure the "
                "config architecture matches the checkpoint."
                f"{hint} You can also omit --config to auto-select the matching "
                "config from configs/skeletongait/.\n"
                f"Original error: {exc}"
            ) from exc

        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.to(self.device)
        model.eval()

        self.model = model
        self.transform = build_evaluator_transform(self.config)
        self.use_amp = bool(evaluator_cfg.get("enable_float16", False)) and self.device.type == "cuda"
        self.embedding_shape: Optional[Tuple[int, int]] = None
        logger.info(
            "SkeletonGait++ ready (blocks=%s, C=%s, class_num=%s)",
            model_cfg.get("Backbone", {}).get("blocks"),
            model_cfg.get("Backbone", {}).get("C"),
            model_cfg.get("SeparateBNNecks", {}).get("class_num"),
        )

    def embed(self, sequence: np.ndarray) -> np.ndarray:
        """Extract one gait embedding from a prepared ``[T, 3, H, W]`` sequence.

        SkeletonGait++'s ``forward`` receives OpenGait's collated tensor layout
        ``[N, T, 3, H, W]`` (transposed to ``[N, 3, T, H, W]`` inside forward)
        plus ``seqL``.  For a single sequence ``N=1`` and ``seqL=[[T]]``.
        The returned embedding has shape ``[C, 16]`` (HPM bins).
        """
        arr = np.ascontiguousarray(sequence, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != 3:
            raise ValueError(
                f"Expected prepared gait sequence with shape [T, 3, H, W], got {arr.shape}"
            )
        num_frames = int(arr.shape[0])
        if num_frames <= 0:
            raise ValueError("Cannot extract an embedding from an empty sequence.")

        x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        seq_len = torch.tensor([[num_frames]], dtype=torch.int32, device=self.device)
        labels = torch.zeros(1, dtype=torch.long, device=self.device)

        try:
            with torch.inference_mode():
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.use_amp,
                ):
                    retval = self.model([[x], labels, None, None, seq_len])
                    embedding = retval["inference_feat"]["embeddings"]
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device.type == "cuda":
                torch.cuda.empty_cache()
                raise MemoryError(
                    f"CUDA out of memory while extracting an embedding for {num_frames} "
                    "frames. Reduce --max-embed-frames and try again."
                ) from exc
            raise

        emb = embedding.float().squeeze(0).cpu().numpy()
        if not np.isfinite(emb).all():
            raise RuntimeError("SkeletonGait++ produced a non-finite embedding.")
        self.embedding_shape = (int(emb.shape[0]), int(emb.shape[1]))
        return emb.astype(np.float32)

    def embed_window_embeddings(
        self, sequence: np.ndarray, max_frames: int
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
        """Embed overlapping windows spanning a sequence.

        Returns the per-window embeddings (unaggregated) and their frame
        ranges.  Callers can average them and/or compare against individual
        gallery windows.
        """
        total = int(sequence.shape[0])
        if max_frames <= 0 or total <= max_frames:
            return [self.embed(sequence)], [(0, total)]

        stride = max(1, max_frames // 2)
        starts = list(range(0, total - max_frames + 1, stride))
        last_start = total - max_frames
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
        windows = [(start, start + max_frames) for start in starts]
        embeddings = [self.embed(sequence[start:end]) for start, end in windows]
        return embeddings, windows

    def embed_windows(
        self, sequence: np.ndarray, max_frames: int
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Extract and temporally aggregate embeddings for long tracks.

        Long tracks are split into overlapping windows of at most
        ``max_frames`` frames; the per-window embeddings are averaged.  This
        avoids unbounded GPU memory use and provides temporal aggregation
        over the whole track.
        """
        embeddings, windows = self.embed_window_embeddings(sequence, max_frames)
        if len(embeddings) == 1:
            return embeddings[0], windows
        aggregated = np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)
        return aggregated, windows

    def compute_distances(self, probe_embedding: np.ndarray, gallery_embeddings: np.ndarray) -> np.ndarray:
        """Same per-bin metric as OpenGait's ``evaluation/metric.py:cuda_dist``.

        ``metric == 'euc'``: mean over the 16 HPM bins of per-bin Euclidean
        distance.  ``metric == 'cos'``: 1 - mean per-bin cosine similarity.
        In both cases lower values mean a closer match.
        """
        probe = torch.as_tensor(
            np.asarray(probe_embedding, dtype=np.float32), device=self.device
        )
        gallery = torch.as_tensor(
            np.asarray(gallery_embeddings, dtype=np.float32), device=self.device
        )
        if probe.ndim == 2:
            probe = probe.unsqueeze(0)
        if gallery.ndim == 2:
            gallery = gallery.unsqueeze(0)
        if probe.ndim != 3 or gallery.ndim != 3:
            raise ValueError(
                f"Expected [C, P] probe and [N, C, P] gallery embeddings, got "
                f"{tuple(probe.shape)} and {tuple(gallery.shape)}"
            )
        if probe.shape[1:] != gallery.shape[1:]:
            raise ValueError(
                f"Embedding shape mismatch: probe {tuple(probe.shape)}, "
                f"gallery {tuple(gallery.shape)}"
            )

        if self.metric == "cos":
            probe = F.normalize(probe, p=2, dim=1)
            gallery = F.normalize(gallery, p=2, dim=1)

        num_bins = probe.size(2)
        num_probe = probe.size(0)
        num_gallery = gallery.size(0)
        dist = torch.zeros(num_probe, num_gallery, device=self.device, dtype=torch.float32)
        for index in range(num_bins):
            x_bin = probe[:, :, index]
            y_bin = gallery[:, :, index]
            if self.metric == "cos":
                dist += torch.matmul(x_bin, y_bin.transpose(0, 1))
            else:
                squared = (
                    torch.sum(x_bin ** 2, dim=1).unsqueeze(1)
                    + torch.sum(y_bin ** 2, dim=1).unsqueeze(0)
                    - 2 * torch.matmul(x_bin, y_bin.transpose(0, 1))
                )
                dist += torch.sqrt(F.relu(squared))
        if self.metric == "cos":
            dist = 1.0 - dist / num_bins
        else:
            dist = dist / num_bins
        return dist.detach().cpu().numpy()
