from collections.abc import Mapping

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from .. import modules
from ..base_model import BaseModel


class _SupgaitEncoder(nn.Module):

    def __init__(self, model_cfg, build_backbone):
        super().__init__()
        cfg = model_cfg["backbone_cfg"]
        if cfg["type"] != "ResNet9":
            raise ValueError(f"Supgait requires ResNet9, got {cfg['type']!r}.")

        net = build_backbone(cfg)
        early = ["conv1", "bn1", "relu"]
        if net.maxpool_flag:
            early.append("maxpool")
        early.append("layer1")

        def stage(names):
            layers = nn.Sequential()
            for name in names:
                layers.add_module(name, getattr(net, name))
            return modules.SetBlockWrapper(layers)

        self.pre_rgb = stage(early)
        self.post_backbone = stage(["layer2", "layer3", "layer4"])

        self.FCs = modules.SeparateFCs(**model_cfg["SeparateFCs"])
        self.BNNecks = modules.SeparateBNNecks(**model_cfg["SeparateBNNecks"])
        self.TP = modules.PackSequenceWrapper(torch.max)
        self.HPP = modules.HorizontalPoolingPyramid(bin_num=model_cfg["bin_num"])

    def encode(self, x):
        return self.post_backbone(self.pre_rgb(x))

    def pool(self, x, seq_lens):
        features = self.TP(x, seq_lens, options={"dim": 2})[0]
        embeddings = self.FCs(self.HPP(features))
        _, logits = self.BNNecks(embeddings)
        return embeddings, logits

    def forward(self, x, seq_lens):
        return self.pool(self.encode(x), seq_lens)


class _SupgaitStream(nn.Module):

    def __init__(self, model_cfg, num_groups, build_backbone):
        super().__init__()
        self.num_FPN = num_groups
        self.Gait = _SupgaitEncoder(model_cfg, build_backbone)

    def test_1(self, x):
        groups = x.chunk(self.num_FPN, dim=1)
        return torch.cat([self.Gait.encode(group) for group in groups], dim=1)

    def test_2(self, x, seq_lens):
        embeddings, logits = [], []
        for group in x.chunk(self.num_FPN, dim=1):
            embedding, scores = self.Gait.pool(group, seq_lens)
            embeddings.append(embedding)
            logits.append(scores)
        return embeddings, logits

    def forward(self, x, seq_lens):
        return self.test_2(self.test_1(x), seq_lens)


def rgb_valid_mask_from_denorm(rgb, thr=2.0, ratio=0.01):
    foreground = (rgb.amax(dim=1) > thr).float()
    rows = foreground.mean(dim=2) > ratio
    cols = foreground.mean(dim=1) > ratio

    def enclosed(active):
        return active.cumsum(dim=1).bool() & active.flip(1).cumsum(dim=1).flip(1).bool()

    valid = enclosed(rows).unsqueeze(2) & enclosed(cols).unsqueeze(1)
    return valid.unsqueeze(1).to(rgb.dtype)


class Supgait(BaseModel):

    _STAGE1_BRANCHES = (
        "Sils_Branch1_list",
        "Sils_Branch2_list",
        "Sils_Head_list",
        "Parsing_Branch1_list",
        "Parsing_Branch2_list",
    )

    def build_network(self, model_cfg):
        self.pretrained_lvm = model_cfg["pretrained_lvm"]
        self.pretrained_stage1 = model_cfg["pretrained_stage1"]
        self.image_size = model_cfg["image_size"]
        self.sils_size = model_cfg["sils_size"]
        self.f4_dim = model_cfg["source_dim"]
        self.num_unknown = model_cfg["num_unknown"]
        self.num_sils = model_cfg["num_sils"]
        self.num_parsing = model_cfg["num_parsing"]
        self.sils_dim = 2

        self.total_layer_num = model_cfg["total_layer_num"]
        self.group_layer_num = model_cfg["group_layer_num"]
        if self.group_layer_num <= 0 or self.total_layer_num % self.group_layer_num:
            raise ValueError("group_layer_num must be a positive divisor of total_layer_num")
        self.num_FPN = self.total_layer_num // self.group_layer_num
        self.fc_dim = self.f4_dim * self.group_layer_num

        self.Gait_Net = _SupgaitStream(model_cfg, self.num_FPN, self.get_backbone)
        self.Sils_Net = _SupgaitStream(model_cfg, self.num_FPN, self.get_backbone)
        self.Parsing_Net = _SupgaitStream(model_cfg, self.num_FPN, self.get_backbone)

        self.Sils_Branch1_list, self.Sils_Branch2_list = self._build_branch(self.num_sils)
        self.Sils_Head_list = nn.ModuleList(
            nn.Sequential(
                nn.Upsample(
                    scale_factor=self.sils_size // (self.image_size // 14),
                    mode="bilinear",
                    align_corners=False,
                ),
                nn.Conv2d(self.num_sils, self.sils_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.sils_dim),
                nn.Softmax(dim=1),
            )
            for _ in range(self.num_FPN)
        )
        self.Parsing_Branch1_list, self.Parsing_Branch2_list = self._build_branch(self.num_parsing)

        self.HumanSpace_Conv_sils = self._build_projection()
        self.HumanSpace_Conv_parsing = self._build_projection()
        self.HumanSpace_Conv = self._build_projection()

    def _build_branch(self, channels):
        """Build independent stage-one encoders and decoders for each layer group."""
        hidden = self.fc_dim // 2
        encoders = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(self.fc_dim, hidden, kernel_size=1),
                nn.BatchNorm2d(hidden),
                nn.GELU(),
                nn.Conv2d(hidden, channels, kernel_size=1),
                nn.BatchNorm2d(channels),
                nn.GELU(),
            )
            for _ in range(self.num_FPN)
        )
        decoders = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, hidden, kernel_size=1),
                nn.BatchNorm2d(hidden),
                nn.GELU(),
                nn.Conv2d(hidden, self.fc_dim, kernel_size=1),
            )
            for _ in range(self.num_FPN)
        )
        return encoders, decoders

    def _build_projection(self):
        hidden = self.fc_dim // 4
        return nn.ModuleList(
            nn.Sequential(
                nn.BatchNorm2d(self.fc_dim, affine=False),
                nn.Conv2d(self.fc_dim, hidden, kernel_size=1),
                nn.BatchNorm2d(hidden, affine=False),
                nn.GELU(),
                nn.Conv2d(hidden, self.num_unknown, kernel_size=1),
                nn.Upsample(
                    size=(2 * self.sils_size, self.sils_size),
                    mode="bilinear",
                    align_corners=False,
                ),
                nn.BatchNorm2d(self.num_unknown, affine=False),
                nn.Sigmoid(),
            )
            for _ in range(self.num_FPN)
        )

    def load_pretrained_stage1(self, ckpt_path):
        """Load the shared branches and, if present, the complete DINOv2 backbone."""
        if not ckpt_path or ckpt_path == "your_path":
            raise ValueError("Set model_cfg.pretrained_stage1 to a Supgait_pretrain checkpoint.")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Expected a stage-one checkpoint at {ckpt_path}.")
        state = checkpoint.get("model", checkpoint)
        if not isinstance(state, Mapping) or not state or not all(isinstance(k, str) for k in state):
            raise ValueError(f"Expected a non-empty stage-one state dict at {ckpt_path}.")
        if all(k.startswith("module.") for k in state):
            state = {k[len("module."):]: v for k, v in state.items()}

        shared = nn.ModuleDict({name: getattr(self, name) for name in self._STAGE1_BRANCHES})
        if any(k.startswith("Backbone.") for k in state):
            shared["Backbone"] = self.Backbone
        state = {k: v for k, v in state.items() if not k.startswith("Parsing_Head_list.")}
        missing = shared.state_dict().keys() - state.keys()
        if missing:
            raise RuntimeError(f"Missing stage-one keys in {ckpt_path}: {sorted(missing)}")
        try:
            shared.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise RuntimeError(f"Incompatible stage-one checkpoint {ckpt_path}: {error}") from error
        self.msg_mgr.log_info(f"Loaded stage-one weights from {ckpt_path}")

    def init_DINOv2(self):
        from transformers import Dinov2Config, Dinov2Model

        config = Dinov2Config.from_pretrained(self.pretrained_lvm + "/config.json")
        self.Backbone = Dinov2Model.from_pretrained(self.pretrained_lvm, config=config).cpu()
        self.msg_mgr.log_info(f"Loaded DINOv2 from {self.pretrained_lvm}")

    @torch.no_grad()
    def count_gflops(self):
        from fvcore.nn import FlopCountAnalysis

        rgb = next(self.parameters()).new_zeros(1, 1, 3, 2 * self.image_size, self.image_size)
        inputs = ([rgb], None, None, None, None)
        modes = {module: module.training for module in self.modules()}
        deterministic_mode = torch.get_deterministic_debug_mode() if rgb.is_cuda else 0
        try:
            if deterministic_mode:
                torch.set_deterministic_debug_mode(0)
            self.eval()
            return FlopCountAnalysis(self, (inputs,)).total() / 1e9
        finally:
            if deterministic_mode:
                torch.set_deterministic_debug_mode(deterministic_mode)
            for module, training in modes.items():
                module.training = training

    def init_parameters(self):
        super().init_parameters()
        self.init_DINOv2()

        self.Backbone.eval().requires_grad_(False)
        self.load_pretrained_stage1(self.pretrained_stage1)
        for name in self._STAGE1_BRANCHES:
            getattr(self, name).eval().requires_grad_(False)

        count = sum(p.numel() for p in self.parameters())
        self.msg_mgr.log_info(f"Total parameters: {count / 1e6:.5f}M")

    @staticmethod
    def preprocess(frames, image_size, mode="bilinear"):
        return F.interpolate(frames, (2 * image_size, image_size), mode=mode, align_corners=False)

    @staticmethod
    def min_max_norm(x):
        return (x - x.min()) / (x.max() - x.min())

    @staticmethod
    def keep_largest_cc_kornia(mask):
        """Keep the largest connected foreground component in each frame."""
        from kornia.contrib import connected_components

        foreground = (mask > 0.5).float()
        labels = connected_components(foreground).long()
        result = torch.zeros_like(foreground)
        for i, frame in enumerate(labels):
            counts = torch.bincount(frame.flatten())
            if counts.numel() <= 1:
                result[i] = foreground[i]
                continue
            counts[0] = 0
            result[i] = frame == counts.argmax()
        return result

    def _group_features(self, frames):
        layers = self.Backbone(frames, output_hidden_states=True).hidden_states[1:]
        tokens = F.layer_norm(torch.cat(layers, dim=-1), (self.f4_dim * len(layers),), eps=1e-6)
        features = rearrange(
            tokens[:, 1:],
            "b (h w) c -> b c h w",
            h=self.image_size // 7,
            w=self.image_size // 14,
        ).contiguous()

        layers = features.chunk(self.total_layer_num, dim=1)
        return [torch.cat(layers[i :: self.num_FPN], dim=1) for i in range(self.num_FPN)]

    def _normalize_branch(self, features):
        tokens = rearrange(features, "b c h w -> b (h w) c").contiguous()
        tokens = F.layer_norm(tokens, (self.fc_dim,), eps=1e-6)
        return rearrange(tokens, "b (h w) c -> b c h w", h=features.size(2)).contiguous()

    @torch.no_grad()
    def _extract_features(self, rgb):
        frames = self.preprocess(rgb, self.image_size)
        mean = torch.tensor([0.485 * 255, 0.456 * 255, 0.406 * 255], device=frames.device)
        std = torch.tensor([0.229 * 255, 0.224 * 255, 0.225 * 255], device=frames.device)
        rgb_denorm = frames * std.view(1, 3, 1, 1) + mean.view(1, 3, 1, 1)
        valid = self.preprocess(rgb_valid_mask_from_denorm(rgb_denorm, thr=8.0), self.sils_size)

        appearance = self._group_features(frames)
        silhouettes, parsing, predictions = [], [], []
        for i, features in enumerate(appearance):
            sils = self.Sils_Branch1_list[i](features)
            predictions.append(self.Sils_Head_list[i](sils))
            silhouettes.append(self._normalize_branch(self.Sils_Branch2_list[i](sils)))

            parts = self.Parsing_Branch1_list[i](features)
            parsing.append(self._normalize_branch(self.Parsing_Branch2_list[i](parts)))

        scores = torch.stack(predictions).mean(dim=0)
        mask = scores.argmax(dim=1, keepdim=True).float() * (valid > 0.5)
        mask = self.keep_largest_cc_kornia(mask)
        return appearance, silhouettes, parsing, mask

    @staticmethod
    def _encode_stream(features, projections, mask, network, batch_size):
        projected = torch.cat([layer(x) for layer, x in zip(projections, features)], dim=1)
        masked = projected * (mask > 0.5).to(projected)
        sequence = rearrange(masked, "(n s) c h w -> n c s h w", n=batch_size).contiguous()
        return network.test_1(sequence)

    @staticmethod
    def _pool_stream(network, chunks, seq_lens):
        embeddings, logits = network.test_2(torch.cat(chunks, dim=2), seq_lens)
        return torch.cat(embeddings, dim=-1), torch.cat(logits, dim=-1)

    def forward(self, inputs):
        ipts, labels, _, _, seq_lens = inputs
        rgb = ipts[0]
        batch_size, frames = rgb.shape[:2]
        sils_chunks, parsing_chunks, app_chunks = [], [], []

        for chunk in rgb.chunk(frames // 96 + 1, dim=1):
            images = rearrange(chunk, "n s c h w -> (n s) c h w").contiguous()
            appearance, silhouettes, parsing, mask = self._extract_features(images)
            sils_chunks.append(
                self._encode_stream(
                    silhouettes, self.HumanSpace_Conv_sils, mask, self.Sils_Net, batch_size
                )
            )
            parsing_chunks.append(
                self._encode_stream(
                    parsing, self.HumanSpace_Conv_parsing, mask, self.Parsing_Net, batch_size
                )
            )
            app_chunks.append(
                self._encode_stream(
                    appearance, self.HumanSpace_Conv, mask, self.Gait_Net, batch_size
                )
            )

        sils_emb, sils_logits = self._pool_stream(self.Sils_Net, sils_chunks, seq_lens)
        parsing_emb, parsing_logits = self._pool_stream(self.Parsing_Net, parsing_chunks, seq_lens)
        app_emb, app_logits = self._pool_stream(self.Gait_Net, app_chunks, seq_lens)

        embeddings = torch.cat([app_emb, sils_emb, parsing_emb], dim=-1)
        training_feat, visual_summary = {}, {}
        if self.training:
            logits = torch.cat([app_logits, sils_logits, parsing_logits], dim=-1)
            training_feat = {
                "triplet": {"embeddings": embeddings, "labels": labels},
                "softmax": {"logits": logits, "labels": labels},
            }
            visual_summary = {
                "image/rgb_img": images[:5].float(),
                "image/human_mask": self.min_max_norm(mask[:5].float()),
            }

        return {
            "training_feat": training_feat,
            "visual_summary": visual_summary,
            "inference_feat": {"embeddings": embeddings},
        }
