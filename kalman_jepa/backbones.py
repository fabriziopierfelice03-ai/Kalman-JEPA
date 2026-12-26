"""
kalman_jepa/backbones.py — Backbone-Agnostic Frozen Vision Foundation Extractors.

Supports multiple frozen ViT families out-of-the-box via `timm`, producing a unified
spatial patch token grid `(B, grid_size^2, D)` plus 12D raw per-patch physical sensor stats:
  - "dinov2_vits14": Meta DINOv2 ViT-S/14 (22M, D=384, 16x16 -> 8x8)
  - "dinov2_vitb14": Meta DINOv2 ViT-B/14 (86M, D=768, 16x16 -> 8x8)
  - "siglip_vitb16": Google SigLIP ViT-B/16 (86M, D=768, 14x14 -> 8x8)
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONE_SPECS: Dict[str, Dict[str, object]] = {
    "dinov2_vits14": {
        "timm_name": "vit_small_patch14_dinov2.lvd142m",
        "img_size": 224,
        "token_dim": 384,
        "display_name": "DINOv2 ViT-S/14 (22M, 384D)",
    },
    "dinov2_vitb14": {
        "timm_name": "vit_base_patch14_dinov2.lvd142m",
        "img_size": 224,
        "token_dim": 768,
        "display_name": "DINOv2 ViT-B/14 (86M, 768D)",
    },
    "siglip_vitb16": {
        "timm_name": "vit_base_patch16_siglip_224",
        "img_size": 224,
        "token_dim": 768,
        "display_name": "SigLIP ViT-B/16 (86M, 768D)",
    },
}


class FrozenBackboneExtractor(nn.Module):
    """
    Unified frozen vision foundation model wrapper that extracts:
      1. Spatial patch tokens: (N, grid_size^2, D)
      2. Un-normalized per-patch 12D raw physical sensor stats: (N, grid_size^2, 12)
    """

    def __init__(
        self,
        backbone_name: str = "dinov2_vits14",
        device: torch.device = torch.device("cpu"),
        grid_size: int = 8,
        pretrained: bool = True,
    ):
        super().__init__()
        import timm
        from timm.data import resolve_model_data_config

        if backbone_name in BACKBONE_SPECS:
            spec = BACKBONE_SPECS[backbone_name]
            timm_name = str(spec["timm_name"])
            self.img_size = int(spec["img_size"])
            self.display_name = str(spec["display_name"])
        else:
            timm_name = backbone_name
            self.img_size = 224
            self.display_name = backbone_name

        self.backbone_name = backbone_name
        self.grid_size = int(grid_size)
        self.n_patches = self.grid_size * self.grid_size

        create_kwargs = {"pretrained": pretrained}
        if "siglip" not in timm_name:
            create_kwargs["img_size"] = self.img_size
        self.model = timm.create_model(timm_name, **create_kwargs).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.token_dim = int(getattr(self.model, "num_features", getattr(self.model, "embed_dim", 384)))
        self.num_prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 1 if "dinov2" in timm_name else 0))

        data_cfg = resolve_model_data_config(self.model)
        mean = data_cfg.get("mean", (0.485, 0.456, 0.406))
        std = data_cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1))

    @staticmethod
    def extract_patch_sensor_stats(rgb_224: torch.Tensor, grid_size: int = 8) -> torch.Tensor:
        """
        Extracts 12D raw un-normalized physical sensor statistics per (grid_size x grid_size) spatial cell.
        Args:
            rgb_224: (N, 3, H, W) float in [0, 1] (H, W divisible by grid_size; 224 -> 28x28 cells for grid=8)
        Returns:
            stats: (N, grid_size^2, 12):
                [ch_mean(3), ch_std(3), dx(1), dy(1), dx2(1), lum_min(1), lum_max(1), lum_rng(1)]
        """
        N, C, H, W = rgb_224.shape
        g = int(grid_size)
        if H % g != 0 or W % g != 0:
            H_new = (H // g) * g
            W_new = (W // g) * g
            rgb_224 = F.interpolate(rgb_224, size=(H_new, W_new), mode="bilinear", align_corners=False)
            H, W = H_new, W_new
        ph, pw = H // g, W // g
        n_p = g * g

        p = rgb_224.reshape(N, C, g, ph, g, pw).permute(0, 2, 4, 1, 3, 5).reshape(N, n_p, C, ph, pw)
        flat = p.reshape(N, n_p, C, ph * pw)
        ch_mean = flat.mean(dim=-1)
        ch_std = flat.std(dim=-1, unbiased=False)

        dx = (p[..., :, 1:] - p[..., :, :-1]).abs().mean(dim=(-1, -2, -3))
        dy = (p[..., 1:, :] - p[..., :-1, :]).abs().mean(dim=(-1, -2, -3))
        dx2 = (p[..., :, 2:] - 2.0 * p[..., :, 1:-1] + p[..., :, :-2]).abs().mean(dim=(-1, -2, -3))

        lum = flat.mean(dim=2)
        l_min = lum.min(dim=-1).values
        l_max = lum.max(dim=-1).values
        l_rng = l_max - l_min

        return torch.cat(
            [
                ch_mean,
                ch_std,
                dx.unsqueeze(-1),
                dy.unsqueeze(-1),
                dx2.unsqueeze(-1),
                l_min.unsqueeze(-1),
                l_max.unsqueeze(-1),
                l_rng.unsqueeze(-1),
            ],
            dim=-1,
        )

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            rgb: (N, 3, H, W) float in [0, 1]
        Returns:
            tokens:  (N, grid_size^2, token_dim)
            p_stats: (N, grid_size^2, 12)
        """
        if rgb.shape[-1] != self.img_size or rgb.shape[-2] != self.img_size:
            rgb_in = F.interpolate(rgb, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        else:
            rgb_in = rgb

        p_stats = self.extract_patch_sensor_stats(rgb_in, grid_size=self.grid_size)
        x_norm = (rgb_in - self.mean) / self.std

        is_cuda = rgb.device.type == "cuda"
        has_native_bf16 = is_cuda and torch.cuda.get_device_capability(rgb.device)[0] >= 8
        amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=is_cuda):
            feats = self.model.forward_features(x_norm)

        if feats.ndim == 4:
            # CNN or NHWC/NCHW feature map
            if feats.shape[1] == self.token_dim:
                spatial = feats.float()
            else:
                spatial = feats.float().permute(0, 3, 1, 2)
        else:
            # ViT sequence: (N, num_prefix + H*W, D)
            spatial_toks = feats[:, self.num_prefix_tokens :, :].float()
            n_tok = spatial_toks.shape[1]
            hw = int(math.isqrt(n_tok))
            if hw * hw != n_tok:
                # Fallback in case register tokens are present
                hw = int(math.isqrt(n_tok))
                spatial_toks = spatial_toks[:, -hw * hw :, :]
            spatial = spatial_toks.reshape(-1, hw, hw, self.token_dim).permute(0, 3, 1, 2)

        pooled = F.adaptive_avg_pool2d(spatial, (self.grid_size, self.grid_size))
        tokens = pooled.permute(0, 2, 3, 1).reshape(-1, self.n_patches, self.token_dim)
        return tokens, p_stats
