"""
kalman_jepa/predictors.py — Action-Conditioned Spatial Vision Transformer Dynamics Predictor.
"""

import torch
import torch.nn as nn


class SpatialViTPredictor(nn.Module):
    """
    Action-conditioned Spatial Vision Transformer predictor over spatial patch tokens (e.g. 8x8 = 64).
    Predicts nonlinear residual dynamics (delta_pos, delta_vel) jointly across all spatial tokens.
    """

    def __init__(
        self,
        in_token_dim: int,
        out_token_dim: int,
        action_dim: int = 2,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 3,
        n_patches: int = 64,
    ):
        super().__init__()
        self.n_patches = int(n_patches)
        self.in_proj = nn.Sequential(
            nn.Linear(in_token_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.act_proj = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, out_token_dim)
        nn.init.normal_(self.out_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_head.bias)

    def forward(self, patch_states: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patch_states: (B, N, in_token_dim)
            action:       (B, action_dim)
        Returns:
            delta:        (B, N, out_token_dim)
        """
        ae = self.act_proj(action).unsqueeze(1)
        h = self.in_proj(patch_states) + self.pos_emb + ae
        h = self.transformer(h)
        return self.out_head(self.out_norm(h))
