"""
kalman_jepa/sigreg.py — Exact Sketched Isotropic Gaussian Regularization (SIGReg)
from Balestriero & LeCun (LeJEPA, 2025).

Forces high-dimensional latent embeddings Z to match N(0, I) via random 1D
unit-sphere projections (Cramer-Wold) and the Epps-Pulley characteristic-function test.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SIGRegLoss(nn.Module):
    """
    Epps-Pulley Sketched Isotropic Gaussian Regularization (LeJEPA).
    L_SIGReg = E_{u ~ S^{D-1}} [ integral |phi_hat_{u^T z}(t) - exp(-t^2 / 2)|^2 exp(-t^2 / 2) dt ]
    """

    def __init__(self, n_slices: int = 128, n_knots: int = 17, t_max: float = 4.0):
        super().__init__()
        self.n_slices = int(n_slices)
        t_grid = torch.linspace(-t_max, t_max, n_knots)
        dt = float(t_grid[1] - t_grid[0])
        trap_w = torch.full_like(t_grid, dt)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5
        gauss_w = torch.exp(-0.5 * t_grid * t_grid)
        self.register_buffer("t_grid", t_grid)
        self.register_buffer("phi_target", gauss_w)
        self.register_buffer("quad_weights", trap_w * gauss_w)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim > 2:
            z = z.reshape(-1, z.shape[-1])
        n_samples, dim = z.shape
        if n_samples < 4:
            return z.new_tensor(0.0)

        u = torch.randn(dim, self.n_slices, device=z.device, dtype=z.dtype)
        u = F.normalize(u, dim=0)
        proj = z @ u  # (N, M)

        angles = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)
        phi_real = torch.cos(angles).mean(dim=0)
        phi_imag = torch.sin(angles).mean(dim=0)

        diff_sq = (phi_real - self.phi_target.view(1, -1)).pow(2) + phi_imag.pow(2)
        ep_per_slice = (diff_sq * self.quad_weights.view(1, -1)).sum(dim=-1)
        return ep_per_slice.mean()
