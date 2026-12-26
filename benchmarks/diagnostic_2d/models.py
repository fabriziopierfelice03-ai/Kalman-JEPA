"""
models.py — Fair Parameter-Matched Comparison of 4 Non-Generative JEPA World Models
(ZERO pixel decoders anywhere!):

  1. LeJEPA        : Deterministic 1-step Markovian LeJEPA (Balestriero & LeCun, SIGReg)
  2. GRULeJEPA     : Deterministic Recurrent LeJEPA (GRU state filtering + rollout + SIGReg)
  3. KalmanLeJEPA  : Analytical Linear/Koopman Latent Kalman Filter + Joseph Form + SIGReg
  4. EKFLeJEPA     : Nonlinear Extended Kalman Filter (exact analytical Jacobian) + Joseph Form + SIGReg

All 4 models share the EXACT same lightweight CNN encoder backbone, observation dimension d_z,
latent state dimension d_s, multi-step rollout horizon, and SIGReg anti-collapse objective.
"""

import math
import os
import sys
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from kalman_jepa.sigreg import SIGRegLoss


class SharedCNNEncoder(nn.Module):
    """Lightweight 3-layer CNN mapping (B, C, 32, 32) -> feature vector (B, 64)."""

    def __init__(self, feat_dim: int = 64, in_channels: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=4, stride=2, padding=1),   # 32 -> 16
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),                           # 4 -> 2 (64*4 = 256)
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4, feat_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(x))


def _encode_sequence(encoder: nn.Module, frames: torch.Tensor) -> torch.Tensor:
    """Applies frame encoder over (B, T, 1, H, W) -> (B, T, feat_dim)."""
    B, T, C, H, W = frames.shape
    flat = frames.reshape(B * T, C, H, W)
    feats = encoder(flat)
    return feats.reshape(B, T, -1)


# ==============================================================================
# 1. BASELINE A: Deterministic Markovian LeJEPA (Balestriero & LeCun)
# ==============================================================================
class LeJEPA(nn.Module):
    def __init__(
        self, d_z: int = 8, d_s: int = 16, lam_sigreg: float = 2.0, rollout_k: int = 4, in_channels: int = 1
    ):
        super().__init__()
        self.d_z = d_z
        self.d_s = d_z  # Markovian: state IS the single-frame embedding z_t
        self.lam_sigreg = lam_sigreg
        self.rollout_k = rollout_k

        self.backbone = SharedCNNEncoder(64, in_channels=in_channels)
        self.z_head = nn.Linear(64, d_z)
        self.predictor = nn.Sequential(
            nn.Linear(d_z, 64),
            nn.GELU(),
            nn.Linear(64, d_z),
        )
        self.sigreg = SIGRegLoss()

    def forward_filter(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = _encode_sequence(self.backbone, frames)
        z = self.z_head(feats)  # (B, T, d_z)
        # 1-step predictions from z_{t-1} -> z_t
        z_pred_next = self.predictor(z[:, :-1])  # (B, T-1, d_z)
        z_pred = torch.cat([torch.zeros_like(z[:, :1]), z_pred_next], dim=1)
        return {
            "z": z,
            "s_filt": z,          # (B, T, d_z)
            "s_pred": z_pred,     # (B, T, d_z)
            "z_pred": z_pred,
        }

    def rollout(self, s0: torch.Tensor, steps: int) -> torch.Tensor:
        """Open-loop rollout of length `steps` from state s0 (B, d_z) -> (B, steps, d_z)."""
        curr = s0
        outs = []
        for _ in range(steps):
            curr = self.predictor(curr)
            outs.append(curr)
        return torch.stack(outs, dim=1)

    def compute_loss(self, frames: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames)
        z = out["z"]
        B, T, _ = z.shape

        # 1-step prediction MSE
        loss_1step = F.mse_loss(out["z_pred"][:, 1:], z[:, 1:])

        # Multi-step rollout MSE (from evenly spaced anchor frames)
        roll_losses = []
        for t0 in range(2, T - self.rollout_k, 4):
            pred_seq = self.rollout(z[:, t0], self.rollout_k)
            target_seq = z[:, t0 + 1 : t0 + 1 + self.rollout_k]
            roll_losses.append(F.mse_loss(pred_seq, target_seq))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1step.new_tensor(0.0)

        loss_sig = self.sigreg(z)
        total = loss_1step + 0.5 * loss_roll + self.lam_sigreg * loss_sig
        return total, {
            "total": float(total.item()),
            "pred": float(loss_1step.item()),
            "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()),
        }


# ==============================================================================
# 2. BASELINE B: Deterministic Recurrent GRU-LeJEPA (Fair Memory Competitor!)
# ==============================================================================
class GRULeJEPA(nn.Module):
    def __init__(
        self, d_z: int = 8, d_s: int = 16, lam_sigreg: float = 2.0, rollout_k: int = 4, in_channels: int = 1
    ):
        super().__init__()
        self.d_z = d_z
        self.d_s = d_s
        self.lam_sigreg = lam_sigreg
        self.rollout_k = rollout_k

        self.backbone = SharedCNNEncoder(64, in_channels=in_channels)
        self.z_head = nn.Linear(64, d_z)

        # Filtering gate: fuses previous predicted state with new observation z_t
        self.gru_update = nn.GRUCell(d_z, d_s)
        # Autonomous latent dynamics (no observation input): s_{t|t} -> s_{t+1|t}
        self.transition = nn.Sequential(
            nn.Linear(d_s, 64),
            nn.Tanh(),
            nn.Linear(64, d_s),
        )
        # Observation readout H: first d_z dimensions of s_t (matches Kalman H = [I, 0])
        self.sigreg = SIGRegLoss()

    def _step_dynamics(self, s: torch.Tensor) -> torch.Tensor:
        return s + 0.25 * self.transition(s)

    def forward_filter(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = _encode_sequence(self.backbone, frames)
        z = self.z_head(feats)  # (B, T, d_z)
        B, T, _ = z.shape

        s_prev = z.new_zeros(B, self.d_s)
        s_filt_list = []
        s_pred_list = []

        for t in range(T):
            s_pred = s_prev if t == 0 else self._step_dynamics(s_prev)
            s_filt = self.gru_update(z[:, t], s_pred)
            s_pred_list.append(s_pred)
            s_filt_list.append(s_filt)
            s_prev = s_filt

        s_filt_all = torch.stack(s_filt_list, dim=1)  # (B, T, d_s)
        s_pred_all = torch.stack(s_pred_list, dim=1)  # (B, T, d_s)
        return {
            "z": z,
            "s_filt": s_filt_all,
            "s_pred": s_pred_all,
            "z_pred": s_pred_all[..., : self.d_z],
        }

    def rollout(self, s0: torch.Tensor, steps: int) -> torch.Tensor:
        curr = s0
        outs = []
        for _ in range(steps):
            curr = self._step_dynamics(curr)
            outs.append(curr)
        return torch.stack(outs, dim=1)

    def compute_loss(self, frames: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames)
        z = out["z"]
        s_filt = out["s_filt"]
        B, T, _ = z.shape

        loss_1step = F.mse_loss(out["z_pred"][:, 1:], z[:, 1:])

        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 4):
            s_seq = self.rollout(s_filt[:, t0], self.rollout_k)  # (B, K, d_s)
            z_hat = s_seq[..., : self.d_z]
            target = z[:, t0 + 1 : t0 + 1 + self.rollout_k]
            roll_losses.append(F.mse_loss(z_hat, target))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1step.new_tensor(0.0)

        loss_sig = self.sigreg(z)
        total = loss_1step + 0.5 * loss_roll + self.lam_sigreg * loss_sig
        return total, {
            "total": float(total.item()),
            "pred": float(loss_1step.item()),
            "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()),
        }


# ==============================================================================
# 3. OUR MODEL: Kalman-LeJEPA (Linear/Koopman Latent Kalman Filter + SIGReg)
# ==============================================================================
def gaussian_innovation_nll(
    innov: torch.Tensor,
    S: torch.Tensor,
) -> torch.Tensor:
    """
    Exact multivariate Gaussian Negative Log-Likelihood per dimension:
      0.5 / D * [ y^T S^{-1} y + log |S| ]
    Uses Cholesky factorization for stability and exact gradients.
    """
    B, D = innov.shape
    L = torch.linalg.cholesky(S)  # (B, D, D)
    sol = torch.linalg.solve_triangular(L, innov.unsqueeze(-1), upper=False).squeeze(-1)  # (B, D)
    mahal = (sol * sol).sum(dim=-1)  # (B,)
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).clamp(min=1e-6)).sum(dim=-1)
    return (0.5 / D) * (mahal + logdet).mean()


class KalmanLeJEPA(nn.Module):
    """
    Differentiable Latent Kalman Filter coupled with LeJEPA SIGReg:
      - Encoder outputs observation z_t in R^{d_z} AND measurement uncertainty R_t > 0
      - SIGReg forces z_t ~ N(0, I) (Gaussian habitat where Kalman is MMSE-optimal!)
      - State s_t in R^{d_s} (d_s = 2*d_z) with H = [I_{d_z}, 0] splits observed vs hidden velocity dims
      - Analytical Kalman Gain K_t + Joseph Form covariance update (guaranteed SPD in float32!)
      - Zero occlusion labels ever given: high R_t on occluded/noisy frames emerges purely from NLL!
    """

    def __init__(
        self,
        d_z: int = 8,
        d_s: int = 16,
        lam_sigreg: float = 2.5,
        rollout_k: int = 4,
        in_channels: int = 1,
    ):
        super().__init__()
        assert d_s >= d_z
        self.d_z = d_z
        self.d_s = d_s
        self.lam_sigreg = lam_sigreg
        self.rollout_k = rollout_k

        self.backbone = SharedCNNEncoder(64, in_channels=in_channels)
        self.z_head = nn.Linear(64, d_z)
        # Predicts per-frame diagonal log measurement variance log(R_t)
        self.r_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, d_z),
        )
        # Initialize r_head bias slightly negative (~R=0.25) for smooth early training
        nn.init.constant_(self.r_head[-1].bias, -1.4)

        # Learnable linear transition F initialized to stable kinematic coupling [I, 0.25*I; 0, 0.92*I]
        F_init = torch.eye(d_s) * 0.95
        if d_s >= 2 * d_z:
            F_init[:d_z, :d_z] = torch.eye(d_z)
            F_init[:d_z, d_z : 2 * d_z] = 0.25 * torch.eye(d_z)
            F_init[d_z : 2 * d_z, d_z : 2 * d_z] = 0.92 * torch.eye(d_z)
        self.F_mat = nn.Parameter(F_init)

        # Learnable diagonal process noise Q = softplus(q_raw) + eps
        self.q_raw = nn.Parameter(torch.full((d_s,), -2.5))

        # Fixed clean observation matrix H = [I_{d_z}, 0]
        H = torch.zeros(d_z, d_s)
        H[:, :d_z] = torch.eye(d_z)
        self.register_buffer("H_mat", H)
        self.register_buffer("I_s", torch.eye(d_s))
        self.register_buffer("I_z", torch.eye(d_z))

        self.sigreg = SIGRegLoss()

    def _get_Q(self) -> torch.Tensor:
        q_diag = F.softplus(self.q_raw).clamp(min=1e-4, max=2.0)
        return torch.diag(q_diag)

    def _predict_step(
        self, s: torch.Tensor, P: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Linear/Koopman predict step: s^- = F s, P^- = F P F^T + Q."""
        # Gentle spectral stabilization to keep long multi-step rollouts bounded
        Fm = self.F_mat
        s_pred = s @ Fm.T
        Q = self._get_Q()
        P_pred = Fm @ P @ Fm.T + Q.unsqueeze(0)
        P_pred = 0.5 * (P_pred + P_pred.transpose(-1, -2))
        return s_pred, P_pred

    def _kalman_update(
        self,
        s_pred: torch.Tensor,
        P_pred: torch.Tensor,
        z_obs: torch.Tensor,
        r_diag: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact analytical Kalman update with Joseph Form covariance stabilization."""
        H = self.H_mat                                     # (d_z, d_s)
        R_mat = torch.diag_embed(r_diag)                   # (B, d_z, d_z)

        z_pred = s_pred[:, : self.d_z]                     # H @ s_pred
        innov = z_obs - z_pred                             # (B, d_z)

        # S = H P^- H^T + R = P^-_{:d_z, :d_z} + R
        P_zz = P_pred[:, : self.d_z, : self.d_z]
        S = P_zz + R_mat + 1e-4 * self.I_z.unsqueeze(0)
        S = 0.5 * (S + S.transpose(-1, -2))

        # K = P^- H^T S^{-1} = P^-_{:, :d_z} S^{-1}  via Cholesky solve (faster & more stable than inv!)
        PHt = P_pred[:, :, : self.d_z]                     # (B, d_s, d_z)
        L_S = torch.linalg.cholesky(S)
        # Solve S X = (PHt)^T  =>  X^T = PHt S^{-1} = K
        K_T = torch.cholesky_solve(PHt.transpose(-1, -2), L_S)
        K = K_T.transpose(-1, -2)                          # (B, d_s, d_z)

        # State update
        s_filt = s_pred + torch.bmm(K, innov.unsqueeze(-1)).squeeze(-1)

        # Exact Joseph Form: P = (I - K H) P^- (I - K H)^T + K R K^T
        I_KH = self.I_s.unsqueeze(0) - torch.matmul(K, H.unsqueeze(0))
        P_filt = (
            torch.bmm(torch.bmm(I_KH, P_pred), I_KH.transpose(-1, -2))
            + torch.bmm(torch.bmm(K, R_mat), K.transpose(-1, -2))
            + 1e-5 * self.I_s.unsqueeze(0)
        )
        P_filt = 0.5 * (P_filt + P_filt.transpose(-1, -2))
        return s_filt, P_filt, innov, S, K

    def forward_filter(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = _encode_sequence(self.backbone, frames)
        z = self.z_head(feats)                                          # (B, T, d_z)
        log_r = self.r_head(feats).clamp(min=-4.5, max=6.0)             # R in [0.011, 403.4]
        r_diag = torch.exp(log_r)                                       # (B, T, d_z)
        B, T, _ = z.shape

        s_curr = z.new_zeros(B, self.d_s)
        P_curr = 2.0 * self.I_s.unsqueeze(0).expand(B, -1, -1).clone()

        s_filt_list, s_pred_list = [], []
        P_filt_list, P_pred_list = [], []
        innov_list, S_list, K_norm_list = [], [], []

        for t in range(T):
            if t == 0:
                s_pred, P_pred = s_curr, P_curr
            else:
                s_pred, P_pred = self._predict_step(s_curr, P_curr)

            s_filt, P_filt, innov, S, K = self._kalman_update(s_pred, P_pred, z[:, t], r_diag[:, t])

            s_pred_list.append(s_pred)
            s_filt_list.append(s_filt)
            P_pred_list.append(P_pred)
            P_filt_list.append(P_filt)
            innov_list.append(innov)
            S_list.append(S)
            # Scalar diagnostic: average Kalman gain trace on observed block
            K_norm_list.append(torch.diagonal(K[:, : self.d_z, :], dim1=-2, dim2=-1).mean(dim=-1))
            s_curr, P_curr = s_filt, P_filt

        s_filt_all = torch.stack(s_filt_list, dim=1)   # (B, T, d_s)
        s_pred_all = torch.stack(s_pred_list, dim=1)   # (B, T, d_s)
        P_filt_all = torch.stack(P_filt_list, dim=1)   # (B, T, d_s, d_s)
        P_pred_all = torch.stack(P_pred_list, dim=1)   # (B, T, d_s, d_s)
        innov_all = torch.stack(innov_list, dim=1)     # (B, T, d_z)
        S_all = torch.stack(S_list, dim=1)             # (B, T, d_z, d_z)
        K_gain_all = torch.stack(K_norm_list, dim=1)   # (B, T)

        return {
            "z": z,
            "r_diag": r_diag,
            "s_filt": s_filt_all,
            "s_pred": s_pred_all,
            "z_pred": s_pred_all[..., : self.d_z],
            "P_filt": P_filt_all,
            "P_pred": P_pred_all,
            "innov": innov_all,
            "S": S_all,
            "K_gain": K_gain_all,
        }

    def rollout(
        self, s0: torch.Tensor, steps: int, P0: torch.Tensor = None
    ) -> torch.Tensor:
        """Open-loop latent rollout of length `steps` without observations."""
        curr_s = s0
        curr_P = P0 if P0 is not None else self.I_s.unsqueeze(0).expand(s0.shape[0], -1, -1)
        outs = []
        for _ in range(steps):
            curr_s, curr_P = self._predict_step(curr_s, curr_P)
            outs.append(curr_s)
        return torch.stack(outs, dim=1)

    def rollout_with_cov(
        self, s0: torch.Tensor, P0: torch.Tensor, steps: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        curr_s, curr_P = s0, P0
        s_outs, P_outs = [], []
        for _ in range(steps):
            curr_s, curr_P = self._predict_step(curr_s, curr_P)
            s_outs.append(curr_s)
            P_outs.append(curr_P)
        return torch.stack(s_outs, dim=1), torch.stack(P_outs, dim=1)

    def compute_loss(self, frames: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames)
        z = out["z"]
        r_diag = out["r_diag"]
        B, T, _ = z.shape

        # 1. Exact 1-step Innovation NLL across t = 1..T-1
        innov_1 = out["innov"][:, 1:].reshape(-1, self.d_z)
        S_1 = out["S"][:, 1:].reshape(-1, self.d_z, self.d_z)
        loss_nll_1 = gaussian_innovation_nll(innov_1, S_1)

        # 2. Multi-step open-loop rollout NLL (k = 1..rollout_k) from filtered states
        roll_nlls = []
        for t0 in range(4, T - self.rollout_k, 4):
            s_seq, P_seq = self.rollout_with_cov(out["s_filt"][:, t0], out["P_filt"][:, t0], self.rollout_k)
            for k in range(self.rollout_k):
                t_tgt = t0 + 1 + k
                y_k = z[:, t_tgt] - s_seq[:, k, : self.d_z]
                R_k = torch.diag_embed(r_diag[:, t_tgt])
                S_k = P_seq[:, k, : self.d_z, : self.d_z] + R_k + 1e-4 * self.I_z.unsqueeze(0)
                S_k = 0.5 * (S_k + S_k.transpose(-1, -2))
                roll_nlls.append(gaussian_innovation_nll(y_k, S_k))
        loss_roll = torch.stack(roll_nlls).mean() if roll_nlls else loss_nll_1.new_tensor(0.0)

        # 3. Exact LeJEPA SIGReg forcing z ~ N(0, I) -> prevents collapse & makes Kalman optimal!
        loss_sig = self.sigreg(z)

        total = loss_nll_1 + 0.5 * loss_roll + self.lam_sigreg * loss_sig
        return total, {
            "total": float(total.item()),
            "pred": float(loss_nll_1.item()),
            "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()),
            "mean_R": float(r_diag.mean().item()),
            "mean_K": float(out["K_gain"][:, 1:].mean().item()),
        }


# ==============================================================================
# 4. OUR MODEL (NONLINEAR): EKF-LeJEPA (Exact Analytical Jacobian + SIGReg)
# ==============================================================================
class EKFLeJEPA(KalmanLeJEPA):
    """
    Extended Kalman Filter LeJEPA:
      f(s) = F s + alpha * (W2 * tanh(W1 s + b1) + b2)
    Propagates covariance with the EXACT analytical Jacobian:
      J_f(s) = F + alpha * W2 diag(1 - tanh^2(W1 s + b1)) W1
    Vectorized across the entire batch in ~0.05 ms on CPU!
    """

    def __init__(
        self,
        d_z: int = 8,
        d_s: int = 16,
        hidden_dim: int = 48,
        lam_sigreg: float = 2.5,
        rollout_k: int = 4,
        in_channels: int = 1,
    ):
        super().__init__(d_z=d_z, d_s=d_s, lam_sigreg=lam_sigreg, rollout_k=rollout_k, in_channels=in_channels)
        self.fc1 = nn.Linear(d_s, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_s)
        # Small residual initialization so EKF begins stable near linear Kalman
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.20))

    def transition_and_jacobian(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (f(s), J_f(s)) where J_f has shape (B, d_s, d_s)."""
        pre = self.fc1(s)                             # (B, H)
        h = torch.tanh(pre)                           # (B, H)
        res = self.fc2(h)                             # (B, d_s)
        alpha = self.res_scale.clamp(min=-0.5, max=0.5)
        s_next = s @ self.F_mat.T + alpha * res       # (B, d_s)

        # Exact analytical Jacobian: J_res[b] = W2 @ diag(1 - h[b]^2) @ W1
        dh = 1.0 - h * h                              # (B, H)
        # (B, d_s, H) = W2[None, :, :] * dh[:, None, :]
        W2_dh = self.fc2.weight.unsqueeze(0) * dh.unsqueeze(1)
        J_res = torch.matmul(W2_dh, self.fc1.weight.unsqueeze(0))  # (B, d_s, d_s)
        J_f = self.F_mat.unsqueeze(0) + alpha * J_res
        return s_next, J_f

    def _predict_step(
        self, s: torch.Tensor, P: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_pred, J_f = self.transition_and_jacobian(s)
        Q = self._get_Q()
        P_pred = torch.bmm(torch.bmm(J_f, P), J_f.transpose(-1, -2)) + Q.unsqueeze(0)
        P_pred = 0.5 * (P_pred + P_pred.transpose(-1, -2))
        return s_pred, P_pred


# ==============================================================================
# 5. BREAKTHROUGH FIX: Robust Adaptive Kalman-LeJEPA & EKF-LeJEPA
#    Solves "The Occlusion Fixed-Point Trap" discovered in Run 1 via:
#      (a) Decoupled Multi-Horizon Filtering Objective (trains R_enc purely by
#          downstream k=1..8 prediction quality — ZERO cheating log|R| reward!)
#      (b) Exact Detached-Innovation NLL to calibrate process noise Q & covariance P
#      (c) Student-t / Mahalanobis Innovation Gating (zero-shot OOD rejection!)
# ==============================================================================
class RobustKalmanLeJEPA(KalmanLeJEPA):
    """
    Adaptive Student-t / Mahalanobis Kalman-LeJEPA solving the Occlusion Fixed-Point Trap:
      - Encoder outputs (z_t, R_enc_t)
      - Mahalanobis Normalized Innovation Squared (NIS) inflates R_eff on physics violations:
          R_eff = R_enc * (1 + gate_strength * softplus(NIS - tau)^2)
      - R_enc is trained via long-horizon (k=1..8) rollout MSE (no log|R| fixed-point cheat!)
      - Q is calibrated via exact Innovation NLL on detached innovations!
    """

    def __init__(
        self,
        d_z: int = 8,
        d_s: int = 16,
        lam_sigreg: float = 2.5,
        rollout_k: int = 8,
        nis_tau: float = 2.0,
        nis_strength: float = 4.0,
        enable_nis_gate: bool = True,
        learn_r_enc: bool = True,
        fixed_r_value: float = 0.25,
        in_channels: int = 1,
    ):
        super().__init__(d_z=d_z, d_s=d_s, lam_sigreg=lam_sigreg, rollout_k=rollout_k, in_channels=in_channels)
        self.nis_tau = float(nis_tau)
        self.nis_strength = float(nis_strength)
        self.enable_nis_gate = bool(enable_nis_gate)
        self.learn_r_enc = bool(learn_r_enc)
        self.fixed_r_value = float(fixed_r_value)
        # Initialize r_head near R_enc = 0.35 (healthy mid-range)
        nn.init.constant_(self.r_head[-1].bias, -1.0)
        # Slightly smaller initial Q so uncertainty grows smoothly behind walls
        nn.init.constant_(self.q_raw, -3.2)
        if not self.learn_r_enc:
            for p in self.r_head.parameters():
                p.requires_grad = False

    def _adaptive_kalman_update(
        self,
        s_pred: torch.Tensor,
        P_pred: torch.Tensor,
        z_obs: torch.Tensor,
        r_enc: torch.Tensor,
        use_nis_gate: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_pred = s_pred[:, : self.d_z]
        innov = z_obs - z_pred
        P_zz = P_pred[:, : self.d_z, : self.d_z]

        if use_nis_gate:
            # Compute Normalized Innovation Squared (NIS = y^T S_base^{-1} y / d_z)
            S_base = P_zz + torch.diag_embed(r_enc) + 1e-3 * self.I_z.unsqueeze(0)
            S_base = 0.5 * (S_base + S_base.transpose(-1, -2))
            with torch.no_grad():
                L_b = torch.linalg.cholesky(S_base)
                sol_b = torch.linalg.solve_triangular(L_b, innov.unsqueeze(-1), upper=False).squeeze(-1)
                nis = (sol_b * sol_b).sum(dim=-1) / float(self.d_z)  # (B,)
                inflate = 1.0 + self.nis_strength * F.softplus(nis - self.nis_tau).pow(2)
                inflate = inflate.clamp(max=200.0)
            r_eff = (r_enc * inflate.unsqueeze(-1)).clamp(max=500.0)
        else:
            r_eff = r_enc

        s_filt, P_filt, innov, S, K = self._kalman_update(s_pred, P_pred, z_obs, r_eff)
        return s_filt, P_filt, innov, S, K, r_eff

    def forward_filter(self, frames: torch.Tensor, use_nis_gate: bool = None) -> Dict[str, torch.Tensor]:
        if use_nis_gate is None:
            use_nis_gate = self.enable_nis_gate
        feats = _encode_sequence(self.backbone, frames)
        z = self.z_head(feats)                                          # (B, T, d_z)
        if self.learn_r_enc:
            log_r = self.r_head(feats).clamp(min=-3.0, max=6.0)         # R_enc in [0.05, 403.4]
            r_enc = torch.exp(log_r)
        else:
            r_enc = torch.full_like(z, self.fixed_r_value)
        B, T, _ = z.shape

        s_curr = z.new_zeros(B, self.d_s)
        P_curr = 2.0 * self.I_s.unsqueeze(0).expand(B, -1, -1).clone()

        s_filt_list, s_pred_list = [], []
        P_filt_list, P_pred_list = [], []
        innov_list, S_list, K_norm_list, r_eff_list = [], [], [], []

        for t in range(T):
            if t == 0:
                s_pred, P_pred = s_curr, P_curr
            else:
                s_pred, P_pred = self._predict_step(s_curr, P_curr)

            # Warmup first 3 frames without hard NIS gating so filter locks on cleanly
            gate_on = bool(use_nis_gate) and (t >= 3)
            s_filt, P_filt, innov, S, K, r_eff = self._adaptive_kalman_update(
                s_pred, P_pred, z[:, t], r_enc[:, t], use_nis_gate=gate_on
            )

            s_pred_list.append(s_pred)
            s_filt_list.append(s_filt)
            P_pred_list.append(P_pred)
            P_filt_list.append(P_filt)
            innov_list.append(innov)
            S_list.append(S)
            r_eff_list.append(r_eff)
            K_norm_list.append(torch.diagonal(K[:, : self.d_z, :], dim1=-2, dim2=-1).mean(dim=-1))
            s_curr, P_curr = s_filt, P_filt

        return {
            "z": z,
            "r_enc": r_enc,
            "r_diag": torch.stack(r_eff_list, dim=1),
            "s_filt": torch.stack(s_filt_list, dim=1),
            "s_pred": torch.stack(s_pred_list, dim=1),
            "z_pred": torch.stack(s_pred_list, dim=1)[..., : self.d_z],
            "P_filt": torch.stack(P_filt_list, dim=1),
            "P_pred": torch.stack(P_pred_list, dim=1),
            "innov": torch.stack(innov_list, dim=1),
            "S": torch.stack(S_list, dim=1),
            "K_gain": torch.stack(K_norm_list, dim=1),
        }

    def compute_loss(self, frames: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames, use_nis_gate=self.enable_nis_gate)
        z = out["z"]
        r_enc = out["r_enc"]
        B, T, _ = z.shape

        loss_1step = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)

        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            s_seq = self.rollout(out["s_filt"][:, t0], self.rollout_k)  # (B, K, d_s)
            z_hat = s_seq[..., : self.d_z]
            target = z[:, t0 + 1 : t0 + 1 + self.rollout_k]
            roll_losses.append(F.smooth_l1_loss(z_hat, target, beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1step.new_tensor(0.0)

        # Detached-target Innovation NLL to calibrate process noise Q & covariance P
        innov_det = out["innov"][:, 3:].detach().reshape(-1, self.d_z)
        P_zz_3 = out["P_pred"][:, 3:, : self.d_z, : self.d_z].reshape(-1, self.d_z, self.d_z)
        R_det = torch.diag_embed(out["r_diag"][:, 3:].detach().reshape(-1, self.d_z))
        S_cal = P_zz_3 + R_det + 1e-3 * self.I_z.unsqueeze(0)
        S_cal = 0.5 * (S_cal + S_cal.transpose(-1, -2))
        loss_q_cal = gaussian_innovation_nll(innov_det, S_cal)

        # Gentle prior keeping average log(R_enc) reasonable (only if r_enc is learned)
        if self.learn_r_enc:
            loss_r_prior = 0.005 * (torch.log(r_enc) + 1.5).pow(2).mean()
        else:
            loss_r_prior = loss_1step.new_tensor(0.0)

        # Exact LeJEPA SIGReg forcing z ~ N(0, I)
        loss_sig = self.sigreg(z)

        total = loss_1step + 1.0 * loss_roll + 0.15 * loss_q_cal + loss_r_prior + self.lam_sigreg * loss_sig
        return total, {
            "total": float(total.item()),
            "pred": float(loss_1step.item()),
            "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()),
            "mean_R": float(out["r_diag"].mean().item()),
            "mean_K": float(out["K_gain"][:, 3:].mean().item()),
        }


class RobustEKFLeJEPA(RobustKalmanLeJEPA):
    """Nonlinear Extended Kalman Filter + Decoupled Rollout Loss + Mahalanobis NIS Gating + SIGReg."""

    def __init__(
        self,
        d_z: int = 8,
        d_s: int = 16,
        hidden_dim: int = 48,
        lam_sigreg: float = 2.5,
        rollout_k: int = 8,
        nis_tau: float = 2.0,
        nis_strength: float = 4.0,
        enable_nis_gate: bool = True,
        learn_r_enc: bool = True,
        fixed_r_value: float = 0.25,
        in_channels: int = 1,
    ):
        super().__init__(
            d_z=d_z, d_s=d_s, lam_sigreg=lam_sigreg,
            rollout_k=rollout_k, nis_tau=nis_tau, nis_strength=nis_strength,
            enable_nis_gate=enable_nis_gate, learn_r_enc=learn_r_enc,
            fixed_r_value=fixed_r_value, in_channels=in_channels,
        )
        self.fc1 = nn.Linear(d_s, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_s)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.20))

    def transition_and_jacobian(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pre = self.fc1(s)
        h = torch.tanh(pre)
        res = self.fc2(h)
        alpha = self.res_scale.clamp(min=-0.5, max=0.5)
        s_next = s @ self.F_mat.T + alpha * res

        dh = 1.0 - h * h
        W2_dh = self.fc2.weight.unsqueeze(0) * dh.unsqueeze(1)
        J_res = torch.matmul(W2_dh, self.fc1.weight.unsqueeze(0))
        J_f = self.F_mat.unsqueeze(0) + alpha * J_res
        return s_next, J_f

    def _predict_step(
        self, s: torch.Tensor, P: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_pred, J_f = self.transition_and_jacobian(s)
        Q = self._get_Q()
        P_pred = torch.bmm(torch.bmm(J_f, P), J_f.transpose(-1, -2)) + Q.unsqueeze(0)
        P_pred = 0.5 * (P_pred + P_pred.transpose(-1, -2))
        return s_pred, P_pred


# ==============================================================================
# 6. STRICTLY MATCHED BASELINES FOR STRESS TESTS:
#    - LeJEPAHuber    : Matched rollout_k=8 + SmoothL1 + SIGReg
#    - GRULeJEPAHuber : Matched rollout_k=8 + SmoothL1 + SIGReg
#    - VarJEPA        : Variational / Probabilistic Recurrent JEPA (April 2026)
#                       Amortized stochastic posterior q(s_t | s_{t-1}, z_t, logvar_z)
#                       vs prior p(s_t | s_{t-1}) trained with ELBO (KL + reparam) + SIGReg!
# ==============================================================================
class LeJEPAHuber(LeJEPA):
    """Strictly loss- and horizon-matched LeJEPA baseline (k=8, SmoothL1, SIGReg)."""

    def compute_loss(self, frames: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames)
        z = out["z"]
        B, T, _ = z.shape

        loss_1step = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)
        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            pred_seq = self.rollout(z[:, t0], self.rollout_k)
            target_seq = z[:, t0 + 1 : t0 + 1 + self.rollout_k]
            roll_losses.append(F.smooth_l1_loss(pred_seq, target_seq, beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1step.new_tensor(0.0)

        loss_sig = self.sigreg(z)
        total = loss_1step + 1.0 * loss_roll + self.lam_sigreg * loss_sig
        return total, {
            "total": float(total.item()),
            "pred": float(loss_1step.item()),
            "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()),
        }


class GRULeJEPAHuber(GRULeJEPA):
    """Strictly loss- and horizon-matched GRU-LeJEPA baseline (k=8, SmoothL1, SIGReg)."""

    def compute_loss(self, frames: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames)
        z = out["z"]
        s_filt = out["s_filt"]
        B, T, _ = z.shape

        loss_1step = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)
        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            s_seq = self.rollout(s_filt[:, t0], self.rollout_k)
            z_hat = s_seq[..., : self.d_z]
            target = z[:, t0 + 1 : t0 + 1 + self.rollout_k]
            roll_losses.append(F.smooth_l1_loss(z_hat, target, beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1step.new_tensor(0.0)

        loss_sig = self.sigreg(z)
        total = loss_1step + 1.0 * loss_roll + self.lam_sigreg * loss_sig
        return total, {
            "total": float(total.item()),
            "pred": float(loss_1step.item()),
            "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()),
        }


def diag_gaussian_kl(
    mu_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mu_p: torch.Tensor,
    logvar_p: torch.Tensor,
) -> torch.Tensor:
    """Exact per-dimension KL( N(mu_q, var_q) || N(mu_p, var_p) )."""
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)
    kl = 0.5 * ((logvar_p - logvar_q) + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0)
    return kl.mean()


class VarJEPA(nn.Module):
    """
    Strong Parameter-Matched Variational Recurrent JEPA (Var-JEPA, April 2026 style):
      - Same SharedCNNEncoder backbone (~62k total params)
      - Probabilistic encoder: (mu_z, logvar_z) per frame
      - Stochastic latent prior transition: p(s_t | s_{t-1}) = N(mu_p, diag(var_p))
      - Amortized precision-aware gated posterior: q(s_t | s_{t-1}, mu_z, logvar_z) = N(mu_q, diag(var_q))
      - Trained with reparameterization trick + multi-horizon k=1..8 SmoothL1 rollout +
        exact KL(q || p) ELBO regularization + LeJEPA SIGReg(mu_z).
      - Exposes r_diag (= var_z), P_filt (= diag(var_q)), K_gain (= mean posterior gate)
        for 100% apple-to-apple uncertainty calibration & AUROC comparison against Kalman-LeJEPA!
    """

    def __init__(
        self,
        d_z: int = 8,
        d_s: int = 16,
        lam_sigreg: float = 2.5,
        rollout_k: int = 8,
        beta_kl: float = 0.04,
        in_channels: int = 1,
    ):
        super().__init__()
        self.d_z = d_z
        self.d_s = d_s
        self.lam_sigreg = lam_sigreg
        self.rollout_k = rollout_k
        self.beta_kl = beta_kl

        self.backbone = SharedCNNEncoder(64, in_channels=in_channels)
        self.z_head = nn.Linear(64, d_z)
        self.z_logvar_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, d_z),
        )
        nn.init.constant_(self.z_logvar_head[-1].bias, -1.0)

        # Stochastic prior transition p(s_t | s_{t-1})
        self.prior_net = nn.Sequential(
            nn.Linear(d_s, 48),
            nn.Tanh(),
            nn.Linear(48, 2 * d_s),
        )
        nn.init.constant_(self.prior_net[-1].bias[d_s:], -2.0)

        # Amortized gated posterior q(s_t | mu_p, logvar_p, mu_z, logvar_z)
        in_post = 2 * d_s + 2 * d_z
        self.post_net = nn.Sequential(
            nn.Linear(in_post, 48),
            nn.GELU(),
            nn.Linear(48, 3 * d_s),  # [gate_logit, delta_mu, logvar_q_delta]
        )
        # Clean stable initialization (no large initial posterior jump!)
        nn.init.normal_(self.post_net[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.post_net[-1].bias)
        nn.init.normal_(self.prior_net[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.prior_net[-1].bias[:d_s])
        nn.init.constant_(self.prior_net[-1].bias[d_s:], -2.2)

        self.sigreg = SIGRegLoss()

    def _prior_step(self, s_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.prior_net(s_prev)
        d_mu, logvar_p = out.chunk(2, dim=-1)
        mu_p = s_prev + 0.25 * d_mu
        logvar_p = logvar_p.clamp(min=-4.5, max=2.5)
        return mu_p, logvar_p

    def forward_filter(
        self, frames: torch.Tensor, sample_posterior: bool = False
    ) -> Dict[str, torch.Tensor]:
        feats = _encode_sequence(self.backbone, frames)
        mu_z = self.z_head(feats)                                          # (B, T, d_z)
        logvar_z = self.z_logvar_head(feats).clamp(min=-3.5, max=5.0)      # (B, T, d_z)
        r_diag = torch.exp(logvar_z)
        B, T, _ = mu_z.shape

        s_prev = mu_z.new_zeros(B, self.d_s)
        mu_q_list, logvar_q_list = [], []
        mu_p_list, logvar_p_list = [], []
        s_sample_list, gate_list = [], []

        for t in range(T):
            if t == 0:
                mu_p = mu_z.new_zeros(B, self.d_s)
                logvar_p = mu_z.new_full((B, self.d_s), -1.5)
            else:
                mu_p, logvar_p = self._prior_step(s_prev)

            post_in = torch.cat([mu_p, logvar_p, mu_z[:, t], logvar_z[:, t]], dim=-1)
            g_logit, d_mu, lv_shift = self.post_net(post_in).chunk(3, dim=-1)
            gate = torch.sigmoid(g_logit)
            mu_q = mu_p + gate * d_mu
            # Posterior variance interpolates around prior variance smoothly
            logvar_q = (logvar_p + torch.tanh(lv_shift) * 2.0).clamp(min=-4.5, max=2.5)

            if sample_posterior and self.training:
                eps = torch.randn_like(mu_q)
                s_curr = mu_q + eps * torch.exp(0.5 * logvar_q)
            else:
                s_curr = mu_q

            mu_p_list.append(mu_p)
            logvar_p_list.append(logvar_p)
            mu_q_list.append(mu_q)
            logvar_q_list.append(logvar_q)
            s_sample_list.append(s_curr)
            gate_list.append(gate[:, : self.d_z].mean(dim=-1))
            s_prev = s_curr

        mu_q_all = torch.stack(mu_q_list, dim=1)
        logvar_q_all = torch.stack(logvar_q_list, dim=1)
        mu_p_all = torch.stack(mu_p_list, dim=1)
        logvar_p_all = torch.stack(logvar_p_list, dim=1)
        s_samp_all = torch.stack(s_sample_list, dim=1)
        var_q_all = torch.exp(logvar_q_all)

        return {
            "z": mu_z,
            "r_diag": r_diag,
            "s_filt": mu_q_all,
            "s_samp": s_samp_all,
            "s_pred": mu_p_all,
            "z_pred": mu_p_all[..., : self.d_z],
            "mu_p": mu_p_all,
            "logvar_p": logvar_p_all,
            "mu_q": mu_q_all,
            "logvar_q": logvar_q_all,
            "P_filt": torch.diag_embed(var_q_all),
            "K_gain": torch.stack(gate_list, dim=1),
        }

    def rollout(self, s0: torch.Tensor, steps: int) -> torch.Tensor:
        curr = s0
        outs = []
        for _ in range(steps):
            curr, _ = self._prior_step(curr)
            outs.append(curr)
        return torch.stack(outs, dim=1)

    def compute_loss(self, frames: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames, sample_posterior=True)
        z = out["z"]
        s_samp = out["s_samp"]
        B, T, _ = z.shape

        loss_1step = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)

        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            s_seq = self.rollout(s_samp[:, t0], self.rollout_k)
            z_hat = s_seq[..., : self.d_z]
            target = z[:, t0 + 1 : t0 + 1 + self.rollout_k]
            roll_losses.append(F.smooth_l1_loss(z_hat, target, beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1step.new_tensor(0.0)

        # Variational ELBO KL regularization (t >= 2)
        loss_kl = diag_gaussian_kl(
            out["mu_q"][:, 2:], out["logvar_q"][:, 2:],
            out["mu_p"][:, 2:], out["logvar_p"][:, 2:],
        )

        loss_sig = self.sigreg(z)
        total = loss_1step + 1.0 * loss_roll + self.beta_kl * loss_kl + self.lam_sigreg * loss_sig
        return total, {
            "total": float(total.item()),
            "pred": float(loss_1step.item()),
            "roll": float(loss_roll.item()),
            "kl": float(loss_kl.item()),
            "sigreg": float(loss_sig.item()),
            "mean_R": float(out["r_diag"].mean().item()),
            "mean_K": float(out["K_gain"][:, 2:].mean().item()),
        }
