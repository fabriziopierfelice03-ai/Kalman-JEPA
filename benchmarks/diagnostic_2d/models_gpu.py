"""
models_gpu.py — GPU-Accelerated Publication-Grade Models for Kalman-LeJEPA:
  1. SpatialCNNEncoder (32x32 & 64x64): Preserves spatial coordinates cleanly without 2x2 crush.
  2. DualAdaptiveKalmanLeJEPA & DualAdaptiveEKFLeJEPA:
       Solves the Clean-Impact Lag vs. OOD-Rejection Tradeoff via Aerospace-style Dual Q/R Adaptation:
         - Visual corruption (high R_enc) OR erratic/incoherent surprise -> INFLATE R (ignore sensor!)
         - Visually clean (low R_enc) AND 2-step temporally coherent maneuver/bounce -> INFLATE Q/P
           (maneuver Q-burst -> K -> 0.9 -> instant zero-lag re-lock on post-collision trajectory!)
  3. Action-Conditioned World Models (LeJEPA, GRU-LeJEPA, Var-JEPA, Action-Kalman-LeJEPA):
       s_{t+1}^- = F s_t + G u_t  with exact analytical control matrix G and Joseph Form + Dual Q/R!

All models are device-agnostic (CUDA / CPU), strictly parameter-matched, ZERO pixel decoders,
and share identical SIGReg + SmoothL1 multi-horizon objectives.
"""

import os
import sys
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from kalman_jepa.sigreg import SIGRegLoss
from models import gaussian_innovation_nll, diag_gaussian_kl


class SpatialCNNEncoder(nn.Module):
    """
    Higher-fidelity spatial-preserving CNN encoder for 32x32 and 64x64 visual worlds.
    - For 32x32: 3 stride-2 layers -> 4x4 grid (8x8 px cells).
    - For 64x64: 3 stride-2 layers -> 8x8 grid (8x8 px cells!) + 1x1 channel projection
      so thin handwritten strokes (Moving MNIST) retain sharp sub-cell localization!
    """

    def __init__(self, feat_dim: int = 128, in_channels: int = 1, img_size: int = 32):
        super().__init__()
        self.img_size = img_size
        layers = [
            nn.Conv2d(in_channels, 24, kernel_size=4, stride=2, padding=1),  # /2
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=4, stride=2, padding=1),           # /4
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1),           # /8 (4x4 on 32, 8x8 on 64)
            nn.GroupNorm(8, 64),
            nn.GELU(),
        ]
        if img_size >= 64:
            # Keep 8x8 spatial resolution (64 cells!) with lightweight 1x1 compression (64->24)
            layers += [
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 24, kernel_size=1, stride=1, padding=0),
                nn.GELU(),
            ]
            self.pool = nn.AdaptiveAvgPool2d((8, 8))
            flat_dim = 24 * 64
        else:
            self.pool = nn.AdaptiveAvgPool2d((4, 4))
            flat_dim = 64 * 16
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, feat_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(self.conv(x)))


def encode_seq(encoder: nn.Module, frames: torch.Tensor) -> torch.Tensor:
    B, T, C, H, W = frames.shape
    return encoder(frames.reshape(B * T, C, H, W)).reshape(B, T, -1)


def temporal_variance_loss(z: torch.Tensor, min_std: float = 0.60) -> torch.Tensor:
    """
    Self-supervised Anti-Static-Shortcut Regularizer (ZERO labels, ZERO decoder):
    Global SIGReg over (B*T, D) allows static sequence identity z_{b,t} = c_b (zero motion!).
    Enforcing within-sequence temporal std >= min_std across each video forces every latent
    dimension to encode smooth spatiotemporal motion instead of static appearance!
    """
    t_std = torch.sqrt(z.var(dim=1, unbiased=False) + 1e-4)  # (B, D)
    return F.relu(min_std - t_std).pow(2).mean()


# ==============================================================================
# 1. MATCHED BASELINES WITH SPATIAL ENCODER (LeJEPA, GRU-LeJEPA, Var-JEPA)
# ==============================================================================
class SpatialLeJEPA(nn.Module):
    def __init__(
        self, d_z: int = 12, d_s: int = 12, feat_dim: int = 128,
        in_channels: int = 1, img_size: int = 32, lam_sigreg: float = 2.5,
        rollout_k: int = 8, action_dim: int = 0, lam_temp_var: float = 0.0,
    ):
        super().__init__()
        self.d_z = d_z
        self.d_s = d_z
        self.action_dim = action_dim
        self.lam_sigreg = lam_sigreg
        self.lam_temp_var = lam_temp_var
        self.rollout_k = rollout_k

        self.backbone = SpatialCNNEncoder(feat_dim, in_channels=in_channels, img_size=img_size)
        self.z_head = nn.Linear(feat_dim, d_z)
        self.predictor = nn.Sequential(
            nn.Linear(d_z + action_dim, 96),
            nn.GELU(),
            nn.Linear(96, d_z),
        )
        self.sigreg = SIGRegLoss()

    def _pred_step(self, z: torch.Tensor, u: Optional[torch.Tensor] = None) -> torch.Tensor:
        inp = torch.cat([z, u], dim=-1) if (self.action_dim > 0 and u is not None) else z
        return self.predictor(inp)

    def forward_filter(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        z = self.z_head(encode_seq(self.backbone, frames))
        B, T, _ = z.shape
        if self.action_dim > 0 and actions is not None:
            z_pred_next = self._pred_step(z[:, :-1], actions[:, :-1])
        else:
            z_pred_next = self._pred_step(z[:, :-1])
        z_pred = torch.cat([torch.zeros_like(z[:, :1]), z_pred_next], dim=1)
        return {"z": z, "s_filt": z, "s_pred": z_pred, "z_pred": z_pred}

    def rollout(
        self, s0: torch.Tensor, steps: int, actions_seq: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        curr = s0
        outs = []
        for k in range(steps):
            u = actions_seq[:, k] if (self.action_dim > 0 and actions_seq is not None) else None
            curr = self._pred_step(curr, u)
            outs.append(curr)
        return torch.stack(outs, dim=1)

    def compute_loss(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames, actions)
        z = out["z"]
        B, T, _ = z.shape
        loss_1 = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)
        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            u_seq = actions[:, t0 : t0 + self.rollout_k] if (self.action_dim > 0 and actions is not None) else None
            pred_seq = self.rollout(z[:, t0], self.rollout_k, u_seq)
            roll_losses.append(F.smooth_l1_loss(pred_seq, z[:, t0 + 1 : t0 + 1 + self.rollout_k], beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1.new_tensor(0.0)
        loss_sig = self.sigreg(z)
        loss_tv = temporal_variance_loss(z) if self.lam_temp_var > 0.0 else loss_1.new_tensor(0.0)
        total = loss_1 + 1.0 * loss_roll + self.lam_sigreg * loss_sig + self.lam_temp_var * loss_tv
        return total, {"total": float(total.item()), "pred": float(loss_1.item()), "roll": float(loss_roll.item()), "sigreg": float(loss_sig.item())}


class SpatialGRULeJEPA(nn.Module):
    def __init__(
        self, d_z: int = 12, d_s: int = 24, feat_dim: int = 128,
        in_channels: int = 1, img_size: int = 32, lam_sigreg: float = 2.5,
        rollout_k: int = 8, action_dim: int = 0, lam_temp_var: float = 0.0,
    ):
        super().__init__()
        self.d_z = d_z
        self.d_s = d_s
        self.action_dim = action_dim
        self.lam_sigreg = lam_sigreg
        self.lam_temp_var = lam_temp_var
        self.rollout_k = rollout_k

        self.backbone = SpatialCNNEncoder(feat_dim, in_channels=in_channels, img_size=img_size)
        self.z_head = nn.Linear(feat_dim, d_z)
        self.gru_update = nn.GRUCell(d_z, d_s)
        self.transition = nn.Sequential(
            nn.Linear(d_s + action_dim, 96),
            nn.Tanh(),
            nn.Linear(96, d_s),
        )
        self.sigreg = SIGRegLoss()

    def _step_dynamics(self, s: torch.Tensor, u: Optional[torch.Tensor] = None) -> torch.Tensor:
        inp = torch.cat([s, u], dim=-1) if (self.action_dim > 0 and u is not None) else s
        return s + 0.25 * self.transition(inp)

    def forward_filter(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        z = self.z_head(encode_seq(self.backbone, frames))
        B, T, _ = z.shape
        s_prev = z.new_zeros(B, self.d_s)
        s_filt_list, s_pred_list = [], []
        for t in range(T):
            if t == 0:
                s_pred = s_prev
            else:
                u_prev = actions[:, t - 1] if (self.action_dim > 0 and actions is not None) else None
                s_pred = self._step_dynamics(s_prev, u_prev)
            s_filt = self.gru_update(z[:, t], s_pred)
            s_pred_list.append(s_pred)
            s_filt_list.append(s_filt)
            s_prev = s_filt
        s_filt_all = torch.stack(s_filt_list, dim=1)
        s_pred_all = torch.stack(s_pred_list, dim=1)
        return {"z": z, "s_filt": s_filt_all, "s_pred": s_pred_all, "z_pred": s_pred_all[..., : self.d_z]}

    def rollout(
        self, s0: torch.Tensor, steps: int, actions_seq: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        curr = s0
        outs = []
        for k in range(steps):
            u = actions_seq[:, k] if (self.action_dim > 0 and actions_seq is not None) else None
            curr = self._step_dynamics(curr, u)
            outs.append(curr)
        return torch.stack(outs, dim=1)

    def compute_loss(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames, actions)
        z, s_filt = out["z"], out["s_filt"]
        B, T, _ = z.shape
        loss_1 = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)
        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            u_seq = actions[:, t0 : t0 + self.rollout_k] if (self.action_dim > 0 and actions is not None) else None
            s_seq = self.rollout(s_filt[:, t0], self.rollout_k, u_seq)
            roll_losses.append(F.smooth_l1_loss(s_seq[..., : self.d_z], z[:, t0 + 1 : t0 + 1 + self.rollout_k], beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1.new_tensor(0.0)
        loss_sig = self.sigreg(z)
        loss_tv = temporal_variance_loss(z) if self.lam_temp_var > 0.0 else loss_1.new_tensor(0.0)
        total = loss_1 + 1.0 * loss_roll + self.lam_sigreg * loss_sig + self.lam_temp_var * loss_tv
        return total, {"total": float(total.item()), "pred": float(loss_1.item()), "roll": float(loss_roll.item()), "sigreg": float(loss_sig.item())}


class SpatialVarJEPA(nn.Module):
    def __init__(
        self, d_z: int = 12, d_s: int = 24, feat_dim: int = 128,
        in_channels: int = 1, img_size: int = 32, lam_sigreg: float = 2.5,
        rollout_k: int = 8, beta_kl: float = 0.04, action_dim: int = 0, lam_temp_var: float = 0.0,
    ):
        super().__init__()
        self.d_z = d_z
        self.d_s = d_s
        self.action_dim = action_dim
        self.lam_sigreg = lam_sigreg
        self.lam_temp_var = lam_temp_var
        self.rollout_k = rollout_k
        self.beta_kl = beta_kl

        self.backbone = SpatialCNNEncoder(feat_dim, in_channels=in_channels, img_size=img_size)
        self.z_head = nn.Linear(feat_dim, d_z)
        self.z_logvar_head = nn.Sequential(nn.Linear(feat_dim, 48), nn.GELU(), nn.Linear(48, d_z))
        nn.init.constant_(self.z_logvar_head[-1].bias, -1.0)

        self.prior_net = nn.Sequential(nn.Linear(d_s + action_dim, 96), nn.Tanh(), nn.Linear(96, 2 * d_s))
        nn.init.normal_(self.prior_net[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.prior_net[-1].bias[:d_s])
        nn.init.constant_(self.prior_net[-1].bias[d_s:], -2.2)

        self.post_net = nn.Sequential(nn.Linear(2 * d_s + 2 * d_z, 96), nn.GELU(), nn.Linear(96, 3 * d_s))
        nn.init.normal_(self.post_net[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.post_net[-1].bias)

        self.sigreg = SIGRegLoss()

    def _prior_step(self, s_prev: torch.Tensor, u: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([s_prev, u], dim=-1) if (self.action_dim > 0 and u is not None) else s_prev
        d_mu, logvar_p = self.prior_net(inp).chunk(2, dim=-1)
        return s_prev + 0.25 * d_mu, logvar_p.clamp(min=-4.5, max=2.5)

    def forward_filter(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor] = None, sample_posterior: bool = False
    ) -> Dict[str, torch.Tensor]:
        feats = encode_seq(self.backbone, frames)
        mu_z = self.z_head(feats)
        logvar_z = self.z_logvar_head(feats).clamp(min=-3.5, max=5.0)
        r_diag = torch.exp(logvar_z)
        B, T, _ = mu_z.shape

        s_prev = mu_z.new_zeros(B, self.d_s)
        mu_q_l, lv_q_l, mu_p_l, lv_p_l, s_samp_l, gate_l = [], [], [], [], [], []
        for t in range(T):
            if t == 0:
                mu_p = mu_z.new_zeros(B, self.d_s)
                lv_p = mu_z.new_full((B, self.d_s), -1.5)
            else:
                u_prev = actions[:, t - 1] if (self.action_dim > 0 and actions is not None) else None
                mu_p, lv_p = self._prior_step(s_prev, u_prev)

            g_log, d_mu, lv_sh = self.post_net(torch.cat([mu_p, lv_p, mu_z[:, t], logvar_z[:, t]], dim=-1)).chunk(3, dim=-1)
            gate = torch.sigmoid(g_log)
            mu_q = mu_p + gate * d_mu
            lv_q = (lv_p + torch.tanh(lv_sh) * 2.0).clamp(min=-4.5, max=2.5)
            s_curr = mu_q + torch.randn_like(mu_q) * torch.exp(0.5 * lv_q) if (sample_posterior and self.training) else mu_q

            mu_p_l.append(mu_p); lv_p_l.append(lv_p)
            mu_q_l.append(mu_q); lv_q_l.append(lv_q)
            s_samp_l.append(s_curr); gate_l.append(gate[:, : self.d_z].mean(dim=-1))
            s_prev = s_curr

        mu_q_all = torch.stack(mu_q_l, dim=1)
        lv_q_all = torch.stack(lv_q_l, dim=1)
        mu_p_all = torch.stack(mu_p_l, dim=1)
        lv_p_all = torch.stack(lv_p_l, dim=1)
        return {
            "z": mu_z, "r_diag": r_diag, "s_filt": mu_q_all, "s_samp": torch.stack(s_samp_l, dim=1),
            "s_pred": mu_p_all, "z_pred": mu_p_all[..., : self.d_z],
            "mu_p": mu_p_all, "logvar_p": lv_p_all, "mu_q": mu_q_all, "logvar_q": lv_q_all,
            "P_filt": torch.diag_embed(torch.exp(lv_q_all)), "K_gain": torch.stack(gate_l, dim=1),
        }

    def rollout(
        self, s0: torch.Tensor, steps: int, actions_seq: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        curr = s0
        outs = []
        for k in range(steps):
            u = actions_seq[:, k] if (self.action_dim > 0 and actions_seq is not None) else None
            curr, _ = self._prior_step(curr, u)
            outs.append(curr)
        return torch.stack(outs, dim=1)

    def compute_loss(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames, actions, sample_posterior=True)
        z, s_samp = out["z"], out["s_samp"]
        B, T, _ = z.shape
        loss_1 = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)
        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            u_seq = actions[:, t0 : t0 + self.rollout_k] if (self.action_dim > 0 and actions is not None) else None
            s_seq = self.rollout(s_samp[:, t0], self.rollout_k, u_seq)
            roll_losses.append(F.smooth_l1_loss(s_seq[..., : self.d_z], z[:, t0 + 1 : t0 + 1 + self.rollout_k], beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1.new_tensor(0.0)
        loss_kl = diag_gaussian_kl(out["mu_q"][:, 2:], out["logvar_q"][:, 2:], out["mu_p"][:, 2:], out["logvar_p"][:, 2:])
        loss_sig = self.sigreg(z)
        loss_tv = temporal_variance_loss(z) if self.lam_temp_var > 0.0 else loss_1.new_tensor(0.0)
        total = loss_1 + 1.0 * loss_roll + self.beta_kl * loss_kl + self.lam_sigreg * loss_sig + self.lam_temp_var * loss_tv
        return total, {
            "total": float(total.item()), "pred": float(loss_1.item()), "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()), "mean_R": float(out["r_diag"].mean().item()),
            "mean_K": float(out["K_gain"][:, 2:].mean().item()),
        }


# ==============================================================================
# 2. OUR UPGRADED MODEL: DUAL-ADAPTIVE Q/R KALMAN-LeJEPA (+ Action Matrix G!)
#    Distinguishes:
#      - Visual degradation / OOD / erratic decoy -> INFLATE R (close eyes!)
#      - Clean coherent physical impact / maneuver -> INFLATE Q/P (instant re-lock, ZERO LAG!)
# ==============================================================================
class SpatialKalmanLeJEPA(nn.Module):
    """
    GPU-ready Robust / Dual-Adaptive Q/R Latent Kalman-LeJEPA with optional exact
    action control matrix G (s_{t+1}^- = F s_t + G u_t).
      - dual_qr_mode=False -> Standard Robust Kalman-LeJEPA (R-inflation only)
      - dual_qr_mode=True  -> Dual-Adaptive Q/R Kalman-LeJEPA (Maneuver Q-burst + OOD R-gate!)
    """

    def __init__(
        self,
        d_z: int = 12,
        d_s: int = 24,
        feat_dim: int = 128,
        in_channels: int = 1,
        img_size: int = 32,
        lam_sigreg: float = 2.5,
        rollout_k: int = 8,
        nis_tau: float = 2.0,
        nis_strength: float = 4.0,
        dual_qr_mode: bool = True,
        q_burst_scale: float = 1.5,
        action_dim: int = 0,
        lam_temp_var: float = 0.0,
    ):
        super().__init__()
        assert d_s >= d_z
        self.d_z = d_z
        self.d_s = d_s
        self.action_dim = action_dim
        self.lam_sigreg = lam_sigreg
        self.lam_temp_var = lam_temp_var
        self.rollout_k = rollout_k
        self.nis_tau = float(nis_tau)
        self.nis_strength = float(nis_strength)
        self.dual_qr_mode = bool(dual_qr_mode)
        self.q_burst_scale = float(q_burst_scale)

        self.backbone = SpatialCNNEncoder(feat_dim, in_channels=in_channels, img_size=img_size)
        self.z_head = nn.Linear(feat_dim, d_z)
        self.r_head = nn.Sequential(
            nn.Linear(feat_dim, 48),
            nn.GELU(),
            nn.Linear(48, d_z),
        )
        nn.init.constant_(self.r_head[-1].bias, -1.2)

        # Kinematic initialization for F
        F_init = torch.eye(d_s) * 0.95
        if d_s >= 2 * d_z:
            F_init[:d_z, :d_z] = torch.eye(d_z)
            F_init[:d_z, d_z : 2 * d_z] = 0.25 * torch.eye(d_z)
            F_init[d_z : 2 * d_z, d_z : 2 * d_z] = 0.92 * torch.eye(d_z)
        self.F_mat = nn.Parameter(F_init)

        # Exact linear control matrix G (when action_dim > 0)
        if action_dim > 0:
            self.G_mat = nn.Parameter(torch.randn(d_s, action_dim) * 0.05)
        else:
            self.G_mat = None

        self.q_raw = nn.Parameter(torch.full((d_s,), -3.0))

        H = torch.zeros(d_z, d_s)
        H[:, :d_z] = torch.eye(d_z)
        self.register_buffer("H_mat", H)
        self.register_buffer("I_s", torch.eye(d_s))
        self.register_buffer("I_z", torch.eye(d_z))
        self.sigreg = SIGRegLoss()

    def _get_Q(self) -> torch.Tensor:
        return torch.diag(F.softplus(self.q_raw).clamp(min=1e-4, max=2.0))

    def _get_F(self) -> torch.Tensor:
        """
        8-Step Contractive Gelfand Spectral-Bounded Transition Matrix:
          Guarantees BOTH ||F||_2 <= 1.08 AND ||F^8||_2^{1/8} <= 1.005 so multi-frame
          open-loop blackouts (k=1..15) can NEVER diverge or extrapolate out-of-distribution!
        """
        Fm = self.F_mat
        sig1 = torch.linalg.matrix_norm(Fm, ord=2).clamp(min=1e-6)
        Fm = Fm / torch.clamp(sig1 / 1.08, min=1.0)
        F2 = Fm @ Fm
        F4 = F2 @ F2
        F8 = F4 @ F4
        rho8 = torch.linalg.matrix_norm(F8, ord=2).clamp(min=1e-6).pow(0.125)
        return Fm / torch.clamp(rho8 / 1.005, min=1.0)

    def _predict_step(
        self, s: torch.Tensor, P: torch.Tensor, u: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Fm = self._get_F()
        s_pred = s @ Fm.T
        if self.G_mat is not None and u is not None:
            s_pred = s_pred + u @ self.G_mat.T
        Q = self._get_Q()
        P_pred = Fm @ P @ Fm.T + Q.unsqueeze(0)
        P_pred = 0.5 * (P_pred + P_pred.transpose(-1, -2))
        return s_pred, P_pred

    def _kalman_update(
        self, s_pred: torch.Tensor, P_pred: torch.Tensor, z_obs: torch.Tensor, r_diag: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        H = self.H_mat
        R_mat = torch.diag_embed(r_diag)
        innov = z_obs - s_pred[:, : self.d_z]

        S = P_pred[:, : self.d_z, : self.d_z] + R_mat + 1e-4 * self.I_z.unsqueeze(0)
        S = 0.5 * (S + S.transpose(-1, -2))

        PHt = P_pred[:, :, : self.d_z]
        L_S = torch.linalg.cholesky(S)
        K = torch.cholesky_solve(PHt.transpose(-1, -2), L_S).transpose(-1, -2)

        s_filt = s_pred + torch.bmm(K, innov.unsqueeze(-1)).squeeze(-1)

        # Exact Joseph Form SPD stabilization
        I_KH = self.I_s.unsqueeze(0) - torch.matmul(K, H.unsqueeze(0))
        P_filt = (
            torch.bmm(torch.bmm(I_KH, P_pred), I_KH.transpose(-1, -2))
            + torch.bmm(torch.bmm(K, R_mat), K.transpose(-1, -2))
            + 1e-5 * self.I_s.unsqueeze(0)
        )
        P_filt = 0.5 * (P_filt + P_filt.transpose(-1, -2))
        return s_filt, P_filt, innov, S, K

    def forward_filter(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor] = None, use_nis_gate: bool = True
    ) -> Dict[str, torch.Tensor]:
        feats = encode_seq(self.backbone, frames)
        z = self.z_head(feats)
        r_enc = torch.exp(self.r_head(feats).clamp(min=-3.5, max=6.0))
        B, T, _ = z.shape

        s_curr = z.new_zeros(B, self.d_s)
        P_curr = 2.0 * self.I_s.unsqueeze(0).expand(B, -1, -1).clone()

        # Dual-Adaptive Q/R maneuver tracker (tracks coherent clean surprises vs erratic decoys/OOD!)
        prev_clean_surprise = z.new_zeros(B)          # 1.0 if t-1 was a clean unexpected frame
        prev_z_obs = z[:, 0].detach()
        running_r_clean = r_enc[:, :3].mean(dim=(1, 2)).detach().clamp(min=0.05, max=0.5)  # (B,)

        s_filt_l, s_pred_l, P_filt_l, P_pred_l = [], [], [], []
        innov_l, S_l, K_l, r_eff_l, q_burst_l = [], [], [], [], []

        for t in range(T):
            if t == 0:
                s_pred, P_pred = s_curr, P_curr
            else:
                u_prev = actions[:, t - 1] if (self.action_dim > 0 and actions is not None) else None
                s_pred, P_pred = self._predict_step(s_curr, P_curr, u_prev)

            z_t = z[:, t]
            r_t = r_enc[:, t]
            q_burst_flag = z.new_zeros(B)

            if use_nis_gate and (t >= 3):
                innov_raw = z_t - s_pred[:, : self.d_z]
                S_base = P_pred[:, : self.d_z, : self.d_z] + torch.diag_embed(r_t) + 1e-3 * self.I_z.unsqueeze(0)
                S_base = 0.5 * (S_base + S_base.transpose(-1, -2))
                with torch.no_grad():
                    L_b = torch.linalg.cholesky(S_base)
                    sol_b = torch.linalg.solve_triangular(L_b, innov_raw.unsqueeze(-1), upper=False).squeeze(-1)
                    nis = (sol_b * sol_b).sum(dim=-1) / float(self.d_z)  # (B,)

                    r_mean_t = r_t.mean(dim=-1)
                    # Visually clean frame? (R_enc near clean baseline, NOT dark/noisy/occluded!)
                    is_vis_clean = (r_mean_t < (1.75 * running_r_clean).clamp(min=0.14, max=0.45))
                    # Smooth temporal continuity with t-1 observation? (Real bounce is smooth; random decoy jumps!)
                    dz_step = (z_t - prev_z_obs).pow(2).mean(dim=-1)
                    is_coherent = dz_step < 0.85

                    if self.dual_qr_mode:
                        # Confirmed real maneuver / elastic impact:
                        # Frame t is visually sharp AND temporally coherent with a prior clean surprise (or moderate clean impact)!
                        is_maneuver = is_vis_clean & is_coherent & (
                            ((prev_clean_surprise > 0.5) & (nis > 1.2))
                            | ((nis > 1.5) & (nis < 4.5))
                        )
                        q_burst_flag = is_maneuver.float()
                        # For confirmed maneuvers: DO NOT inflate R; inflate P_pred (Q-burst) so K -> 0.9!
                        # For OOD / noisy / erratic decoy: inflate R via Mahalanobis NIS!
                        raw_inflate = (1.0 + self.nis_strength * F.softplus(nis - self.nis_tau).pow(2)).clamp(max=200.0)
                        inflate = torch.where(is_maneuver, torch.ones_like(raw_inflate), raw_inflate)
                        # Update maneuver memory for next frame
                        prev_clean_surprise = (is_vis_clean & (nis > self.nis_tau)).float()
                    else:
                        inflate = (1.0 + self.nis_strength * F.softplus(nis - self.nis_tau).pow(2)).clamp(max=200.0)

                    # Gently adapt clean baseline on non-surprising clean frames
                    update_clean = is_vis_clean & (nis < self.nis_tau)
                    running_r_clean = torch.where(update_clean, 0.92 * running_r_clean + 0.08 * r_mean_t, running_r_clean)

                if self.dual_qr_mode and q_burst_flag.any():
                    P_pred = P_pred + (q_burst_flag * self.q_burst_scale).view(B, 1, 1) * self.I_s.unsqueeze(0)
                r_eff = (r_t * inflate.unsqueeze(-1)).clamp(max=500.0)
            else:
                r_eff = r_t

            s_filt, P_filt, innov, S, K = self._kalman_update(s_pred, P_pred, z_t, r_eff)
            prev_z_obs = z_t.detach()

            s_pred_l.append(s_pred); s_filt_l.append(s_filt)
            P_pred_l.append(P_pred); P_filt_l.append(P_filt)
            innov_l.append(innov); S_l.append(S); r_eff_l.append(r_eff); q_burst_l.append(q_burst_flag)
            K_l.append(torch.diagonal(K[:, : self.d_z, :], dim1=-2, dim2=-1).mean(dim=-1))
            s_curr, P_curr = s_filt, P_filt

        return {
            "z": z, "r_enc": r_enc, "r_diag": torch.stack(r_eff_l, dim=1),
            "s_filt": torch.stack(s_filt_l, dim=1), "s_pred": torch.stack(s_pred_l, dim=1),
            "z_pred": torch.stack(s_pred_l, dim=1)[..., : self.d_z],
            "P_filt": torch.stack(P_filt_l, dim=1), "P_pred": torch.stack(P_pred_l, dim=1),
            "innov": torch.stack(innov_l, dim=1), "S": torch.stack(S_l, dim=1),
            "K_gain": torch.stack(K_l, dim=1), "q_burst": torch.stack(q_burst_l, dim=1),
        }

    def rollout(
        self, s0: torch.Tensor, steps: int, actions_seq: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        curr_s = s0
        curr_P = self.I_s.unsqueeze(0).expand(s0.shape[0], -1, -1)
        outs = []
        for k in range(steps):
            u = actions_seq[:, k] if (self.action_dim > 0 and actions_seq is not None) else None
            curr_s, curr_P = self._predict_step(curr_s, curr_P, u)
            outs.append(curr_s)
        return torch.stack(outs, dim=1)

    def compute_loss(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward_filter(frames, actions, use_nis_gate=True)
        z, r_enc = out["z"], out["r_enc"]
        B, T, _ = z.shape

        loss_1 = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)
        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            u_seq = actions[:, t0 : t0 + self.rollout_k] if (self.action_dim > 0 and actions is not None) else None
            s_seq = self.rollout(out["s_filt"][:, t0], self.rollout_k, u_seq)
            roll_losses.append(F.smooth_l1_loss(s_seq[..., : self.d_z], z[:, t0 + 1 : t0 + 1 + self.rollout_k], beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1.new_tensor(0.0)

        # Calibrate Q & P on detached innovations
        innov_det = out["innov"][:, 3:].detach().reshape(-1, self.d_z)
        P_zz_3 = out["P_pred"][:, 3:, : self.d_z, : self.d_z].reshape(-1, self.d_z, self.d_z)
        R_det = torch.diag_embed(out["r_diag"][:, 3:].detach().reshape(-1, self.d_z))
        S_cal = 0.5 * (P_zz_3 + R_det + 1e-3 * self.I_z.unsqueeze(0))
        S_cal = S_cal + S_cal.transpose(-1, -2)
        loss_q_cal = gaussian_innovation_nll(innov_det, S_cal)

        loss_r_prior = 0.005 * (torch.log(r_enc) + 1.8).pow(2).mean()
        # Gentle 8-step spectral-stability penalty keeping ||F^8||_2 <= 1.0
        Fm = self._get_F()
        F2 = Fm @ Fm
        F4 = F2 @ F2
        F8 = F4 @ F4
        loss_spec = 0.15 * F.relu(torch.linalg.matrix_norm(F8, ord=2) - 1.02).pow(2)
        loss_sig = self.sigreg(z)
        loss_tv = temporal_variance_loss(z) if self.lam_temp_var > 0.0 else loss_1.new_tensor(0.0)

        total = (
            loss_1 + 1.0 * loss_roll + 0.15 * loss_q_cal + loss_r_prior
            + loss_spec + self.lam_sigreg * loss_sig + self.lam_temp_var * loss_tv
        )
        return total, {
            "total": float(total.item()), "pred": float(loss_1.item()), "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()), "mean_R": float(out["r_diag"].mean().item()),
            "mean_K": float(out["K_gain"][:, 3:].mean().item()),
            "q_burst_rate": float(out["q_burst"][:, 3:].mean().item()),
        }


class SpatialEKFLeJEPA(SpatialKalmanLeJEPA):
    """Nonlinear Extended Kalman Filter with exact analytical Jacobian + Dual-Adaptive Q/R + optional G u_t."""

    def __init__(
        self,
        d_z: int = 12,
        d_s: int = 24,
        hidden_dim: int = 64,
        feat_dim: int = 128,
        in_channels: int = 1,
        img_size: int = 32,
        lam_sigreg: float = 2.5,
        rollout_k: int = 8,
        nis_tau: float = 2.0,
        nis_strength: float = 4.0,
        dual_qr_mode: bool = True,
        q_burst_scale: float = 1.5,
        action_dim: int = 0,
    ):
        super().__init__(
            d_z=d_z, d_s=d_s, feat_dim=feat_dim, in_channels=in_channels, img_size=img_size,
            lam_sigreg=lam_sigreg, rollout_k=rollout_k, nis_tau=nis_tau, nis_strength=nis_strength,
            dual_qr_mode=dual_qr_mode, q_burst_scale=q_burst_scale, action_dim=action_dim,
        )
        self.fc1 = nn.Linear(d_s, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_s)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.20))

    def transition_and_jacobian(
        self, s: torch.Tensor, u: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.fc1(s))
        alpha = self.res_scale.clamp(min=-0.5, max=0.5)
        s_next = s @ self.F_mat.T + alpha * self.fc2(h)
        if self.G_mat is not None and u is not None:
            s_next = s_next + u @ self.G_mat.T
        dh = 1.0 - h * h
        J_res = torch.matmul(self.fc2.weight.unsqueeze(0) * dh.unsqueeze(1), self.fc1.weight.unsqueeze(0))
        J_f = self.F_mat.unsqueeze(0) + alpha * J_res
        return s_next, J_f

    def _predict_step(
        self, s: torch.Tensor, P: torch.Tensor, u: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_pred, J_f = self.transition_and_jacobian(s, u)
        Q = self._get_Q()
        P_pred = torch.bmm(torch.bmm(J_f, P), J_f.transpose(-1, -2)) + Q.unsqueeze(0)
        P_pred = 0.5 * (P_pred + P_pred.transpose(-1, -2))
        return s_pred, P_pred
