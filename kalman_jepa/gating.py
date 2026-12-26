"""
kalman_jepa/gating.py — Unified Bayesian Outlier-Mixture (BOM) Zero-Label Gate.

Derives effective observation noise R_eff analytically from a 2-component Gaussian
outlier-mixture measurement model (Ting, Theodorou & Schaal 2007):
    z_t | s_t ~ (1 - pi) * N(p^-, S_clean) + pi * N(p^-, S_out)

Supports three camera/sensor operating modes with zero corruption labels:
  1. "patch_static"      : Per-patch running median/MAD over 12D raw sensor stats (fixed cameras).
  2. "spatial_invariant" : Spatially-pooled running median/MAD across all patches (moving wrist cameras).
  3. "latent_only"       : Pure latent-space norm/std MAD + dynamics NIS (zero pixel statistics!).
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BayesianOutlierGate(nn.Module):
    """
    Principled 2-component Bayesian Outlier-Mixture (BOM) gate with provable Anti-Lockout bound.

    Core generative parameters:
      - outlier_prior (pi): Prior probability that a patch observation is corrupted (default 0.05).
      - r_max (R_out)     : Bounded outlier observation variance ceiling (default 400.0).
      - d_eff             : Effective independent degrees of freedom in the patch innovation LLR.
    """

    VALID_SENSOR_MODES = ("patch_static", "spatial_invariant", "latent_only")

    def __init__(
        self,
        n_patches: int = 64,
        sensor_dim: int = 12,
        sensor_mode: str = "patch_static",
        outlier_prior: float = 0.05,
        r_max: float = 400.0,
        d_eff: float = 16.0,
        outlier_stat_var: float = 0.90,
        outlier_var_ratio: float = 6.0,
        beta_sens: float = 8.0,
        sens_margin: float = 1.50,
        log_r_init: float = -5.0,
        use_sensor_gate: bool = True,
        use_nis_gate: bool = True,
        use_frame_coherence: bool = True,
    ):
        super().__init__()
        if sensor_mode not in self.VALID_SENSOR_MODES:
            raise ValueError(f"Unknown sensor_mode={sensor_mode}; expected one of {self.VALID_SENSOR_MODES}")

        self.n_patches = int(n_patches)
        self.sensor_mode = str(sensor_mode)
        self.stat_dim = 2 if self.sensor_mode == "latent_only" else int(sensor_dim)
        self.outlier_prior = float(outlier_prior)
        self.log_prior_odds = float(math.log(outlier_prior / max(1.0 - outlier_prior, 1e-6)))
        self.r_max = float(r_max)
        self.d_eff = float(d_eff)
        self.outlier_stat_var = float(outlier_stat_var)
        self.outlier_var_ratio = float(outlier_var_ratio)
        self.beta_sens = float(beta_sens)
        self.sens_margin = float(sens_margin)
        self.log_r_init = float(log_r_init)
        self.use_sensor_gate = bool(use_sensor_gate)
        self.use_nis_gate = bool(use_nis_gate)
        self.use_frame_coherence = bool(use_frame_coherence)

        buf_rows = self.n_patches if self.sensor_mode == "patch_static" else 1
        self.register_buffer("s_mu", torch.zeros(buf_rows, self.stat_dim))
        self.register_buffer("s_var", torch.ones(buf_rows, self.stat_dim))
        self.register_buffer("s_inited", torch.tensor(0))
        self.register_buffer("r_clean_med", torch.tensor(math.exp(log_r_init)))

        self.r_head = nn.Sequential(
            nn.Linear(self.stat_dim, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )
        nn.init.constant_(self.r_head[-1].bias, log_r_init)

    @staticmethod
    def latent_token_stats(z_norm: torch.Tensor) -> torch.Tensor:
        """
        Extracts 2D zero-pixel latent statistics per patch from standardized embeddings z_norm (..., P, D):
          [RMS norm, channel std]
        """
        rms = torch.sqrt(z_norm.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        std = z_norm.std(dim=-1, unbiased=False, keepdim=True)
        return torch.cat([rms, std], dim=-1)

    def _select_stats(self, z_norm: torch.Tensor, p_stats: torch.Tensor) -> torch.Tensor:
        if self.sensor_mode == "latent_only":
            return self.latent_token_stats(z_norm)
        return p_stats

    def anomaly_vector(
        self, z_norm: torch.Tensor, p_stats: torch.Tensor, update_ema: bool = False
    ) -> torch.Tensor:
        """
        Computes two-sided robust MAD-standardized anomaly vector log1p((s - mu)^2 / var).
        Uses 1.4826 * MAD = consistent Gaussian std estimator (50% breakdown point!).
        """
        raw = self._select_stats(z_norm, p_stats).float()
        if update_ema and self.training:
            with torch.no_grad():
                if self.sensor_mode == "patch_static":
                    flat = raw.reshape(-1, self.n_patches, self.stat_dim)
                    b_med = flat.median(dim=0).values
                    b_mad = (flat - b_med.unsqueeze(0)).abs().median(dim=0).values.clamp(min=2e-3)
                else:
                    # Spatially invariant: pool across batch, time, AND all spatial patches!
                    flat = raw.reshape(-1, self.stat_dim)
                    b_med = flat.median(dim=0, keepdim=True).values
                    b_mad = (flat - b_med).abs().median(dim=0, keepdim=True).values.clamp(min=2e-3)
                b_var = (1.4826 * b_mad).pow(2).clamp(min=5e-4)
                if int(self.s_inited.item()) == 0:
                    self.s_mu.copy_(b_med)
                    self.s_var.copy_(b_var)
                    self.s_inited.fill_(1)
                else:
                    self.s_mu.mul_(0.95).add_(0.05 * b_med)
                    self.s_var.mul_(0.95).add_(0.05 * b_var)

        z2 = ((raw - self.s_mu).pow(2) / (self.s_var + 5e-4)).clamp(max=250.0)
        return torch.log1p(z2)

    def predict_r_enc(
        self, z_norm: torch.Tensor, p_stats: torch.Tensor, update_ema: bool = False
    ) -> torch.Tensor:
        """
        Predicts base per-patch observation variance R_enc from two-sided anomaly stats.
        Returns: (..., n_patches, 1)
        """
        anom = self.anomaly_vector(z_norm, p_stats, update_ema=update_ema)
        r_enc = torch.exp(self.r_head(anom.detach()).clamp(min=-6.0, max=5.5))
        if update_ema and self.training:
            with torch.no_grad():
                b_rmed = r_enc.median().clamp(min=0.003, max=0.06)
                self.r_clean_med.mul_(0.95).add_(0.05 * b_rmed)
        return r_enc

    def compute_r_eff(
        self,
        innov: torch.Tensor,
        p00: torch.Tensor,
        r_enc: torch.Tensor,
        enable_gate: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Exact 2-component Bayesian Outlier-Mixture (BOM) gate.

        Args:
            innov: (B, P, D) innovation y_t = z_obs - pos_pred
            p00:   (B, P, D) prior position variance
            r_enc: (B, P, 1) sensor head variance
            enable_gate: False during warm-up steps (t < 2)

        Returns:
            r_eff: (B, P, 1) effective bounded observation variance in [r_base, r_max]
            info:  dict with nis, w_inlier, w_local, llr_dyn, llr_sens
        """
        r_ref = self.r_clean_med.clamp(min=0.003, max=0.06)
        s_clean = p00 + r_ref + 1e-3
        nis = (innov.pow(2) / s_clean).mean(dim=-1).detach()  # (B, P)

        # Statistical outlier innovation variance (unit-standardized unrelated patch ~ 2.4 or 16x nominal)
        s_out = torch.maximum(
            torch.full_like(s_clean, self.outlier_stat_var),
            self.outlier_var_ratio * s_clean,
        )

        # Exact 2-component Gaussian mixture log-likelihood ratio (dynamics evidence)
        if self.use_nis_gate:
            llr_dyn = (
                0.5
                * self.d_eff
                * (
                    nis * (1.0 - (s_clean / s_out).mean(dim=-1).detach())
                    - torch.log(s_out / s_clean).mean(dim=-1).detach()
                )
            )
        else:
            llr_dyn = torch.full_like(nis, -8.0)

        # Sensor log-likelihood ratio (two-sided MAD sensor head evidence)
        log_r_ratio = torch.log((r_enc.squeeze(-1) / r_ref).clamp(min=1e-3)).detach()
        if self.use_sensor_gate:
            llr_sens = self.beta_sens * F.relu(log_r_ratio - self.sens_margin)
        else:
            llr_sens = torch.zeros_like(nis)

        # Local per-patch posterior inlier probability (100% spatially localized!)
        log_odds_local = self.log_prior_odds + llr_dyn + llr_sens
        w_local = torch.sigmoid(-log_odds_local)

        # Frame-level spatial coherence check for crisp-sensor teleportation (Glitch Decoy):
        # Active ONLY when raw sensor looks crisp across >=85% of patches AND the median patch
        # also exhibits global ViT attention shift (distinguishes full-frame Glitch Decoy from
        # 39% Textured Partial Occlusion where >=60% of the scene is genuinely unchanged!).
        if self.use_frame_coherence and self.use_nis_gate:
            frac_sens_bad = (log_r_ratio > (self.sens_margin + 0.45)).float().mean(dim=-1)
            is_crisp = (frac_sens_bad < 0.15).float()
            k_top = min(8, nis.shape[-1])
            top8_llr = torch.topk(llr_dyn, k=k_top, dim=-1).values.mean(dim=-1)
            med_nis = nis.median(dim=-1).values
            global_shift = (med_nis > 1.25).float()
            llr_frame = is_crisp * global_shift * F.relu(top8_llr - 1.5)
        else:
            llr_frame = torch.zeros(nis.shape[0], device=nis.device, dtype=nis.dtype)

        if enable_gate:
            log_odds_eff = log_odds_local + llr_frame.unsqueeze(-1)
            w_inlier = torch.sigmoid(-log_odds_eff)
            r_base = r_enc.clamp(min=1e-4, max=self.r_max)
            # Exact precision-mixture variance (bounded above by r_max -> provable Anti-Lockout!)
            r_eff = 1.0 / (
                w_inlier.unsqueeze(-1) / r_base + (1.0 - w_inlier.unsqueeze(-1)) / self.r_max
            )
        else:
            w_inlier = torch.ones_like(w_local)
            r_eff = r_enc.clamp(min=1e-4, max=self.r_max)

        return r_eff, {
            "nis": nis,
            "w_inlier": w_inlier,
            "w_local": w_local,
            "llr_dyn": llr_dyn,
            "llr_sens": llr_sens,
            "r_ref": r_ref,
        }
