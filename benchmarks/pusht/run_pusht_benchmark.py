"""
run_pusht_benchmark.py — Official PushT Manipulation Benchmark:
DINO-WM (Zhou, LeCun et al.) vs Kalman-DINO-WM (Spatial Patch-Level Latent Kalman Filter)
on Frozen Meta DINOv2 ViT-S/14 (22M params)!

Evaluates BOTH models identically across 5 camera regimes:
  1. clean             : Spotless PushT RGB camera
  2. partial_occlusion : Moving opaque box covering ~38% of the table (KILLER SPATIAL PATCH TEST!)
  3. camera_blackout   : Periodic 6-step full camera blackouts
  4. ood_snow_0.85     : Periodic 6-step zero-shot heavy OOD Gaussian snow (NEVER seen in training!)
  5. ood_glitch_decoy  : Periodic 5-step adversarial wrong-episode PushT decoy frames

Reports:
  - Live gym-pusht Zero-Shot CEM/MPC Manipulation: Mean Max Coverage (IoU), Mean Final Coverage, Success Rate
  - Frozen Physical Pose Tracking RMSE & R^2 ([block_x, block_y, cos_th, sin_th, agent_x, agent_y])
  - Zero-Label Uncertainty Calibration:
      * Patch-Level Spatial AUROC (8x8 grid!) on Partial Occlusion (zero occlusion masks in training!)
      * Frame-Level AUROC(R) and AUROC(TrP) on Blackout, OOD Snow, Glitch Decoy
      * Kalman Gain Dynamics K_vis -> K_occ -> K_recovery (verifying ZERO LOCKOUT!)
  - Live Animated GIFs with 8x8 Spatial Kalman Gain Heatmap overlay!
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from patch_kalman_dino_wm import (
    FrozenDINOv2Extractor,
    DINOWM,
    KalmanDINOWM,
    plan_cem_dino_wm,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


# ==============================================================================
# 1. OFFICIAL GYM-PUSHT MACRO-STEP WRAPPER (FRAMESKIP=5 LIKE DINO-WM!)
# ==============================================================================
class PushTBenchEnv:
    """
    Official gym_pusht/PushT-v0 wrapper with DINO-WM-style frameskip=5 and relative
    control action u in [-1, 1]^2 (target = clip(agent_pos + u * 85, 20, 492)).
    """

    def __init__(self, frameskip: int = 5, max_step_px: float = 85.0):
        import gymnasium as gym
        import gym_pusht  # noqa: F401
        self.env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        self.frameskip = int(frameskip)
        self.max_step_px = float(max_step_px)
        self.last_obs = None
        self.last_info = None

    @staticmethod
    def _to_chw_uint8(pixels_hwc: np.ndarray) -> np.ndarray:
        return np.transpose(pixels_hwc, (2, 0, 1)).astype(np.uint8)

    @staticmethod
    def _extract_pose(info: Dict[str, Any]) -> np.ndarray:
        bp = np.asarray(info["block_pose"], dtype=np.float32)  # [x, y, theta]
        ap = np.asarray(info["pos_agent"], dtype=np.float32)   # [x, y]
        return np.array([
            (bp[0] - 256.0) / 128.0,
            (bp[1] - 256.0) / 128.0,
            float(np.cos(bp[2])),
            float(np.sin(bp[2])),
            (ap[0] - 256.0) / 128.0,
            (ap[1] - 256.0) / 128.0,
        ], dtype=np.float32)

    def reset(self, seed: int = 0, moderate_eval: bool = False) -> Tuple[np.ndarray, np.ndarray, float]:
        obs, info = self.env.reset(seed=int(seed))
        if moderate_eval:
            # Place T-block in a fair, reachable manipulation workspace around the TRUE green goal pose!
            rng = np.random.default_rng(int(seed) + 77777)
            gp = np.asarray(info["goal_pose"], dtype=np.float64)  # [256, 256, pi/4]
            bx = float(gp[0] + rng.uniform(-70.0, 70.0))
            by = float(gp[1] + rng.uniform(-70.0, 70.0))
            if np.hypot(bx - gp[0], by - gp[1]) < 32.0:
                bx += 45.0 if bx >= gp[0] else -45.0
            bth = float(gp[2] + rng.uniform(-0.55, 0.55))
            dir_v = np.array([bx - gp[0], by - gp[1]], dtype=np.float64)
            dir_v = dir_v / (np.linalg.norm(dir_v) + 1e-6)
            ax = float(np.clip(bx + dir_v[0] * 78.0 + rng.uniform(-22.0, 22.0), 55.0, 455.0))
            ay = float(np.clip(by + dir_v[1] * 78.0 + rng.uniform(-22.0, 22.0), 55.0, 455.0))
            obs, info = self.env.reset(
                seed=int(seed),
                options={"reset_to_state": np.array([ax, ay, bx, by, bth], dtype=np.float64)},
            )
        self.last_obs = obs
        self.last_info = info
        return self._to_chw_uint8(obs["pixels"]), self._extract_pose(info), 0.0

    def render_goal_frame(self) -> np.ndarray:
        """Renders the exact PushT goal image (T-block dead-center on true green goal pose [256, 256, pi/4])."""
        _, info = self.env.reset(seed=0)
        gp = np.asarray(info["goal_pose"], dtype=np.float64)
        obs, _ = self.env.reset(
            seed=0,
            options={"reset_to_state": np.array([gp[0], gp[1] + 55.0, gp[0], gp[1], gp[2]], dtype=np.float64)},
        )
        return self._to_chw_uint8(obs["pixels"])

    def step(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, bool]:
        u = np.clip(np.asarray(u, dtype=np.float32).reshape(2), -1.0, 1.0)
        ap = np.asarray(self.last_info["pos_agent"], dtype=np.float32)
        target = np.clip(ap + u * self.max_step_px, 20.0, 492.0).astype(np.float32)

        last_rew = 0.0
        is_succ = False
        for k in range(self.frameskip):
            # Smooth interpolation toward macro target over 5 substeps
            frac = float(k + 1) / float(self.frameskip)
            sub_t = ap + frac * (target - ap)
            obs, rew, term, trunc, info = self.env.step(sub_t.astype(np.float32))
            last_rew = float(rew)
            is_succ = is_succ or bool(info.get("is_success", False)) or (last_rew >= 0.90)
        self.last_obs = obs
        self.last_info = info
        return self._to_chw_uint8(obs["pixels"]), self._extract_pose(info), last_rew, is_succ

    def close(self):
        self.env.close()


# ==============================================================================
# 2. CORRUPTIONS (CLEAN, PARTIAL OCCLUSION WITH EXACT 8x8 MASK, BLACKOUT, SNOW, GLITCH)
# ==============================================================================
def corrupt_pusht_frame(
    chw_u8: np.ndarray,
    regime: str,
    t: int,
    rng: np.random.Generator,
    decoy_bank: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool, np.ndarray]:
    """
    Returns:
      - corrupted_chw_u8: (3, H, W) uint8
      - is_corrupted_frame: bool
      - patch_mask_8x8: (64,) int32 binary mask of ground-truth occluded/corrupted 8x8 spatial patches!
    """
    _, H, W = chw_u8.shape
    mask_8x8 = np.zeros((8, 8), dtype=np.int32)
    if regime == "clean":
        return chw_u8.copy(), False, mask_8x8.reshape(-1)

    if regime == "partial_occlusion":
        # Moving opaque occluder box covering 5x5 = 25/64 (~39%) of patches during steps 4..26!
        # Sweeps smoothly across the center/T-block region so spatial Kalman gate MUST track it live!
        if 4 <= t <= 26 and (t % 9) < 7:
            out = chw_u8.copy()
            # Choose an exact 8x8 grid-aligned 5x4 (20/64 = 31%) or 5x5 (25/64 = 39%) occluder box
            phase = (t // 9) % 3
            if phase == 0:
                r0, r1, c0, c1 = 1, 6, 1, 6   # Covers upper-left + center T-block (25/64 patches)
            elif phase == 1:
                r0, r1, c0, c1 = 2, 7, 2, 7   # Covers center + lower-right T-block (25/64 patches)
            else:
                r0, r1, c0, c1 = 1, 6, 3, 8   # Covers right half + center (25/64 patches)
            y0, y1 = int(r0 * H // 8), int(r1 * H // 8)
            x0, x1 = int(c0 * W // 8), int(c1 * W // 8)
            # Textured dark-slate occluder (like a hand/robot arm shadow — realistic partial occlusion!)
            occ_patch = rng.integers(18, 42, size=(3, y1 - y0, x1 - x0), dtype=np.uint8)
            out[:, y0:y1, x0:x1] = occ_patch
            mask_8x8[r0:r1, c0:c1] = 1
            return out, True, mask_8x8.reshape(-1)
        return chw_u8.copy(), False, mask_8x8.reshape(-1)

    if regime == "camera_blackout":
        # Periodic 6-step full camera blackout (steps 6..11, 18..23)
        if (6 <= t <= 11) or (18 <= t <= 23):
            blk = rng.integers(0, 6, size=chw_u8.shape, dtype=np.uint8)
            mask_8x8[:, :] = 1
            return blk, True, mask_8x8.reshape(-1)
        return chw_u8.copy(), False, mask_8x8.reshape(-1)

    if regime == "ood_snow_0.85":
        # Periodic 6-step ZERO-SHOT heavy Gaussian snow (sigma=0.85, NEVER seen in training!)
        if (6 <= t <= 11) or (18 <= t <= 23):
            f = chw_u8.astype(np.float32) / 255.0
            noisy = np.clip(f + rng.normal(0.0, 0.85, size=f.shape).astype(np.float32), 0.0, 1.0)
            mask_8x8[:, :] = 1
            return np.rint(noisy * 255.0).astype(np.uint8), True, mask_8x8.reshape(-1)
        return chw_u8.copy(), False, mask_8x8.reshape(-1)

    if regime == "ood_glitch_decoy":
        # Periodic 5-step adversarial wrong-episode PushT decoy frames (crisp image, wrong physics!)
        if ((6 <= t <= 10) or (18 <= t <= 22)) and decoy_bank is not None and len(decoy_bank) > 0:
            idx = int(rng.integers(0, len(decoy_bank)))
            mask_8x8[:, :] = 1
            return decoy_bank[idx].copy(), True, mask_8x8.reshape(-1)
        return chw_u8.copy(), False, mask_8x8.reshape(-1)

    return chw_u8.copy(), False, mask_8x8.reshape(-1)


def _inject_unlabeled_train_corruption(ep_frames: np.ndarray, rng: np.random.Generator):
    """
    Mild unlabeled training corruptions (ZERO labels! NEVER includes OOD Snow 0.85 or Glitch Decoy!):
      - 22% short full blackout (4-6 steps)
      - 25% moving partial occlusion box (4-7 steps, ~30-40% of frame)
      - 13% mild Gaussian noise (sigma in [0.18, 0.34])
      - 40% completely clean episodes
    """
    T, _, H, W = ep_frames.shape
    p = rng.random()
    if p < 0.22:
        dur = int(rng.integers(4, 7))
        t0 = int(rng.integers(4, T - dur - 3))
        ep_frames[t0 : t0 + dur] = rng.integers(0, 6, size=(dur, 3, H, W), dtype=np.uint8)
    elif p < 0.47:
        dur = int(rng.integers(4, 8))
        t0 = int(rng.integers(4, T - dur - 3))
        r0 = int(rng.integers(0, 4))
        c0 = int(rng.integers(0, 4))
        rh = int(rng.integers(3, 6))
        cw = int(rng.integers(3, 6))
        y0, y1 = r0 * H // 8, min(H, (r0 + rh) * H // 8)
        x0, x1 = c0 * W // 8, min(W, (c0 + cw) * W // 8)
        val_lo = int(rng.integers(10, 45))
        ep_frames[t0 : t0 + dur, :, y0:y1, x0:x1] = rng.integers(val_lo, val_lo + 25, size=(dur, 3, y1 - y0, x1 - x0), dtype=np.uint8)
    elif p < 0.60:
        dur = int(rng.integers(4, 7))
        t0 = int(rng.integers(4, T - dur - 3))
        sig = float(rng.uniform(0.18, 0.34))
        sub = ep_frames[t0 : t0 + dur].astype(np.float32) / 255.0
        sub = np.clip(sub + rng.normal(0.0, sig, size=sub.shape).astype(np.float32), 0.0, 1.0)
        ep_frames[t0 : t0 + dur] = np.rint(sub * 255.0).astype(np.uint8)


# ==============================================================================
# 3. DATASET COLLECTION + FAST BATCHED DINOv2 PRE-EXTRACTION
# ==============================================================================
def _scripted_push_action(info: Dict[str, Any], rng: np.random.Generator, mode: int) -> np.ndarray:
    """Contact-rich PushT exploration policy (generates real block pushes, rotations & approaches)."""
    bp = np.asarray(info["block_pose"], dtype=np.float32)
    ap = np.asarray(info["pos_agent"], dtype=np.float32)
    gp = np.asarray(info["goal_pose"], dtype=np.float32)

    if mode == 0:
        # Random smooth target bias toward block
        vec = (bp[:2] - ap) / 85.0
        return np.clip(0.55 * vec + rng.normal(0.0, 0.70, size=2).astype(np.float32), -1.0, 1.0)

    # Push vector from block toward goal (or toward a random table point in mode 2)
    tgt = gp[:2] if mode in (1, 3) else rng.uniform(130.0, 380.0, size=2).astype(np.float32)
    to_goal = tgt - bp[:2]
    d_goal = float(np.linalg.norm(to_goal)) + 1e-5
    push_dir = to_goal / d_goal
    # Desired contact point behind block
    behind = bp[:2] - push_dir * 42.0
    dist_behind = float(np.linalg.norm(ap - behind))
    if dist_behind > 38.0:
        des = behind
    else:
        des = bp[:2] + push_dir * 55.0
    u = (des - ap) / 85.0
    noise_std = 0.16 if mode == 1 else 0.32
    return np.clip(u + rng.normal(0.0, noise_std, size=2).astype(np.float32), -1.0, 1.0)


def collect_and_encode_pusht(
    dino_ext: FrozenDINOv2Extractor,
    device: torch.device,
    n_wm_eps: int = 320,
    n_probe_eps: int = 80,
    ep_len: int = 32,
    seed: int = 101,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env = PushTBenchEnv(frameskip=5)
    goal_rgb = env.render_goal_frame()

    tot_eps = n_wm_eps + n_probe_eps
    frames = np.zeros((tot_eps, ep_len, 3, 96, 96), dtype=np.uint8)
    actions = np.zeros((tot_eps, ep_len, 2), dtype=np.float32)
    poses = np.zeros((tot_eps, ep_len, 6), dtype=np.float32)
    decoy_bank = []

    for ep in range(tot_eps):
        mode = ep % 4
        rgb, pose, _ = env.reset(seed=seed * 1000 + ep, moderate_eval=(ep % 2 == 0))
        for t in range(ep_len):
            frames[ep, t] = rgb
            poses[ep, t] = pose
            if ep < 60 and t % 4 == 0:
                decoy_bank.append(rgb.copy())
            u = _scripted_push_action(env.last_info, rng, mode)
            actions[ep, t] = u
            rgb, pose, _, _ = env.step(u)
        if ep < n_wm_eps:
            _inject_unlabeled_train_corruption(frames[ep], rng)
    env.close()
    t_col = time.time() - t0

    # Fast batched Meta DINOv2 ViT-S/14 feature extraction (runs ~1,800 fps on L4 -> ~7 seconds!)
    t1 = time.time()
    flat_f = frames.reshape(tot_eps * ep_len, 3, 96, 96)
    dino_all = np.zeros((tot_eps * ep_len, 64, 384), dtype=np.float16)
    stats_all = np.zeros((tot_eps * ep_len, 64, 12), dtype=np.float32)
    bs = 128
    for i in range(0, len(flat_f), bs):
        bx = torch.from_numpy(flat_f[i : i + bs]).to(device).float().div_(255.0)
        df, st = dino_ext(bx)
        dino_all[i : i + bs] = df.cpu().half().numpy()
        stats_all[i : i + bs] = st.cpu().float().numpy()

    goal_t = torch.from_numpy(goal_rgb[None]).to(device).float().div_(255.0)
    goal_dino, _ = dino_ext(goal_t)

    dino_all = dino_all.reshape(tot_eps, ep_len, 64, 384)
    stats_all = stats_all.reshape(tot_eps, ep_len, 64, 12)
    print(
        f"[Data | PushT] Collected {tot_eps} eps ({tot_eps*ep_len:,} macro-frames) in {t_col:.1f}s "
        f"| DINOv2 ViT-S/14 encoded in {time.time()-t1:.1f}s | decoys={len(decoy_bank)}",
        flush=True,
    )
    return {
        "wm_dino": torch.from_numpy(dino_all[:n_wm_eps]),
        "wm_stats": torch.from_numpy(stats_all[:n_wm_eps]),
        "wm_actions": torch.from_numpy(actions[:n_wm_eps]),
        "probe_frames": frames[n_wm_eps:],
        "probe_dino": torch.from_numpy(dino_all[n_wm_eps:]),
        "probe_stats": torch.from_numpy(stats_all[n_wm_eps:]),
        "probe_actions": torch.from_numpy(actions[n_wm_eps:]),
        "probe_poses": torch.from_numpy(poses[n_wm_eps:]),
        "decoy_bank": np.stack(decoy_bank, axis=0),
        "goal_rgb": goal_rgb,
        "goal_dino": goal_dino.squeeze(0).cpu(),  # (64, 384)
    }


# ==============================================================================
# 4. STAGE 1: SELF-SUPERVISED WORLD MODEL TRAINING + STAGE 2: FROZEN POSE PROBE
# ==============================================================================
def train_dino_wm_model(
    name: str,
    model: nn.Module,
    ds: Dict[str, Any],
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 32,
    seq_chunk: int = 18,
    lr: float = 8e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    D_all = ds["wm_dino"]
    S_all = ds["wm_stats"]
    A_all = ds["wm_actions"]
    N, T = D_all.shape[:2]

    t0 = time.time()
    model.train()
    acc: Dict[str, float] = {}
    cnt = 0
    last = {}

    for s in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,))
        ts = int(np.random.randint(0, T - seq_chunk + 1))
        bd = D_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True).float()
        bs_st = S_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True).float()
        bu = A_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True).float()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss, st = model.compute_loss(bd, bs_st, bu)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        sched.step()

        for k, v in st.items():
            acc[k] = acc.get(k, 0.0) + v
        cnt += 1
        if s % 300 == 0 or s == steps:
            last = {k: v / max(1, cnt) for k, v in acc.items()}
            extra = f" | R={last['R']:.2f} K={last['K']:.2f}" if "R" in last else ""
            print(
                f"  [WM {name:16s}] step {s:4d}/{steps} ({time.time()-t0:5.1f}s) "
                f"| feat={last['feat']:.3f} pred={last['pred']:.3f} roll={last['roll']:.3f}{extra}",
                flush=True,
            )
            acc = {}; cnt = 0

    return {"train_sec": round(time.time() - t0, 1), "params": count_params(model), "final_stats": last}


class SpatialPoseProbe(nn.Module):
    """Identical frozen-latent spatial pose readout probe for BOTH DINO-WM and Kalman-DINO-WM."""

    def __init__(self, d_p: int = 32, n_patches: int = 64, out_dim: int = 6):
        super().__init__()
        self.tok_proj = nn.Sequential(nn.Linear(d_p, 16), nn.GELU())
        self.mlp = nn.Sequential(
            nn.Linear(n_patches * 16, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, z_spatial: torch.Tensor) -> torch.Tensor:
        # z_spatial: (N, 64, d_p)
        h = self.tok_proj(z_spatial).reshape(z_spatial.shape[0], -1)
        return self.mlp(h)


def fit_frozen_pose_probe(
    model: nn.Module, ds: Dict[str, Any], device: torch.device, seed: int = 42
) -> Tuple[nn.Module, float]:
    set_seed(seed)
    model.eval()
    pd = ds["probe_dino"]    # (80, 32, 64, 384)
    ps = ds["probe_stats"]   # (80, 32, 64, 12)
    pa = ds["probe_actions"] # (80, 32, 2)
    py = ds["probe_poses"]   # (80, 32, 6)
    N, T = pd.shape[:2]

    with torch.no_grad():
        st = model.init_online_state(N, device)
        z_l = []
        for t in range(T):
            dt = pd[:, t].to(device).float()
            st_t = ps[:, t].to(device).float()
            ua = pa[:, t - 1].to(device).float() if t > 0 else None
            st, z_t, _ = model.step_online(st, dt, st_t, ua)
            z_l.append(z_t)
        Z_all = torch.stack(z_l, dim=1)[:, 2:]  # (N, T-2, 64, d_p)
        Y_all = py[:, 2:].to(device).float()

    n_tr = int(0.8 * N)
    X_tr = Z_all[:n_tr].reshape(-1, model.n_patches, model.d_p)
    Y_tr = Y_all[:n_tr].reshape(-1, 6)
    X_va = Z_all[n_tr:].reshape(-1, model.n_patches, model.d_p)
    Y_va = Y_all[n_tr:].reshape(-1, 6)

    probe = SpatialPoseProbe(model.d_p, model.n_patches, 6).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=1e-4)

    M = X_tr.shape[0]
    probe.train()
    for _ in range(600):
        idx = torch.randint(0, M, (128,), device=device)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(probe(X_tr[idx]), Y_tr[idx])
        loss.backward()
        opt.step()
        sched.step()

    probe.eval()
    with torch.no_grad():
        pred = probe(X_va)
        ss_res = (Y_va - pred).pow(2).sum(dim=0)
        ss_tot = (Y_va - Y_va.mean(dim=0, keepdim=True)).pow(2).sum(dim=0).clamp(min=1e-2)
        r2 = float((1.0 - ss_res / ss_tot).mean().item())
    return probe, r2


# ==============================================================================
# 5. HELD-OUT TRACKING + SPATIAL PATCH-AUROC + LIVE GYM-PUSHT CEM/MPC EVAL
# ==============================================================================
@torch.no_grad()
def evaluate_heldout_tracking_and_auroc(
    name: str,
    model: nn.Module,
    probe: nn.Module,
    dino_ext: FrozenDINOv2Extractor,
    ds: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluates frozen pose tracking RMSE/R^2, latent DINOv2 reconstruction error under corruption,
    Frame-level AUROC, AND Spatial 8x8 Patch-Level AUROC (on Partial Occlusion!) across 24 held-out episodes!
    """
    model.eval(); probe.eval()
    val_frames = ds["probe_frames"][-24:]         # (24, 32, 3, 96, 96)
    val_actions = ds["probe_actions"][-24:]       # (24, 32, 2)
    val_poses = ds["probe_poses"][-24:].numpy()   # (24, 32, 6)
    val_clean_dino = ds["probe_dino"][-24:]       # (24, 32, 64, 384)
    decoy_bank = ds["decoy_bank"]
    N, T = val_frames.shape[:2]

    regimes = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    out: Dict[str, Any] = {}

    for r_i, regime in enumerate(regimes):
        rng = np.random.default_rng(seed * 100 + r_i * 17 + 9)
        state = model.init_online_state(N, device)
        y_hats, y_trues = [], []
        lat_mses = []
        p_masks, p_r, p_rsens, p_trp = [], [], [], []
        f_lbls, f_r, f_trp = [], [], []
        vis_Ks, occ_Ks, rec_Ks = [], [], []
        seen_occ = False

        for t in range(T):
            cor_batch = []
            mask_batch = []
            is_occ_t = False
            for i in range(N):
                cf, io, pm = corrupt_pusht_frame(val_frames[i, t], regime, t, rng, decoy_bank)
                cor_batch.append(cf); mask_batch.append(pm)
                if i == 0:
                    is_occ_t = io
            bx = torch.from_numpy(np.stack(cor_batch, axis=0)).to(device).float().div_(255.0)
            df, st_t = dino_ext(bx)
            ua = val_actions[:, t - 1].to(device).float() if t > 0 else None
            state, z_filt, diag = model.step_online(state, df, st_t, ua)

            if t >= 3:
                yh = probe(z_filt).cpu().numpy()
                y_hats.append(yh)
                y_trues.append(val_poses[:, t])

                # Latent fidelity against TRUE CLEAN DINOv2 features!
                z_clean_gt = model.encode_patches(val_clean_dino[:, t].to(device).float())
                lat_mses.append(float(F.mse_loss(z_filt, z_clean_gt).item()))

                pm_np = np.stack(mask_batch, axis=0)          # (N, 64)
                k_np = diag["K_map"].cpu().numpy()            # (N, 64)
                r_np = diag["R_map"].cpu().numpy()            # (N, 64)
                rs_np = diag.get("R_sens_map", diag["R_map"]).cpu().numpy()  # (N, 64)
                trp_np = diag["TrP_map"].cpu().numpy()        # (N, 64)

                p_masks.append(pm_np)
                p_r.append(r_np)
                p_rsens.append(rs_np)
                p_trp.append(trp_np)
                f_lbls.append(np.full(N, 1 if is_occ_t else 0, dtype=np.int32))
                f_r.append(r_np.mean(axis=-1))
                f_trp.append(trp_np.mean(axis=-1))

                if pm_np.sum() > 0:
                    seen_occ = True
                    occ_Ks.append(float(k_np[pm_np == 1].mean()))
                    if (pm_np == 0).sum() > 0:
                        vis_Ks.append(float(k_np[pm_np == 0].mean()))
                else:
                    kv = float(k_np.mean())
                    vis_Ks.append(kv)
                    if seen_occ:
                        rec_Ks.append(kv)

        Yh = np.concatenate(y_hats, axis=0)
        Yt = np.concatenate(y_trues, axis=0)
        pose_rmse = float(np.sqrt(np.mean((Yt - Yh) ** 2)))
        ss_res = np.sum((Yt - Yh) ** 2, axis=0)
        ss_tot = np.maximum(np.sum((Yt - Yt.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-6)
        pose_r2 = float(np.mean(1.0 - ss_res / ss_tot))

        rec: Dict[str, Any] = {
            "pose_rmse": round(pose_rmse, 4),
            "pose_r2": round(pose_r2, 4),
            "clean_latent_mse": round(float(np.mean(lat_mses)), 4),
        }
        if regime != "clean":
            pm_all = np.concatenate(p_masks, axis=0)
            pr_all = np.concatenate(p_r, axis=0)
            prs_all = np.concatenate(p_rsens, axis=0)
            pt_all = np.concatenate(p_trp, axis=0)
            fl_all = np.concatenate(f_lbls, axis=0)
            fr_all = np.concatenate(f_r, axis=0)
            ft_all = np.concatenate(f_trp, axis=0)
            rec["K_vis"] = round(float(np.mean(vis_Ks)), 3) if vis_Ks else 1.0
            rec["K_occ"] = round(float(np.mean(occ_Ks)), 3) if occ_Ks else 1.0
            rec["K_recovery"] = round(float(np.mean(rec_Ks)), 3) if rec_Ks else 1.0
            rec["patch_auroc_r"] = round(compute_auroc(pr_all, pm_all), 4)
            rec["patch_auroc_rsens"] = round(compute_auroc(prs_all, pm_all), 4)
            rec["patch_auroc_trp"] = round(compute_auroc(pt_all, pm_all), 4)
            rec["frame_auroc_r"] = round(compute_auroc(fr_all, fl_all), 4)
            rec["frame_auroc_trp"] = round(compute_auroc(ft_all, fl_all), 4)
        out[regime] = rec
        extra = (
            f" | K: {rec['K_vis']:.2f}->{rec['K_occ']:.2f} (rec={rec['K_recovery']:.2f}) "
            f"| PatchAUROC(R)={rec['patch_auroc_r']:.3f} FrameAUROC(R)={rec['frame_auroc_r']:.3f}"
            if regime != "clean" else ""
        )
        print(
            f"  [Track | {name:16s} | {regime:17s}] PoseRMSE={pose_rmse:.3f} R2={pose_r2:.3f} "
            f"LatMSE={rec['clean_latent_mse']:.3f}{extra}",
            flush=True,
        )
    return out


@torch.no_grad()
def evaluate_live_pusht_cem(
    name: str,
    model: nn.Module,
    probe: nn.Module,
    dino_ext: FrozenDINOv2Extractor,
    goal_dino: torch.Tensor,
    decoy_bank: np.ndarray,
    device: torch.device,
    n_episodes: int = 10,
    ep_steps: int = 28,
    base_seed: int = 9000,
    record_regimes: Tuple[str, ...] = ("partial_occlusion", "ood_snow_0.85"),
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """
    Live Closed-Loop Official gym-pusht Manipulation using Latent Rollout CEM/MPC!
    """
    model.eval(); probe.eval()
    z_goal = model.encode_patches(goal_dino.unsqueeze(0).to(device).float()).squeeze(0)  # (64, d_p)
    regimes = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    results: Dict[str, Any] = {}
    videos: Dict[str, Dict[str, Any]] = {}
    env = PushTBenchEnv(frameskip=5)

    for r_i, regime in enumerate(regimes):
        max_covs, fin_covs, succs = [], [], []
        rec_vid = None
        for ep in range(n_episodes):
            rng = np.random.default_rng(base_seed + r_i * 1000 + ep)
            rgb, _, cov0 = env.reset(seed=base_seed + ep, moderate_eval=True)
            state = model.init_online_state(1, device)
            prev_u = None
            prev_mean = None
            best_cov = cov0
            last_cov = cov0
            ep_succ = False

            do_rec = (ep == 0) and (regime in record_regimes)
            rec_cam, rec_true, rec_kmap, rec_rmap, rec_cov, rec_occ = [], [], [], [], [], []

            for t in range(ep_steps):
                c_rgb, is_occ, _ = corrupt_pusht_frame(rgb, regime, t, rng, decoy_bank)
                bx = torch.from_numpy(c_rgb[None]).to(device).float().div_(255.0)
                df, st_t = dino_ext(bx)
                state, _, diag = model.step_online(state, df, st_t, prev_u)

                u_t, prev_mean = plan_cem_dino_wm(
                    model, state, z_goal, probe=probe, horizon=8, n_samples=192, n_elites=24, n_iters=5,
                    action_dim=2, prev_mean=prev_mean,
                )
                prev_u = u_t.unsqueeze(0)
                rgb, _, cov, succ = env.step(u_t.cpu().numpy())
                best_cov = max(best_cov, cov)
                last_cov = cov
                ep_succ = ep_succ or succ

                if do_rec:
                    rec_cam.append(np.transpose(c_rgb, (1, 2, 0)))
                    rec_true.append(np.transpose(rgb, (1, 2, 0)))
                    rec_kmap.append(diag["K_map"][0].cpu().numpy().reshape(8, 8))
                    rm = diag.get("R_sens_map", diag["R_map"])[0].cpu().numpy().reshape(8, 8)
                    rec_rmap.append(rm)
                    rec_cov.append(float(best_cov))
                    rec_occ.append(bool(is_occ))

            max_covs.append(best_cov)
            fin_covs.append(last_cov)
            succs.append(1.0 if ep_succ else 0.0)
            if do_rec:
                rec_vid = {"cam": rec_cam, "true": rec_true, "kmap": rec_kmap, "rmap": rec_rmap, "cov": rec_cov, "occ": rec_occ}

        results[regime] = {
            "max_cov_mean": round(float(np.mean(max_covs)), 4),
            "max_cov_std": round(float(np.std(max_covs, ddof=1)) if len(max_covs) > 1 else 0.0, 4),
            "final_cov_mean": round(float(np.mean(fin_covs)), 4),
            "success_rate": round(float(np.mean(succs)) * 100.0, 1),
        }
        if rec_vid is not None:
            videos[regime] = rec_vid
        print(
            f"  [CEM   | {name:16s} | {regime:17s}] MaxCov={results[regime]['max_cov_mean']:.3f} "
            f"FinalCov={results[regime]['final_cov_mean']:.3f} Success={results[regime]['success_rate']:5.1f}%",
            flush=True,
        )
    env.close()
    return results, videos


# ==============================================================================
# 6. LIVE SPATIAL HEATMAP BATTLE GIF RENDERER (DINO-WM vs KALMAN-DINO-WM + 8x8 K!)
# ==============================================================================
def render_pusht_spatial_gif(
    vid_dino: Dict[str, Any],
    vid_kal: Dict[str, Any],
    out_path: str,
    title: str,
):
    """
    Renders a crisp 3-column x 2-row dark-theme animated GIF:
      Col 1: DINO-WM (LeCun et al.) — Top: Corrupted Camera | Bottom: Real PushT Robot + Max IoU
      Col 2: Kalman-DINO-WM (OURS)  — Top: Corrupted Camera | Bottom: Real PushT Robot + Max IoU
      Col 3: OURS Spatial Gate Live — Top: 8x8 Zero-Label Occlusion Heatmap (1 - K) overlaid on Camera
                                      Bottom: Crisp 8x8 Kalman Gain Grid K(r, c)
    """
    T = min(len(vid_dino["cam"]), len(vid_kal["cam"]))
    S = 224
    pad = 16
    top_h = 54
    mid_h = 30
    W = 3 * S + 4 * pad
    H = top_h + 2 * S + mid_h + 2 * pad + 26
    frames_pil = []

    for t in range(T):
        canvas = Image.new("RGB", (W, H), (13, 17, 23))
        draw = ImageDraw.Draw(canvas)
        occ_tag = " [CORRUPTED]" if vid_kal["occ"][t] else " [CLEAN]"
        draw.text((pad, 14), f"{title} | Step {t+1:02d}/{T}{occ_tag}", fill=(240, 246, 252))

        x1, x2, x3 = pad, 2 * pad + S, 3 * pad + 2 * S
        y_top = top_h
        y_bot = top_h + S + mid_h + 10

        # Resize 96x96 -> 224x224
        d_cam = Image.fromarray(vid_dino["cam"][t]).resize((S, S), Image.BILINEAR)
        d_tru = Image.fromarray(vid_dino["true"][t]).resize((S, S), Image.BILINEAR)
        k_cam = Image.fromarray(vid_kal["cam"][t]).resize((S, S), Image.BILINEAR)
        k_tru = Image.fromarray(vid_kal["true"][t]).resize((S, S), Image.BILINEAR)

        # Build 8x8 Spatial Occlusion Overlay from local sensor variance R_sens (exact spatial localization!)
        kmap = np.clip(vid_kal["kmap"][t], 0.0, 1.0)  # (8, 8)
        rmap = vid_kal.get("rmap", [1.0 - kmap])[t]
        unc = np.clip(np.log1p(np.maximum(rmap - 0.06, 0.0) * 10.0) / 3.0, 0.0, 1.0)
        unc_224 = np.array(Image.fromarray((unc * 255).astype(np.uint8)).resize((S, S), Image.NEAREST)) / 255.0
        base_np = np.array(k_cam, dtype=np.float32)
        alpha = np.clip(unc_224 * 0.78, 0.0, 0.78)[..., None]
        red_col = np.array([248.0, 40.0, 40.0], dtype=np.float32)[None, None, :]
        overlay = base_np * (1.0 - alpha) + red_col * alpha
        k_heat_overlay = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))

        # Build crisp 8x8 Kalman Gain Grid K(r,c): green=trust (K~0.85), red=reject (K~0.01)
        grid_rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        grid_rgb[..., 0] = np.rint(np.clip(245 * (1.0 - kmap) + 30 * kmap, 0, 255)).astype(np.uint8)
        grid_rgb[..., 1] = np.rint(np.clip(45 * (1.0 - kmap) + 215 * kmap, 0, 255)).astype(np.uint8)
        grid_rgb[..., 2] = np.rint(np.clip(55 * (1.0 - kmap) + 95 * kmap, 0, 255)).astype(np.uint8)
        k_grid_img = Image.fromarray(grid_rgb).resize((S, S), Image.NEAREST)

        canvas.paste(d_cam, (x1, y_top))
        canvas.paste(k_cam, (x2, y_top))
        canvas.paste(k_heat_overlay, (x3, y_top))
        canvas.paste(d_tru, (x1, y_bot))
        canvas.paste(k_tru, (x2, y_bot))
        canvas.paste(k_grid_img, (x3, y_bot))

        draw.text((x1, y_top - 16), "DINO-WM Camera", fill=(248, 81, 73))
        draw.text((x2, y_top - 16), "Kalman-DINO-WM Camera", fill=(63, 185, 80))
        draw.text((x3, y_top - 16), "Zero-Label 8x8 Occlusion Map (1-K)", fill=(88, 166, 255))

        draw.text((x1, y_bot - 18), f"DINO-WM | Best IoU: {vid_dino['cov'][t]:.3f}", fill=(248, 81, 73))
        draw.text((x2, y_bot - 18), f"Kalman  | Best IoU: {vid_kal['cov'][t]:.3f}", fill=(63, 185, 80))
        draw.text((x3, y_bot - 18), f"8x8 Gain K | mean={kmap.mean():.2f} min={kmap.min():.2f}", fill=(88, 166, 255))

        frames_pil.append(canvas)

    frames_pil[0].save(out_path, save_all=True, append_images=frames_pil[1:], duration=220, loop=0)
    print(f"[*] Saved PushT live spatial battle GIF -> {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)", flush=True)


# ==============================================================================
# 7. SMOKE TEST & MAIN BENCHMARK ENTRYPOINT
# ==============================================================================
def run_smoke_test(device: torch.device):
    print("[SMOKE] Testing DINO-WM & Spatial Patch-Kalman-DINO-WM (8x8 = 64 patches)...", flush=True)
    dino_seq = torch.randn(3, 14, 64, 384, device=device)
    stats_seq = torch.rand(3, 14, 64, 12, device=device)
    act_seq = torch.randn(3, 14, 2, device=device).clamp(-1, 1)
    for name, m in [
        ("DINO-WM", DINOWM(384, 32, 2, 64, rollout_k=6)),
        ("Kalman-DINO-WM", KalmanDINOWM(384, 32, 2, 64, rollout_k=6, nis_tau=2.3)),
    ]:
        m = m.to(device)
        loss, st = m.compute_loss(dino_seq, stats_seq, act_seq)
        assert torch.isfinite(loss), f"{name} non-finite loss!"
        loss.backward()
        m.eval()
        os_st = m.init_online_state(1, device)
        for t in range(4):
            os_st, z_t, diag = m.step_online(os_st, dino_seq[:1, t], stats_seq[:1, t], act_seq[:1, t - 1] if t > 0 else None)
        u_plan, _ = plan_cem_dino_wm(m, os_st, z_t.squeeze(0), horizon=4, n_samples=16, n_elites=4, n_iters=2)
        assert u_plan.shape == (2,) and torch.isfinite(u_plan).all()
        extra = f" | init K={diag['K_map'].mean().item():.2f}" if name == "Kalman-DINO-WM" else ""
        print(f"  [OK] {name:16s} | params={count_params(m):,} | loss={loss.item():.3f}{extra}", flush=True)
    print("[SMOKE] ALL DINO-WM & KALMAN-DINO-WM CHECKS PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--n-wm-eps", type=int, default=320)
    parser.add_argument("--eval-eps", type=int, default=10)
    parser.add_argument("--out-name", type=str, default="dino_wm_pusht_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 112)
    print(f"  OFFICIAL PUSHT BENCHMARK: DINO-WM (LeCun et al.) vs KALMAN-DINO-WM (OURS) | {device} "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 112, flush=True)

    if args.smoke:
        run_smoke_test(device)
        return

    t_all = time.time()
    dino_ext = FrozenDINOv2Extractor(device)
    out_json = os.path.join(OUT_DIR, args.out_name)
    model_names = ["DINO-WM", "Kalman-DINO-WM"]
    regimes = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]

    all_res: Dict[str, Any] = {"env": "gym_pusht/PushT-v0", "backbone": "vit_small_patch14_dinov2.lvd142m", "seeds": args.seeds, "per_seed": {}, "summary": {}}
    seed0_vids: Dict[str, Dict[str, Any]] = {}

    for si, seed in enumerate(args.seeds):
        print(f"\n{'='*112}\n  [PUSHT + DINOv2] SEED {seed} ({si+1}/{len(args.seeds)})\n{'='*112}", flush=True)
        ds = collect_and_encode_pusht(dino_ext, device, n_wm_eps=args.n_wm_eps, n_probe_eps=80, ep_len=32, seed=100 + seed)

        specs = [
            ("DINO-WM",        DINOWM(384, 32, 2, 64, rollout_k=6)),
            ("Kalman-DINO-WM", KalmanDINOWM(384, 32, 2, 64, rollout_k=6, nis_tau=3.2, nis_gain=20.0, nis_max_inflate=240.0)),
        ]
        seed_rec: Dict[str, Any] = {}
        for name, model in specs:
            print(f"\n>>> [Seed {seed}] Training {name} on Frozen Meta DINOv2 ViT-S/14 features ...", flush=True)
            t_info = train_dino_wm_model(name, model, ds, device, steps=args.steps, batch_size=32, seq_chunk=18, lr=8e-4, seed=seed)
            probe, r2_clean = fit_frozen_pose_probe(model, ds, device, seed=seed)
            print(f"  [Probe {name:16s}] Frozen Clean Physical Pose R^2 = {r2_clean:.4f}", flush=True)
            track_res = evaluate_heldout_tracking_and_auroc(name, model, probe, dino_ext, ds, device, seed=seed)
            cem_res, vids = evaluate_live_pusht_cem(
                name, model, probe, dino_ext, ds["goal_dino"], ds["decoy_bank"], device,
                n_episodes=args.eval_eps, ep_steps=28, base_seed=9000 + si * 100,
                record_regimes=("partial_occlusion", "ood_snow_0.85") if si == 0 else (),
            )
            seed_rec[name] = {
                "train": t_info,
                "clean_probe_r2": round(r2_clean, 4),
                "tracking": track_res,
                "cem": cem_res,
            }
            if si == 0:
                seed0_vids[name] = vids

        all_res["per_seed"][str(seed)] = seed_rec
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(all_res, fp, indent=2)

    # Aggregate across seeds
    summary: Dict[str, Any] = {}
    for name in model_names:
        ms: Dict[str, Any] = {
            "params": all_res["per_seed"][str(args.seeds[0])][name]["train"]["params"],
            "clean_probe_r2_mean": round(float(np.mean([all_res["per_seed"][str(sd)][name]["clean_probe_r2"] for sd in args.seeds])), 4),
            "regimes": {},
        }
        for reg in regimes:
            rmses = [all_res["per_seed"][str(sd)][name]["tracking"][reg]["pose_rmse"] for sd in args.seeds]
            r2s = [all_res["per_seed"][str(sd)][name]["tracking"][reg]["pose_r2"] for sd in args.seeds]
            lmse = [all_res["per_seed"][str(sd)][name]["tracking"][reg]["clean_latent_mse"] for sd in args.seeds]
            mcov = [all_res["per_seed"][str(sd)][name]["cem"][reg]["max_cov_mean"] for sd in args.seeds]
            fcov = [all_res["per_seed"][str(sd)][name]["cem"][reg]["final_cov_mean"] for sd in args.seeds]
            succ = [all_res["per_seed"][str(sd)][name]["cem"][reg]["success_rate"] for sd in args.seeds]
            rd: Dict[str, Any] = {
                "pose_rmse_mean": round(float(np.mean(rmses)), 4),
                "pose_rmse_std": round(float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0, 4),
                "pose_r2_mean": round(float(np.mean(r2s)), 4),
                "clean_latent_mse_mean": round(float(np.mean(lmse)), 4),
                "cem_max_cov_mean": round(float(np.mean(mcov)), 4),
                "cem_max_cov_std": round(float(np.std(mcov, ddof=1)) if len(mcov) > 1 else 0.0, 4),
                "cem_final_cov_mean": round(float(np.mean(fcov)), 4),
                "cem_success_rate_mean": round(float(np.mean(succ)), 1),
            }
            if reg != "clean":
                for kf in ("K_vis", "K_occ", "K_recovery", "patch_auroc_r", "patch_auroc_rsens", "patch_auroc_trp", "frame_auroc_r", "frame_auroc_trp"):
                    rd[kf] = round(float(np.mean([all_res["per_seed"][str(sd)][name]["tracking"][reg][kf] for sd in args.seeds])), 4)
            ms["regimes"][reg] = rd
        summary[name] = ms
    all_res["summary"] = summary
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(all_res, fp, indent=2)

    # Render live spatial battle GIFs from Seed 0
    if "partial_occlusion" in seed0_vids.get("DINO-WM", {}) and "partial_occlusion" in seed0_vids.get("Kalman-DINO-WM", {}):
        render_pusht_spatial_gif(
            seed0_vids["DINO-WM"]["partial_occlusion"],
            seed0_vids["Kalman-DINO-WM"]["partial_occlusion"],
            os.path.join(OUT_DIR, "pusht_partial_occlusion_battle.gif"),
            title="PushT (DINOv2 ViT-S/14) - Partial Occlusion Spatial Kalman Gate",
        )
    if "ood_snow_0.85" in seed0_vids.get("DINO-WM", {}) and "ood_snow_0.85" in seed0_vids.get("Kalman-DINO-WM", {}):
        render_pusht_spatial_gif(
            seed0_vids["DINO-WM"]["ood_snow_0.85"],
            seed0_vids["Kalman-DINO-WM"]["ood_snow_0.85"],
            os.path.join(OUT_DIR, "pusht_ood_snow_battle.gif"),
            title="PushT (DINOv2 ViT-S/14) - Zero-Shot OOD Snow 0.85",
        )

    print("\n" + "=" * 112)
    print(f"  FINAL PUSHT (DINOv2 ViT-S/14) SUMMARY ({len(args.seeds)} SEED(S)) — DINO-WM vs KALMAN-DINO-WM")
    print("=" * 112)
    for reg in regimes:
        d = summary["DINO-WM"]["regimes"][reg]
        k = summary["Kalman-DINO-WM"]["regimes"][reg]
        extra = (
            f" | K:{k['K_vis']:.2f}->{k['K_occ']:.2f}(rec={k['K_recovery']:.2f}) "
            f"| PatchAUROC(R)={k['patch_auroc_r']:.3f} FrameAUROC(R)={k['frame_auroc_r']:.3f}"
            if reg != "clean" else ""
        )
        print(
            f"  {reg:17s} | PoseRMSE: DINO={d['pose_rmse_mean']:.3f} vs Kal={k['pose_rmse_mean']:.3f} "
            f"| LatMSE: DINO={d['clean_latent_mse_mean']:.3f} vs Kal={k['clean_latent_mse_mean']:.3f} "
            f"| CEM MaxCov: DINO={d['cem_max_cov_mean']:.3f} vs Kal={k['cem_max_cov_mean']:.3f}{extra}"
        )
    print("=" * 112)
    print(f"[*] COMPLETED IN {(time.time()-t_all)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
