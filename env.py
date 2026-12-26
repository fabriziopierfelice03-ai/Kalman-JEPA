"""
env.py — Occluded 2D Physics World (32x32 pixel sequences, zero ground-truth leakage).

Generates synthetic trajectories of a bouncing ball in a 2D arena with:
  - Smooth linear kinematics + nonlinear elastic wall bounces
  - Train regime: mixed clean frames, moderate variable sensor noise, and random short occlusions
  - 4 Strictly Disjoint Evaluation Regimes:
      1. clean            : No occlusions, low sensor noise (sigma=0.03)
      2. wall_occlusion   : Persistent central black wall (x in [11, 21]) hiding the ball for ~6-14 frames
      3. random_blackout  : Sudden 8-frame total camera blackouts
      4. ood_sensor_noise : Heavy zero-shot OOD snow/Gaussian noise bursts (sigma=0.75-0.95)
"""

from typing import Dict, Tuple
import numpy as np
import torch


def render_ball_frames(
    xs: np.ndarray,
    ys: np.ndarray,
    img_size: int = 32,
    ball_sigma: float = 2.0,
) -> np.ndarray:
    """Vectorized Gaussian ball renderer -> shape (N, T, 1, H, W) in [0, 1]."""
    grid = np.arange(img_size, dtype=np.float32)
    gy, gx = np.meshgrid(grid, grid, indexing="ij")  # (H, W)
    dx = gx[None, None, :, :] - xs[:, :, None, None]
    dy = gy[None, None, :, :] - ys[:, :, None, None]
    frames = np.exp(-0.5 * (dx * dx + dy * dy) / (ball_sigma * ball_sigma))
    return frames[:, :, None, :, :].astype(np.float32)


def generate_physics_dataset(
    n_seq: int,
    seq_len: int = 36,
    regime: str = "train",
    seed: int = 42,
    img_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """
    Generates (N, T, 1, 32, 32) noisy/occluded pixel videos + ground-truth states (x, y, vx, vy)
    STRICTLY reserved for post-hoc frozen linear probing & evaluation.
    """
    rng = np.random.default_rng(seed)
    margin = 4.0
    lo, hi = margin, float(img_size) - margin

    xs = np.zeros((n_seq, seq_len), dtype=np.float32)
    ys = np.zeros((n_seq, seq_len), dtype=np.float32)
    vxs = np.zeros((n_seq, seq_len), dtype=np.float32)
    vys = np.zeros((n_seq, seq_len), dtype=np.float32)

    # Initial positions & speeds (fast enough to cross arena & wall cleanly)
    x = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
    y = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_seq).astype(np.float32)
    speeds = rng.uniform(1.1, 2.1, size=n_seq).astype(np.float32)
    vx = speeds * np.cos(angles)
    vy = speeds * np.sin(angles)

    # For wall_occlusion evaluation, ensure balls actually traverse the central wall!
    if regime == "wall_occlusion":
        start_left = rng.random(n_seq) < 0.5
        x = np.where(start_left, rng.uniform(lo + 0.5, 9.5, n_seq), rng.uniform(22.5, hi - 0.5, n_seq)).astype(np.float32)
        vx_mag = rng.uniform(1.0, 1.8, n_seq).astype(np.float32)
        vx = np.where(start_left, vx_mag, -vx_mag)
        vy = rng.uniform(-1.2, 1.2, n_seq).astype(np.float32)

    for t in range(seq_len):
        xs[:, t] = x
        ys[:, t] = y
        vxs[:, t] = vx
        vys[:, t] = vy

        # Small physical process jitter + elastic wall bounces
        x_next = x + vx
        y_next = y + vy

        hit_lo_x = x_next < lo
        hit_hi_x = x_next > hi
        x_next = np.where(hit_lo_x, 2.0 * lo - x_next, x_next)
        x_next = np.where(hit_hi_x, 2.0 * hi - x_next, x_next)
        vx = np.where(hit_lo_x | hit_hi_x, -vx, vx)

        hit_lo_y = y_next < lo
        hit_hi_y = y_next > hi
        y_next = np.where(hit_lo_y, 2.0 * lo - y_next, y_next)
        y_next = np.where(hit_hi_y, 2.0 * hi - y_next, y_next)
        vy = np.where(hit_lo_y | hit_hi_y, -vy, vy)

        # Tiny velocity process noise so true world isn't 100% deterministic
        vx = np.clip(vx + rng.normal(0.0, 0.02, size=n_seq).astype(np.float32), -2.4, 2.4)
        vy = np.clip(vy + rng.normal(0.0, 0.02, size=n_seq).astype(np.float32), -2.4, 2.4)
        x, y = x_next, y_next

    clean_frames = render_ball_frames(xs, ys, img_size=img_size, ball_sigma=2.0)
    frames = clean_frames.copy()
    is_occluded = np.zeros((n_seq, seq_len), dtype=np.float32)
    noise_sigma = np.full((n_seq, seq_len), 0.03, dtype=np.float32)

    if regime == "train":
        # Realistic mixed training distribution:
        # - Baseline noise varies per sequence/frame in [0.02, 0.15]
        # - 35% of sequences have a random 4-7 frame camera blackout
        # - 30% of sequences have a random 4-6 frame moderate noise burst (sigma=0.35)
        # - 25% of sequences have a narrow central occluder strip (x in [13, 19])
        base_sig = rng.uniform(0.02, 0.12, size=(n_seq, 1)).astype(np.float32)
        noise_sigma[:] = base_sig

        # Narrow occluder on 25% of training sequences
        has_strip = rng.random(n_seq) < 0.25
        for i in np.where(has_strip)[0]:
            frames[i, :, :, :, 13:19] = 0.0
            occ_mask = (xs[i] >= 12.5) & (xs[i] <= 19.5)
            is_occluded[i, occ_mask] = 1.0

        # Random camera blackout bursts on 35% of training sequences
        has_blackout = rng.random(n_seq) < 0.35
        for i in np.where(has_blackout)[0]:
            dur = int(rng.integers(4, min(8, max(5, seq_len // 3))))
            lo_t = min(6, max(2, seq_len // 5))
            hi_t = max(lo_t + 1, seq_len - dur - 2)
            t0 = int(rng.integers(lo_t, hi_t))
            frames[i, t0 : t0 + dur] = 0.0
            is_occluded[i, t0 : t0 + dur] = 1.0

        # Moderate sensor noise bursts on 30% of training sequences
        has_burst = rng.random(n_seq) < 0.30
        for i in np.where(has_burst)[0]:
            dur = int(rng.integers(4, min(7, max(5, seq_len // 3))))
            lo_t = min(6, max(2, seq_len // 5))
            hi_t = max(lo_t + 1, seq_len - dur - 2)
            t0 = int(rng.integers(lo_t, hi_t))
            noise_sigma[i, t0 : t0 + dur] = rng.uniform(0.30, 0.45)

    elif regime == "clean":
        noise_sigma[:] = 0.03

    elif regime == "wall_occlusion":
        # Wide persistent central black wall: x in [10, 22] (12 pixels wide -> ~7-12 frames hidden!)
        noise_sigma[:] = 0.04
        frames[:, :, :, :, 10:22] = 0.0
        is_occluded = ((xs >= 10.0) & (xs <= 22.0)).astype(np.float32)

    elif regime == "random_blackout":
        # Long 10-frame total camera blackout starting around t=10..16
        noise_sigma[:] = 0.04
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 16))
            dur = 10
            frames[i, t0 : t0 + dur] = 0.0
            is_occluded[i, t0 : t0 + dur] = 1.0

    elif regime == "ood_sensor_noise":
        # Zero-shot OOD heavy camera snow burst (sigma = 0.85, NEVER seen in training!)
        noise_sigma[:] = 0.04
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 16))
            dur = 8
            noise_sigma[i, t0 : t0 + dur] = 0.85
            is_occluded[i, t0 : t0 + dur] = 1.0
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Inject per-frame Gaussian sensor noise and clip to [0, 1]
    noise = rng.normal(0.0, 1.0, size=frames.shape).astype(np.float32) * noise_sigma[:, :, None, None, None]
    # Keep total blackouts truly black (unless OOD snow burst)
    if regime in ("random_blackout", "train"):
        blackout_mask = (frames.max(axis=(2, 3, 4)) < 1e-5)
        frames = np.clip(frames + noise, 0.0, 1.0)
        frames[blackout_mask] = np.clip(
            rng.normal(0.0, 0.015, size=frames[blackout_mask].shape).astype(np.float32), 0.0, 1.0
        )
    else:
        frames = np.clip(frames + noise, 0.0, 1.0)

    # Normalize ground-truth targets to roughly [-1, 1] for clean linear probing
    states = np.stack(
        [
            (xs - 16.0) / 12.0,
            (ys - 16.0) / 12.0,
            vxs / 2.0,
            vys / 2.0,
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "frames": torch.from_numpy(frames),           # (N, T, 1, 32, 32)
        "states": torch.from_numpy(states),           # (N, T, 4) normalized [x, y, vx, vy]
        "is_occluded": torch.from_numpy(is_occluded), # (N, T)
        "noise_sigma": torch.from_numpy(noise_sigma), # (N, T)
    }
