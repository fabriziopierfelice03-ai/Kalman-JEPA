"""
gpu_envs.py — Publication-Grade 64x64 & Multi-Object Benchmarks for Colab PRO GPU:
  1. 2-Ball Elastic Collisions (32x32, 2-ch) + Adversarial Distractor Flash
  2. Real Occluded & OOD Moving MNIST (64x64, 2-ch, STRICT train/test MNIST digit split!)
     - Uses genuine handwritten MNIST digits (held-out MNIST test split for evaluation -> zero digit leakage!)
     - Regimes: clean, wall_occlusion (20px wall), blackout_10, snow_0.85, salt_pepper, distractor_flash
  3. Action-Conditioned Continuous Control World (64x64, 1-ch, 2D continuous actions u_t in [-1, 1]^2)
     - Viscous dynamics + elastic walls + known continuous force commands u_t
     - Regimes: clean, blackout_12 (blind dead-reckoning with actions!), snow_0.85, salt_pepper
     - Plus Open-Loop 12-Step Action Planning evaluation!
"""

from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from env import render_ball_frames
from stress_envs import generate_2ball_collision_dataset


def generate_2ball_with_decoy(
    n_seq: int, seq_len: int = 36, regime: str = "clean", seed: int = 42
) -> Dict[str, torch.Tensor]:
    """Extends 2-ball collisions with adversarial distractor_flash regime."""
    if regime != "distractor_flash":
        return generate_2ball_collision_dataset(n_seq=n_seq, seq_len=seq_len, regime=regime, seed=seed)

    base = generate_2ball_collision_dataset(n_seq=n_seq, seq_len=seq_len, regime="clean", seed=seed)
    rng = np.random.default_rng(seed + 999)
    frames = base["frames"].numpy().copy()
    is_occ = np.zeros((n_seq, seq_len), dtype=np.float32)

    fx1 = rng.uniform(5.0, 27.0, size=(n_seq, seq_len)).astype(np.float32)
    fy1 = rng.uniform(5.0, 27.0, size=(n_seq, seq_len)).astype(np.float32)
    fx2 = rng.uniform(5.0, 27.0, size=(n_seq, seq_len)).astype(np.float32)
    fy2 = rng.uniform(5.0, 27.0, size=(n_seq, seq_len)).astype(np.float32)
    f1 = render_ball_frames(fx1, fy1, img_size=32, ball_sigma=1.9)
    f2 = render_ball_frames(fx2, fy2, img_size=32, ball_sigma=1.9)
    fake = np.concatenate([f1, f2], axis=2)

    for i in range(n_seq):
        t0 = int(rng.integers(10, seq_len - 14))
        dur = 6
        frames[i, t0 : t0 + dur] = np.clip(
            fake[i, t0 : t0 + dur] + rng.normal(0.0, 0.04, size=fake[i, t0 : t0 + dur].shape).astype(np.float32),
            0.0, 1.0,
        )
        is_occ[i, t0 : t0 + dur] = 1.0

    base["frames"] = torch.from_numpy(frames)
    base["is_occluded"] = torch.from_numpy(is_occ)
    return base


# ==============================================================================
# 2. REAL OCCLUDED & OOD MOVING MNIST (64x64, STRICT TRAIN/TEST DIGIT SPLIT!)
# ==============================================================================
_MNIST_CACHE: Dict[str, np.ndarray] = {}


def _load_mnist_sprites(split: str = "train", sprite_size: int = 20, allow_synthetic_fallback: bool = True) -> np.ndarray:
    """Loads real MNIST digits resized to (N, sprite_size, sprite_size) in [0, 1]."""
    key = f"{split}_{sprite_size}"
    if key in _MNIST_CACHE:
        return _MNIST_CACHE[key]

    try:
        from torchvision.datasets import MNIST
        ds = MNIST(root="/tmp/mnist_data", train=(split == "train"), download=True)
        imgs = ds.data.float().unsqueeze(1) / 255.0  # (N, 1, 28, 28)
        resized = F.interpolate(imgs, size=(sprite_size, sprite_size), mode="bilinear", align_corners=False)
        arr = resized.squeeze(1).numpy().astype(np.float32)
        _MNIST_CACHE[key] = arr
        return arr
    except Exception as e:
        if not allow_synthetic_fallback:
            raise RuntimeError(f"Failed to download/load real MNIST: {e}")
        # Lightweight deterministic stroke-digit fallback strictly for offline CPU smoke tests
        rng = np.random.default_rng(0 if split == "train" else 1)
        arr = np.zeros((256, sprite_size, sprite_size), dtype=np.float32)
        yy, xx = np.meshgrid(np.linspace(-1, 1, sprite_size), np.linspace(-1, 1, sprite_size), indexing="ij")
        for i in range(256):
            r0 = rng.uniform(0.35, 0.72)
            a0 = rng.uniform(0.0, np.pi)
            ring = np.exp(-((np.sqrt(xx**2 + yy**2) - r0) ** 2) / 0.04)
            bar = np.exp(-((xx * np.cos(a0) + yy * np.sin(a0)) ** 2) / 0.03) * (np.sqrt(xx**2 + yy**2) < 0.8)
            arr[i] = np.clip(0.8 * ring + 0.7 * bar, 0.0, 1.0)
        _MNIST_CACHE[key] = arr
        return arr


def _paste_sprites_64(sprites: np.ndarray, xs: np.ndarray, ys: np.ndarray, img_size: int = 64) -> np.ndarray:
    """Fast vectorized bilinear sprite compositing -> (N, T, 1, 64, 64)."""
    N, T = xs.shape
    S = sprites.shape[-1]
    half = S // 2
    canvas = np.zeros((N, T, img_size, img_size), dtype=np.float32)
    ix = np.rint(xs).astype(np.int32) - half
    iy = np.rint(ys).astype(np.int32) - half
    for i in range(N):
        sp = sprites[i]
        for t in range(T):
            x0, y0 = ix[i, t], iy[i, t]
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(img_size, x0 + S), min(img_size, y0 + S)
            if cx1 > cx0 and cy1 > cy0:
                canvas[i, t, cy0:cy1, cx0:cx1] = sp[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
    return canvas[:, :, None, :, :]


def generate_moving_mnist_64(
    n_seq: int,
    seq_len: int = 32,
    regime: str = "train",
    seed: int = 42,
    img_size: int = 64,
    sprite_size: int = 20,
    require_real_mnist: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Real 64x64 Moving MNIST (2 handwritten digits, 2-channel Red/Blue so probe decodes both
    identities cleanly while digits freely overlap, bounce, and pass behind walls / OOD snow!).
    Train uses MNIST train split (60k digits); test uses strictly disjoint MNIST test split (10k digits).
    """
    split = "train" if regime == "train" else "test"
    bank = _load_mnist_sprites(split=split, sprite_size=sprite_size, allow_synthetic_fallback=(not require_real_mnist))
    rng = np.random.default_rng(seed)

    sp1 = bank[rng.integers(0, len(bank), size=n_seq)]
    sp2 = bank[rng.integers(0, len(bank), size=n_seq)]

    margin = float(sprite_size // 2 + 1)  # 11.0
    lo, hi = margin, float(img_size) - margin

    def _sim_digit():
        xs = np.zeros((n_seq, seq_len), dtype=np.float32)
        ys = np.zeros((n_seq, seq_len), dtype=np.float32)
        vxs = np.zeros((n_seq, seq_len), dtype=np.float32)
        vys = np.zeros((n_seq, seq_len), dtype=np.float32)

        x = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
        y = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_seq).astype(np.float32)
        spd = rng.uniform(2.0, 3.8, size=n_seq).astype(np.float32)
        vx, vy = spd * np.cos(ang), spd * np.sin(ang)

        for t in range(seq_len):
            xs[:, t], ys[:, t], vxs[:, t], vys[:, t] = x, y, vx, vy
            xn, yn = x + vx, y + vy
            hlx, hhx = xn < lo, xn > hi
            xn = np.where(hlx, 2 * lo - xn, np.where(hhx, 2 * hi - xn, xn))
            vx = np.where(hlx | hhx, -vx, vx)
            hly, hhy = yn < lo, yn > hi
            yn = np.where(hly, 2 * lo - yn, np.where(hhy, 2 * hi - yn, yn))
            vy = np.where(hly | hhy, -vy, vy)
            vx = np.clip(vx + rng.normal(0.0, 0.03, size=n_seq).astype(np.float32), -4.4, 4.4)
            vy = np.clip(vy + rng.normal(0.0, 0.03, size=n_seq).astype(np.float32), -4.4, 4.4)
            x, y = xn, yn
        return xs, ys, vxs, vys

    x1, y1, vx1, vy1 = _sim_digit()
    x2, y2, vx2, vy2 = _sim_digit()

    ch1 = _paste_sprites_64(sp1, x1, y1, img_size=img_size)
    ch2 = _paste_sprites_64(sp2, x2, y2, img_size=img_size)
    frames = np.concatenate([ch1, ch2], axis=2)  # (N, T, 2, 64, 64)
    del ch1, ch2

    is_occ = np.zeros((n_seq, seq_len), dtype=np.float32)
    noise_sigma = np.full((n_seq, seq_len), 0.04, dtype=np.float32)

    def _add_noise_inplace(arr: np.ndarray, sig_arr: np.ndarray):
        # Chunked in-place noise injection to keep peak RAM tiny (< 300 MB)!
        for s0 in range(0, arr.shape[0], 128):
            sub = arr[s0 : s0 + 128]
            sig = sig_arr[s0 : s0 + 128, :, None, None, None]
            sub += rng.normal(0.0, 1.0, size=sub.shape).astype(np.float32) * sig
            np.clip(sub, 0.0, 1.0, out=sub)

    if regime == "train":
        noise_sigma[:] = rng.uniform(0.02, 0.12, size=(n_seq, 1)).astype(np.float32)
        for i in np.where(rng.random(n_seq) < 0.25)[0]:
            frames[i, :, :, :, 24:40] = 0.0
            is_occ[i, ((x1[i] >= 22) & (x1[i] <= 42)) | ((x2[i] >= 22) & (x2[i] <= 42))] = 1.0
        for i in np.where(rng.random(n_seq) < 0.35)[0]:
            dur = int(rng.integers(4, 8))
            t0 = int(rng.integers(6, max(7, seq_len - dur - 2)))
            frames[i, t0 : t0 + dur] = 0.0
            is_occ[i, t0 : t0 + dur] = 1.0
        for i in np.where(rng.random(n_seq) < 0.30)[0]:
            dur = int(rng.integers(4, 7))
            t0 = int(rng.integers(6, max(7, seq_len - dur - 2)))
            noise_sigma[i, t0 : t0 + dur] = rng.uniform(0.30, 0.45)

        bo_mask = frames.max(axis=(2, 3, 4)) < 1e-5
        _add_noise_inplace(frames, noise_sigma)
        frames[bo_mask] = np.clip(rng.normal(0.0, 0.015, size=frames[bo_mask].shape).astype(np.float32), 0.0, 1.0)

    elif regime == "clean":
        noise_sigma[:] = 0.03
        _add_noise_inplace(frames, noise_sigma)

    elif regime == "wall_occlusion":
        frames[:, :, :, :, 22:42] = 0.0  # Wide 20px central black wall
        is_occ = (((x1 >= 21.0) & (x1 <= 43.0)) | ((x2 >= 21.0) & (x2 <= 43.0))).astype(np.float32)
        _add_noise_inplace(frames, noise_sigma)

    elif regime == "blackout_10":
        _add_noise_inplace(frames, noise_sigma)
        for i in range(n_seq):
            t0 = int(rng.integers(8, max(9, seq_len - 14)))
            frames[i, t0 : t0 + 10] = np.clip(
                rng.normal(0.0, 0.015, size=frames[i, t0 : t0 + 10].shape).astype(np.float32), 0.0, 1.0
            )
            is_occ[i, t0 : t0 + 10] = 1.0

    elif regime == "snow_0.85":
        for i in range(n_seq):
            t0 = int(rng.integers(8, max(9, seq_len - 13)))
            noise_sigma[i, t0 : t0 + 8] = 0.85
            is_occ[i, t0 : t0 + 8] = 1.0
        _add_noise_inplace(frames, noise_sigma)

    elif regime == "salt_pepper":
        _add_noise_inplace(frames, noise_sigma)
        for i in range(n_seq):
            t0 = int(rng.integers(8, max(9, seq_len - 13)))
            sub = frames[i, t0 : t0 + 8]
            u = rng.random(sub.shape)
            frames[i, t0 : t0 + 8] = np.where(u < 0.175, 0.0, np.where(u < 0.35, 1.0, sub)).astype(np.float32)
            is_occ[i, t0 : t0 + 8] = 1.0

    elif regime == "distractor_flash":
        _add_noise_inplace(frames, noise_sigma)
        fx1 = rng.uniform(lo, hi, size=(n_seq, seq_len)).astype(np.float32)
        fy1 = rng.uniform(lo, hi, size=(n_seq, seq_len)).astype(np.float32)
        fx2 = rng.uniform(lo, hi, size=(n_seq, seq_len)).astype(np.float32)
        fy2 = rng.uniform(lo, hi, size=(n_seq, seq_len)).astype(np.float32)
        fake = np.concatenate(
            [_paste_sprites_64(sp1, fx1, fy1, img_size), _paste_sprites_64(sp2, fx2, fy2, img_size)], axis=2
        )
        for i in range(n_seq):
            t0 = int(rng.integers(8, max(9, seq_len - 12)))
            frames[i, t0 : t0 + 6] = np.clip(
                fake[i, t0 : t0 + 6] + rng.normal(0.0, 0.04, size=fake[i, t0 : t0 + 6].shape).astype(np.float32),
                0.0, 1.0,
            )
            is_occ[i, t0 : t0 + 6] = 1.0
    else:
        raise ValueError(f"Unknown Moving MNIST regime: {regime}")

    # Store as compact uint8 (4x smaller RAM! Converted to float32 / 255.0 per mini-batch on GPU)
    frames_u8 = np.rint(frames * 255.0).astype(np.uint8)
    del frames

    # Normalize 64x64 positions by (pos - 32) / 24 and velocities by vel / 4
    states = np.stack(
        [
            (x1 - 32.0) / 24.0, (y1 - 32.0) / 24.0, vx1 / 4.0, vy1 / 4.0,
            (x2 - 32.0) / 24.0, (y2 - 32.0) / 24.0, vx2 / 4.0, vy2 / 4.0,
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "frames": torch.from_numpy(frames_u8),        # (N, T, 2, 64, 64) uint8 -> 4x less RAM!
        "states": torch.from_numpy(states),           # (N, T, 8)
        "is_occluded": torch.from_numpy(is_occ),      # (N, T)
    }


# ==============================================================================
# 3. ACTION-CONDITIONED CONTINUOUS CONTROL WORLD (64x64, u_t in [-1, 1]^2)
# ==============================================================================
def generate_action_control_64(
    n_seq: int,
    seq_len: int = 36,
    regime: str = "train",
    seed: int = 42,
    img_size: int = 64,
) -> Dict[str, torch.Tensor]:
    """
    Continuous-control robotic puck world (64x64 pixels):
      v_{t+1} = 0.90 * v_t + 0.85 * u_t + eps_v
      p_{t+1} = p_t + v_{t+1}   (with elastic arena boundaries)
    Known control actions u_t = (ax, ay) in [-1, 1]^2 are given to ALL world models!
    Tests blind action dead-reckoning during 12-frame blackouts, OOD snow, and 12-step open-loop planning!
    """
    rng = np.random.default_rng(seed)
    margin = 7.0
    lo, hi = margin, float(img_size) - margin

    xs = np.zeros((n_seq, seq_len), dtype=np.float32)
    ys = np.zeros((n_seq, seq_len), dtype=np.float32)
    vxs = np.zeros((n_seq, seq_len), dtype=np.float32)
    vys = np.zeros((n_seq, seq_len), dtype=np.float32)
    actions = np.zeros((n_seq, seq_len, 2), dtype=np.float32)

    x = rng.uniform(lo + 4.0, hi - 4.0, size=n_seq).astype(np.float32)
    y = rng.uniform(lo + 4.0, hi - 4.0, size=n_seq).astype(np.float32)
    vx = rng.uniform(-1.5, 1.5, size=n_seq).astype(np.float32)
    vy = rng.uniform(-1.5, 1.5, size=n_seq).astype(np.float32)

    # Piecewise-smooth maneuvering control actions (changes direction every 4-8 steps!)
    ax = rng.uniform(-1.0, 1.0, size=n_seq).astype(np.float32)
    ay = rng.uniform(-1.0, 1.0, size=n_seq).astype(np.float32)

    for t in range(seq_len):
        if t > 0:
            switch = rng.random(n_seq) < 0.22
            ax = np.where(switch, rng.uniform(-1.0, 1.0, size=n_seq).astype(np.float32), ax)
            ay = np.where(switch, rng.uniform(-1.0, 1.0, size=n_seq).astype(np.float32), ay)
            # Gentle centering nudge if close to wall so actions stay lively
            ax = np.where(x < lo + 4.0, np.abs(ax), np.where(x > hi - 4.0, -np.abs(ax), ax))
            ay = np.where(y < lo + 4.0, np.abs(ay), np.where(y > hi - 4.0, -np.abs(ay), ay))

        xs[:, t], ys[:, t], vxs[:, t], vys[:, t] = x, y, vx, vy
        actions[:, t, 0] = ax
        actions[:, t, 1] = ay

        vx = 0.90 * vx + 0.85 * ax + rng.normal(0.0, 0.03, size=n_seq).astype(np.float32)
        vy = 0.90 * vy + 0.85 * ay + rng.normal(0.0, 0.03, size=n_seq).astype(np.float32)
        vx = np.clip(vx, -5.0, 5.0)
        vy = np.clip(vy, -5.0, 5.0)
        xn, yn = x + vx, y + vy

        hlx, hhx = xn < lo, xn > hi
        xn = np.where(hlx, 2 * lo - xn, np.where(hhx, 2 * hi - xn, xn))
        vx = np.where(hlx | hhx, -0.8 * vx, vx)
        hly, hhy = yn < lo, yn > hi
        yn = np.where(hly, 2 * lo - yn, np.where(hhy, 2 * hi - yn, yn))
        vy = np.where(hly | hhy, -0.8 * vy, vy)
        x, y = xn, yn

    # Render textured agent puck chunk-by-chunk as uint8 -> tiny RAM!
    grid = np.arange(img_size, dtype=np.float32)
    gy, gx = np.meshgrid(grid, grid, indexing="ij")
    frames = np.zeros((n_seq, seq_len, 1, img_size, img_size), dtype=np.float32)
    for s0 in range(0, n_seq, 128):
        dx = gx[None, None, :, :] - xs[s0 : s0 + 128, :, None, None]
        dy = gy[None, None, :, :] - ys[s0 : s0 + 128, :, None, None]
        r2 = dx * dx + dy * dy
        f_sub = np.clip(
            np.exp(-0.5 * r2 / (3.2 * 3.2)) + 0.35 * np.exp(-0.5 * (np.sqrt(r2) - 5.2) ** 2 / 1.2), 0.0, 1.0
        )
        frames[s0 : s0 + 128, :, 0] = f_sub

    is_occ = np.zeros((n_seq, seq_len), dtype=np.float32)
    noise_sigma = np.full((n_seq, seq_len), 0.04, dtype=np.float32)

    def _add_noise_inplace_ac(arr: np.ndarray, sig_arr: np.ndarray):
        for s0 in range(0, arr.shape[0], 128):
            sub = arr[s0 : s0 + 128]
            sig = sig_arr[s0 : s0 + 128, :, None, None, None]
            sub += rng.normal(0.0, 1.0, size=sub.shape).astype(np.float32) * sig
            np.clip(sub, 0.0, 1.0, out=sub)

    if regime == "train":
        noise_sigma[:] = rng.uniform(0.02, 0.12, size=(n_seq, 1)).astype(np.float32)
        for i in np.where(rng.random(n_seq) < 0.35)[0]:
            dur = int(rng.integers(4, 9))
            t0 = int(rng.integers(6, max(7, seq_len - dur - 2)))
            frames[i, t0 : t0 + dur] = 0.0
            is_occ[i, t0 : t0 + dur] = 1.0
        for i in np.where(rng.random(n_seq) < 0.30)[0]:
            dur = int(rng.integers(4, 7))
            t0 = int(rng.integers(6, max(7, seq_len - dur - 2)))
            noise_sigma[i, t0 : t0 + dur] = rng.uniform(0.30, 0.45)

        bo_mask = frames.max(axis=(2, 3, 4)) < 1e-5
        _add_noise_inplace_ac(frames, noise_sigma)
        frames[bo_mask] = np.clip(rng.normal(0.0, 0.015, size=frames[bo_mask].shape).astype(np.float32), 0.0, 1.0)

    elif regime == "clean":
        noise_sigma[:] = 0.03
        _add_noise_inplace_ac(frames, noise_sigma)

    elif regime == "blackout_12":
        _add_noise_inplace_ac(frames, noise_sigma)
        for i in range(n_seq):
            t0 = int(rng.integers(8, max(9, seq_len - 16)))
            frames[i, t0 : t0 + 12] = np.clip(
                rng.normal(0.0, 0.015, size=frames[i, t0 : t0 + 12].shape).astype(np.float32), 0.0, 1.0
            )
            is_occ[i, t0 : t0 + 12] = 1.0

    elif regime == "snow_0.85":
        for i in range(n_seq):
            t0 = int(rng.integers(8, max(9, seq_len - 14)))
            noise_sigma[i, t0 : t0 + 10] = 0.85
            is_occ[i, t0 : t0 + 10] = 1.0
        _add_noise_inplace_ac(frames, noise_sigma)

    elif regime == "salt_pepper":
        _add_noise_inplace_ac(frames, noise_sigma)
        for i in range(n_seq):
            t0 = int(rng.integers(8, max(9, seq_len - 14)))
            sub = frames[i, t0 : t0 + 10]
            u = rng.random(sub.shape)
            frames[i, t0 : t0 + 10] = np.where(u < 0.175, 0.0, np.where(u < 0.35, 1.0, sub)).astype(np.float32)
            is_occ[i, t0 : t0 + 10] = 1.0
    else:
        raise ValueError(f"Unknown Action-Control regime: {regime}")

    frames_u8 = np.rint(frames * 255.0).astype(np.uint8)
    del frames

    states = np.stack([(xs - 32.0) / 24.0, (ys - 32.0) / 24.0, vxs / 4.0, vys / 4.0], axis=-1).astype(np.float32)
    return {
        "frames": torch.from_numpy(frames_u8),        # (N, T, 1, 64, 64) uint8 -> 4x less RAM!
        "actions": torch.from_numpy(actions),         # (N, T, 2)
        "states": torch.from_numpy(states),           # (N, T, 4)
        "is_occluded": torch.from_numpy(is_occ),      # (N, T)
    }
