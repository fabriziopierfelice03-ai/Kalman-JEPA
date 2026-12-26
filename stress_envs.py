"""
stress_envs.py — Extended Publication-Grade Stress-Test Environments for Kalman-JEPA:

  1. 1-Ball 14-Regime OOD & Corruption Suite:
       - clean
       - wall_occlusion (wide 12px persistent central wall)
       - blackout_5, blackout_10, blackout_15 (escalating camera blackouts)
       - snow_0.20, snow_0.40, snow_0.60, snow_0.85, snow_1.10, snow_1.40 (full OOD noise curve)
       - salt_pepper (35% dead/hot pixels — NEVER seen in training!)
       - contrast_drop (85% contrast collapse — NEVER seen in training!)
       - distractor_flash (true ball occluded + bright fake decoy ball at random location!)

  2. Stress Test 2 — Genuinely Nonlinear 2-Ball Elastic Collision World (2-channel RGB-style):
       - Two equal-mass balls (Red channel 0, Blue channel 1) bouncing off walls AND
         colliding elastically with each other (exact 2D momentum exchange!).
       - 8D ground-truth state [x1, y1, vx1, vy1, x2, y2, vx2, vy2] strictly for frozen probe eval.
       - Evaluates whether EKF / Kalman / Var-JEPA / GRU handle coupled nonlinear dynamics
         under clean, wall occlusion, 10-frame blackout, OOD snow (0.85), and salt-and-pepper!
"""

from typing import Dict
import numpy as np
import torch

from env import render_ball_frames


def _generate_1ball_trajectories(
    n_seq: int, seq_len: int, seed: int, img_size: int = 32, wall_crossing: bool = False
):
    rng = np.random.default_rng(seed)
    margin = 4.0
    lo, hi = margin, float(img_size) - margin

    xs = np.zeros((n_seq, seq_len), dtype=np.float32)
    ys = np.zeros((n_seq, seq_len), dtype=np.float32)
    vxs = np.zeros((n_seq, seq_len), dtype=np.float32)
    vys = np.zeros((n_seq, seq_len), dtype=np.float32)

    if wall_crossing:
        start_left = rng.random(n_seq) < 0.5
        x = np.where(start_left, rng.uniform(lo + 0.5, 9.5, n_seq), rng.uniform(22.5, hi - 0.5, n_seq)).astype(np.float32)
        y = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
        vx_mag = rng.uniform(1.0, 1.8, n_seq).astype(np.float32)
        vx = np.where(start_left, vx_mag, -vx_mag)
        vy = rng.uniform(-1.2, 1.2, n_seq).astype(np.float32)
    else:
        x = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
        y = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
        angles = rng.uniform(0.0, 2.0 * np.pi, size=n_seq).astype(np.float32)
        speeds = rng.uniform(1.1, 2.1, size=n_seq).astype(np.float32)
        vx = speeds * np.cos(angles)
        vy = speeds * np.sin(angles)

    for t in range(seq_len):
        xs[:, t] = x
        ys[:, t] = y
        vxs[:, t] = vx
        vys[:, t] = vy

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

        vx = np.clip(vx + rng.normal(0.0, 0.02, size=n_seq).astype(np.float32), -2.4, 2.4)
        vy = np.clip(vy + rng.normal(0.0, 0.02, size=n_seq).astype(np.float32), -2.4, 2.4)
        x, y = x_next, y_next

    states = np.stack(
        [(xs - 16.0) / 12.0, (ys - 16.0) / 12.0, vxs / 2.0, vys / 2.0], axis=-1
    ).astype(np.float32)
    return xs, ys, states, rng


def generate_1ball_regime(
    regime: str,
    n_seq: int = 240,
    seq_len: int = 36,
    seed: int = 500,
    img_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """Generates any of the 14 stress-test regimes for 1-ball 32x32 physics."""
    xs, ys, states, rng = _generate_1ball_trajectories(
        n_seq=n_seq, seq_len=seq_len, seed=seed, img_size=img_size,
        wall_crossing=(regime == "wall_occlusion"),
    )
    frames = render_ball_frames(xs, ys, img_size=img_size, ball_sigma=2.0)
    is_occluded = np.zeros((n_seq, seq_len), dtype=np.float32)
    noise_sigma = np.full((n_seq, seq_len), 0.04, dtype=np.float32)

    if regime == "clean":
        noise_sigma[:] = 0.03
        noise = rng.normal(0.0, 1.0, size=frames.shape).astype(np.float32) * noise_sigma[:, :, None, None, None]
        frames = np.clip(frames + noise, 0.0, 1.0)

    elif regime == "wall_occlusion":
        frames[:, :, :, :, 10:22] = 0.0
        is_occluded = ((xs >= 10.0) & (xs <= 22.0)).astype(np.float32)
        noise = rng.normal(0.0, 1.0, size=frames.shape).astype(np.float32) * noise_sigma[:, :, None, None, None]
        frames = np.clip(frames + noise, 0.0, 1.0)

    elif regime.startswith("blackout_"):
        dur = int(regime.split("_")[1])
        noise = rng.normal(0.0, 1.0, size=frames.shape).astype(np.float32) * noise_sigma[:, :, None, None, None]
        frames = np.clip(frames + noise, 0.0, 1.0)
        for i in range(n_seq):
            t0 = int(rng.integers(8, max(9, seq_len - dur - 5)))
            frames[i, t0 : t0 + dur] = np.clip(
                rng.normal(0.0, 0.015, size=frames[i, t0 : t0 + dur].shape).astype(np.float32), 0.0, 1.0
            )
            is_occluded[i, t0 : t0 + dur] = 1.0

    elif regime.startswith("snow_"):
        sig = float(regime.split("_")[1])
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 14))
            dur = 8
            noise_sigma[i, t0 : t0 + dur] = sig
            is_occluded[i, t0 : t0 + dur] = 1.0
        noise = rng.normal(0.0, 1.0, size=frames.shape).astype(np.float32) * noise_sigma[:, :, None, None, None]
        frames = np.clip(frames + noise, 0.0, 1.0)

    elif regime == "salt_pepper":
        # Zero-shot OOD: 35% of pixels randomly flipped to 0.0 or 1.0 during 8-frame burst!
        noise = rng.normal(0.0, 0.04, size=frames.shape).astype(np.float32)
        frames = np.clip(frames + noise, 0.0, 1.0)
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 14))
            dur = 8
            sub = frames[i, t0 : t0 + dur]
            u = rng.random(sub.shape)
            sub = np.where(u < 0.175, 0.0, np.where(u < 0.35, 1.0, sub)).astype(np.float32)
            frames[i, t0 : t0 + dur] = sub
            is_occluded[i, t0 : t0 + dur] = 1.0

    elif regime == "contrast_drop":
        # Zero-shot OOD: sudden 85% dimming / lens fog during 8-frame burst!
        noise = rng.normal(0.0, 0.04, size=frames.shape).astype(np.float32)
        frames = np.clip(frames + noise, 0.0, 1.0)
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 14))
            dur = 8
            frames[i, t0 : t0 + dur] = np.clip(
                0.15 * frames[i, t0 : t0 + dur]
                + rng.normal(0.05, 0.05, size=frames[i, t0 : t0 + dur].shape).astype(np.float32),
                0.0, 1.0,
            )
            is_occluded[i, t0 : t0 + dur] = 1.0

    elif regime == "distractor_flash":
        # Adversarial zero-shot OOD: true ball vanishes for 6 frames and a FAKE bright decoy ball
        # jumps to a random far-away location on each frame!
        noise = rng.normal(0.0, 0.04, size=frames.shape).astype(np.float32)
        frames = np.clip(frames + noise, 0.0, 1.0)
        fake_x = rng.uniform(5.0, 27.0, size=(n_seq, seq_len)).astype(np.float32)
        fake_y = rng.uniform(5.0, 27.0, size=(n_seq, seq_len)).astype(np.float32)
        fake_frames = render_ball_frames(fake_x, fake_y, img_size=img_size, ball_sigma=2.0)
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 14))
            dur = 6
            frames[i, t0 : t0 + dur] = np.clip(
                fake_frames[i, t0 : t0 + dur]
                + rng.normal(0.0, 0.04, size=frames[i, t0 : t0 + dur].shape).astype(np.float32),
                0.0, 1.0,
            )
            is_occluded[i, t0 : t0 + dur] = 1.0
    else:
        raise ValueError(f"Unknown 1-ball stress regime: {regime}")

    return {
        "frames": torch.from_numpy(frames),
        "states": torch.from_numpy(states),
        "is_occluded": torch.from_numpy(is_occluded),
        "noise_sigma": torch.from_numpy(noise_sigma),
    }


def generate_1ball_ood_stress_suite(n_seq: int = 240, seq_len: int = 36, base_seed: int = 500) -> Dict[str, Dict[str, torch.Tensor]]:
    regimes = [
        "clean",
        "wall_occlusion",
        "blackout_5",
        "blackout_10",
        "blackout_15",
        "snow_0.20",
        "snow_0.40",
        "snow_0.60",
        "snow_0.85",
        "snow_1.10",
        "snow_1.40",
        "salt_pepper",
        "contrast_drop",
        "distractor_flash",
    ]
    return {
        r: generate_1ball_regime(r, n_seq=n_seq, seq_len=seq_len, seed=base_seed + i * 17)
        for i, r in enumerate(regimes)
    }


# ==============================================================================
# STRESS TEST 2: GENUINELY NONLINEAR 2-BALL ELASTIC COLLISION WORLD (2-Channel)
# ==============================================================================
def generate_2ball_collision_dataset(
    n_seq: int,
    seq_len: int = 32,
    regime: str = "train",
    seed: int = 42,
    img_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """
    2-channel (Red = Ball 1, Blue = Ball 2) 32x32 physics with EXACT 2D elastic ball-ball
    collisions + elastic wall bounces.
    States: (N, T, 8) = [x1, y1, vx1, vy1, x2, y2, vx2, vy2] normalized identically.
    """
    rng = np.random.default_rng(seed)
    margin = 3.5
    lo, hi = margin, float(img_size) - margin
    radius = 2.6
    min_dist = 2.0 * radius

    x1 = np.zeros((n_seq, seq_len), dtype=np.float32)
    y1 = np.zeros((n_seq, seq_len), dtype=np.float32)
    vx1 = np.zeros((n_seq, seq_len), dtype=np.float32)
    vy1 = np.zeros((n_seq, seq_len), dtype=np.float32)
    x2 = np.zeros((n_seq, seq_len), dtype=np.float32)
    y2 = np.zeros((n_seq, seq_len), dtype=np.float32)
    vx2 = np.zeros((n_seq, seq_len), dtype=np.float32)
    vy2 = np.zeros((n_seq, seq_len), dtype=np.float32)
    collided = np.zeros((n_seq, seq_len), dtype=np.float32)

    # Initialize two non-overlapping balls; bias 55% of sequences toward converging trajectories
    # so collisions happen frequently!
    p1x = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
    p1y = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
    p2x = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
    p2y = rng.uniform(lo + 1.0, hi - 1.0, size=n_seq).astype(np.float32)
    # Push apart any initial overlap
    for _ in range(5):
        dx0 = p1x - p2x
        dy0 = p1y - p2y
        d0 = np.sqrt(dx0 * dx0 + dy0 * dy0) + 1e-6
        bad = d0 < (min_dist + 1.0)
        if not bad.any():
            break
        p2x[bad] = rng.uniform(lo + 1.0, hi - 1.0, size=int(bad.sum())).astype(np.float32)
        p2y[bad] = rng.uniform(lo + 1.0, hi - 1.0, size=int(bad.sum())).astype(np.float32)

    # Velocities: half random, half aimed roughly toward midpoint for high collision density
    ang1 = rng.uniform(0.0, 2.0 * np.pi, size=n_seq).astype(np.float32)
    ang2 = rng.uniform(0.0, 2.0 * np.pi, size=n_seq).astype(np.float32)
    spd1 = rng.uniform(1.0, 1.9, size=n_seq).astype(np.float32)
    spd2 = rng.uniform(1.0, 1.9, size=n_seq).astype(np.float32)
    u1x, u1y = spd1 * np.cos(ang1), spd1 * np.sin(ang1)
    u2x, u2y = spd2 * np.cos(ang2), spd2 * np.sin(ang2)

    aim = rng.random(n_seq) < 0.60
    if aim.any():
        mx = 0.5 * (p1x[aim] + p2x[aim]) + rng.normal(0.0, 2.0, size=int(aim.sum())).astype(np.float32)
        my = 0.5 * (p1y[aim] + p2y[aim]) + rng.normal(0.0, 2.0, size=int(aim.sum())).astype(np.float32)
        d1x, d1y = mx - p1x[aim], my - p1y[aim]
        n1 = np.sqrt(d1x * d1x + d1y * d1y) + 1e-6
        d2x, d2y = mx - p2x[aim], my - p2y[aim]
        n2 = np.sqrt(d2x * d2x + d2y * d2y) + 1e-6
        u1x[aim] = spd1[aim] * (d1x / n1)
        u1y[aim] = spd1[aim] * (d1y / n1)
        u2x[aim] = spd2[aim] * (d2x / n2)
        u2y[aim] = spd2[aim] * (d2y / n2)

    # Sub-step integration (2 substeps/frame) for crisp elastic collisions
    for t in range(seq_len):
        x1[:, t], y1[:, t], vx1[:, t], vy1[:, t] = p1x, p1y, u1x, u1y
        x2[:, t], y2[:, t], vx2[:, t], vy2[:, t] = p2x, p2y, u2x, u2y

        hit_any = np.zeros(n_seq, dtype=bool)
        for _sub in range(2):
            dt = 0.5
            p1x = p1x + u1x * dt
            p1y = p1y + u1y * dt
            p2x = p2x + u2x * dt
            p2y = p2y + u2y * dt

            # Wall bounces for Ball 1 & Ball 2
            for px, py, ux, uy in ((p1x, p1y, u1x, u1y), (p2x, p2y, u2x, u2y)):
                hlx = px < lo
                hhx = px > hi
                px[hlx] = 2.0 * lo - px[hlx]
                px[hhx] = 2.0 * hi - px[hhx]
                ux[hlx | hhx] *= -1.0

                hly = py < lo
                hhy = py > hi
                py[hly] = 2.0 * lo - py[hly]
                py[hhy] = 2.0 * hi - py[hhy]
                uy[hly | hhy] *= -1.0

            # Exact 2D equal-mass elastic ball-ball collision
            dx = p1x - p2x
            dy = p1y - p2y
            dist = np.sqrt(dx * dx + dy * dy) + 1e-6
            overlap = dist < min_dist
            if overlap.any():
                nx = dx / dist
                ny = dy / dist
                rvn = (u1x - u2x) * nx + (u1y - u2y) * ny
                approaching = overlap & (rvn < 0.0)
                if approaching.any():
                    u1x[approaching] -= rvn[approaching] * nx[approaching]
                    u1y[approaching] -= rvn[approaching] * ny[approaching]
                    u2x[approaching] += rvn[approaching] * nx[approaching]
                    u2y[approaching] += rvn[approaching] * ny[approaching]
                    hit_any |= approaching
                # Separate overlapping centers cleanly
                push = 0.5 * (min_dist - dist) * overlap
                p1x += push * nx
                p1y += push * ny
                p2x -= push * nx
                p2y -= push * ny

        collided[:, t] = hit_any.astype(np.float32)
        u1x = np.clip(u1x + rng.normal(0.0, 0.015, size=n_seq).astype(np.float32), -2.4, 2.4)
        u1y = np.clip(u1y + rng.normal(0.0, 0.015, size=n_seq).astype(np.float32), -2.4, 2.4)
        u2x = np.clip(u2x + rng.normal(0.0, 0.015, size=n_seq).astype(np.float32), -2.4, 2.4)
        u2y = np.clip(u2y + rng.normal(0.0, 0.015, size=n_seq).astype(np.float32), -2.4, 2.4)

    ch1 = render_ball_frames(x1, y1, img_size=img_size, ball_sigma=1.9)  # (N, T, 1, 32, 32)
    ch2 = render_ball_frames(x2, y2, img_size=img_size, ball_sigma=1.9)
    frames = np.concatenate([ch1, ch2], axis=2)                          # (N, T, 2, 32, 32)

    is_occluded = np.zeros((n_seq, seq_len), dtype=np.float32)
    noise_sigma = np.full((n_seq, seq_len), 0.04, dtype=np.float32)

    if regime == "train":
        base_sig = rng.uniform(0.02, 0.12, size=(n_seq, 1)).astype(np.float32)
        noise_sigma[:] = base_sig
        has_strip = rng.random(n_seq) < 0.25
        for i in np.where(has_strip)[0]:
            frames[i, :, :, :, 13:19] = 0.0
            occ_m = ((x1[i] >= 12.5) & (x1[i] <= 19.5)) | ((x2[i] >= 12.5) & (x2[i] <= 19.5))
            is_occluded[i, occ_m] = 1.0
        has_bo = rng.random(n_seq) < 0.35
        for i in np.where(has_bo)[0]:
            dur = int(rng.integers(4, 8))
            t0 = int(rng.integers(6, seq_len - dur - 2))
            frames[i, t0 : t0 + dur] = 0.0
            is_occluded[i, t0 : t0 + dur] = 1.0
        has_burst = rng.random(n_seq) < 0.30
        for i in np.where(has_burst)[0]:
            dur = int(rng.integers(4, 7))
            t0 = int(rng.integers(6, seq_len - dur - 2))
            noise_sigma[i, t0 : t0 + dur] = rng.uniform(0.30, 0.45)

        blackout_mask = frames.max(axis=(2, 3, 4)) < 1e-5
        noise = rng.normal(0.0, 1.0, size=frames.shape).astype(np.float32) * noise_sigma[:, :, None, None, None]
        frames = np.clip(frames + noise, 0.0, 1.0)
        frames[blackout_mask] = np.clip(
            rng.normal(0.0, 0.015, size=frames[blackout_mask].shape).astype(np.float32), 0.0, 1.0
        )

    elif regime == "clean":
        noise_sigma[:] = 0.03
        frames = np.clip(frames + rng.normal(0.0, 0.03, size=frames.shape).astype(np.float32), 0.0, 1.0)

    elif regime == "wall_occlusion":
        frames[:, :, :, :, 11:21] = 0.0
        is_occluded = (((x1 >= 11.0) & (x1 <= 21.0)) | ((x2 >= 11.0) & (x2 <= 21.0))).astype(np.float32)
        frames = np.clip(frames + rng.normal(0.0, 0.04, size=frames.shape).astype(np.float32), 0.0, 1.0)

    elif regime == "blackout_10":
        frames = np.clip(frames + rng.normal(0.0, 0.04, size=frames.shape).astype(np.float32), 0.0, 1.0)
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 15))
            frames[i, t0 : t0 + 10] = np.clip(
                rng.normal(0.0, 0.015, size=frames[i, t0 : t0 + 10].shape).astype(np.float32), 0.0, 1.0
            )
            is_occluded[i, t0 : t0 + 10] = 1.0

    elif regime == "snow_0.85":
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 14))
            noise_sigma[i, t0 : t0 + 8] = 0.85
            is_occluded[i, t0 : t0 + 8] = 1.0
        noise = rng.normal(0.0, 1.0, size=frames.shape).astype(np.float32) * noise_sigma[:, :, None, None, None]
        frames = np.clip(frames + noise, 0.0, 1.0)

    elif regime == "salt_pepper":
        frames = np.clip(frames + rng.normal(0.0, 0.04, size=frames.shape).astype(np.float32), 0.0, 1.0)
        for i in range(n_seq):
            t0 = int(rng.integers(10, seq_len - 14))
            sub = frames[i, t0 : t0 + 8]
            u = rng.random(sub.shape)
            frames[i, t0 : t0 + 8] = np.where(u < 0.175, 0.0, np.where(u < 0.35, 1.0, sub)).astype(np.float32)
            is_occluded[i, t0 : t0 + 8] = 1.0
    else:
        raise ValueError(f"Unknown 2-ball regime: {regime}")

    states = np.stack(
        [
            (x1 - 16.0) / 12.0, (y1 - 16.0) / 12.0, vx1 / 2.0, vy1 / 2.0,
            (x2 - 16.0) / 12.0, (y2 - 16.0) / 12.0, vx2 / 2.0, vy2 / 2.0,
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "frames": torch.from_numpy(frames),           # (N, T, 2, 32, 32)
        "states": torch.from_numpy(states),           # (N, T, 8)
        "is_occluded": torch.from_numpy(is_occluded), # (N, T)
        "collided": torch.from_numpy(collided),       # (N, T)
    }
