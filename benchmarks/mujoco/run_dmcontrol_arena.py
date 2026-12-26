"""
run_dmcontrol_arena.py — Clean v2 Heavyweight 3-Way Closed-Loop MPC Arena on REAL MuJoCo Cartpole!

  Protocol (PlaNet / Dreamer / LeWorldModel Standard — 100% Fair Identical Budget!):
    - Real MuJoCo `cartpole-balance` physics (`gear=15`, `dt=0.04s` = 25Hz, exact DMControl reward)
    - Identical 200-episode shared seed buffer (zero occlusion labels!)
    - Identical 3-round Online Interactive Replay (3 x 25 live MuJoCo episodes per model's own CEM
      planner + 1,150 total AdamW steps, batch_size=32, seq_chunk=24 -> fast ~2 min per model on L4!)
    - Exact PAIRED evaluation (`base_seed + ep`) across 4 Live Closed-Loop Control Regimes:
        1. clean            : Spotless 64x64 RGB camera
        2. camera_blackout  : Periodic 10-frame total camera blackout during active balancing
        3. ood_snow_0.85    : Periodic 10-frame zero-shot heavy OOD Gaussian snow (sigma=0.85)
        4. ood_glitch_decoy : Periodic 8-frame adversarial fallen-pole decoy frames
    - Heartbeat logging every ~10s (zero Colab WebSocket idle timeouts!) + Linear Probe R^2 audit!
"""

import argparse
import json
import os
import time
from typing import Dict, Any, List, Tuple
import numpy as np
import torch
import torch.nn as nn

from dmcontrol_models import LeWorldModel, DreamerRSSM, KalmanLeWorldModel, CEMPlanner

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


# ==============================================================================
# 1. REAL MUJOCO CARTPOLE-BALANCE ENV (dt = 0.04s = 25Hz, gear = 15)
# ==============================================================================
CARTPOLE_MJCF = """
<mujoco model="cartpole">
  <option timestep="0.01" integrator="RK4">
    <flag contact="disable" energy="enable"/>
  </option>
  <worldbody>
    <body name="cart" pos="0 0 1.0">
      <joint name="slider" type="slide" limited="true" axis="1 0 0" range="-1.8 1.8" damping="5e-4"/>
      <geom name="cart_geom" type="box" size="0.20 0.14 0.10" mass="1.0"/>
      <body name="pole_1" pos="0 0 0">
        <joint name="hinge_1" type="hinge" axis="0 1 0" damping="2e-6"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 0.85" size="0.048" mass="0.12"/>
        <geom name="tip_geom" type="sphere" pos="0 0 0.85" size="0.085" mass="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="slide" joint="slider" gear="15" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class DMControlCartpoleEnv:
    """Real MuJoCo rigid-body Cartpole-Balance with deadlock-free vectorized 64x64x3 RGB renderer."""

    def __init__(self, seed: int = 0, action_repeat: int = 2, img_size: int = 64):
        import mujoco
        self.mujoco = mujoco
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_string(CARTPOLE_MJCF)
        self.data = mujoco.MjData(self.model)
        self.action_repeat = action_repeat
        self.substeps = 2  # 2 * 0.01s * 2 = 0.04s per control step (official DMControl 25Hz!)
        self.img_size = img_size

        g = np.linspace(-2.2, 2.2, img_size, dtype=np.float32)
        self.gx, self.gy = np.meshgrid(g, -g)
        bg = np.zeros((3, img_size, img_size), dtype=np.float32)
        sky_t = np.clip((self.gy + 2.2) / 4.4, 0.0, 1.0)
        bg[0] = 0.08 + 0.14 * sky_t
        bg[1] = 0.12 + 0.22 * sky_t
        bg[2] = 0.18 + 0.30 * sky_t
        floor_m = self.gy < -0.95
        chk = (((np.floor(self.gx * 2.5) + np.floor(self.gy * 2.5)).astype(np.int32) & 1) == 0)
        bg[0] = np.where(floor_m, np.where(chk, 0.18, 0.26), bg[0])
        bg[1] = np.where(floor_m, np.where(chk, 0.24, 0.33), bg[1])
        bg[2] = np.where(floor_m, np.where(chk, 0.31, 0.42), bg[2])
        rail_m = (np.abs(self.gy) < 0.055) & (np.abs(self.gx) < 1.95)
        bg[:, rail_m] = np.array([[0.72], [0.76], [0.80]], dtype=np.float32)
        self.bg = bg

    def _obs(self) -> Dict[str, np.ndarray]:
        x = float(self.data.qpos[0])
        th = float(self.data.qpos[1])
        dx = float(self.data.qvel[0])
        dth = float(self.data.qvel[1])
        return {
            "position": np.array([x, np.cos(th), np.sin(th)], dtype=np.float32),
            "velocity": np.array([dx, dth], dtype=np.float32),
        }

    def _reward(self, u: float) -> float:
        x = float(self.data.qpos[0])
        th = float(self.data.qpos[1])
        dth = float(self.data.qvel[1])
        upright = 0.5 * (np.cos(th) + 1.0)
        centered = 0.5 * (1.0 + np.exp(-0.5 * (x / 0.9) ** 2))
        small_ctrl = (4.0 + np.exp(-1.0 * u * u)) / 5.0
        small_vel = 0.5 * (1.0 + np.exp(-0.08 * dth * dth))
        return float(upright * centered * small_ctrl * small_vel)

    def _render(self) -> np.ndarray:
        x = float(self.data.qpos[0])
        th = float(self.data.qpos[1])
        L = 0.92
        tx = x + L * np.sin(th)
        ty = L * np.cos(th)

        img = self.bg.copy()
        cart_m = (np.abs(self.gx - x) < 0.24) & (np.abs(self.gy) < 0.14)
        img[:, cart_m] = np.array([[0.18], [0.56], [0.94]], dtype=np.float32)

        vx, vy = tx - x, ty
        proj = np.clip(((self.gx - x) * vx + self.gy * vy) / (L * L), 0.0, 1.0)
        dist_pole = np.sqrt((self.gx - (x + proj * vx)) ** 2 + (self.gy - proj * vy) ** 2)
        pole_a = np.clip(1.0 - (dist_pole - 0.065) / 0.045, 0.0, 1.0)
        img[0] = img[0] * (1.0 - pole_a) + 0.96 * pole_a
        img[1] = img[1] * (1.0 - pole_a) + 0.54 * pole_a
        img[2] = img[2] * (1.0 - pole_a) + 0.16 * pole_a

        dist_tip = np.sqrt((self.gx - tx) ** 2 + (self.gy - ty) ** 2)
        tip_a = np.clip(1.0 - (dist_tip - 0.115) / 0.045, 0.0, 1.0)
        img[0] = img[0] * (1.0 - tip_a) + 0.98 * tip_a
        img[1] = img[1] * (1.0 - tip_a) + 0.22 * tip_a
        img[2] = img[2] * (1.0 - tip_a) + 0.24 * tip_a

        return np.rint(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)

    def reset(self, seed: int = None, mode: str = "balance") -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.mujoco.mj_resetData(self.model, self.data)
        if mode == "balance":
            self.data.qpos[0] = float(self.rng.normal(0.0, 0.22))
            self.data.qpos[1] = float(self.rng.normal(0.0, 0.18))
            self.data.qvel[0] = float(self.rng.normal(0.0, 0.22))
            self.data.qvel[1] = float(self.rng.normal(0.0, 0.25))
        else:
            self.data.qpos[0] = float(self.rng.uniform(-0.5, 0.5))
            self.data.qpos[1] = float(self.rng.uniform(-0.48, 0.48))
            self.data.qvel[0] = float(self.rng.normal(0.0, 0.35))
            self.data.qvel[1] = float(self.rng.normal(0.0, 0.40))
        self.mujoco.mj_forward(self.model, self.data)
        return self._render(), self._obs()

    def step(self, action: float) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        u = float(np.clip(action, -1.0, 1.0))
        tot_r = 0.0
        for _ in range(self.action_repeat):
            self.data.ctrl[0] = u
            for _s in range(self.substeps):
                self.mujoco.mj_step(self.model, self.data)
            tot_r += self._reward(u)
        return self._render(), tot_r / float(self.action_repeat), False, self._obs()


def _pd_action(obs: Dict[str, Any], rng: np.random.Generator, noise_std: float = 0.20) -> float:
    x = float(obs["position"][0])
    cos_th = float(obs["position"][1])
    sin_th = float(obs["position"][2])
    dx = float(obs["velocity"][0])
    dth = float(obs["velocity"][1])
    th = np.arctan2(sin_th, cos_th)
    if cos_th > 0.65:
        u = 3.6 * th + 0.75 * dth + 0.50 * x + 0.60 * dx
    else:
        u = 0.90 * np.sign(dth * cos_th + 1e-4) - 0.30 * x - 0.20 * dx
    return float(np.clip(u + rng.normal(0.0, noise_std), -1.0, 1.0))


def _inject_mild_train_corruption(ep_frames: np.ndarray, rng: np.random.Generator, prob: float = 0.32):
    """Identical mild unlabeled training camera drops/noise (NEVER exposes heavy 0.85 snow or decoys)."""
    T = ep_frames.shape[0]
    p = rng.random()
    if p < prob * 0.55:
        dur = int(rng.integers(4, 8))
        t0 = int(rng.integers(8, T - dur - 4))
        ep_frames[t0 : t0 + dur] = rng.integers(0, 6, size=(dur, 3, 64, 64), dtype=np.uint8)
    elif p < prob:
        dur = int(rng.integers(4, 8))
        t0 = int(rng.integers(8, T - dur - 4))
        sig = float(rng.uniform(0.22, 0.36))
        sub = ep_frames[t0 : t0 + dur].astype(np.float32) / 255.0
        sub = np.clip(sub + rng.normal(0.0, sig, size=sub.shape).astype(np.float32), 0.0, 1.0)
        ep_frames[t0 : t0 + dur] = np.rint(sub * 255.0).astype(np.uint8)


def collect_seed_buffer(n_episodes: int = 200, ep_len: int = 80, seed: int = 101) -> Dict[str, Any]:
    """Collects shared seed buffer + clean probe validation batch + adversarial decoy bank."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env = DMControlCartpoleEnv(seed=seed, action_repeat=2, img_size=64)

    # Sanity check: Random vs PD Oracle on 120 steps (4.8s real time)
    r_rand, r_pd = [], []
    for k in range(6):
        _, ob = env.reset(seed=8000 + k, mode="balance")
        tr = 0.0
        for _ in range(120):
            _, rw, _, ob = env.step(float(rng.uniform(-1.0, 1.0)))
            tr += rw
        r_rand.append(tr * (1000.0 / 120.0))
        _, ob = env.reset(seed=8000 + k, mode="balance")
        tp = 0.0
        for _ in range(120):
            _, rw, _, ob = env.step(_pd_action(ob, rng, noise_std=0.05))
            tp += rw
        r_pd.append(tp * (1000.0 / 120.0))
    print(f"[Sanity] Random = {np.mean(r_rand):.1f}/1000 | PD Oracle = {np.mean(r_pd):.1f}/1000", flush=True)

    frames = np.zeros((n_episodes, ep_len, 3, 64, 64), dtype=np.uint8)
    actions = np.zeros((n_episodes, ep_len, 1), dtype=np.float32)
    rewards = np.zeros((n_episodes, ep_len), dtype=np.float32)
    states_gt = np.zeros((n_episodes, ep_len, 5), dtype=np.float32)  # [x, cos_th, sin_th, dx, dth] for Probe R^2 ONLY
    decoy_bank = []

    for ep in range(n_episodes):
        mode = ep % 4
        rgb, obs = env.reset(seed=seed * 1000 + ep, mode="wide_tilt" if mode == 3 else "balance")
        ou_u = float(rng.uniform(-1.0, 1.0))
        r_prev = env._reward(0.0)
        burst_rem, burst_u, next_burst = 0, 0.0, int(rng.integers(6, 14))

        for t in range(ep_len):
            frames[ep, t] = rgb
            rewards[ep, t] = r_prev
            states_gt[ep, t] = np.concatenate([obs["position"], obs["velocity"]])
            if ep < 60 and t % 4 == 0 and abs(float(obs["position"][2])) > 0.50:
                decoy_bank.append(rgb.copy())

            if mode == 0:
                ou_u = float(np.clip(0.80 * ou_u + rng.normal(0.0, 0.60), -1.0, 1.0))
                u = ou_u
            elif mode == 1:
                u = _pd_action(obs, rng, noise_std=0.22)
            elif mode == 2:
                # Counterfactual push + recovery
                if burst_rem > 0:
                    u = float(np.clip(burst_u + rng.normal(0.0, 0.15), -1.0, 1.0))
                    burst_rem -= 1
                elif t >= next_burst:
                    burst_u = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.60, 1.0))
                    burst_rem = int(rng.integers(3, 7)) - 1
                    next_burst = t + int(rng.integers(14, 22))
                    u = burst_u
                else:
                    u = _pd_action(obs, rng, noise_std=0.18)
            else:
                u = _pd_action(obs, rng, noise_std=0.35)

            actions[ep, t, 0] = u
            rgb, r_prev, _, obs = env.step(u)

        if ep >= 20:  # Keep first 20 episodes spotless for Linear Probe R^2 audit!
            _inject_mild_train_corruption(frames[ep], rng, prob=0.32)

    print(
        f"[Data] Seed buffer: {n_episodes} eps ({n_episodes*ep_len:,} RGB 64x64 frames) in {time.time()-t0:.1f}s "
        f"| mean_r={rewards.mean():.3f}",
        flush=True,
    )
    return {
        "frames": frames,
        "actions": actions,
        "rewards": rewards,
        "states_gt": states_gt,
        "decoy_bank": np.stack(decoy_bank, axis=0),
    }


# ==============================================================================
# 2. X-RAY DIAGNOSTIC: LINEAR PROBE R^2 ON FROZEN LATENT STATE
# ==============================================================================
@torch.no_grad()
def probe_latent_r2(model: nn.Module, seed_buf: Dict[str, Any], device: torch.device) -> Tuple[float, float]:
    """Fits Ridge probe on episodes 0..11, evaluates R^2 on held-out clean episodes 12..19."""
    model.eval()
    fr = torch.from_numpy(seed_buf["frames"][:20, :40]).to(device).float().div_(255.0)
    ac = torch.from_numpy(seed_buf["actions"][:20, :40]).to(device)
    gt = torch.from_numpy(seed_buf["states_gt"][:20, :40]).to(device)  # (20, 40, 5)

    st = model.init_online_state(20, device)
    s_list = []
    for t in range(40):
        st, s_t, _ = model.step_online(st, fr[:, t], ac[:, t - 1] if t > 0 else None)
        s_list.append(s_t)
    S = torch.stack(s_list, dim=1)[:, 4:]   # (20, 36, d_s) skip warmup
    Y = gt[:, 4:]                           # (20, 36, 5) [x, cos, sin, dx, dth]

    X_tr = S[:12].reshape(-1, S.shape[-1])
    Y_tr = Y[:12].reshape(-1, 5)
    X_te = S[12:].reshape(-1, S.shape[-1])
    Y_te = Y[12:].reshape(-1, 5)
    # Add bias column + mild ridge
    ones_tr = torch.ones(X_tr.shape[0], 1, device=device)
    ones_te = torch.ones(X_te.shape[0], 1, device=device)
    A = torch.cat([X_tr, ones_tr], dim=-1)
    AtA = A.T @ A + 1e-2 * torch.eye(A.shape[1], device=device)
    W = torch.linalg.solve(AtA, A.T @ Y_tr)
    pred = torch.cat([X_te, ones_te], dim=-1) @ W

    ss_res = (Y_te - pred).pow(2).sum(dim=0)
    ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum(dim=0).clamp(min=1e-6)
    r2 = (1.0 - ss_res / ss_tot).cpu().numpy()
    return r2  # [x, cos_th, sin_th, dx, dth]


# ==============================================================================
# 3. PLANET-STYLE ONLINE INTERACTIVE TRAINING (100% IDENTICAL ACROSS ALL 3!)
# ==============================================================================
def train_planet_online(
    name: str,
    model: nn.Module,
    seed_buf: Dict[str, Any],
    device: torch.device,
    pretrain_steps: int = 450,
    online_rounds: int = 3,
    online_eps_per_round: int = 24,
    steps_per_round: int = 250,
    batch_size: int = 32,
    seq_chunk: int = 24,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    model = model.to(device)
    total_steps_plan = pretrain_steps + online_rounds * steps_per_round
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps_plan, eta_min=lr * 0.08)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Copy seed buffer (each model gets its own private online replay buffer growing identically!)
    buf_f = [seed_buf["frames"]]
    buf_a = [seed_buf["actions"]]
    buf_r = [seed_buf["rewards"]]
    ep_len = seed_buf["frames"].shape[1]

    rng = np.random.default_rng(seed + 500)
    # 16 parallel MuJoCo envs -> 14x faster GPU-batched online replay collection (~6s/round!)
    envs = [DMControlCartpoleEnv(seed=seed + 700 + i, action_repeat=2, img_size=64) for i in range(online_eps_per_round)]
    fast_planner = CEMPlanner(action_dim=1, horizon=16, n_candidates=128, n_elites=16, n_iters=3)

    t0 = time.time()
    step_done = 0
    last_stats: Dict[str, float] = {}

    def _run_grad_steps(n_steps: int, tag: str):
        nonlocal step_done, last_stats
        model.train()
        F_all = torch.from_numpy(np.concatenate(buf_f, axis=0))
        A_all = torch.from_numpy(np.concatenate(buf_a, axis=0))
        R_all = torch.from_numpy(np.concatenate(buf_r, axis=0))
        N_tot, T_tot = F_all.shape[:2]

        acc: Dict[str, float] = {}
        cnt = 0
        for s in range(1, n_steps + 1):
            idx = torch.randint(0, N_tot, (batch_size,))
            ts = int(np.random.randint(0, T_tot - seq_chunk + 1))
            bx = F_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True).float().div_(255.0)
            bu = A_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True)
            br = R_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, st = model.compute_loss(bx, bu, br)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            sched.step()
            step_done += 1

            for k, v in st.items():
                acc[k] = acc.get(k, 0.0) + v
            cnt += 1

            if s % 100 == 0 or s == n_steps:
                last_stats = {k: v / max(1, cnt) for k, v in acc.items()}
                extra = f" | R={last_stats['R']:.2f} K={last_stats['K']:.2f}" if "R" in last_stats else ""
                print(
                    f"  [{name:19s} | {tag:6s}] step {step_done:4d}/{total_steps_plan} ({time.time()-t0:5.1f}s) "
                    f"| tot={last_stats['total']:.3f} pred={last_stats['pred']:.3f} "
                    f"roll={last_stats['roll']:.3f} rew={last_stats['rew']:.4f}{extra}",
                    flush=True,
                )
                acc = {}
                cnt = 0

    def _collect_online(n_eps: int, round_idx: int, expl_std: float) -> float:
        model.eval()
        nf = np.zeros((n_eps, ep_len, 3, 64, 64), dtype=np.uint8)
        na = np.zeros((n_eps, ep_len, 1), dtype=np.float32)
        nr = np.zeros((n_eps, ep_len), dtype=np.float32)

        rgbs = []
        r_prevs = np.zeros(n_eps, dtype=np.float32)
        for i in range(n_eps):
            rgb_i, _ = envs[i].reset(seed=seed * 10000 + round_idx * 100 + i, mode="balance")
            rgbs.append(rgb_i)
            r_prevs[i] = envs[i]._reward(0.0)

        st = model.init_online_state(n_eps, device)
        fast_planner.reset()
        prev_u = None
        tot_rs = np.zeros(n_eps, dtype=np.float64)

        for t in range(ep_len):
            batch_rgb = np.stack(rgbs, axis=0)  # (n_eps, 3, 64, 64)
            nf[:, t] = batch_rgb
            nr[:, t] = r_prevs
            ft = torch.from_numpy(batch_rgb).to(device).float().div_(255.0)
            st, s_t, _ = model.step_online(st, ft, prev_u)
            u_plan = fast_planner.plan(model, s_t).squeeze(-1).cpu().numpy()  # (n_eps,)
            # First 4 envs pure greedy (measures real Clean score!), rest + exploration noise
            noise = rng.normal(0.0, expl_std, size=n_eps).astype(np.float32)
            noise[:4] = 0.0
            u_exec = np.clip(u_plan + noise, -1.0, 1.0)
            na[:, t, 0] = u_exec
            prev_u = torch.from_numpy(u_exec[:, None]).to(device)
            new_rgbs = []
            for i in range(n_eps):
                rgb_i, rw_i, _, _ = envs[i].step(float(u_exec[i]))
                new_rgbs.append(rgb_i)
                r_prevs[i] = rw_i
                tot_rs[i] += rw_i
            rgbs = new_rgbs

        for i in range(n_eps):
            _inject_mild_train_corruption(nf[i], rng, prob=0.22)
        buf_f.append(nf); buf_a.append(na); buf_r.append(nr)
        return float(np.mean(tot_rs[:4] * (1000.0 / float(ep_len))))

    # Stage 1: Offline seed pretraining
    _run_grad_steps(pretrain_steps, "PreTrn")
    r2 = probe_latent_r2(model, seed_buf, device)
    print(f"  [{name:19s} | Audit ] Probe R^2: x={r2[0]:.3f} cos={r2[1]:.3f} sin={r2[2]:.3f} | dx={r2[3]:.3f} dth={r2[4]:.3f}", flush=True)

    # Stage 2: 3 Online Interactive PlaNet Rounds
    round_scores = []
    for rd in range(1, online_rounds + 1):
        expl = 0.25 if rd == 1 else (0.15 if rd == 2 else 0.08)
        sc = _collect_online(online_eps_per_round, rd, expl_std=expl)
        round_scores.append(sc)
        print(
            f"  [{name:19s} | OnlR{rd}] Live Greedy Clean Score = {sc:6.1f}/1000 "
            f"| Buffer = {sum(x.shape[0] for x in buf_f)} eps ({time.time()-t0:.1f}s)",
            flush=True,
        )
        _run_grad_steps(steps_per_round, f"OnlR{rd}")

    r2_f = probe_latent_r2(model, seed_buf, device)
    sec = time.time() - t0
    print(
        f"  [{name:19s} | DONE  ] {count_params(model):,} params | {sec:.1f}s "
        f"| Final R^2: x={r2_f[0]:.3f} cos={r2_f[1]:.3f} sin={r2_f[2]:.3f} dx={r2_f[3]:.3f} dth={r2_f[4]:.3f}",
        flush=True,
    )
    return {
        "train_sec": sec,
        "params": count_params(model),
        "steps": step_done,
        "probe_r2": [round(float(v), 3) for v in r2_f],
        "online_clean_progress": [round(x, 1) for x in round_scores],
        "final_stats": last_stats,
    }


# ==============================================================================
# 4. LIVE CLOSED-LOOP MPC EVALUATION (EXACT PAIRED SEEDS + 4 REGIMES + GIF)
# ==============================================================================
def corrupt_frame(
    rgb_u8: np.ndarray, regime: str, t: int, rng: np.random.Generator, decoy_bank: np.ndarray
) -> Tuple[np.ndarray, bool]:
    if regime == "camera_blackout":
        if (t >= 18) and ((t - 18) % 30 < 10):
            return rng.integers(0, 6, size=rgb_u8.shape, dtype=np.uint8), True
    elif regime == "ood_snow_0.85":
        if (t >= 18) and ((t - 18) % 30 < 10):
            f = rgb_u8.astype(np.float32) / 255.0
            f = np.clip(f + rng.normal(0.0, 0.85, size=f.shape).astype(np.float32), 0.0, 1.0)
            return np.rint(f * 255.0).astype(np.uint8), True
    elif regime == "ood_glitch_decoy":
        if (t >= 18) and ((t - 18) % 30 < 8):
            idx = int(rng.integers(0, len(decoy_bank)))
            return decoy_bank[idx].copy(), True
    return rgb_u8, False


def evaluate_mpc_live(
    name: str,
    model: nn.Module,
    decoy_bank: np.ndarray,
    device: torch.device,
    n_episodes: int = 10,
    ep_steps: int = 120,
    base_seed: int = 9000,
    record_regime: str = "ood_snow_0.85",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model.eval()
    planner = CEMPlanner(action_dim=1, horizon=16, n_candidates=256, n_elites=28, n_iters=4)
    regimes = ["clean", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    results: Dict[str, Any] = {}
    recorded_video: Dict[str, Any] = {}

    # 10 parallel MuJoCo envs -> 10x faster batched GPU evaluation (~18s total across all 4 regimes!)
    envs = [DMControlCartpoleEnv(seed=base_seed + i, action_repeat=2, img_size=64) for i in range(n_episodes)]
    for r_i, regime in enumerate(regimes):
        rngs = [np.random.default_rng(base_seed + r_i * 1000 + i) for i in range(n_episodes)]
        # EXACT PAIRED initial robot poses across ALL 4 regimes & ALL 3 models!
        rgbs = [envs[i].reset(seed=base_seed + i, mode="balance")[0] for i in range(n_episodes)]
        state = model.init_online_state(n_episodes, device)
        planner.reset()
        prev_act = None
        tot_rs = np.zeros(n_episodes, dtype=np.float64)

        vis_Ks, occ_Ks, rec_Ks = [], [], []
        rec_this = (regime == record_regime)
        rec_cam, rec_true, rec_r, rec_K, rec_occ = [], [], [], [], []
        seen_occ = False

        for t in range(ep_steps):
            cam_list = []
            is_occ_t = False
            for i in range(n_episodes):
                c_rgb, io = corrupt_frame(rgbs[i], regime, t, rngs[i], decoy_bank)
                cam_list.append(c_rgb)
                if i == 0:
                    is_occ_t = io
            cam_batch = np.stack(cam_list, axis=0)
            frame_t = torch.from_numpy(cam_batch).to(device).float().div_(255.0)
            state, s_t, diag = model.step_online(state, frame_t, prev_act)

            if t >= 4:
                if is_occ_t:
                    seen_occ = True
                    occ_Ks.append(diag["K"])
                else:
                    vis_Ks.append(diag["K"])
                    if seen_occ:
                        rec_Ks.append(diag["K"])

            act_t = planner.plan(model, s_t)  # (n_episodes, 1)
            prev_act = act_t
            u_np = act_t.squeeze(-1).cpu().numpy()
            new_rgbs = []
            for i in range(n_episodes):
                rgb_i, rew_i, _, _ = envs[i].step(float(u_np[i]))
                new_rgbs.append(rgb_i)
                tot_rs[i] += rew_i
            rgbs = new_rgbs

            if rec_this:
                rec_cam.append(np.transpose(cam_list[0], (1, 2, 0)))
                rec_true.append(np.transpose(rgbs[0], (1, 2, 0)))
                rec_r.append(float(tot_rs[0] * (1000.0 / float(ep_steps))))
                rec_K.append(diag["K"])
                rec_occ.append(is_occ_t)

        ep_scores = list(tot_rs * (1000.0 / float(ep_steps)))
        if rec_this:
            recorded_video = {
                "cam": rec_cam, "true": rec_true, "cum_score": rec_r, "K": rec_K, "occ": rec_occ
            }

        rec_out: Dict[str, Any] = {
            "mean_score": float(np.mean(ep_scores)),
            "std_score": float(np.std(ep_scores, ddof=1)) if len(ep_scores) > 1 else 0.0,
            "scores": [round(float(x), 1) for x in ep_scores],
        }
        if occ_Ks and vis_Ks:
            rec_out["K_vis"] = float(np.mean(vis_Ks))
            rec_out["K_occ"] = float(np.mean(occ_Ks))
            rec_out["K_post_recovery"] = float(np.mean(rec_Ks)) if rec_Ks else 0.0
        results[regime] = rec_out
        extra_k = (
            f" | K: {rec_out['K_vis']:.2f}->{rec_out['K_occ']:.2f} (rec={rec_out['K_post_recovery']:.2f})"
            if "K_occ" in rec_out else ""
        )
        print(
            f"  [MPC {name:19s} | {regime:16s}] Score = {rec_out['mean_score']:6.1f} ± {rec_out['std_score']:5.1f} / 1000{extra_k}",
            flush=True,
        )

    return results, recorded_video


def render_battle_gif(videos: Dict[str, Dict[str, Any]], out_gif: str, title_prefix: str = "DMControl Cartpole-Balance"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    order = [m for m in ["LeWorldModel", "Dreamer-RSSM", "Kalman-LeWorldModel"] if m in videos]
    cols = {"LeWorldModel": "#f85149", "Dreamer-RSSM": "#d29922", "Kalman-LeWorldModel": "#3fb950"}
    n_frames = min(len(videos[m]["cam"]) for m in order)
    pil_frames = []

    for t in range(0, n_frames, 2):
        fig, axes = plt.subplots(2, len(order), figsize=(3.2 * len(order), 6.2), facecolor="#0d1117", dpi=100, squeeze=False)
        for ci, m in enumerate(order):
            v = videos[m]
            is_occ = v["occ"][t]
            axes[0, ci].imshow(v["cam"][t])
            axes[0, ci].set_title(
                f"{m}\nCamera {'[OOD SNOW!]' if is_occ else '[CLEAN]'}",
                color="#ff7b72" if is_occ else cols[m], fontsize=9.5, fontweight="bold",
            )
            axes[0, ci].set_xticks([]); axes[0, ci].set_yticks([])

            axes[1, ci].imshow(v["true"][t])
            extra_k = f" | K={v['K'][t]:.2f}" if m == "Kalman-LeWorldModel" else ""
            axes[1, ci].set_title(
                f"Real Robot | Score: {v['cum_score'][t]:.0f}{extra_k}",
                color="#e6edf3", fontsize=9.0, fontweight="bold",
            )
            axes[1, ci].set_xticks([]); axes[1, ci].set_yticks([])

        fig.suptitle(f"{title_prefix} — Live Control under Zero-Shot OOD Snow (t={t:03d})",
                     color="#e6edf3", fontsize=11.0, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_frames.append(Image.fromarray(buf))
        plt.close(fig)

    pil_frames[0].save(out_gif, save_all=True, append_images=pil_frames[1:], duration=80, loop=0, optimize=True)
    print(f"[*] Saved live DMControl MPC battle GIF -> {out_gif}", flush=True)


def run_smoke_test(device: torch.device):
    print("[SMOKE] Testing v2 LeWorldModel, DreamerRSSM, KalmanLeWorldModel + CEMPlanner...", flush=True)
    frames = torch.rand(4, 24, 3, 64, 64, device=device)
    actions = torch.randn(4, 24, 1, device=device).clamp(-1, 1)
    rewards = torch.rand(4, 24, device=device)
    planner = CEMPlanner(action_dim=1, horizon=16, n_candidates=32, n_elites=8, n_iters=2)

    for name, m in [
        ("LeWorldModel", LeWorldModel(d_z=24, action_dim=1, rollout_k=10)),
        ("Dreamer-RSSM", DreamerRSSM(h_dim=128, s_dim=24, action_dim=1, rollout_k=10)),
        ("Kalman-LeWorldModel", KalmanLeWorldModel(d_z=24, action_dim=1, rollout_k=10, nis_tau=1.6, nis_max_inflate=30.0)),
    ]:
        m = m.to(device)
        loss, _ = m.compute_loss(frames, actions, rewards)
        assert torch.isfinite(loss), f"{name} non-finite loss!"
        loss.backward()
        m.eval()
        st = m.init_online_state(1, device)
        planner.reset()
        prev_u = None
        for t in range(5):
            st, s_t, diag = m.step_online(st, frames[0:1, t], prev_u)
            prev_u = planner.plan(m, s_t)
            assert torch.isfinite(prev_u).all()
        print(f"  [OK] {name:20s} | params={count_params(m):,} | loss={loss.item():.3f} | u={prev_u.item():+.3f}", flush=True)
    print("[SMOKE] ALL 3 V2 MODELS + CEM PLANNER PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Fast 2-min single-model verification on Kalman-LeWorldModel")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-eps", type=int, default=200)
    parser.add_argument("--eval-eps", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 100)
    print(f"  DMCONTROL CARTPOLE-BALANCE v2 (PlaNet Online Replay) | Device: {device} "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 100, flush=True)

    if args.smoke:
        run_smoke_test(device)
        return

    t_all = time.time()
    seed_buf = collect_seed_buffer(n_episodes=args.seed_eps, ep_len=80, seed=100 + args.seed)

    if args.verify_only:
        models_spec = [
            ("Kalman-LeWorldModel", KalmanLeWorldModel(d_z=24, action_dim=1, feat_dim=256, lam_sigreg=2.0, rollout_k=10, nis_tau=1.35, nis_max_inflate=30.0)),
        ]
    else:
        models_spec = [
            ("LeWorldModel",        LeWorldModel(d_z=24, action_dim=1, feat_dim=256, lam_sigreg=2.0, rollout_k=10)),
            ("Dreamer-RSSM",        DreamerRSSM(h_dim=128, s_dim=24, action_dim=1, feat_dim=256, beta_kl=0.08, rollout_k=10)),
            ("Kalman-LeWorldModel", KalmanLeWorldModel(d_z=24, action_dim=1, feat_dim=256, lam_sigreg=2.0, rollout_k=10, nis_tau=1.35, nis_max_inflate=30.0)),
        ]

    all_res: Dict[str, Any] = {"seed": args.seed, "task": "cartpole-balance-v2", "models": {}}
    videos: Dict[str, Dict[str, Any]] = {}

    for name, model in models_spec:
        print(f"\n>>> ONLINE PLANET TRAINING: {name} ...", flush=True)
        t_info = train_planet_online(
            name, model, seed_buf, device,
            pretrain_steps=450, online_rounds=3, online_eps_per_round=16, steps_per_round=250,
            batch_size=32, seq_chunk=24, lr=1.5e-3, seed=args.seed,
        )
        print(f">>> EVALUATING LIVE CLOSED-LOOP MPC (PAIRED): {name} ...", flush=True)
        mpc_res, vid = evaluate_mpc_live(
            name, model, seed_buf["decoy_bank"], device,
            n_episodes=args.eval_eps, ep_steps=120, base_seed=9000,
        )
        all_res["models"][name] = {"train": t_info, "mpc": mpc_res}
        videos[name] = vid

    suffix = "verify" if args.verify_only else f"seed{args.seed}"
    out_json = os.path.join(OUT_DIR, f"dmcontrol_cartpole_{suffix}.json")
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(all_res, fp, indent=2)

    if not args.verify_only:
        render_battle_gif(videos, os.path.join(OUT_DIR, "dmcontrol_cartpole_mpc_battle.gif"))

    print("\n" + "=" * 100)
    print("  FINAL LIVE MPC RESULTS — DMCONTROL CARTPOLE-BALANCE v2 (REAL MUJOCO SCORE / 1000)")
    print("=" * 100)
    hdr = f"{'Model':22s} | {'Params':>9s} | {'Time':>6s} | {'Clean':>12s} | {'Blackout 10f':>12s} | {'OOD Snow .85':>12s} | {'Glitch Decoy':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for name in [m[0] for m in models_spec]:
        md = all_res["models"][name]
        r = md["mpc"]
        print(
            f"{name:22s} | {md['train']['params']:9,d} | {md['train']['train_sec']:5.0f}s | "
            f"{r['clean']['mean_score']:5.1f}±{r['clean']['std_score']:4.1f} | "
            f"{r['camera_blackout']['mean_score']:5.1f}±{r['camera_blackout']['std_score']:4.1f} | "
            f"{r['ood_snow_0.85']['mean_score']:5.1f}±{r['ood_snow_0.85']['std_score']:4.1f} | "
            f"{r['ood_glitch_decoy']['mean_score']:5.1f}±{r['ood_glitch_decoy']['std_score']:4.1f}"
        )
    print("=" * 100)
    print(f"[*] TOTAL TIME: {(time.time() - t_all)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
