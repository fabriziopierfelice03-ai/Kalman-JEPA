"""
run_overnight_mujoco.py — Publication-Grade Overnight 3-Way MuJoCo Robotics Showdown!

  Two Real MuJoCo DMControl Continuous-Control Robots (64x64x3 RGB Pixels, Zero Decoder for JEPA/Kalman):
    1. `--env cartpole` : Cartpole-Balance (1D continuous force, unstable inverted pendulum)
    2. `--env reacher`  : Reacher-Easy (2-DOF planar robot arm, 2D continuous torques, 360-deg target)

  Three Heavyweight Competitors (100% Identical Shared Encoder, Latent Actor-Critic, Replay & Compute Budget):
    1. LeWorldModel        : LeCun / Balestriero (2026) SIGReg + 3-frame deterministic + Latent AC (ZERO decoder)
    2. Dreamer-RSSM        : Hafner et al. DreamerV3-style GRU RSSM + Pixel Decoder + Latent AC
    3. Kalman-LeWorldModel : OURS — SIGReg + Exact 2x2 Coupled Joseph Kalman + NIS-Masked InfoNCE
                             + Anti-Lockout Capped Huber/Student-t Gate + Latent AC (ZERO decoder, ZERO labels!)

  Key Upgrades for 850-980/1000 Clean Control & Rock-Solid Scientific Rigor:
    - 6,000 gradient steps (600 pretrain + 30 online Dreamer rounds x 180 steps, 600 live interactive episodes!)
    - Best-checkpoint tracking on clean validation every 2 rounds (prevents late-training policy drift!)
    - Real-data 1-step TD critic anchor alongside H=15 DreamerV3 imagination lambda-returns
    - Progressive JSON checkpoint saved after EVERY model + 16 exact PAIRED eval episodes x 4 regimes + GIF!
"""

import argparse
import copy
import json
import os
import time
from typing import Dict, Any, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dmcontrol_models import LeWorldModel, DreamerRSSM, KalmanLeWorldModel
from run_dmcontrol_arena import (
    DMControlCartpoleEnv,
    _pd_action as _cartpole_pd_action,
    _inject_mild_train_corruption,
    corrupt_frame,
    render_battle_gif,
    set_seed,
    count_params,
    OUT_DIR,
)


# ==============================================================================
# 1. SECOND REAL MUJOCO ENV: DMCONTROL REACHER-EASY (2-DOF ARM, 2D ACTIONS!)
# ==============================================================================
REACHER_MJCF = """
<mujoco model="reacher">
  <option timestep="0.01" integrator="RK4" gravity="0 0 0">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <body name="arm" pos="0 0 0">
      <joint name="shoulder" type="hinge" axis="0 0 1" damping="0.02"/>
      <geom name="arm_geom" type="capsule" fromto="0 0 0 0.12 0 0" size="0.012" mass="0.08"/>
      <body name="hand" pos="0.12 0 0">
        <joint name="wrist" type="hinge" axis="0 0 1" limited="true" range="-2.8 2.8" damping="0.02"/>
        <geom name="hand_geom" type="capsule" fromto="0 0 0 0.10 0 0" size="0.010" mass="0.05"/>
        <geom name="finger" type="sphere" pos="0.10 0 0" size="0.014" mass="0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_m" joint="shoulder" gear="0.06" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="wrist_m" joint="wrist" gear="0.06" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class DMControlReacherEnv:
    """Real MuJoCo 2-DOF Planar Reacher-Easy with crisp 64x64x3 RGB top-down renderer."""

    def __init__(self, seed: int = 0, action_repeat: int = 2, img_size: int = 64):
        import mujoco
        self.mujoco = mujoco
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_string(REACHER_MJCF)
        self.data = mujoco.MjData(self.model)
        self.action_repeat = action_repeat
        self.substeps = 2  # 0.04s = 25Hz
        self.img_size = img_size
        self.L1 = 0.12
        self.L2 = 0.10
        self.tx = 0.12
        self.ty = 0.08

        g = np.linspace(-0.27, 0.27, img_size, dtype=np.float32)
        self.gx, self.gy = np.meshgrid(g, -g)
        bg = np.zeros((3, img_size, img_size), dtype=np.float32)
        r_grid = np.sqrt(self.gx ** 2 + self.gy ** 2)
        inside = r_grid < 0.245
        chk = (((np.floor(self.gx * 16.0) + np.floor(self.gy * 16.0)).astype(np.int32) & 1) == 0)
        bg[0] = np.where(inside, np.where(chk, 0.12, 0.16), 0.05)
        bg[1] = np.where(inside, np.where(chk, 0.15, 0.20), 0.07)
        bg[2] = np.where(inside, np.where(chk, 0.20, 0.26), 0.11)
        # Subtle circular arena border + center pivot
        ring = np.abs(r_grid - 0.245) < 0.008
        bg[:, ring] = np.array([[0.35], [0.42], [0.52]], dtype=np.float32)
        self.bg = bg

    def _fk(self) -> Tuple[float, float, float, float]:
        q0 = float(self.data.qpos[0])
        q1 = float(self.data.qpos[1])
        ex = self.L1 * np.cos(q0)
        ey = self.L1 * np.sin(q0)
        fx = ex + self.L2 * np.cos(q0 + q1)
        fy = ey + self.L2 * np.sin(q0 + q1)
        return ex, ey, fx, fy

    def _obs(self) -> Dict[str, np.ndarray]:
        q0, q1 = float(self.data.qpos[0]), float(self.data.qpos[1])
        dq0, dq1 = float(self.data.qvel[0]), float(self.data.qvel[1])
        _, _, fx, fy = self._fk()
        return {
            "q": np.array([q0, q1, dq0, dq1], dtype=np.float32),
            "target": np.array([self.tx, self.ty, fx - self.tx, fy - self.ty], dtype=np.float32),
        }

    def _reward(self, u: np.ndarray) -> float:
        _, _, fx, fy = self._fk()
        dist = float(np.hypot(fx - self.tx, fy - self.ty))
        # Smooth DMControl Reacher-Easy tolerance reward in [0, 1]
        near = float(np.exp(-0.5 * (dist / 0.065) ** 2))
        ctrl = (9.0 + float(np.exp(-0.5 * float(np.sum(u * u))))) / 10.0
        return float(near * ctrl)

    def _render(self) -> np.ndarray:
        ex, ey, fx, fy = self._fk()
        img = self.bg.copy()

        # Bright green target sphere at (tx, ty)
        d_tgt = np.sqrt((self.gx - self.tx) ** 2 + (self.gy - self.ty) ** 2)
        t_a = np.clip(1.0 - (d_tgt - 0.026) / 0.010, 0.0, 1.0)
        img[0] = img[0] * (1.0 - t_a) + 0.18 * t_a
        img[1] = img[1] * (1.0 - t_a) + 0.92 * t_a
        img[2] = img[2] * (1.0 - t_a) + 0.35 * t_a

        # Blue upper arm: (0, 0) -> (ex, ey)
        p1 = np.clip((self.gx * ex + self.gy * ey) / (self.L1 ** 2), 0.0, 1.0)
        d1 = np.sqrt((self.gx - p1 * ex) ** 2 + (self.gy - p1 * ey) ** 2)
        a1 = np.clip(1.0 - (d1 - 0.013) / 0.008, 0.0, 1.0)
        img[0] = img[0] * (1.0 - a1) + 0.22 * a1
        img[1] = img[1] * (1.0 - a1) + 0.58 * a1
        img[2] = img[2] * (1.0 - a1) + 0.96 * a1

        # Orange forearm: (ex, ey) -> (fx, fy)
        vx, vy = fx - ex, fy - ey
        p2 = np.clip(((self.gx - ex) * vx + (self.gy - ey) * vy) / (self.L2 ** 2), 0.0, 1.0)
        d2 = np.sqrt((self.gx - (ex + p2 * vx)) ** 2 + (self.gy - (ey + p2 * vy)) ** 2)
        a2 = np.clip(1.0 - (d2 - 0.011) / 0.008, 0.0, 1.0)
        img[0] = img[0] * (1.0 - a2) + 0.96 * a2
        img[1] = img[1] * (1.0 - a2) + 0.54 * a2
        img[2] = img[2] * (1.0 - a2) + 0.16 * a2

        # Bright red/white fingertip marker at (fx, fy)
        d_tip = np.sqrt((self.gx - fx) ** 2 + (self.gy - fy) ** 2)
        tip_a = np.clip(1.0 - (d_tip - 0.017) / 0.008, 0.0, 1.0)
        img[0] = img[0] * (1.0 - tip_a) + 0.98 * tip_a
        img[1] = img[1] * (1.0 - tip_a) + 0.22 * tip_a
        img[2] = img[2] * (1.0 - tip_a) + 0.28 * tip_a

        # White center shoulder pivot
        d_piv = np.sqrt(self.gx ** 2 + self.gy ** 2)
        piv_a = np.clip(1.0 - (d_piv - 0.014) / 0.007, 0.0, 1.0)
        img[0] = img[0] * (1.0 - piv_a) + 0.85 * piv_a
        img[1] = img[1] * (1.0 - piv_a) + 0.88 * piv_a
        img[2] = img[2] * (1.0 - piv_a) + 0.92 * piv_a

        return np.rint(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)

    def reset(self, seed: int = None, mode: str = "balance") -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = float(self.rng.uniform(-np.pi, np.pi))
        self.data.qpos[1] = float(self.rng.uniform(-2.0, 2.0))
        self.data.qvel[:] = self.rng.normal(0.0, 0.2, size=2)
        rad = float(self.rng.uniform(0.06, 0.19))
        ang = float(self.rng.uniform(-np.pi, np.pi))
        self.tx = rad * float(np.cos(ang))
        self.ty = rad * float(np.sin(ang))
        self.mujoco.mj_forward(self.model, self.data)
        return self._render(), self._obs()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        u = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        tot_r = 0.0
        for _ in range(self.action_repeat):
            self.data.ctrl[0] = float(u[0])
            self.data.ctrl[1] = float(u[1])
            for _s in range(self.substeps):
                self.mujoco.mj_step(self.model, self.data)
            tot_r += self._reward(u)
        return self._render(), tot_r / float(self.action_repeat), False, self._obs()


def _reacher_oracle_action(obs: Dict[str, Any], rng: np.random.Generator, noise_std: float = 0.15) -> np.ndarray:
    """Analytical Jacobian-transpose PD controller strictly for Sanity check & seed buffer diversity."""
    q0, q1, dq0, dq1 = obs["q"]
    _, _, ex_err, ey_err = obs["target"]  # (fx - tx, fy - ty)
    L1, L2 = 0.12, 0.10
    # J = [[-L1 sin q0 - L2 sin(q0+q1), -L2 sin(q0+q1)], [L1 cos q0 + L2 cos(q0+q1), L2 cos(q0+q1)]]
    s0, c0 = np.sin(q0), np.cos(q0)
    s01, c01 = np.sin(q0 + q1), np.cos(q0 + q1)
    j00, j01 = -L1 * s0 - L2 * s01, -L2 * s01
    j10, j11 = L1 * c0 + L2 * c01, L2 * c01
    # Force towards target = -k_p * err
    fx_d, fy_d = -18.0 * ex_err, -18.0 * ey_err
    tau0 = (j00 * fx_d + j10 * fy_d) - 0.18 * dq0
    tau1 = (j01 * fx_d + j11 * fy_d) - 0.14 * dq1
    u = np.array([tau0, tau1], dtype=np.float32) + rng.normal(0.0, noise_std, size=2).astype(np.float32)
    return np.clip(u, -1.0, 1.0)


def make_env(env_name: str, seed: int):
    if env_name == "cartpole":
        return DMControlCartpoleEnv(seed=seed, action_repeat=2, img_size=64)
    elif env_name == "reacher":
        return DMControlReacherEnv(seed=seed, action_repeat=2, img_size=64)
    raise ValueError(f"Unknown env: {env_name}")


def step_env_action(env, env_name: str, u_vec: np.ndarray):
    if env_name == "cartpole":
        return env.step(float(u_vec[0]))
    return env.step(u_vec)


def collect_overnight_seed_buffer(
    env_name: str, n_episodes: int = 220, ep_len: int = 80, seed: int = 101
) -> Dict[str, Any]:
    """Collects shared seed buffer + Sanity Random vs Oracle baseline for either Cartpole or Reacher."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env = make_env(env_name, seed)
    action_dim = 1 if env_name == "cartpole" else 2
    eval_len = 150 if env_name == "cartpole" else 120

    # Sanity check: Random vs Oracle
    r_rand, r_orc = [], []
    for k in range(8):
        _, ob = env.reset(seed=8000 + k, mode="balance")
        tr = 0.0
        for _ in range(eval_len):
            u = rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
            _, rw, _, ob = step_env_action(env, env_name, u)
            tr += rw
        r_rand.append(tr * (1000.0 / eval_len))

        _, ob = env.reset(seed=8000 + k, mode="balance")
        to = 0.0
        for _ in range(eval_len):
            if env_name == "cartpole":
                u = np.array([_cartpole_pd_action(ob, rng, noise_std=0.05)], dtype=np.float32)
            else:
                u = _reacher_oracle_action(ob, rng, noise_std=0.05)
            _, rw, _, ob = step_env_action(env, env_name, u)
            to += rw
        r_orc.append(to * (1000.0 / eval_len))
    print(f"[Sanity | {env_name:8s}] Random = {np.mean(r_rand):.1f}/1000 | Oracle = {np.mean(r_orc):.1f}/1000", flush=True)

    frames = np.zeros((n_episodes, ep_len, 3, 64, 64), dtype=np.uint8)
    actions = np.zeros((n_episodes, ep_len, action_dim), dtype=np.float32)
    rewards = np.zeros((n_episodes, ep_len), dtype=np.float32)
    decoy_bank = []

    for ep in range(n_episodes):
        mode = ep % 4
        rgb, obs = env.reset(seed=seed * 1000 + ep, mode="wide_tilt" if (env_name == "cartpole" and mode == 3) else "balance")
        ou_u = rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
        r_prev = env._reward(0.0 if env_name == "cartpole" else np.zeros(2, dtype=np.float32))
        burst_rem, burst_u, next_burst = 0, np.zeros(action_dim, dtype=np.float32), int(rng.integers(6, 14))

        for t in range(ep_len):
            frames[ep, t] = rgb
            rewards[ep, t] = r_prev
            if ep < 80 and t % 4 == 0:
                if env_name == "cartpole":
                    if abs(float(obs["position"][2])) > 0.50:
                        decoy_bank.append(rgb.copy())
                else:
                    decoy_bank.append(rgb.copy())

            if mode == 0:
                ou_u = np.clip(0.80 * ou_u + rng.normal(0.0, 0.60, size=action_dim).astype(np.float32), -1.0, 1.0)
                u = ou_u
            elif mode == 1:
                if env_name == "cartpole":
                    u = np.array([_cartpole_pd_action(obs, rng, noise_std=0.22)], dtype=np.float32)
                else:
                    u = _reacher_oracle_action(obs, rng, noise_std=0.22)
            elif mode == 2:
                if burst_rem > 0:
                    u = np.clip(burst_u + rng.normal(0.0, 0.15, size=action_dim).astype(np.float32), -1.0, 1.0)
                    burst_rem -= 1
                elif t >= next_burst:
                    burst_u = (rng.choice([-1.0, 1.0], size=action_dim) * rng.uniform(0.6, 1.0, size=action_dim)).astype(np.float32)
                    burst_rem = int(rng.integers(3, 7)) - 1
                    next_burst = t + int(rng.integers(14, 22))
                    u = burst_u
                else:
                    if env_name == "cartpole":
                        u = np.array([_cartpole_pd_action(obs, rng, noise_std=0.18)], dtype=np.float32)
                    else:
                        u = _reacher_oracle_action(obs, rng, noise_std=0.18)
            else:
                if env_name == "cartpole":
                    u = np.array([_cartpole_pd_action(obs, rng, noise_std=0.38)], dtype=np.float32)
                else:
                    u = _reacher_oracle_action(obs, rng, noise_std=0.45)

            actions[ep, t] = u
            rgb, r_prev, _, obs = step_env_action(env, env_name, u)

        if ep >= 20:
            _inject_mild_train_corruption(frames[ep], rng, prob=0.32)

    print(
        f"[Data   | {env_name:8s}] Seed buffer: {n_episodes} eps ({n_episodes*ep_len:,} frames) in {time.time()-t0:.1f}s "
        f"| mean_r={rewards.mean():.3f} | decoys={len(decoy_bank)}",
        flush=True,
    )
    return {
        "frames": frames,
        "actions": actions,
        "rewards": rewards,
        "decoy_bank": np.stack(decoy_bank, axis=0),
        "sanity": {"random": round(float(np.mean(r_rand)), 1), "oracle": round(float(np.mean(r_orc)), 1)},
    }


# ==============================================================================
# 2. DREAMERV3-STYLE LATENT ACTOR-CRITIC + REAL-DATA TD CRITIC ANCHOR
# ==============================================================================
class LatentActor(nn.Module):
    def __init__(self, d_s: int, action_dim: int = 1, hidden: int = 224):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * action_dim),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_mu, raw_std = self.net(s).chunk(2, dim=-1)
        mu = 2.2 * torch.tanh(raw_mu / 2.2)
        std = 0.08 + 0.62 * torch.sigmoid(raw_std)
        if deterministic:
            return torch.tanh(mu), torch.zeros(s.shape[0], device=s.device)
        eps = torch.randn_like(mu)
        u = torch.tanh(mu + std * eps)
        ent = (0.5 * torch.log(2.0 * np.pi * np.e * std * std) + torch.log((1.0 - u * u).clamp(min=1e-4))).sum(dim=-1)
        return u, ent


class LatentCritic(nn.Module):
    def __init__(self, d_s: int, hidden: int = 224):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


class OvernightDreamerAC:
    """DreamerV3 Imagination Lambda-Returns + Real-Buffer TD Anchor + Cosine LR."""

    def __init__(
        self,
        d_s: int,
        action_dim: int,
        device: torch.device,
        total_ac_steps: int,
        horizon: int = 15,
        gamma: float = 0.98,
        lam: float = 0.95,
        ent_coef: float = 2.5e-3,
    ):
        self.actor = LatentActor(d_s, action_dim).to(device)
        self.critic = LatentCritic(d_s).to(device)
        self.critic_t = copy.deepcopy(self.critic).to(device)
        for p in self.critic_t.parameters():
            p.requires_grad_(False)

        self.opt_actor = torch.optim.AdamW(self.actor.parameters(), lr=3.5e-4, weight_decay=1e-4)
        self.opt_critic = torch.optim.AdamW(self.critic.parameters(), lr=6.0e-4, weight_decay=1e-4)
        self.sched_actor = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_actor, T_max=max(1, total_ac_steps), eta_min=6e-5)
        self.sched_critic = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_critic, T_max=max(1, total_ac_steps), eta_min=1.2e-4)

        self.horizon = horizon
        self.gamma = gamma
        self.lam = lam
        self.ent_coef = ent_coef
        self.ret_scale = 1.0

    def update(
        self,
        wm: nn.Module,
        s_real: torch.Tensor,
        r_real: torch.Tensor,
    ) -> Tuple[float, float]:
        """
        s_real: (B, T_s, d_s) detached real filtered states
        r_real: (B, T_s) real observed MuJoCo rewards
        """
        wm_req = [p.requires_grad for p in wm.parameters()]
        for p in wm.parameters():
            p.requires_grad_(False)

        # Pick 3 starting states per sequence -> 3*B = 96 parallel imagination rollouts!
        s0 = s_real[:, [3, 6, 9]].reshape(-1, s_real.shape[-1])
        s = s0
        states = [s]
        rews, ents = [], []
        for _ in range(self.horizon):
            u, ent = self.actor(s, deterministic=False)
            s, r = wm.imagine_step(s, u)
            states.append(s)
            rews.append(r)
            ents.append(ent)

        S_im = torch.stack(states, dim=1)   # (M, H+1, d_s)
        R_im = torch.stack(rews, dim=1)     # (M, H)
        E_im = torch.stack(ents, dim=1)     # (M, H)

        with torch.no_grad():
            V_t = self.critic_t(S_im)

        G = V_t[:, -1]
        rets_rev = []
        for k in reversed(range(self.horizon)):
            G = R_im[:, k] + self.gamma * ((1.0 - self.lam) * V_t[:, k + 1] + self.lam * G)
            rets_rev.append(G)
        rets = torch.stack(rets_rev[::-1], dim=1)

        with torch.no_grad():
            flat_r = rets.detach().reshape(-1)
            q95 = torch.quantile(flat_r, 0.95)
            q05 = torch.quantile(flat_r, 0.05)
            scale = float(torch.clamp(q95 - q05, min=1.0).item())
            self.ret_scale = 0.985 * self.ret_scale + 0.015 * scale

        # 1. Actor update
        self.opt_actor.zero_grad(set_to_none=True)
        loss_actor = -(rets / self.ret_scale).mean() - self.ent_coef * E_im.mean()
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
        self.opt_actor.step()
        self.sched_actor.step()

        # 2. Critic update: Dreamer imagination lambda-returns + Real-Data 1-step TD anchor!
        self.opt_critic.zero_grad(set_to_none=True)
        V_im_pred = self.critic(S_im[:, :-1].detach())
        loss_cri_im = F.smooth_l1_loss(V_im_pred, rets.detach(), beta=2.0)

        # Real-data TD anchor grounds V(s) strictly to REAL MuJoCo rewards!
        with torch.no_grad():
            td_tgt = r_real[:, 4:] + self.gamma * self.critic_t(s_real[:, 4:])
        V_real_pred = self.critic(s_real[:, 3:-1])
        loss_cri_real = F.smooth_l1_loss(V_real_pred, td_tgt, beta=2.0)

        loss_critic = loss_cri_im + 0.6 * loss_cri_real
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=2.0)
        self.opt_critic.step()
        self.sched_critic.step()

        for p, rq in zip(wm.parameters(), wm_req):
            p.requires_grad_(rq)
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
                pt.data.mul_(0.985).add_(0.015 * p.data)

        return float(rets.mean().item()), float(loss_critic.item())


# ==============================================================================
# 3. OVERNIGHT TRAINING LOOP WITH BEST-CHECKPOINT SELECTION (6,000 STEPS!)
# ==============================================================================
def train_overnight_model(
    env_name: str,
    name: str,
    model: nn.Module,
    seed_buf: Dict[str, Any],
    device: torch.device,
    pretrain_steps: int = 600,
    online_rounds: int = 30,
    online_eps_per_round: int = 20,
    steps_per_round: int = 180,
    batch_size: int = 32,
    seq_chunk: int = 24,
    seed: int = 42,
) -> Tuple[OvernightDreamerAC, Dict[str, Any]]:
    set_seed(seed)
    action_dim = 1 if env_name == "cartpole" else 2
    eval_len = 150 if env_name == "cartpole" else 120
    model = model.to(device)
    total_steps_plan = pretrain_steps + online_rounds * steps_per_round
    ac = OvernightDreamerAC(
        d_s=model.d_s, action_dim=action_dim, device=device,
        total_ac_steps=max(1, total_steps_plan - 200), horizon=15, gamma=0.98, lam=0.95,
    )

    opt_wm = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=1e-4)
    sched_wm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wm, T_max=total_steps_plan, eta_min=1.5e-4)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Keep first 120 seed episodes permanently + rolling online buffer up to 480 total episodes!
    seed_f = seed_buf["frames"]
    seed_a = seed_buf["actions"]
    seed_r = seed_buf["rewards"]
    ep_len = seed_f.shape[1]
    onl_f: List[np.ndarray] = []
    onl_a: List[np.ndarray] = []
    onl_r: List[np.ndarray] = []

    rng = np.random.default_rng(seed + 500)
    envs = [make_env(env_name, seed + 700 + i) for i in range(online_eps_per_round)]
    val_envs = [make_env(env_name, 7700 + i) for i in range(8)]

    t0 = time.time()
    step_done = 0
    last_stats: Dict[str, float] = {}

    best_val = -1.0
    best_round = 0
    best_wm_sd = None
    best_act_sd = None

    def _get_buffer_tensors():
        if onl_f:
            of = np.concatenate(onl_f, axis=0)[-360:]
            oa = np.concatenate(onl_a, axis=0)[-360:]
            or_ = np.concatenate(onl_r, axis=0)[-360:]
            F_all = torch.from_numpy(np.concatenate([seed_f[:140], of], axis=0))
            A_all = torch.from_numpy(np.concatenate([seed_a[:140], oa], axis=0))
            R_all = torch.from_numpy(np.concatenate([seed_r[:140], or_], axis=0))
        else:
            F_all = torch.from_numpy(seed_f)
            A_all = torch.from_numpy(seed_a)
            R_all = torch.from_numpy(seed_r)
        return F_all, A_all, R_all

    def _extract_real_seq(bx: torch.Tensor, bu: torch.Tensor) -> torch.Tensor:
        B = bx.shape[0]
        st = model.init_online_state(B, device)
        s_list = []
        with torch.no_grad():
            for t in range(12):
                st, s_t, _ = model.step_online(st, bx[:, t], bu[:, t - 1] if t > 0 else None)
                s_list.append(s_t)
        return torch.stack(s_list, dim=1).detach()  # (B, 12, d_s)

    @torch.no_grad()
    def _eval_val_clean() -> float:
        model.eval(); ac.actor.eval()
        rgbs = [val_envs[i].reset(seed=7700 + i, mode="balance")[0] for i in range(8)]
        st = model.init_online_state(8, device)
        prev_u = None
        tot_rs = np.zeros(8, dtype=np.float64)
        for _ in range(eval_len):
            ft = torch.from_numpy(np.stack(rgbs, axis=0)).to(device).float().div_(255.0)
            st, s_t, _ = model.step_online(st, ft, prev_u)
            u_t, _ = ac.actor(s_t, deterministic=True)
            prev_u = u_t
            u_np = u_t.cpu().numpy()
            new_rgbs = []
            for i in range(8):
                rgb_i, rw_i, _, _ = step_env_action(val_envs[i], env_name, u_np[i])
                new_rgbs.append(rgb_i)
                tot_rs[i] += rw_i
            rgbs = new_rgbs
        return float(np.mean(tot_rs * (1000.0 / float(eval_len))))

    def _run_grad_steps(n_steps: int, tag: str):
        nonlocal step_done, last_stats
        F_all, A_all, R_all = _get_buffer_tensors()
        N_tot, T_tot = F_all.shape[:2]
        acc: Dict[str, float] = {}
        cnt = 0
        for s in range(1, n_steps + 1):
            model.train(); ac.actor.train(); ac.critic.train()
            idx = torch.randint(0, N_tot, (batch_size,))
            ts = int(np.random.randint(0, T_tot - seq_chunk + 1))
            bx = F_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True).float().div_(255.0)
            bu = A_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True)
            br = R_all[idx, ts : ts + seq_chunk].to(device, non_blocking=True)

            opt_wm.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss_wm, st_wm = model.compute_loss(bx, bu, br)
            loss_wm.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt_wm.step()
            sched_wm.step()

            im_ret, cri_l = 0.0, 0.0
            if step_done >= 200:
                model.eval()
                s_seq = _extract_real_seq(bx, bu)
                im_ret, cri_l = ac.update(model, s_seq, br[:, :12])

            step_done += 1
            for k, v in st_wm.items():
                acc[k] = acc.get(k, 0.0) + v
            acc["G_im"] = acc.get("G_im", 0.0) + im_ret
            acc["cri"] = acc.get("cri", 0.0) + cri_l
            cnt += 1

            # Heartbeat every 120 steps (~10-25s) -> zero WebSocket timeout!
            if s % 120 == 0 or s == n_steps:
                last_stats = {k: v / max(1, cnt) for k, v in acc.items()}
                extra = f" | R={last_stats['R']:.2f} K={last_stats['K']:.2f}" if "R" in last_stats else ""
                print(
                    f"  [{env_name:8s} | {name:19s} | {tag:6s}] step {step_done:4d}/{total_steps_plan} ({time.time()-t0:6.1f}s) "
                    f"| pred={last_stats['pred']:.3f} rew={last_stats['rew']:.4f} G_im={last_stats['G_im']:5.2f}{extra}",
                    flush=True,
                )
                acc = {}
                cnt = 0

    def _collect_online(n_eps: int, round_idx: int, expl_std: float):
        model.eval(); ac.actor.eval()
        nf = np.zeros((n_eps, ep_len, 3, 64, 64), dtype=np.uint8)
        na = np.zeros((n_eps, ep_len, action_dim), dtype=np.float32)
        nr = np.zeros((n_eps, ep_len), dtype=np.float32)
        rgbs = []
        r_prevs = np.zeros(n_eps, dtype=np.float32)
        for i in range(n_eps):
            rgb_i, _ = envs[i].reset(seed=seed * 10000 + round_idx * 100 + i, mode="balance")
            rgbs.append(rgb_i)
            r_prevs[i] = envs[i]._reward(0.0 if env_name == "cartpole" else np.zeros(2, dtype=np.float32))
        st = model.init_online_state(n_eps, device)
        prev_u = None
        with torch.no_grad():
            for t in range(ep_len):
                batch_rgb = np.stack(rgbs, axis=0)
                nf[:, t] = batch_rgb
                nr[:, t] = r_prevs
                ft = torch.from_numpy(batch_rgb).to(device).float().div_(255.0)
                st, s_t, _ = model.step_online(st, ft, prev_u)
                u_det, _ = ac.actor(s_t, deterministic=True)
                u_np = u_det.cpu().numpy()
                noise = rng.normal(0.0, expl_std, size=(n_eps, action_dim)).astype(np.float32)
                noise[:4] = 0.0
                u_exec = np.clip(u_np + noise, -1.0, 1.0)
                na[:, t] = u_exec
                prev_u = torch.from_numpy(u_exec).to(device)
                new_rgbs = []
                for i in range(n_eps):
                    rgb_i, rw_i, _, _ = step_env_action(envs[i], env_name, u_exec[i])
                    new_rgbs.append(rgb_i)
                    r_prevs[i] = rw_i
                rgbs = new_rgbs
        for i in range(n_eps):
            _inject_mild_train_corruption(nf[i], rng, prob=0.22)
        onl_f.append(nf); onl_a.append(na); onl_r.append(nr)

    # Stage 1: Seed pretrain
    _run_grad_steps(pretrain_steps, "PreTrn")

    # Stage 2: 30 Online DreamerV3 Rounds with Best-Checkpoint Selection!
    val_history = []
    for rd in range(1, online_rounds + 1):
        expl = max(0.06, 0.35 * (0.94 ** rd))
        _collect_online(online_eps_per_round, rd, expl_std=expl)
        _run_grad_steps(steps_per_round, f"OnlR{rd:02d}")
        if rd % 2 == 0 or rd == online_rounds:
            val_sc = _eval_val_clean()
            val_history.append({"round": rd, "step": step_done, "val_clean": round(val_sc, 1)})
            tag_best = ""
            if val_sc > best_val:
                best_val = val_sc
                best_round = rd
                best_wm_sd = copy.deepcopy(model.state_dict())
                best_act_sd = copy.deepcopy(ac.actor.state_dict())
                tag_best = "  <-- NEW BEST!"
            print(
                f"  [{env_name:8s} | {name:19s} | ValR{rd:02d}] Clean Val = {val_sc:6.1f}/1000 "
                f"(Best = {best_val:6.1f} @ R{best_round:02d}) | {time.time()-t0:6.1f}s{tag_best}",
                flush=True,
            )

    # Restore exact BEST checkpoint for fair final 4-regime evaluation!
    if best_wm_sd is not None:
        model.load_state_dict(best_wm_sd)
        ac.actor.load_state_dict(best_act_sd)

    sec = time.time() - t0
    tot_params = count_params(model) + count_params(ac.actor) + count_params(ac.critic)
    print(
        f"  [{env_name:8s} | {name:19s} | DONE  ] {tot_params:,} params | {sec/60.0:.2f} min "
        f"| Restored Best Val = {best_val:.1f}/1000 (@ R{best_round:02d})",
        flush=True,
    )
    return ac, {
        "train_sec": sec,
        "params": tot_params,
        "steps": step_done,
        "best_val_clean": round(best_val, 1),
        "best_round": best_round,
        "val_history": val_history,
        "final_stats": last_stats,
    }


# ==============================================================================
# 4. FINAL 16-EPISODE PAIRED EVALUATION ACROSS ALL 4 REGIMES + LIVE BATTLE GIF
# ==============================================================================
@torch.no_grad()
def evaluate_overnight_live(
    env_name: str,
    name: str,
    model: nn.Module,
    ac: OvernightDreamerAC,
    decoy_bank: np.ndarray,
    device: torch.device,
    n_episodes: int = 16,
    base_seed: int = 9000,
    record_regime: str = "ood_snow_0.85",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model.eval(); ac.actor.eval()
    ep_steps = 150 if env_name == "cartpole" else 120
    regimes = ["clean", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    results: Dict[str, Any] = {}
    recorded_video: Dict[str, Any] = {}

    envs = [make_env(env_name, base_seed + i) for i in range(n_episodes)]
    for r_i, regime in enumerate(regimes):
        rngs = [np.random.default_rng(base_seed + r_i * 1000 + i) for i in range(n_episodes)]
        # EXACT PAIRED initial robot poses across ALL 4 regimes & ALL 3 models!
        rgbs = [envs[i].reset(seed=base_seed + i, mode="balance")[0] for i in range(n_episodes)]
        state = model.init_online_state(n_episodes, device)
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

            act_t, _ = ac.actor(s_t, deterministic=True)
            prev_act = act_t
            u_np = act_t.cpu().numpy()
            new_rgbs = []
            for i in range(n_episodes):
                rgb_i, rew_i, _, _ = step_env_action(envs[i], env_name, u_np[i])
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
            f"  [EVAL {env_name:8s} | {name:19s} | {regime:16s}] Score = {rec_out['mean_score']:6.1f} ± {rec_out['std_score']:5.1f} / 1000{extra_k}",
            flush=True,
        )

    return results, recorded_video


def run_smoke_test(device: torch.device):
    print("[SMOKE] Testing Overnight Dreamer-AC across BOTH Cartpole (1D) and Reacher (2D)...", flush=True)
    for env_name, adim in [("cartpole", 1), ("reacher", 2)]:
        frames = torch.rand(4, 24, 3, 64, 64, device=device)
        actions = torch.randn(4, 24, adim, device=device).clamp(-1, 1)
        rewards = torch.rand(4, 24, device=device)
        for name, m in [
            ("LeWorldModel",        LeWorldModel(d_z=24, action_dim=adim, rollout_k=10)),
            ("Dreamer-RSSM",        DreamerRSSM(h_dim=128, s_dim=24, action_dim=adim, rollout_k=10)),
            ("Kalman-LeWorldModel", KalmanLeWorldModel(d_z=24, action_dim=adim, rollout_k=10, nis_tau=1.35)),
        ]:
            m = m.to(device)
            ac = OvernightDreamerAC(d_s=m.d_s, action_dim=adim, device=device, total_ac_steps=100, horizon=12)
            loss, _ = m.compute_loss(frames, actions, rewards)
            assert torch.isfinite(loss), f"{env_name}/{name} non-finite WM loss!"
            loss.backward()
            m.eval()
            with torch.no_grad():
                st = m.init_online_state(4, device)
                sl = []
                for t in range(12):
                    st, s_t, _ = m.step_online(st, frames[:, t], actions[:, t - 1] if t > 0 else None)
                    sl.append(s_t)
                s_seq = torch.stack(sl, dim=1)
            g_im, cri_l = ac.update(m, s_seq.detach(), rewards[:, :12])
            u_det, _ = ac.actor(s_seq[:, -1], deterministic=True)
            assert u_det.shape == (4, adim) and np.isfinite(g_im) and np.isfinite(cri_l)
            print(f"  [OK] {env_name:8s} | {name:19s} | WM={loss.item():.3f} | G_im={g_im:.2f} | cri={cri_l:.3f}", flush=True)
    print("[SMOKE] ALL 6 ENV x MODEL COMBINATIONS PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--env", type=str, default="cartpole", choices=["cartpole", "reacher"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrain-steps", type=int, default=600)
    parser.add_argument("--online-rounds", type=int, default=30)
    parser.add_argument("--steps-per-round", type=int, default=180)
    parser.add_argument("--eval-eps", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 106)
    print(f"  OVERNIGHT MUJOCO SHOWDOWN [{args.env.upper()}] | Device: {device} "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 106, flush=True)

    if args.smoke:
        run_smoke_test(device)
        return

    t_all = time.time()
    action_dim = 1 if args.env == "cartpole" else 2
    seed_buf = collect_overnight_seed_buffer(args.env, n_episodes=220, ep_len=80, seed=100 + args.seed)

    models_spec = [
        ("LeWorldModel",        LeWorldModel(d_z=24, action_dim=action_dim, feat_dim=256, lam_sigreg=2.0, rollout_k=10)),
        ("Dreamer-RSSM",        DreamerRSSM(h_dim=128, s_dim=24, action_dim=action_dim, feat_dim=256, beta_kl=0.08, rollout_k=10)),
        ("Kalman-LeWorldModel", KalmanLeWorldModel(d_z=24, action_dim=action_dim, feat_dim=256, lam_sigreg=2.0, rollout_k=10, nis_tau=1.35, nis_max_inflate=60.0)),
    ]

    out_json = os.path.join(OUT_DIR, f"overnight_{args.env}_seed{args.seed}.json")
    all_res: Dict[str, Any] = {
        "seed": args.seed,
        "env": args.env,
        "sanity": seed_buf["sanity"],
        "models": {},
    }
    videos: Dict[str, Dict[str, Any]] = {}

    for name, model in models_spec:
        print(f"\n>>> OVERNIGHT TRAINING [{args.env.upper()}]: {name} ...", flush=True)
        ac, t_info = train_overnight_model(
            args.env, name, model, seed_buf, device,
            pretrain_steps=args.pretrain_steps,
            online_rounds=args.online_rounds,
            online_eps_per_round=20,
            steps_per_round=args.steps_per_round,
            batch_size=32, seq_chunk=24, seed=args.seed,
        )
        print(f">>> FINAL PAIRED EVAL [{args.env.upper()}] ({args.eval_eps} eps x 4 regimes): {name} ...", flush=True)
        ev_res, vid = evaluate_overnight_live(
            args.env, name, model, ac, seed_buf["decoy_bank"], device,
            n_episodes=args.eval_eps, base_seed=9000,
        )
        all_res["models"][name] = {"train": t_info, "eval": ev_res}
        videos[name] = vid

        # Progressive save after EVERY model so zero progress can ever be lost!
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(all_res, fp, indent=2)

    gif_path = os.path.join(OUT_DIR, f"overnight_{args.env}_battle.gif")
    title_str = "DMControl Cartpole-Balance" if args.env == "cartpole" else "DMControl Reacher-Easy (2-DOF Arm)"
    render_battle_gif(videos, gif_path, title_prefix=title_str)

    print("\n" + "=" * 106)
    print(f"  FINAL OVERNIGHT RESULTS — REAL MUJOCO {args.env.upper()} (SCORE / 1000 | Random={seed_buf['sanity']['random']} | Oracle={seed_buf['sanity']['oracle']})")
    print("=" * 106)
    hdr = f"{'Model (+Dreamer AC)':22s} | {'Params':>9s} | {'Time':>7s} | {'Clean':>12s} | {'Blackout 10f':>12s} | {'OOD Snow .85':>12s} | {'Glitch Decoy':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for name in [m[0] for m in models_spec]:
        md = all_res["models"][name]
        r = md["eval"]
        print(
            f"{name:22s} | {md['train']['params']:9,d} | {md['train']['train_sec']/60.0:5.1f}m | "
            f"{r['clean']['mean_score']:5.1f}±{r['clean']['std_score']:4.1f} | "
            f"{r['camera_blackout']['mean_score']:5.1f}±{r['camera_blackout']['std_score']:4.1f} | "
            f"{r['ood_snow_0.85']['mean_score']:5.1f}±{r['ood_snow_0.85']['std_score']:4.1f} | "
            f"{r['ood_glitch_decoy']['mean_score']:5.1f}±{r['ood_glitch_decoy']['std_score']:4.1f}"
        )
    print("=" * 106)
    print(f"[*] {args.env.upper()} TOTAL TIME: {(time.time() - t_all)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
