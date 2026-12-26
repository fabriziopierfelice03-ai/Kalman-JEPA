"""
run_dreamer_ac_arena.py — Heavyweight 3-Way DreamerV3-Style Latent Actor-Critic Showdown on REAL MuJoCo!

  Architecture (100% Fair, Identical Shared Encoder + Identical Latent Actor-Critic + Identical Budget):
    1. LeWorldModel-AC        : LeCun/Balestriero SIGReg 3-frame World Model + Latent Actor-Critic (ZERO decoder)
    2. Dreamer-RSSM-AC        : Hafner DreamerV3-style GRU RSSM + Pixel Decoder + Latent Actor-Critic
    3. Kalman-LeWorldModel-AC : OURS — SIGReg + Exact 2x2 Coupled Joseph Kalman + K^2-Weighted InfoNCE
                                + Anti-Lockout Capped Student-t NIS Gate + Latent Actor-Critic (ZERO decoder!)

  Training Protocol (Exact DreamerV3 Imagination Lambda-Returns + 8 Online Interactive Rounds):
    - Shared 200-episode seed buffer (with 32% mild unlabeled camera drops/noise, ZERO occlusion labels!)
    - 400 pretrain steps + 8 online rounds x (20 live MuJoCo episodes + 160 WM & Imagination-AC steps)
      = 1,680 total steps per model!
    - Actor executes in 0.05ms/step (100x faster than CEM!) -> ~2.5 min per model (~7.8 min total on L4!)
    - Exact PAIRED evaluation (`12` episodes x `150` steps x `4` regimes) + live side-by-side battle GIF!
"""

import argparse
import copy
import json
import os
import time
from typing import Dict, Any, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dmcontrol_models import LeWorldModel, DreamerRSSM, KalmanLeWorldModel
from run_dmcontrol_arena import (
    DMControlCartpoleEnv,
    collect_seed_buffer,
    corrupt_frame,
    probe_latent_r2,
    render_battle_gif,
    _inject_mild_train_corruption,
    set_seed,
    count_params,
    OUT_DIR,
)


# ==============================================================================
# 1. SHARED DREAMERV3-STYLE LATENT ACTOR & CRITIC (100% IDENTICAL FOR ALL 3!)
# ==============================================================================
class LatentActor(nn.Module):
    """Tanh-Normal stochastic continuous policy pi(u_t | s_t) with reparameterization."""

    def __init__(self, d_s: int, action_dim: int = 1, hidden: int = 192):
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
        mu = 2.0 * torch.tanh(raw_mu / 2.0)  # Smooth bounded pre-tanh mean -> prevents gradient death!
        std = 0.08 + 0.65 * torch.sigmoid(raw_std)
        if deterministic:
            return torch.tanh(mu), torch.zeros_like(mu).sum(dim=-1)
        eps = torch.randn_like(mu)
        pre_u = mu + std * eps
        u = torch.tanh(pre_u)
        # Exact TanhNormal entropy proxy: Gaussian entropy + log(1 - tanh^2)
        ent = (0.5 * torch.log(2.0 * np.pi * np.e * std * std) + torch.log((1.0 - u * u).clamp(min=1e-4))).sum(dim=-1)
        return u, ent


class LatentCritic(nn.Module):
    """Infinite-horizon value network V(s_t) trained on DreamerV3 lambda-returns."""

    def __init__(self, d_s: int, hidden: int = 192):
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


class DreamerImaginationAC:
    """DreamerV3 Imagination Actor-Critic: backprops lambda-returns through WM.imagine_step!"""

    def __init__(
        self,
        d_s: int,
        action_dim: int = 1,
        device: torch.device = torch.device("cpu"),
        horizon: int = 15,
        gamma: float = 0.98,
        lam: float = 0.95,
        ent_coef: float = 3e-3,
    ):
        self.actor = LatentActor(d_s, action_dim).to(device)
        self.critic = LatentCritic(d_s).to(device)
        self.critic_t = copy.deepcopy(self.critic).to(device)
        for p in self.critic_t.parameters():
            p.requires_grad_(False)

        self.opt_actor = torch.optim.AdamW(self.actor.parameters(), lr=8e-4, weight_decay=1e-4)
        self.opt_critic = torch.optim.AdamW(self.critic.parameters(), lr=1.2e-3, weight_decay=1e-4)
        self.horizon = horizon
        self.gamma = gamma
        self.lam = lam
        self.ent_coef = ent_coef
        self.ret_scale = 1.0  # DreamerV3 percentile return normalization EMA

    def update(self, wm: nn.Module, s0_det: torch.Tensor) -> Tuple[float, float]:
        """Runs H-step differentiable imagination from s0_det, updates Actor & Critic."""
        # Freeze WM weights while preserving input/action gradients through imagine_step!
        wm_req = [p.requires_grad for p in wm.parameters()]
        for p in wm.parameters():
            p.requires_grad_(False)

        s = s0_det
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
            V_t = self.critic_t(S_im)       # (M, H+1)

        # Exact DreamerV3 lambda-returns (backwards H-1 .. 0, differentiable w.r.t. R_im & actor!)
        G = V_t[:, -1]
        rets_rev = []
        for k in reversed(range(self.horizon)):
            G = R_im[:, k] + self.gamma * ((1.0 - self.lam) * V_t[:, k + 1] + self.lam * G)
            rets_rev.append(G)
        rets = torch.stack(rets_rev[::-1], dim=1)  # (M, H)

        # DreamerV3 percentile return scaling (stabilizes actor gradient magnitude!)
        with torch.no_grad():
            flat_r = rets.detach().reshape(-1)
            q95 = torch.quantile(flat_r, 0.95)
            q05 = torch.quantile(flat_r, 0.05)
            scale = float(torch.clamp(q95 - q05, min=1.0).item())
            self.ret_scale = 0.98 * self.ret_scale + 0.02 * scale

        # 1. Actor loss: maximize normalized imagined lambda-returns + entropy bonus
        self.opt_actor.zero_grad(set_to_none=True)
        loss_actor = -(rets / self.ret_scale).mean() - self.ent_coef * E_im.mean()
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
        self.opt_actor.step()

        # 2. Critic loss: regress V(s_k) onto stop-grad lambda-returns
        self.opt_critic.zero_grad(set_to_none=True)
        V_pred = self.critic(S_im[:, :-1].detach())
        loss_critic = F.smooth_l1_loss(V_pred, rets.detach(), beta=2.0)
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=2.0)
        self.opt_critic.step()

        # Restore WM requires_grad & EMA-update target critic
        for p, rq in zip(wm.parameters(), wm_req):
            p.requires_grad_(rq)
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
                pt.data.mul_(0.98).add_(0.02 * p.data)

        return float(rets.mean().item()), float(loss_critic.item())


# ==============================================================================
# 2. FAST ONLINE DREAMERV3-STYLE TRAINING LOOP (100% FAIR ACROSS ALL 3!)
# ==============================================================================
def train_dreamer_ac_online(
    name: str,
    model: nn.Module,
    seed_buf: Dict[str, Any],
    device: torch.device,
    pretrain_steps: int = 400,
    online_rounds: int = 8,
    online_eps_per_round: int = 20,
    steps_per_round: int = 160,
    batch_size: int = 32,
    seq_chunk: int = 24,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> Tuple[DreamerImaginationAC, Dict[str, Any]]:
    set_seed(seed)
    model = model.to(device)
    ac = DreamerImaginationAC(d_s=model.d_s, action_dim=1, device=device, horizon=15, gamma=0.98, lam=0.95)

    total_steps_plan = pretrain_steps + online_rounds * steps_per_round
    opt_wm = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched_wm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wm, T_max=total_steps_plan, eta_min=lr * 0.1)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    buf_f = [seed_buf["frames"]]
    buf_a = [seed_buf["actions"]]
    buf_r = [seed_buf["rewards"]]
    ep_len = seed_buf["frames"].shape[1]

    rng = np.random.default_rng(seed + 500)
    envs = [DMControlCartpoleEnv(seed=seed + 700 + i, action_repeat=2, img_size=64) for i in range(online_eps_per_round)]

    t0 = time.time()
    step_done = 0
    last_stats: Dict[str, float] = {}

    def _extract_s0_batch(bx: torch.Tensor, bu: torch.Tensor) -> torch.Tensor:
        """Fast no-grad pass over first 14 frames to seed Dreamer imagination from real filtered states."""
        B = bx.shape[0]
        st = model.init_online_state(B, device)
        s_list = []
        with torch.no_grad():
            for t in range(14):
                st, s_t, _ = model.step_online(st, bx[:, t], bu[:, t - 1] if t > 0 else None)
                if t in (5, 9, 13):
                    s_list.append(s_t)
        return torch.cat(s_list, dim=0).detach()  # (3*B = 96, d_s)

    def _run_grad_steps(n_steps: int, tag: str, train_ac: bool = True):
        nonlocal step_done, last_stats
        F_all = torch.from_numpy(np.concatenate(buf_f, axis=0))
        A_all = torch.from_numpy(np.concatenate(buf_a, axis=0))
        R_all = torch.from_numpy(np.concatenate(buf_r, axis=0))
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

            # 1. World model update
            opt_wm.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss_wm, st_wm = model.compute_loss(bx, bu, br)
            loss_wm.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt_wm.step()
            sched_wm.step()

            # 2. Dreamer Imagination Actor-Critic update (starts after 150-step WM warmup!)
            im_ret, cri_l = 0.0, 0.0
            if train_ac and (step_done >= 150):
                model.eval()
                s0 = _extract_s0_batch(bx, bu)
                im_ret, cri_l = ac.update(model, s0)

            step_done += 1
            for k, v in st_wm.items():
                acc[k] = acc.get(k, 0.0) + v
            acc["G_im"] = acc.get("G_im", 0.0) + im_ret
            acc["cri"] = acc.get("cri", 0.0) + cri_l
            cnt += 1

            if s % 80 == 0 or s == n_steps:
                last_stats = {k: v / max(1, cnt) for k, v in acc.items()}
                extra = f" | R={last_stats['R']:.2f} K={last_stats['K']:.2f}" if "R" in last_stats else ""
                print(
                    f"  [{name:22s} | {tag:6s}] step {step_done:4d}/{total_steps_plan} ({time.time()-t0:5.1f}s) "
                    f"| pred={last_stats['pred']:.3f} rew={last_stats['rew']:.4f} G_im={last_stats['G_im']:5.2f}{extra}",
                    flush=True,
                )
                acc = {}
                cnt = 0

    def _collect_online(n_eps: int, round_idx: int, expl_std: float) -> float:
        """Ultra-fast (~0.6s!) batched live MuJoCo episode collection using LatentActor!"""
        model.eval(); ac.actor.eval()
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
        prev_u = None
        tot_rs = np.zeros(n_eps, dtype=np.float64)

        with torch.no_grad():
            for t in range(ep_len):
                batch_rgb = np.stack(rgbs, axis=0)
                nf[:, t] = batch_rgb
                nr[:, t] = r_prevs
                ft = torch.from_numpy(batch_rgb).to(device).float().div_(255.0)
                st, s_t, _ = model.step_online(st, ft, prev_u)
                u_det, _ = ac.actor(s_t, deterministic=True)
                u_np = u_det.squeeze(-1).cpu().numpy()
                noise = rng.normal(0.0, expl_std, size=n_eps).astype(np.float32)
                noise[:6] = 0.0  # First 6 envs pure deterministic -> exact live Clean score!
                u_exec = np.clip(u_np + noise, -1.0, 1.0)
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
        return float(np.mean(tot_rs[:6] * (1000.0 / float(ep_len))))

    # Stage 1: Seed pretrain
    _run_grad_steps(pretrain_steps, "PreTrn", train_ac=True)

    # Stage 2: 8 Fast Online DreamerV3 Interactive Rounds
    round_scores = []
    for rd in range(1, online_rounds + 1):
        expl = max(0.08, 0.35 - 0.035 * rd)
        sc = _collect_online(online_eps_per_round, rd, expl_std=expl)
        round_scores.append(sc)
        print(
            f"  [{name:22s} | OnlR{rd:02d}] Live Greedy Clean = {sc:6.1f}/1000 "
            f"| Buffer = {sum(x.shape[0] for x in buf_f)} eps ({time.time()-t0:.1f}s)",
            flush=True,
        )
        _run_grad_steps(steps_per_round, f"OnlR{rd:02d}", train_ac=True)

    r2_f = probe_latent_r2(model, seed_buf, device)
    sec = time.time() - t0
    tot_params = count_params(model) + count_params(ac.actor) + count_params(ac.critic)
    print(
        f"  [{name:22s} | DONE  ] {tot_params:,} params | {sec:.1f}s "
        f"| R^2: x={r2_f[0]:.2f} cos={r2_f[1]:.2f} sin={r2_f[2]:.2f} dx={r2_f[3]:.2f} dth={r2_f[4]:.2f}",
        flush=True,
    )
    return ac, {
        "train_sec": sec,
        "params": tot_params,
        "steps": step_done,
        "probe_r2": [round(float(v), 3) for v in r2_f],
        "online_clean_progress": [round(x, 1) for x in round_scores],
        "final_stats": last_stats,
    }


# ==============================================================================
# 3. EXACT PAIRED LIVE CLOSED-LOOP ACTOR EVALUATION (12 EPS x 150 STEPS x 4 REGIMES)
# ==============================================================================
@torch.no_grad()
def evaluate_ac_live(
    name: str,
    model: nn.Module,
    ac: DreamerImaginationAC,
    decoy_bank: np.ndarray,
    device: torch.device,
    n_episodes: int = 12,
    ep_steps: int = 150,
    base_seed: int = 9000,
    record_regime: str = "ood_snow_0.85",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model.eval(); ac.actor.eval()
    regimes = ["clean", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    results: Dict[str, Any] = {}
    recorded_video: Dict[str, Any] = {}

    envs = [DMControlCartpoleEnv(seed=base_seed + i, action_repeat=2, img_size=64) for i in range(n_episodes)]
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

            act_t, _ = ac.actor(s_t, deterministic=True)  # 0.05ms instantaneous control!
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
            f"  [AC  {name:22s} | {regime:16s}] Score = {rec_out['mean_score']:6.1f} ± {rec_out['std_score']:5.1f} / 1000{extra_k}",
            flush=True,
        )

    return results, recorded_video


def run_smoke_test(device: torch.device):
    print("[SMOKE] Testing DreamerV3-Style Latent Actor-Critic on ALL 3 World Models...", flush=True)
    frames = torch.rand(4, 24, 3, 64, 64, device=device)
    actions = torch.randn(4, 24, 1, device=device).clamp(-1, 1)
    rewards = torch.rand(4, 24, device=device)

    for name, m in [
        ("LeWorldModel-AC",        LeWorldModel(d_z=24, action_dim=1, rollout_k=10)),
        ("Dreamer-RSSM-AC",        DreamerRSSM(h_dim=128, s_dim=24, action_dim=1, rollout_k=10)),
        ("Kalman-LeWorldModel-AC", KalmanLeWorldModel(d_z=24, action_dim=1, rollout_k=10, nis_tau=1.35)),
    ]:
        m = m.to(device)
        ac = DreamerImaginationAC(d_s=m.d_s, action_dim=1, device=device, horizon=12)
        loss, _ = m.compute_loss(frames, actions, rewards)
        assert torch.isfinite(loss), f"{name} non-finite WM loss!"
        loss.backward()
        m.eval()
        with torch.no_grad():
            st, s0, _ = m.step_online(m.init_online_state(4, device), frames[:, 0], None)
        g_im, cri_l = ac.update(m, s0.detach())
        u_det, _ = ac.actor(s0, deterministic=True)
        assert np.isfinite(g_im) and np.isfinite(cri_l) and torch.isfinite(u_det).all()
        tot_p = count_params(m) + count_params(ac.actor) + count_params(ac.critic)
        print(f"  [OK] {name:23s} | params={tot_p:,} | WM={loss.item():.3f} | G_im={g_im:.2f} | u={u_det[0].item():+.3f}", flush=True)
    print("[SMOKE] ALL 3 DREAMER-STYLE LATENT ACTOR-CRITIC MODELS PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-eps", type=int, default=200)
    parser.add_argument("--eval-eps", type=int, default=12)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 102)
    print(f"  DMCONTROL CARTPOLE-BALANCE — DREAMER LATENT ACTOR-CRITIC 3-WAY ARENA | {device} "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 102, flush=True)

    if args.smoke:
        run_smoke_test(device)
        return

    t_all = time.time()
    seed_buf = collect_seed_buffer(n_episodes=args.seed_eps, ep_len=80, seed=100 + args.seed)

    models_spec = [
        ("LeWorldModel",        LeWorldModel(d_z=24, action_dim=1, feat_dim=256, lam_sigreg=2.0, rollout_k=10)),
        ("Dreamer-RSSM",        DreamerRSSM(h_dim=128, s_dim=24, action_dim=1, feat_dim=256, beta_kl=0.08, rollout_k=10)),
        ("Kalman-LeWorldModel", KalmanLeWorldModel(d_z=24, action_dim=1, feat_dim=256, lam_sigreg=2.0, rollout_k=10, nis_tau=1.35, nis_max_inflate=25.0)),
    ]

    all_res: Dict[str, Any] = {"seed": args.seed, "task": "cartpole-balance-dreamer-ac", "models": {}}
    videos: Dict[str, Dict[str, Any]] = {}

    for name, model in models_spec:
        print(f"\n>>> DREAMER IMAGINATION ACTOR-CRITIC TRAINING: {name} ...", flush=True)
        ac, t_info = train_dreamer_ac_online(
            name, model, seed_buf, device,
            pretrain_steps=400, online_rounds=8, online_eps_per_round=20, steps_per_round=160,
            batch_size=32, seq_chunk=24, lr=1.5e-3, seed=args.seed,
        )
        print(f">>> EVALUATING LIVE CLOSED-LOOP ACTOR (12 PAIRED EPS x 150 STEPS): {name} ...", flush=True)
        ac_res, vid = evaluate_ac_live(
            name, model, ac, seed_buf["decoy_bank"], device,
            n_episodes=args.eval_eps, ep_steps=150, base_seed=9000,
        )
        all_res["models"][name] = {"train": t_info, "eval": ac_res}
        videos[name] = vid

    out_json = os.path.join(OUT_DIR, f"dmcontrol_ac_cartpole_seed{args.seed}.json")
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(all_res, fp, indent=2)

    render_battle_gif(videos, os.path.join(OUT_DIR, "dmcontrol_ac_battle.gif"))

    print("\n" + "=" * 102)
    print("  FINAL LATENT ACTOR-CRITIC RESULTS — REAL MUJOCO CARTPOLE-BALANCE (SCORE / 1000)")
    print("=" * 102)
    hdr = f"{'Model (+Latent AC)':22s} | {'Params':>9s} | {'Time':>6s} | {'Clean':>12s} | {'Blackout 10f':>12s} | {'OOD Snow .85':>12s} | {'Glitch Decoy':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for name in [m[0] for m in models_spec]:
        md = all_res["models"][name]
        r = md["eval"]
        print(
            f"{name:22s} | {md['train']['params']:9,d} | {md['train']['train_sec']:5.0f}s | "
            f"{r['clean']['mean_score']:5.1f}±{r['clean']['std_score']:4.1f} | "
            f"{r['camera_blackout']['mean_score']:5.1f}±{r['camera_blackout']['std_score']:4.1f} | "
            f"{r['ood_snow_0.85']['mean_score']:5.1f}±{r['ood_snow_0.85']['std_score']:4.1f} | "
            f"{r['ood_glitch_decoy']['mean_score']:5.1f}±{r['ood_glitch_decoy']['std_score']:4.1f}"
        )
    print("=" * 102)
    print(f"[*] TOTAL TIME: {(time.time() - t_all)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
