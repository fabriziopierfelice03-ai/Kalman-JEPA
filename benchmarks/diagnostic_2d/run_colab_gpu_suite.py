"""
run_colab_gpu_suite.py — Master CUDA GPU Suite for Kalman-LeJEPA on Colab PRO (L4 / A100):

  EXP 1 — 2-Ball Elastic Collisions (32x32, 2-ch, SpatialCNN, 3 seeds):
          Tests Dual-Adaptive Q/R Kalman-LeJEPA & EKF-LeJEPA (zero-lag collision fix!)
          vs LeJEPA, GRU-LeJEPA, Var-JEPA, and R-only Robust Kalman across
          Clean, Post-Collision, Wall, 10f Blackout, OOD Snow 0.85, Salt&Pepper, & Adversarial Decoy!

  EXP 2 — Real Occluded & OOD Moving MNIST (64x64, 2-ch, STRICT train/test MNIST digits, 3 seeds):
          Tests whether Kalman-LeJEPA scales cleanly to real handwritten digit video (64x64)
          with zero digit leakage, zero pixel decoder, zero occlusion labels!

  EXP 3 — Action-Conditioned Continuous Control World Model (64x64, 1-ch, u_t in [-1,1]^2, 3 seeds):
          Tests Action-Kalman-LeJEPA (s_{t+1}^- = F s_t + G u_t) on:
          Clean tracking, 12-frame Blind Action Dead-Reckoning, OOD Snow 0.85, Salt&Pepper,
          AND pure 12-Step Open-Loop Action Planning (MPC rollout error)!
"""

import argparse
import json
import os
import time
from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_gpu import (
    SpatialLeJEPA,
    SpatialGRULeJEPA,
    SpatialVarJEPA,
    SpatialKalmanLeJEPA,
    SpatialEKFLeJEPA,
)
from gpu_envs import (
    generate_2ball_with_decoy,
    generate_moving_mnist_64,
    generate_action_control_64,
)
from run_stress_test_1 import compute_auroc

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


def train_gpu_model(
    name: str,
    model: nn.Module,
    frames: torch.Tensor,
    actions: Optional[torch.Tensor],
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 2.0e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n_seq = frames.shape[0]
    t0 = time.time()
    model.train()
    last_stats = {}

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_seq)
        ep_s: Dict[str, float] = {}
        nb = 0
        for i in range(0, n_seq, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 8:
                continue
            bx = frames[idx].to(device, non_blocking=True)
            if bx.dtype == torch.uint8:
                bx = bx.float().div_(255.0)
            bu = actions[idx].to(device, non_blocking=True) if actions is not None else None
            opt.zero_grad(set_to_none=True)
            loss, stats = model.compute_loss(bx, bu)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            for k, v in stats.items():
                ep_s[k] = ep_s.get(k, 0.0) + v
            nb += 1
        sched.step()
        last_stats = {k: v / max(1, nb) for k, v in ep_s.items()}
        if ep in (1, epochs // 2, epochs):
            extra = ""
            if "mean_R" in last_stats:
                extra += f" | R={last_stats['mean_R']:.2f} K={last_stats['mean_K']:.2f}"
            if "q_burst_rate" in last_stats:
                extra += f" Qburst={last_stats['q_burst_rate']*100:.1f}%"
            print(
                f"  [{name:22s}] Ep {ep:02d}/{epochs} | tot={last_stats['total']:.4f} "
                f"pred={last_stats['pred']:.4f} roll={last_stats['roll']:.4f} sig={last_stats['sigreg']:.4f}{extra}",
                flush=True,
            )

    sec = time.time() - t0
    print(f"  [{name:22s}] Done ({count_params(model):,} params) in {sec:.1f}s", flush=True)
    return {"train_sec": sec, "params": count_params(model), "final_stats": last_stats}


@torch.no_grad()
def extract_states_gpu(
    model: nn.Module, frames: torch.Tensor, actions: Optional[torch.Tensor], device: torch.device, batch_size: int = 64
) -> Dict[str, torch.Tensor]:
    model.eval()
    chunks: Dict[str, List[torch.Tensor]] = {}
    for i in range(0, frames.shape[0], batch_size):
        bx = frames[i : i + batch_size].to(device)
        if bx.dtype == torch.uint8:
            bx = bx.float().div_(255.0)
        bu = actions[i : i + batch_size].to(device) if actions is not None else None
        out = model.forward_filter(bx, bu)
        for k, v in out.items():
            chunks.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(vs, dim=0) for k, vs in chunks.items()}


def fit_mlp_probe_gpu(
    X: np.ndarray, Y: np.ndarray, device: torch.device, epochs: int = 120, seed: int = 0
) -> nn.Module:
    set_seed(seed)
    D, Out = X.shape[1], Y.shape[1]
    probe = nn.Sequential(
        nn.Linear(D, 128), nn.GELU(),
        nn.Linear(128, 128), nn.GELU(),
        nn.Linear(128, Out),
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)).to(device)
    Yt = torch.from_numpy(Y.astype(np.float32)).to(device)
    N = Xt.shape[0]
    bs = 1024
    probe.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(probe(Xt[idx]), Yt[idx])
            loss.backward()
            opt.step()
    probe.eval()
    return probe.cpu()


def compute_errors_generic(y_pred: np.ndarray, y_true: np.ndarray, pos_scale: float, vel_scale: float, n_obj: int):
    if n_obj == 1:
        dx = (y_pred[..., 0] - y_true[..., 0]) * pos_scale
        dy = (y_pred[..., 1] - y_true[..., 1]) * pos_scale
        dvx = (y_pred[..., 2] - y_true[..., 2]) * vel_scale
        dvy = (y_pred[..., 3] - y_true[..., 3]) * vel_scale
        return np.sqrt(dx * dx + dy * dy), np.sqrt(dvx * dvx + dvy * dvy)
    else:
        dx1 = (y_pred[..., 0] - y_true[..., 0]) * pos_scale
        dy1 = (y_pred[..., 1] - y_true[..., 1]) * pos_scale
        dvx1 = (y_pred[..., 2] - y_true[..., 2]) * vel_scale
        dvy1 = (y_pred[..., 3] - y_true[..., 3]) * vel_scale
        dx2 = (y_pred[..., 4] - y_true[..., 4]) * pos_scale
        dy2 = (y_pred[..., 5] - y_true[..., 5]) * pos_scale
        dvx2 = (y_pred[..., 6] - y_true[..., 6]) * vel_scale
        dvy2 = (y_pred[..., 7] - y_true[..., 7]) * vel_scale
        pos = 0.5 * (np.sqrt(dx1 * dx1 + dy1 * dy1) + np.sqrt(dx2 * dx2 + dy2 * dy2))
        vel = 0.5 * (np.sqrt(dvx1 * dvx1 + dvy1 * dvy1) + np.sqrt(dvx2 * dvx2 + dvy2 * dvy2))
        return pos, vel


def eval_benchmark(
    model: nn.Module,
    probe_ds: Dict[str, torch.Tensor],
    test_sets: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
    pos_scale: float,
    vel_scale: float,
    n_obj: int,
    seed: int,
    eval_open_loop_planning: bool = False,
) -> Dict[str, Any]:
    p_out = extract_states_gpu(model, probe_ds["frames"], probe_ds.get("actions"), device)
    X_fit = p_out["s_filt"][:, 4:].reshape(-1, p_out["s_filt"].shape[-1]).numpy()
    Y_fit = probe_ds["states"][:, 4:].reshape(-1, probe_ds["states"].shape[-1]).numpy()
    probe = fit_mlp_probe_gpu(X_fit, Y_fit, device=device, epochs=120, seed=seed)

    regimes_out: Dict[str, Any] = {}
    for rname, ds in test_sets.items():
        out = extract_states_gpu(model, ds["frames"], ds.get("actions"), device)
        S_lat = out["s_filt"].numpy()
        Y_true = ds["states"].numpy()
        occ = ds["is_occluded"].numpy()
        N, T, D = S_lat.shape

        with torch.no_grad():
            Y_mlp = probe(torch.from_numpy(S_lat.reshape(-1, D).astype(np.float32))).numpy().reshape(N, T, -1)
        pos_err, vel_err = compute_errors_generic(Y_mlp, Y_true, pos_scale, vel_scale, n_obj)

        warm = np.zeros((N, T), dtype=bool)
        warm[:, 5:] = True
        occ_mask = warm & (occ > 0.5)
        vis_mask = warm & (occ <= 0.5)

        rec: Dict[str, Any] = {
            "all_pos_px": float(pos_err[warm].mean()),
            "all_vel": float(vel_err[warm].mean()),
            "occ_pos_px": float(pos_err[occ_mask].mean()) if occ_mask.any() else None,
            "occ_vel": float(vel_err[occ_mask].mean()) if occ_mask.any() else None,
        }

        if "collided" in ds:
            coll = ds["collided"].numpy()
            post_coll = np.zeros((N, T), dtype=bool)
            for dt in range(1, 5):
                post_coll[:, dt:] |= (coll[:, :-dt] > 0.5)
            post_coll &= warm
            if post_coll.any():
                rec["post_coll_pos_px"] = float(pos_err[post_coll].mean())
                rec["post_coll_vel"] = float(vel_err[post_coll].mean())

        if "r_diag" in out and "P_filt" in out:
            r_mean = out["r_diag"].mean(dim=-1).numpy()
            P_tr = torch.diagonal(out["P_filt"], dim1=-2, dim2=-1).sum(dim=-1).numpy()
            w_tr = np.sqrt(np.clip(P_tr[warm], 1e-8, None))
            corr = float(np.corrcoef(w_tr, pos_err[warm])[0, 1]) if np.std(w_tr) > 1e-7 else 0.0
            unc = {"corr_sqrtTrP_posErr": corr}
            if occ_mask.any() and vis_mask.any():
                unc["auroc_R"] = compute_auroc(r_mean[warm], occ[warm])
                unc["auroc_TrP"] = compute_auroc(P_tr[warm], occ[warm])
            if "q_burst" in out:
                unc["q_burst_vis"] = float(out["q_burst"].numpy()[vis_mask].mean()) if vis_mask.any() else 0.0
                unc["q_burst_occ"] = float(out["q_burst"].numpy()[occ_mask].mean()) if occ_mask.any() else 0.0
            rec["uncertainty"] = unc

        regimes_out[rname] = rec

    # Pure 12-Step Open-Loop Action Planning Rollout (starting from filtered state at t0=10!)
    if eval_open_loop_planning and "clean" in test_sets:
        ds = test_sets["clean"]
        t0, H = 10, 12
        out = extract_states_gpu(model, ds["frames"], ds["actions"], device)
        s0 = out["s_filt"][:, t0].to(device)
        u_plan = ds["actions"][:, t0 : t0 + H].to(device)
        model.eval()
        with torch.no_grad():
            s_plan = model.rollout(s0, H, u_plan).cpu().numpy()  # (N, H, D)
            Y_plan = probe(torch.from_numpy(s_plan.reshape(-1, s_plan.shape[-1]).astype(np.float32))).numpy().reshape(s_plan.shape[0], H, -1)
        Y_tgt = ds["states"][:, t0 + 1 : t0 + 1 + H].numpy()
        p_err, v_err = compute_errors_generic(Y_plan, Y_tgt, pos_scale, vel_scale, n_obj)
        regimes_out["open_loop_plan_12"] = {
            "all_pos_px": float(p_err.mean()),
            "step6_pos_px": float(p_err[:, 5].mean()),
            "step12_pos_px": float(p_err[:, 11].mean()),
            "all_vel": float(v_err.mean()),
        }

    return {"regimes": regimes_out}


def aggregate_multi_seed(per_seed: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    seeds = sorted(per_seed.keys())
    models = list(per_seed[seeds[0]].keys())
    regimes = list(per_seed[seeds[0]][models[0]]["regimes"].keys())
    out: Dict[str, Any] = {"seeds": seeds, "models": {}}
    for m in models:
        m_d: Dict[str, Any] = {
            "params": per_seed[seeds[0]][m]["train"]["params"],
            "mean_train_sec": float(np.mean([per_seed[s][m]["train"]["train_sec"] for s in seeds])),
            "regimes": {},
        }
        for r in regimes:
            r_d: Dict[str, Any] = {}
            sample_r = per_seed[seeds[0]][m]["regimes"][r]
            for k, v in sample_r.items():
                if k == "uncertainty":
                    u_d = {}
                    for uk in v.keys():
                        vals = [per_seed[s][m]["regimes"][r]["uncertainty"].get(uk) for s in seeds]
                        vals = [x for x in vals if x is not None and not np.isnan(x)]
                        if vals:
                            u_d[uk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
                    r_d["uncertainty"] = u_d
                elif v is not None:
                    vals = [per_seed[s][m]["regimes"][r].get(k) for s in seeds]
                    vals = [x for x in vals if x is not None and not np.isnan(x)]
                    if vals:
                        r_d[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "values": vals}
            m_d["regimes"][r] = r_d
        out["models"][m] = m_d
    return out


def print_summary_table(title: str, summary: Dict[str, Any], cols: List[tuple]):
    print("\n" + "=" * 108)
    print(f"  {title}")
    print("=" * 108)
    hdr = f"{'Model':27s} | " + " | ".join(f"{lbl:>12s}" for _, _, lbl in cols)
    print(hdr)
    print("-" * len(hdr))
    for m, md in summary["models"].items():
        cells = []
        for r, k, _ in cols:
            if r in md["regimes"] and k in md["regimes"][r]:
                d = md["regimes"][r][k]
                cells.append(f"{d['mean']:5.2f}±{d['std']:4.2f}")
            else:
                cells.append(f"{'—':>12s}")
        print(f"{m:27s} | " + " | ".join(f"{c:>12s}" for c in cells))
    print("-" * len(hdr), flush=True)


# ==============================================================================
# EXP 1: 2-BALL COLLISIONS WITH SPATIAL CNN & DUAL-ADAPTIVE Q/R KALMAN
# ==============================================================================
def run_exp1_2ball(device: torch.device, seeds: List[int], smoke: bool = False):
    print("\n" + "#" * 96)
    print("  GPU EXP 1: 2-BALL NONLINEAR COLLISIONS — DUAL-ADAPTIVE Q/R KALMAN FIX (SPATIAL CNN)")
    print("#" * 96, flush=True)
    n_tr = 64 if smoke else 2048
    n_pr = 32 if smoke else 400
    n_te = 32 if smoke else 256
    ep = 2 if smoke else 32

    probe_ds = generate_2ball_with_decoy(n_seq=n_pr, seq_len=32, regime="clean", seed=3202)
    test_sets = {
        r: generate_2ball_with_decoy(n_seq=n_te, seq_len=36, regime=r, seed=3500 + i * 19)
        for i, r in enumerate(["clean", "wall_occlusion", "blackout_10", "snow_0.85", "salt_pepper", "distractor_flash"])
    }

    per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        print(f"\n--- EXP 1 | Seed {seed} ---", flush=True)
        train_ds = generate_2ball_with_decoy(n_seq=n_tr, seq_len=32, regime="train", seed=3000 + seed)
        models = [
            ("LeJEPA (k=8)",              SpatialLeJEPA(d_z=12, d_s=12, feat_dim=128, in_channels=2, img_size=32)),
            ("GRU-LeJEPA (k=8)",          SpatialGRULeJEPA(d_z=12, d_s=24, feat_dim=128, in_channels=2, img_size=32)),
            ("Var-JEPA (k=8)",            SpatialVarJEPA(d_z=12, d_s=24, feat_dim=128, in_channels=2, img_size=32)),
            ("Robust Kalman (R-only)",    SpatialKalmanLeJEPA(d_z=12, d_s=24, feat_dim=128, in_channels=2, img_size=32, dual_qr_mode=False)),
            ("Dual-QR Kalman-LeJEPA",     SpatialKalmanLeJEPA(d_z=12, d_s=24, feat_dim=128, in_channels=2, img_size=32, dual_qr_mode=True)),
            ("Dual-QR EKF-LeJEPA",        SpatialEKFLeJEPA(d_z=12, d_s=24, hidden_dim=64, feat_dim=128, in_channels=2, img_size=32, dual_qr_mode=True)),
        ]
        s_res = {}
        for name, model in models:
            t_info = train_gpu_model(f"E1s{seed}|{name[:14]}", model, train_ds["frames"], None, device, epochs=ep, batch_size=64, lr=1.2e-3, seed=seed)
            ev = eval_benchmark(model, probe_ds, test_sets, device, pos_scale=12.0, vel_scale=2.0, n_obj=2, seed=seed)
            ev["train"] = t_info
            s_res[name] = ev
        per_seed[seed] = s_res

    summary = aggregate_multi_seed(per_seed)
    out_p = os.path.join(OUT_DIR, "gpu_exp1_2ball.json")
    with open(out_p, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print_summary_table("GPU EXP 1 RESULTS: 2-BALL ELASTIC COLLISIONS (Mean +/- Std px)", summary, [
        ("clean", "all_pos_px", "Clean"),
        ("clean", "post_coll_pos_px", "Post-Coll"),
        ("wall_occlusion", "occ_pos_px", "Wall Occ"),
        ("blackout_10", "occ_pos_px", "BO-10f"),
        ("snow_0.85", "occ_pos_px", "Snow .85"),
        ("salt_pepper", "occ_pos_px", "SaltPep"),
        ("distractor_flash", "occ_pos_px", "Decoy"),
    ])
    return summary


# ==============================================================================
# EXP 2: REAL OCCLUDED & OOD MOVING MNIST (64x64, STRICT TEST DIGIT SPLIT!)
# ==============================================================================
def run_exp2_mnist64(device: torch.device, seeds: List[int], smoke: bool = False):
    import gc
    print("\n" + "#" * 96)
    print("  GPU EXP 2 (v3): REAL MOVING MNIST 64x64 — Anti-Static-Shortcut (TemporalVar) + Contractive F")
    print("#" * 96, flush=True)
    n_tr = 64 if smoke else 2048
    n_pr = 32 if smoke else 400
    n_te = 32 if smoke else 240
    ep = 2 if smoke else 32
    req_real = (not smoke)

    probe_ds = generate_moving_mnist_64(n_seq=n_pr, seq_len=32, regime="clean", seed=4202, require_real_mnist=req_real)
    test_sets = {
        r: generate_moving_mnist_64(n_seq=n_te, seq_len=36, regime=r, seed=4500 + i * 23, require_real_mnist=req_real)
        for i, r in enumerate(["clean", "wall_occlusion", "blackout_10", "snow_0.85", "salt_pepper", "distractor_flash"])
    }

    per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        print(f"\n--- EXP 2 (Moving MNIST 64x64 v3) | Seed {seed} ---", flush=True)
        train_ds = generate_moving_mnist_64(n_seq=n_tr, seq_len=32, regime="train", seed=4000 + seed, require_real_mnist=req_real)
        # IDENTICAL Temporal-Variance Anti-Shortcut (lam_temp_var=1.5) & 8x8 SpatialCNN across ALL 4 models!
        models = [
            ("LeJEPA (k=8)",            SpatialLeJEPA(d_z=12, d_s=12, feat_dim=192, in_channels=2, img_size=64, lam_temp_var=1.5)),
            ("GRU-LeJEPA (k=8)",        SpatialGRULeJEPA(d_z=12, d_s=24, feat_dim=192, in_channels=2, img_size=64, lam_temp_var=1.5)),
            ("Var-JEPA (k=8)",          SpatialVarJEPA(d_z=12, d_s=24, feat_dim=192, in_channels=2, img_size=64, lam_temp_var=1.5)),
            ("Robust Kalman-LeJEPA",    SpatialKalmanLeJEPA(d_z=12, d_s=24, feat_dim=192, in_channels=2, img_size=64, dual_qr_mode=False, lam_temp_var=1.5)),
        ]
        s_res = {}
        for name, model in models:
            t_info = train_gpu_model(f"E2s{seed}|{name[:14]}", model, train_ds["frames"], None, device, epochs=ep, batch_size=64, lr=1.2e-3, seed=seed)
            ev = eval_benchmark(model, probe_ds, test_sets, device, pos_scale=24.0, vel_scale=4.0, n_obj=2, seed=seed)
            ev["train"] = t_info
            s_res[name] = ev
        per_seed[seed] = s_res
        del train_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = aggregate_multi_seed(per_seed)
    out_p = os.path.join(OUT_DIR, "gpu_exp2_mnist64.json")
    with open(out_p, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print_summary_table("GPU EXP 2 RESULTS: REAL MOVING MNIST 64x64 (Mean +/- Std px on 64x64)", summary, [
        ("clean", "all_pos_px", "Clean"),
        ("wall_occlusion", "occ_pos_px", "Wall 20px"),
        ("blackout_10", "occ_pos_px", "BO-10f"),
        ("snow_0.85", "occ_pos_px", "Snow .85"),
        ("salt_pepper", "occ_pos_px", "SaltPep"),
        ("distractor_flash", "occ_pos_px", "Decoy"),
    ])
    return summary


# ==============================================================================
# EXP 3: ACTION-CONDITIONED CONTINUOUS CONTROL WORLD MODEL (64x64, F s + G u)
# ==============================================================================
def run_exp3_action64(device: torch.device, seeds: List[int], smoke: bool = False):
    import gc
    print("\n" + "#" * 96)
    print("  GPU EXP 3: ACTION-CONDITIONED CONTROL WORLD MODEL (64x64, s_{t+1} = F s_t + G u_t)")
    print("#" * 96, flush=True)
    n_tr = 64 if smoke else 1600
    n_pr = 32 if smoke else 360
    n_te = 32 if smoke else 240
    ep = 2 if smoke else 26

    probe_ds = generate_action_control_64(n_seq=n_pr, seq_len=36, regime="clean", seed=5202)
    test_sets = {
        r: generate_action_control_64(n_seq=n_te, seq_len=36, regime=r, seed=5500 + i * 29)
        for i, r in enumerate(["clean", "blackout_12", "snow_0.85", "salt_pepper"])
    }

    per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        print(f"\n--- EXP 3 (Action Control 64x64) | Seed {seed} ---", flush=True)
        train_ds = generate_action_control_64(n_seq=n_tr, seq_len=36, regime="train", seed=5000 + seed)
        models = [
            ("Action-LeJEPA (k=8)",         SpatialLeJEPA(d_z=8, d_s=8, feat_dim=128, in_channels=1, img_size=64, action_dim=2)),
            ("Action-GRU-LeJEPA (k=8)",     SpatialGRULeJEPA(d_z=8, d_s=16, feat_dim=128, in_channels=1, img_size=64, action_dim=2)),
            ("Action-Var-JEPA (k=8)",       SpatialVarJEPA(d_z=8, d_s=16, feat_dim=128, in_channels=1, img_size=64, action_dim=2)),
            ("Action-Kalman-LeJEPA",        SpatialKalmanLeJEPA(d_z=8, d_s=16, feat_dim=128, in_channels=1, img_size=64, action_dim=2, dual_qr_mode=False)),
        ]
        s_res = {}
        for name, model in models:
            t_info = train_gpu_model(f"E3s{seed}|{name[:14]}", model, train_ds["frames"], train_ds["actions"], device, epochs=ep, batch_size=64, lr=1.2e-3, seed=seed)
            ev = eval_benchmark(
                model, probe_ds, test_sets, device, pos_scale=24.0, vel_scale=4.0, n_obj=1, seed=seed,
                eval_open_loop_planning=True,
            )
            ev["train"] = t_info
            s_res[name] = ev
        per_seed[seed] = s_res
        del train_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = aggregate_multi_seed(per_seed)
    out_p = os.path.join(OUT_DIR, "gpu_exp3_action64.json")
    with open(out_p, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print_summary_table("GPU EXP 3 RESULTS: ACTION-CONDITIONED CONTROL 64x64 (Mean +/- Std px)", summary, [
        ("clean", "all_pos_px", "Clean"),
        ("blackout_12", "occ_pos_px", "12f Blind u"),
        ("snow_0.85", "occ_pos_px", "Snow .85"),
        ("salt_pepper", "occ_pos_px", "SaltPep"),
        ("open_loop_plan_12", "all_pos_px", "12f PlanAvg"),
        ("open_loop_plan_12", "step12_pos_px", "Plan@t+12"),
    ])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["all", "exp1", "exp2", "exp3"], default="all")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-seed 2-epoch CPU sanity check")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 96)
    print(f"  KALMAN-LeJEPA GPU BENCHMARK SUITE | Device: {device} "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 96, flush=True)

    seeds = [42] if args.smoke else [42, 123, 777]
    t0 = time.time()

    if args.suite in ("all", "exp1"):
        run_exp1_2ball(device, seeds, smoke=args.smoke)
    if args.suite in ("all", "exp2"):
        run_exp2_mnist64(device, seeds, smoke=args.smoke)
    if args.suite in ("all", "exp3"):
        run_exp3_action64(device, seeds, smoke=args.smoke)

    print(f"\n[*] FULL GPU SUITE FINISHED in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
