"""
train_benchmark.py — Strictly Fair Zero-Leakage Benchmark:
  LeJEPA  vs  GRU-LeJEPA  vs  Kalman-LeJEPA  vs  EKF-LeJEPA

Protocol:
  1. Train all 4 models 100% self-supervised on identical 32x32 pixel sequences
     (zero ground-truth coordinates, zero occlusion masks, zero pixel decoders!).
  2. Freeze each model and fit Ridge Linear + 2-layer MLP probes strictly on
     a disjoint CLEAN validation set mapping s_filt -> (x, y, vx, vy).
  3. Evaluate frozen models + frozen probes across 4 disjoint held-out test regimes:
       - clean
       - wall_occlusion (wide 12px central wall, 7-12 frames hidden)
       - random_blackout (10 consecutive pitch-black frames)
       - ood_sensor_noise (zero-shot heavy Gaussian snow sigma=0.85)
  4. Audit emergent uncertainty calibration (R_t, K_t, Tr(P_t) vs true occlusions & errors).
"""

import json
import os
import time
from typing import Dict, Any, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import generate_physics_dataset
from models import LeJEPA, GRULeJEPA, KalmanLeJEPA, EKFLeJEPA

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(
    name: str,
    model: nn.Module,
    train_frames: torch.Tensor,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n_seq = train_frames.shape[0]
    t0 = time.time()
    history = []

    model.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_seq)
        ep_stats = {}
        n_batches = 0
        for i in range(0, n_seq, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 8:
                continue
            batch = train_frames[idx]
            opt.zero_grad(set_to_none=True)
            loss, stats = model.compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            for k, v in stats.items():
                ep_stats[k] = ep_stats.get(k, 0.0) + v
            n_batches += 1
        sched.step()
        avg = {k: v / max(1, n_batches) for k, v in ep_stats.items()}
        history.append(avg)
        if ep in (1, epochs // 2, epochs):
            extra = f" | R={avg['mean_R']:.2f} K={avg['mean_K']:.2f}" if "mean_R" in avg else ""
            print(
                f"  [{name:13s}] Ep {ep:02d}/{epochs} | total={avg['total']:.4f} "
                f"| pred={avg['pred']:.4f} | roll={avg['roll']:.4f} | sigreg={avg['sigreg']:.4f}{extra}"
            )

    elapsed = time.time() - t0
    print(f"  [{name:13s}] Trained ({count_params(model):,} params) in {elapsed:.1f}s")
    return {"history": history, "train_sec": elapsed, "params": count_params(model)}


@torch.no_grad()
def extract_filtered_states(model: nn.Module, frames: torch.Tensor, batch_size: int = 64) -> Dict[str, torch.Tensor]:
    model.eval()
    chunks = {}
    for i in range(0, frames.shape[0], batch_size):
        out = model.forward_filter(frames[i : i + batch_size])
        for k, v in out.items():
            chunks.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(vs, dim=0) for k, vs in chunks.items()}


def fit_ridge_probe(X: np.ndarray, Y: np.ndarray, alpha: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form Ridge linear probe mapping latent state X (N, D) -> Y (N, 4)."""
    x_mean = X.mean(axis=0, keepdims=True)
    y_mean = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    D = X.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(D), Xc.T @ Yc)
    b = y_mean - x_mean @ W
    return W, b


def fit_mlp_probe(X: np.ndarray, Y: np.ndarray, epochs: int = 120, seed: int = 0) -> nn.Module:
    """Compact frozen-representation nonlinear readout probe (trained ONLY on clean val frames)."""
    torch.manual_seed(seed)
    D = X.shape[1]
    probe = nn.Sequential(
        nn.Linear(D, 48),
        nn.GELU(),
        nn.Linear(48, 48),
        nn.GELU(),
        nn.Linear(48, Y.shape[1]),
    )
    opt = torch.optim.AdamW(probe.parameters(), lr=5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32))
    Yt = torch.from_numpy(Y.astype(np.float32))
    N = Xt.shape[0]
    bs = 512
    probe.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(probe(Xt[idx]), Yt[idx])
            loss.backward()
            opt.step()
    probe.eval()
    return probe


def compute_pos_vel_errors(y_pred_norm: np.ndarray, y_true_norm: np.ndarray) -> Dict[str, np.ndarray]:
    """Converts normalized [-1, 1] predictions back into exact physical units (pixels & px/frame)."""
    # x, y were normalized by (pos - 16)/12 -> multiply by 12 for pixels
    # vx, vy were normalized by vel/2 -> multiply by 2 for px/frame
    dx = (y_pred_norm[..., 0] - y_true_norm[..., 0]) * 12.0
    dy = (y_pred_norm[..., 1] - y_true_norm[..., 1]) * 12.0
    dvx = (y_pred_norm[..., 2] - y_true_norm[..., 2]) * 2.0
    dvy = (y_pred_norm[..., 3] - y_true_norm[..., 3]) * 2.0
    pos_err = np.sqrt(dx * dx + dy * dy)
    vel_err = np.sqrt(dvx * dvx + dvy * dvy)
    return {"pos_err": pos_err, "vel_err": vel_err}


def evaluate_model_all_regimes(
    name: str,
    model: nn.Module,
    probe_data: Dict[str, torch.Tensor],
    test_sets: Dict[str, Dict[str, torch.Tensor]],
) -> Dict[str, Any]:
    # Fit frozen probes strictly on CLEAN validation set (t >= 4 so recurrent/Kalman warmed up)
    p_out = extract_filtered_states(model, probe_data["frames"])
    X_fit = p_out["s_filt"][:, 4:].reshape(-1, p_out["s_filt"].shape[-1]).numpy()
    Y_fit = probe_data["states"][:, 4:].reshape(-1, 4).numpy()

    W_lin, b_lin = fit_ridge_probe(X_fit, Y_fit, alpha=1e-1)
    mlp_probe = fit_mlp_probe(X_fit, Y_fit, epochs=100, seed=42)

    results: Dict[str, Any] = {"regimes": {}}

    for rname, ds in test_sets.items():
        out = extract_filtered_states(model, ds["frames"])
        S_lat = out["s_filt"].numpy()        # (N, T, D)
        Y_true = ds["states"].numpy()        # (N, T, 4)
        occ = ds["is_occluded"].numpy()      # (N, T)
        N, T, D = S_lat.shape

        # Linear probe predictions
        Y_lin = (S_lat.reshape(-1, D) @ W_lin + b_lin).reshape(N, T, 4)
        err_lin = compute_pos_vel_errors(Y_lin, Y_true)

        # MLP probe predictions
        with torch.no_grad():
            Y_mlp = mlp_probe(torch.from_numpy(S_lat.reshape(-1, D).astype(np.float32))).numpy().reshape(N, T, 4)
        err_mlp = compute_pos_vel_errors(Y_mlp, Y_true)

        # Evaluate after warmup (t >= 5)
        warm = np.zeros((N, T), dtype=bool)
        warm[:, 5:] = True

        occ_mask = warm & (occ > 0.5)
        vis_mask = warm & (occ <= 0.5)

        rec: Dict[str, Any] = {
            "all_pos_px_lin": float(err_lin["pos_err"][warm].mean()),
            "all_vel_lin": float(err_lin["vel_err"][warm].mean()),
            "all_pos_px_mlp": float(err_mlp["pos_err"][warm].mean()),
            "all_vel_mlp": float(err_mlp["vel_err"][warm].mean()),
            "vis_pos_px_mlp": float(err_mlp["pos_err"][vis_mask].mean()) if vis_mask.any() else None,
            "occ_pos_px_lin": float(err_lin["pos_err"][occ_mask].mean()) if occ_mask.any() else None,
            "occ_pos_px_mlp": float(err_mlp["pos_err"][occ_mask].mean()) if occ_mask.any() else None,
            "occ_vel_mlp": float(err_mlp["vel_err"][occ_mask].mean()) if occ_mask.any() else None,
        }

        # Error vs consecutive occlusion depth k = 1..10
        if occ_mask.any():
            depth_errs = {k: [] for k in range(1, 11)}
            for i in range(N):
                streak = 0
                for t in range(T):
                    if occ[i, t] > 0.5 and t >= 5:
                        streak += 1
                        if streak <= 10:
                            depth_errs[streak].append(float(err_mlp["pos_err"][i, t]))
                    else:
                        streak = 0
            rec["depth_pos_px_mlp"] = {
                str(k): (float(np.mean(v)) if len(v) >= 5 else None)
                for k, v in depth_errs.items()
            }

        # Emergent Uncertainty Diagnostics (Kalman / EKF only!)
        if "r_diag" in out and "P_filt" in out and "K_gain" in out:
            r_mean = out["r_diag"].mean(dim=-1).numpy()                      # (N, T)
            P_tr = torch.diagonal(out["P_filt"], dim1=-2, dim2=-1).sum(dim=-1).numpy()  # (N, T)
            K_g = out["K_gain"].numpy()                                      # (N, T)

            rec["uncertainty"] = {
                "R_vis": float(r_mean[vis_mask].mean()) if vis_mask.any() else None,
                "R_occ": float(r_mean[occ_mask].mean()) if occ_mask.any() else None,
                "K_vis": float(K_g[vis_mask].mean()) if vis_mask.any() else None,
                "K_occ": float(K_g[occ_mask].mean()) if occ_mask.any() else None,
                "TrP_vis": float(P_tr[vis_mask].mean()) if vis_mask.any() else None,
                "TrP_occ": float(P_tr[occ_mask].mean()) if occ_mask.any() else None,
                "corr_sqrtTrP_posErr": float(
                    np.corrcoef(np.sqrt(P_tr[warm]), err_mlp["pos_err"][warm])[0, 1]
                ),
            }

            # Save 1 clean representative trajectory trace for wall_occlusion & random_blackout & ood_sensor_noise
            if rname in ("wall_occlusion", "random_blackout", "ood_sensor_noise"):
                # Pick a trajectory with long occlusion (e.g. >= 8 occluded frames)
                occ_counts = occ[:, 5:].sum(axis=1)
                best_idx = int(np.argmax(occ_counts))
                rec["sample_trace"] = {
                    "idx": best_idx,
                    "is_occluded": occ[best_idx].tolist(),
                    "pos_err_mlp": err_mlp["pos_err"][best_idx].tolist(),
                    "R_mean": r_mean[best_idx].tolist(),
                    "K_gain": K_g[best_idx].tolist(),
                    "TrP": P_tr[best_idx].tolist(),
                    "x_true": (Y_true[best_idx, :, 0] * 12.0 + 16.0).tolist(),
                    "y_true": (Y_true[best_idx, :, 1] * 12.0 + 16.0).tolist(),
                    "x_pred": (Y_mlp[best_idx, :, 0] * 12.0 + 16.0).tolist(),
                    "y_pred": (Y_mlp[best_idx, :, 1] * 12.0 + 16.0).tolist(),
                }
        elif rname in ("wall_occlusion", "random_blackout", "ood_sensor_noise"):
            occ_counts = occ[:, 5:].sum(axis=1)
            best_idx = int(np.argmax(occ_counts))
            rec["sample_trace"] = {
                "idx": best_idx,
                "is_occluded": occ[best_idx].tolist(),
                "pos_err_mlp": err_mlp["pos_err"][best_idx].tolist(),
                "x_true": (Y_true[best_idx, :, 0] * 12.0 + 16.0).tolist(),
                "y_true": (Y_true[best_idx, :, 1] * 12.0 + 16.0).tolist(),
                "x_pred": (Y_mlp[best_idx, :, 0] * 12.0 + 16.0).tolist(),
                "y_pred": (Y_mlp[best_idx, :, 1] * 12.0 + 16.0).tolist(),
            }

        results["regimes"][rname] = rec

    return results


def main():
    torch.set_num_threads(min(12, os.cpu_count() or 4))
    print("=" * 86)
    print("  KALMAN-LeJEPA FIRST BENCHMARK — 100% SELF-SUPERVISED, ZERO PIXEL DECODER")
    print("=" * 86)

    print("[1/4] Generating strictly disjoint train / probe / 4 test physics datasets...")
    train_ds = generate_physics_dataset(n_seq=1024, seq_len=32, regime="train", seed=101)
    probe_ds = generate_physics_dataset(n_seq=320, seq_len=32, regime="clean", seed=202)
    test_sets = {
        "clean":            generate_physics_dataset(n_seq=240, seq_len=36, regime="clean", seed=301),
        "wall_occlusion":   generate_physics_dataset(n_seq=240, seq_len=36, regime="wall_occlusion", seed=302),
        "random_blackout":  generate_physics_dataset(n_seq=240, seq_len=36, regime="random_blackout", seed=303),
        "ood_sensor_noise": generate_physics_dataset(n_seq=240, seq_len=36, regime="ood_sensor_noise", seed=304),
    }

    models_spec = [
        ("LeJEPA",       LeJEPA(d_z=8, d_s=8, lam_sigreg=2.0, rollout_k=4)),
        ("GRU-LeJEPA",   GRULeJEPA(d_z=8, d_s=16, lam_sigreg=2.0, rollout_k=4)),
        ("Kalman-LeJEPA", KalmanLeJEPA(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=4)),
        ("EKF-LeJEPA",   EKFLeJEPA(d_z=8, d_s=16, hidden_dim=48, lam_sigreg=2.5, rollout_k=4)),
    ]

    all_results: Dict[str, Any] = {}
    print("\n[2/4] Training all 4 models on identical pixel sequences (24 epochs)...")
    for name, model in models_spec:
        t_info = train_model(name, model, train_ds["frames"], epochs=24, batch_size=64, lr=2.5e-3, seed=42)
        eval_res = evaluate_model_all_regimes(name, model, probe_ds, test_sets)
        eval_res["train"] = t_info
        all_results[name] = eval_res

    print("\n[3/4] COMPARATIVE BENCHMARK RESULTS (Position RMSE in Pixels — LOWER IS BETTER)")
    print("-" * 92)
    print(f"{'Model':15s} | {'Clean':>8s} | {'Wall Occ':>9s} | {'10f Blackout':>12s} | {'OOD Snow 0.85':>13s} | {'Vel (Occ)':>9s}")
    print("-" * 92)
    for name in [m[0] for m in models_spec]:
        r = all_results[name]["regimes"]
        print(
            f"{name:15s} | "
            f"{r['clean']['all_pos_px_mlp']:7.2f}px | "
            f"{r['wall_occlusion']['occ_pos_px_mlp']:8.2f}px | "
            f"{r['random_blackout']['occ_pos_px_mlp']:11.2f}px | "
            f"{r['ood_sensor_noise']['occ_pos_px_mlp']:12.2f}px | "
            f"{r['wall_occlusion']['occ_vel_mlp']:8.3f}"
        )
    print("-" * 92)

    print("\n[4/4] EMERGENT UNCERTAINTY DIAGNOSTICS (Zero Occlusion Labels Ever Seen!)")
    for name in ("Kalman-LeJEPA", "EKF-LeJEPA"):
        print(f"  >>> {name}:")
        for rname in ("wall_occlusion", "random_blackout", "ood_sensor_noise"):
            u = all_results[name]["regimes"][rname]["uncertainty"]
            print(
                f"      {rname:17s} | R: vis={u['R_vis']:.3f} -> occ={u['R_occ']:.2f} "
                f"| K: vis={u['K_vis']:.3f} -> occ={u['K_occ']:.3f} "
                f"| Tr(P): vis={u['TrP_vis']:.2f} -> occ={u['TrP_occ']:.2f} "
                f"| corr(sqrt(TrP), err)={u['corr_sqrtTrP_posErr']:+.3f}"
            )

    out_path = os.path.join(OUT_DIR, "benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2)
    print(f"\n[*] Saved full benchmark audit -> {out_path}")


if __name__ == "__main__":
    main()
