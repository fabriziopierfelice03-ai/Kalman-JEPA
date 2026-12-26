"""
run_stress_test_2.py — Stress Test 2: Genuinely Nonlinear 2-Ball Elastic Collision World!
  - 2-Channel (Red Ball 1, Blue Ball 2) 32x32 pixel sequences with EXACT 2D elastic
    ball-ball collisions + wall bounces (8D coupled nonlinear physical state!).
  - 3 Independent Random Seeds (42, 123, 777) -> Mean +/- Std.
  - 5 Parameter-Matched Models (d_z=12, d_s=24, in_channels=2, k=8 SmoothL1 + SIGReg):
      1. LeJEPA (k=8)
      2. GRU-LeJEPA (k=8)
      3. Var-JEPA (k=8)
      4. Robust Kalman-LeJEPA  (Linear/Koopman latent transition + Joseph + NIS)
      5. Robust EKF-LeJEPA     (Nonlinear EKF analytical Jacobian + Joseph + NIS)
  - 5 Evaluation Regimes:
      clean, wall_occlusion, blackout_10, snow_0.85, salt_pepper
    PLUS dedicated post-collision error slice (frames within 4 steps after a real ball-ball bounce!).
"""

import concurrent.futures
import json
import os
import time
from typing import Dict, Any, List
import numpy as np
import torch

from stress_envs import generate_2ball_collision_dataset
from models import (
    LeJEPAHuber,
    GRULeJEPAHuber,
    VarJEPA,
    RobustKalmanLeJEPA,
    RobustEKFLeJEPA,
)
from train_benchmark import (
    train_model,
    extract_filtered_states,
    fit_ridge_probe,
    fit_mlp_probe,
    OUT_DIR,
)
from run_stress_test_1 import compute_auroc


def compute_2ball_errors(y_pred_norm: np.ndarray, y_true_norm: np.ndarray) -> Dict[str, np.ndarray]:
    dx1 = (y_pred_norm[..., 0] - y_true_norm[..., 0]) * 12.0
    dy1 = (y_pred_norm[..., 1] - y_true_norm[..., 1]) * 12.0
    dvx1 = (y_pred_norm[..., 2] - y_true_norm[..., 2]) * 2.0
    dvy1 = (y_pred_norm[..., 3] - y_true_norm[..., 3]) * 2.0

    dx2 = (y_pred_norm[..., 4] - y_true_norm[..., 4]) * 12.0
    dy2 = (y_pred_norm[..., 5] - y_true_norm[..., 5]) * 12.0
    dvx2 = (y_pred_norm[..., 6] - y_true_norm[..., 6]) * 2.0
    dvy2 = (y_pred_norm[..., 7] - y_true_norm[..., 7]) * 2.0

    pos_err = 0.5 * (np.sqrt(dx1 * dx1 + dy1 * dy1) + np.sqrt(dx2 * dx2 + dy2 * dy2))
    vel_err = 0.5 * (np.sqrt(dvx1 * dvx1 + dvy1 * dvy1) + np.sqrt(dvx2 * dvx2 + dvy2 * dvy2))
    return {"pos_err": pos_err, "vel_err": vel_err}


def build_stress2_models() -> List[tuple]:
    return [
        ("LeJEPA (k=8)",         LeJEPAHuber(d_z=12, d_s=12, lam_sigreg=2.5, rollout_k=8, in_channels=2)),
        ("GRU-LeJEPA (k=8)",     GRULeJEPAHuber(d_z=12, d_s=24, lam_sigreg=2.5, rollout_k=8, in_channels=2)),
        ("Var-JEPA (k=8)",       VarJEPA(d_z=12, d_s=24, lam_sigreg=2.5, rollout_k=8, beta_kl=0.04, in_channels=2)),
        ("Robust Kalman-LeJEPA", RobustKalmanLeJEPA(d_z=12, d_s=24, lam_sigreg=2.5, rollout_k=8, in_channels=2)),
        ("Robust EKF-LeJEPA",    RobustEKFLeJEPA(d_z=12, d_s=24, hidden_dim=64, lam_sigreg=2.5, rollout_k=8, in_channels=2)),
    ]


def evaluate_model_2ball(
    model: torch.nn.Module,
    probe_data: Dict[str, torch.Tensor],
    test_sets: Dict[str, Dict[str, torch.Tensor]],
    seed: int,
) -> Dict[str, Any]:
    p_out = extract_filtered_states(model, probe_data["frames"])
    X_fit = p_out["s_filt"][:, 4:].reshape(-1, p_out["s_filt"].shape[-1]).numpy()
    Y_fit = probe_data["states"][:, 4:].reshape(-1, 8).numpy()

    W_lin, b_lin = fit_ridge_probe(X_fit, Y_fit, alpha=1e-1)
    mlp_probe = fit_mlp_probe(X_fit, Y_fit, epochs=120, seed=seed)

    regimes_out: Dict[str, Any] = {}
    for rname, ds in test_sets.items():
        out = extract_filtered_states(model, ds["frames"])
        S_lat = out["s_filt"].numpy()
        Y_true = ds["states"].numpy()
        occ = ds["is_occluded"].numpy()
        coll = ds["collided"].numpy()
        N, T, D = S_lat.shape

        Y_lin = (S_lat.reshape(-1, D) @ W_lin + b_lin).reshape(N, T, 8)
        err_lin = compute_2ball_errors(Y_lin, Y_true)

        with torch.no_grad():
            Y_mlp = mlp_probe(torch.from_numpy(S_lat.reshape(-1, D).astype(np.float32))).numpy().reshape(N, T, 8)
        err_mlp = compute_2ball_errors(Y_mlp, Y_true)

        warm = np.zeros((N, T), dtype=bool)
        warm[:, 5:] = True
        occ_mask = warm & (occ > 0.5)
        vis_mask = warm & (occ <= 0.5)

        # Post-collision mask: 1..4 frames right after a true elastic ball-ball impact
        post_coll = np.zeros((N, T), dtype=bool)
        for dt in range(1, 5):
            post_coll[:, dt:] |= (coll[:, :-dt] > 0.5)
        post_coll &= warm

        rec: Dict[str, Any] = {
            "all_pos_px_lin": float(err_lin["pos_err"][warm].mean()),
            "all_pos_px_mlp": float(err_mlp["pos_err"][warm].mean()),
            "all_vel_mlp": float(err_mlp["vel_err"][warm].mean()),
            "occ_pos_px_mlp": float(err_mlp["pos_err"][occ_mask].mean()) if occ_mask.any() else None,
            "occ_vel_mlp": float(err_mlp["vel_err"][occ_mask].mean()) if occ_mask.any() else None,
            "post_coll_pos_px_mlp": float(err_mlp["pos_err"][post_coll].mean()) if post_coll.any() else None,
            "post_coll_vel_mlp": float(err_mlp["vel_err"][post_coll].mean()) if post_coll.any() else None,
        }

        if "r_diag" in out and "P_filt" in out and "K_gain" in out:
            r_mean = out["r_diag"].mean(dim=-1).numpy()
            P_tr = torch.diagonal(out["P_filt"], dim1=-2, dim2=-1).sum(dim=-1).numpy()
            w_tr = np.sqrt(np.clip(P_tr[warm], 1e-8, None))
            w_err = err_mlp["pos_err"][warm]
            corr = float(np.corrcoef(w_tr, w_err)[0, 1]) if np.std(w_tr) > 1e-7 else 0.0
            unc = {
                "corr_sqrtTrP_posErr": corr,
                "R_vis": float(r_mean[vis_mask].mean()) if vis_mask.any() else None,
                "R_occ": float(r_mean[occ_mask].mean()) if occ_mask.any() else None,
                "TrP_vis": float(P_tr[vis_mask].mean()) if vis_mask.any() else None,
                "TrP_occ": float(P_tr[occ_mask].mean()) if occ_mask.any() else None,
            }
            if occ_mask.any() and vis_mask.any():
                unc["auroc_R"] = compute_auroc(r_mean[warm], occ[warm])
                unc["auroc_TrP"] = compute_auroc(P_tr[warm], occ[warm])
            rec["uncertainty"] = unc

        regimes_out[rname] = rec
    return {"regimes": regimes_out}


def run_single_seed_2ball(seed: int) -> Dict[str, Any]:
    torch.set_num_threads(4)
    t_seed = time.time()
    print(f"[2-Ball Seed {seed}] Starting Stress Test 2 (5 models x 5 regimes, 4 CPU threads)...", flush=True)

    train_ds = generate_2ball_collision_dataset(n_seq=1024, seq_len=32, regime="train", seed=2000 + seed)
    probe_ds = generate_2ball_collision_dataset(n_seq=320, seq_len=32, regime="clean", seed=2202)
    test_sets = {
        r: generate_2ball_collision_dataset(n_seq=240, seq_len=36, regime=r, seed=2500 + i * 19)
        for i, r in enumerate(["clean", "wall_occlusion", "blackout_10", "snow_0.85", "salt_pepper"])
    }
    coll_rate = float((test_sets["clean"]["collided"].sum(dim=1) > 0).float().mean().item())
    print(f"[2-Ball Seed {seed}] Test collision rate: {coll_rate*100:.1f}% of trajectories collide!", flush=True)

    seed_res: Dict[str, Any] = {}
    for name, model in build_stress2_models():
        t_info = train_model(
            f"2B-s{seed}|{name[:9]}", model, train_ds["frames"],
            epochs=24, batch_size=64, lr=2.5e-3, seed=seed,
        )
        ev = evaluate_model_2ball(model, probe_ds, test_sets, seed=seed)
        ev["train"] = {
            "train_sec": t_info["train_sec"],
            "params": t_info["params"],
            "final_stats": t_info["history"][-1],
        }
        seed_res[name] = ev

    out_path = os.path.join(OUT_DIR, f"stress2_2ball_seed_{seed}.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(seed_res, fp, indent=2)
    print(f"[2-Ball Seed {seed}] DONE in {(time.time() - t_seed)/60.0:.1f} min -> {out_path}", flush=True)
    return seed_res


def aggregate_2ball(per_seed: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    seeds = sorted(per_seed.keys())
    model_names = list(per_seed[seeds[0]].keys())
    regime_names = list(per_seed[seeds[0]][model_names[0]]["regimes"].keys())

    summary: Dict[str, Any] = {"seeds": seeds, "models": {}}
    for m in model_names:
        m_agg: Dict[str, Any] = {
            "params": per_seed[seeds[0]][m]["train"]["params"],
            "mean_train_sec": float(np.mean([per_seed[s][m]["train"]["train_sec"] for s in seeds])),
            "regimes": {},
        }
        for r in regime_names:
            r_agg: Dict[str, Any] = {}
            for key in ("all_pos_px_mlp", "all_pos_px_lin", "occ_pos_px_mlp", "occ_vel_mlp", "post_coll_pos_px_mlp", "post_coll_vel_mlp"):
                vals = [per_seed[s][m]["regimes"][r].get(key) for s in seeds]
                vals = [v for v in vals if v is not None and not np.isnan(v)]
                if vals:
                    r_agg[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "values": vals}
            if "uncertainty" in per_seed[seeds[0]][m]["regimes"][r]:
                u_agg: Dict[str, Any] = {}
                for uk in ("corr_sqrtTrP_posErr", "auroc_R", "auroc_TrP", "R_vis", "R_occ", "TrP_vis", "TrP_occ"):
                    vals = [per_seed[s][m]["regimes"][r]["uncertainty"].get(uk) for s in seeds]
                    vals = [v for v in vals if v is not None and not np.isnan(v)]
                    if vals:
                        u_agg[uk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
                r_agg["uncertainty"] = u_agg
            m_agg["regimes"][r] = r_agg
        summary["models"][m] = m_agg
    return summary


def main():
    t0 = time.time()
    seeds = [42, 123, 777]
    print("=" * 98)
    print("  STRESS TEST 2: GENUINELY NONLINEAR 2-BALL ELASTIC COLLISIONS (3 SEEDS x 5 MODELS)")
    print("=" * 98)

    per_seed: Dict[int, Dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        fut_to_seed = {ex.submit(run_single_seed_2ball, s): s for s in seeds}
        for fut in concurrent.futures.as_completed(fut_to_seed):
            s = fut_to_seed[fut]
            per_seed[s] = fut.result()

    summary = aggregate_2ball(per_seed)
    out_path = os.path.join(OUT_DIR, "stress_test_2_2ball_results.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    print(f"\n[*] STRESS TEST 2 FINISHED in {(time.time() - t0)/60.0:.1f} min -> {out_path}\n")
    cols = [
        ("clean", "all_pos_px_mlp", "Clean"),
        ("clean", "post_coll_pos_px_mlp", "Post-Coll"),
        ("wall_occlusion", "occ_pos_px_mlp", "Wall Occ"),
        ("blackout_10", "occ_pos_px_mlp", "BO-10f"),
        ("snow_0.85", "occ_pos_px_mlp", "Snow .85"),
        ("salt_pepper", "occ_pos_px_mlp", "SaltPep"),
    ]
    header = f"{'Model (2-Ball)':22s} | " + " | ".join(f"{lbl:>12s}" for _, _, lbl in cols)
    print(header)
    print("-" * len(header))
    for m, mdata in summary["models"].items():
        cells = []
        for r, k, _ in cols:
            d = mdata["regimes"][r][k]
            cells.append(f"{d['mean']:5.2f}±{d['std']:4.2f}")
        print(f"{m:22s} | " + " | ".join(f"{c:>12s}" for c in cells))
    print("-" * len(header))


if __name__ == "__main__":
    main()
