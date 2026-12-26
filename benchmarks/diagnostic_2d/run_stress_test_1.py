"""
run_stress_test_1.py — Publication-Grade Stress Test 1 (1-Ball 32x32 Physics):
  - 3 Independent Random Seeds (42, 123, 777) -> Mean +/- Std across every regime!
  - 7 Strictly Parameter-Matched Models (~59k-68k params, SAME CNN + SIGReg + k=8 SmoothL1):
      1. LeJEPA (k=8)                 : Deterministic Markovian LeJEPA
      2. GRU-LeJEPA (k=8)             : Deterministic Recurrent GRU-LeJEPA
      3. Var-JEPA (k=8)               : Probabilistic Variational Recurrent JEPA (ELBO + KL)
      4. Kalman (Stationary)          : 2x2 Ablation (Fixed R=0.25, No NIS Gate)
      5. Kalman (Learned R, No NIS)   : 2x2 Ablation (Learned R_enc, No NIS Gate)
      6. Kalman (Fixed R + NIS)       : 2x2 Ablation (Fixed R=0.25, Mahalanobis NIS Gate)
      7. Robust Kalman-LeJEPA (Full)  : 2x2 Ablation (Learned R_enc + Mahalanobis NIS Gate)
  - 14 Held-Out Evaluation Regimes:
      clean, wall_occlusion, blackout_{5,10,15},
      snow_{0.20, 0.40, 0.60, 0.85, 1.10, 1.40},
      salt_pepper (OOD), contrast_drop (OOD), distractor_flash (adversarial OOD!)
  - Exact Zero-Label Uncertainty Calibration:
      Pearson r(sqrt(Tr P), pixel_err) + Exact AUROC of corruption detection (R_eff & Tr P)
      for BOTH Var-JEPA and all Kalman models!

Runs 3 seeds in parallel via ProcessPoolExecutor (4 PyTorch threads per worker on 12-core CPU).
"""

import concurrent.futures
import json
import os
import time
from typing import Dict, Any, List
import numpy as np
import torch

from env import generate_physics_dataset
from stress_envs import generate_1ball_ood_stress_suite
from models import (
    LeJEPAHuber,
    GRULeJEPAHuber,
    VarJEPA,
    RobustKalmanLeJEPA,
)
from train_benchmark import (
    train_model,
    extract_filtered_states,
    fit_ridge_probe,
    fit_mlp_probe,
    compute_pos_vel_errors,
    OUT_DIR,
)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-aware rank-based AUROC (pure NumPy)."""
    pos = labels > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def build_stress1_models() -> List[tuple]:
    return [
        ("LeJEPA (k=8)",              LeJEPAHuber(d_z=8, d_s=8, lam_sigreg=2.5, rollout_k=8)),
        ("GRU-LeJEPA (k=8)",          GRULeJEPAHuber(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=8)),
        ("Var-JEPA (k=8)",            VarJEPA(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=8, beta_kl=0.04)),
        ("Kalman (Stationary)",       RobustKalmanLeJEPA(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=8, enable_nis_gate=False, learn_r_enc=False)),
        ("Kalman (Learned R, No NIS)",RobustKalmanLeJEPA(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=8, enable_nis_gate=False, learn_r_enc=True)),
        ("Kalman (Fixed R + NIS)",    RobustKalmanLeJEPA(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=8, enable_nis_gate=True,  learn_r_enc=False)),
        ("Robust Kalman-LeJEPA",      RobustKalmanLeJEPA(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=8, enable_nis_gate=True,  learn_r_enc=True)),
    ]


def evaluate_model_stress1(
    model: torch.nn.Module,
    probe_data: Dict[str, torch.Tensor],
    test_sets: Dict[str, Dict[str, torch.Tensor]],
    seed: int,
) -> Dict[str, Any]:
    p_out = extract_filtered_states(model, probe_data["frames"])
    X_fit = p_out["s_filt"][:, 4:].reshape(-1, p_out["s_filt"].shape[-1]).numpy()
    Y_fit = probe_data["states"][:, 4:].reshape(-1, 4).numpy()

    W_lin, b_lin = fit_ridge_probe(X_fit, Y_fit, alpha=1e-1)
    mlp_probe = fit_mlp_probe(X_fit, Y_fit, epochs=100, seed=seed)

    regimes_out: Dict[str, Any] = {}
    for rname, ds in test_sets.items():
        out = extract_filtered_states(model, ds["frames"])
        S_lat = out["s_filt"].numpy()
        Y_true = ds["states"].numpy()
        occ = ds["is_occluded"].numpy()
        N, T, D = S_lat.shape

        Y_lin = (S_lat.reshape(-1, D) @ W_lin + b_lin).reshape(N, T, 4)
        err_lin = compute_pos_vel_errors(Y_lin, Y_true)

        with torch.no_grad():
            Y_mlp = mlp_probe(torch.from_numpy(S_lat.reshape(-1, D).astype(np.float32))).numpy().reshape(N, T, 4)
        err_mlp = compute_pos_vel_errors(Y_mlp, Y_true)

        warm = np.zeros((N, T), dtype=bool)
        warm[:, 5:] = True
        occ_mask = warm & (occ > 0.5)
        vis_mask = warm & (occ <= 0.5)

        rec: Dict[str, Any] = {
            "all_pos_px_lin": float(err_lin["pos_err"][warm].mean()),
            "all_pos_px_mlp": float(err_mlp["pos_err"][warm].mean()),
            "all_vel_mlp": float(err_mlp["vel_err"][warm].mean()),
            "vis_pos_px_mlp": float(err_mlp["pos_err"][vis_mask].mean()) if vis_mask.any() else None,
            "occ_pos_px_lin": float(err_lin["pos_err"][occ_mask].mean()) if occ_mask.any() else None,
            "occ_pos_px_mlp": float(err_mlp["pos_err"][occ_mask].mean()) if occ_mask.any() else None,
            "occ_vel_mlp": float(err_mlp["vel_err"][occ_mask].mean()) if occ_mask.any() else None,
        }

        if "r_diag" in out and "P_filt" in out and "K_gain" in out:
            r_mean = out["r_diag"].mean(dim=-1).numpy()
            P_tr = torch.diagonal(out["P_filt"], dim1=-2, dim2=-1).sum(dim=-1).numpy()
            K_g = out["K_gain"].numpy()

            w_tr = np.sqrt(np.clip(P_tr[warm], 1e-8, None))
            w_err = err_mlp["pos_err"][warm]
            corr = float(np.corrcoef(w_tr, w_err)[0, 1]) if np.std(w_tr) > 1e-7 else 0.0

            unc = {
                "R_vis": float(r_mean[vis_mask].mean()) if vis_mask.any() else None,
                "R_occ": float(r_mean[occ_mask].mean()) if occ_mask.any() else None,
                "K_vis": float(K_g[vis_mask].mean()) if vis_mask.any() else None,
                "K_occ": float(K_g[occ_mask].mean()) if occ_mask.any() else None,
                "TrP_vis": float(P_tr[vis_mask].mean()) if vis_mask.any() else None,
                "TrP_occ": float(P_tr[occ_mask].mean()) if occ_mask.any() else None,
                "corr_sqrtTrP_posErr": corr,
            }
            if occ_mask.any() and vis_mask.any():
                w_labels = occ[warm]
                unc["auroc_R"] = compute_auroc(r_mean[warm], w_labels)
                unc["auroc_TrP"] = compute_auroc(P_tr[warm], w_labels)
            rec["uncertainty"] = unc

        regimes_out[rname] = rec
    return {"regimes": regimes_out}


def run_single_seed(seed: int) -> Dict[str, Any]:
    torch.set_num_threads(4)
    t_seed = time.time()
    print(f"[Seed {seed}] Starting Stress Test 1 (7 models x 14 regimes, 4 CPU threads)...", flush=True)

    # Seed-specific training draw + fixed held-out probe & 14-regime test suite for exact paired comparison
    train_ds = generate_physics_dataset(n_seq=1024, seq_len=32, regime="train", seed=1000 + seed)
    probe_ds = generate_physics_dataset(n_seq=320, seq_len=32, regime="clean", seed=202)
    test_sets = generate_1ball_ood_stress_suite(n_seq=240, seq_len=36, base_seed=500)

    seed_results: Dict[str, Any] = {}
    for name, model in build_stress1_models():
        t_info = train_model(
            f"s{seed}|{name[:11]}", model, train_ds["frames"],
            epochs=24, batch_size=64, lr=2.5e-3, seed=seed,
        )
        ev = evaluate_model_stress1(model, probe_ds, test_sets, seed=seed)
        ev["train"] = {
            "train_sec": t_info["train_sec"],
            "params": t_info["params"],
            "final_stats": t_info["history"][-1],
        }
        seed_results[name] = ev

    out_path = os.path.join(OUT_DIR, f"stress1_seed_{seed}.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(seed_results, fp, indent=2)
    print(f"[Seed {seed}] DONE in {(time.time() - t_seed)/60.0:.1f} min -> {out_path}", flush=True)
    return seed_results


def aggregate_seeds(per_seed: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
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
            for key in ("all_pos_px_mlp", "all_pos_px_lin", "occ_pos_px_mlp", "occ_pos_px_lin", "occ_vel_mlp", "all_vel_mlp"):
                vals = [per_seed[s][m]["regimes"][r].get(key) for s in seeds]
                vals = [v for v in vals if v is not None and not np.isnan(v)]
                if vals:
                    r_agg[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "values": vals}
            if "uncertainty" in per_seed[seeds[0]][m]["regimes"][r]:
                u_agg: Dict[str, Any] = {}
                for uk in ("R_vis", "R_occ", "K_vis", "K_occ", "TrP_vis", "TrP_occ", "corr_sqrtTrP_posErr", "auroc_R", "auroc_TrP"):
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
    print("=" * 100)
    print("  STRESS TEST 1: 3-SEED STATISTICAL BENCHMARK + VAR-JEPA + 2x2 KALMAN ABLATION + 14 OOD REGIMES")
    print("=" * 100)

    per_seed: Dict[int, Dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        fut_to_seed = {ex.submit(run_single_seed, s): s for s in seeds}
        for fut in concurrent.futures.as_completed(fut_to_seed):
            s = fut_to_seed[fut]
            per_seed[s] = fut.result()

    summary = aggregate_seeds(per_seed)
    out_path = os.path.join(OUT_DIR, "stress_test_1_results.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    print(f"\n[*] ALL 3 SEEDS FINISHED in {(time.time() - t0)/60.0:.1f} min -> {out_path}\n")
    cols = [
        ("clean", "all_pos_px_mlp", "Clean"),
        ("wall_occlusion", "occ_pos_px_mlp", "Wall Occ"),
        ("blackout_10", "occ_pos_px_mlp", "BO-10f"),
        ("blackout_15", "occ_pos_px_mlp", "BO-15f"),
        ("snow_0.85", "occ_pos_px_mlp", "Snow .85"),
        ("snow_1.40", "occ_pos_px_mlp", "Snow 1.4"),
        ("salt_pepper", "occ_pos_px_mlp", "SaltPep"),
        ("contrast_drop", "occ_pos_px_mlp", "DimFog"),
        ("distractor_flash", "occ_pos_px_mlp", "Decoy"),
    ]
    header = f"{'Model':27s} | " + " | ".join(f"{lbl:>12s}" for _, _, lbl in cols)
    print(header)
    print("-" * len(header))
    for m, mdata in summary["models"].items():
        cells = []
        for r, k, _ in cols:
            d = mdata["regimes"][r][k]
            cells.append(f"{d['mean']:5.2f}±{d['std']:4.2f}")
        print(f"{m:27s} | " + " | ".join(f"{c:>12s}" for c in cells))
    print("-" * len(header))

    print("\nZERO-LABEL ANOMALY DETECTION AUROC (Tr(P) / R_eff) & CALIBRATION r (Mean over 3 seeds):")
    for m in ("Var-JEPA (k=8)", "Kalman (Learned R, No NIS)", "Kalman (Fixed R + NIS)", "Robust Kalman-LeJEPA"):
        print(f"  >>> {m}:")
        for r in ("wall_occlusion", "blackout_10", "snow_0.85", "salt_pepper", "distractor_flash"):
            u = summary["models"][m]["regimes"][r].get("uncertainty", {})
            ar = u.get("auroc_R", {}).get("mean", float("nan"))
            ap = u.get("auroc_TrP", {}).get("mean", float("nan"))
            cr = u.get("corr_sqrtTrP_posErr", {}).get("mean", float("nan"))
            print(f"      {r:17s} | AUROC(R)={ar:.3f} | AUROC(TrP)={ap:.3f} | r(sqrt(TrP), err)={cr:+.3f}")


if __name__ == "__main__":
    main()
