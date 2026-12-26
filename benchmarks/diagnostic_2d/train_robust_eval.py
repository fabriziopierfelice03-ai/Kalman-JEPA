"""
train_robust_eval.py — Run 2: Evaluates Robust Adaptive Kalman-LeJEPA & Robust EKF-LeJEPA
(solving the Occlusion Fixed-Point Trap discovered in Run 1) alongside a strictly matched
GRU-LeJEPA (k=8, Huber) baseline on the EXACT same datasets & seeds as Run 1,
merging all results into results/benchmark_results.json.
"""

import json
import os
import torch
import torch.nn.functional as F

from env import generate_physics_dataset
from models import GRULeJEPA, RobustKalmanLeJEPA, RobustEKFLeJEPA
from train_benchmark import train_model, evaluate_model_all_regimes, OUT_DIR


class GRULeJEPAHuber(GRULeJEPA):
    """Strictly matched GRU-LeJEPA control with identical rollout_k=8 & SmoothL1 loss."""

    def compute_loss(self, frames: torch.Tensor):
        out = self.forward_filter(frames)
        z = out["z"]
        s_filt = out["s_filt"]
        B, T, _ = z.shape

        loss_1step = F.smooth_l1_loss(out["z_pred"][:, 1:], z[:, 1:], beta=1.0)
        roll_losses = []
        for t0 in range(4, T - self.rollout_k, 3):
            s_seq = self.rollout(s_filt[:, t0], self.rollout_k)
            z_hat = s_seq[..., : self.d_z]
            target = z[:, t0 + 1 : t0 + 1 + self.rollout_k]
            roll_losses.append(F.smooth_l1_loss(z_hat, target, beta=1.0))
        loss_roll = torch.stack(roll_losses).mean() if roll_losses else loss_1step.new_tensor(0.0)
        loss_sig = self.sigreg(z)
        total = loss_1step + 1.0 * loss_roll + self.lam_sigreg * loss_sig
        return total, {
            "total": float(total.item()),
            "pred": float(loss_1step.item()),
            "roll": float(loss_roll.item()),
            "sigreg": float(loss_sig.item()),
        }


def main():
    torch.set_num_threads(min(12, os.cpu_count() or 4))
    res_path = os.path.join(OUT_DIR, "benchmark_results.json")
    with open(res_path, "r", encoding="utf-8") as fp:
        all_results = json.load(fp)

    print("=" * 90)
    print("  RUN 2: ROBUST ADAPTIVE KALMAN-LeJEPA & EKF-LeJEPA (SOLVING OCCLUSION FIXED-POINT TRAP)")
    print("=" * 90)

    train_ds = generate_physics_dataset(n_seq=1024, seq_len=32, regime="train", seed=101)
    probe_ds = generate_physics_dataset(n_seq=320, seq_len=32, regime="clean", seed=202)
    test_sets = {
        "clean":            generate_physics_dataset(n_seq=240, seq_len=36, regime="clean", seed=301),
        "wall_occlusion":   generate_physics_dataset(n_seq=240, seq_len=36, regime="wall_occlusion", seed=302),
        "random_blackout":  generate_physics_dataset(n_seq=240, seq_len=36, regime="random_blackout", seed=303),
        "ood_sensor_noise": generate_physics_dataset(n_seq=240, seq_len=36, regime="ood_sensor_noise", seed=304),
    }

    new_models = [
        ("GRU-LeJEPA (k=8)",        GRULeJEPAHuber(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=8)),
        ("Robust Kalman-LeJEPA",    RobustKalmanLeJEPA(d_z=8, d_s=16, lam_sigreg=2.5, rollout_k=8)),
        ("Robust EKF-LeJEPA",       RobustEKFLeJEPA(d_z=8, d_s=16, hidden_dim=48, lam_sigreg=2.5, rollout_k=8)),
    ]

    for name, model in new_models:
        t_info = train_model(name, model, train_ds["frames"], epochs=24, batch_size=64, lr=2.5e-3, seed=42)
        eval_res = evaluate_model_all_regimes(name, model, probe_ds, test_sets)
        eval_res["train"] = t_info
        all_results[name] = eval_res

    with open(res_path, "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2)

    order = [
        "LeJEPA",
        "GRU-LeJEPA",
        "GRU-LeJEPA (k=8)",
        "Kalman-LeJEPA",
        "EKF-LeJEPA",
        "Robust Kalman-LeJEPA",
        "Robust EKF-LeJEPA",
    ]
    print("\n" + "=" * 98)
    print(f"{'Model':22s} | {'Clean':>8s} | {'Wall Occ':>9s} | {'10f Blackout':>12s} | {'OOD Snow 0.85':>13s} | {'Vel (Occ)':>9s}")
    print("-" * 98)
    for name in order:
        if name not in all_results:
            continue
        r = all_results[name]["regimes"]
        print(
            f"{name:22s} | "
            f"{r['clean']['all_pos_px_mlp']:7.2f}px | "
            f"{r['wall_occlusion']['occ_pos_px_mlp']:8.2f}px | "
            f"{r['random_blackout']['occ_pos_px_mlp']:11.2f}px | "
            f"{r['ood_sensor_noise']['occ_pos_px_mlp']:12.2f}px | "
            f"{r['wall_occlusion']['occ_vel_mlp']:8.3f}"
        )
    print("=" * 98)

    print("\nEMERGENT UNCERTAINTY DIAGNOSTICS (Robust Adaptive Models — Zero Occlusion Labels!):")
    for name in ("Robust Kalman-LeJEPA", "Robust EKF-LeJEPA"):
        print(f"  >>> {name}:")
        for rname in ("wall_occlusion", "random_blackout", "ood_sensor_noise"):
            u = all_results[name]["regimes"][rname]["uncertainty"]
            print(
                f"      {rname:17s} | R: vis={u['R_vis']:.3f} -> occ={u['R_occ']:.2f} "
                f"| K: vis={u['K_vis']:.3f} -> occ={u['K_occ']:.3f} "
                f"| Tr(P): vis={u['TrP_vis']:.2f} -> occ={u['TrP_occ']:.2f} "
                f"| corr(sqrt(TrP), err)={u['corr_sqrtTrP_posErr']:+.3f}"
            )


if __name__ == "__main__":
    main()
