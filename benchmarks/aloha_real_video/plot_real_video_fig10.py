"""
plot_real_video_fig10.py — Generates Publication-Grade Figure 10:
  Real-World Physical Robot RGB Camera Validation (`lerobot/aloha_static_cups_open` + Meta DINOv2 ViT-S/14)
  3 Seeds (42, 123, 777): Drop-In Native 384D Kalman-DINO-WM vs DINO-WM (K=1) vs EMA-Smooth (K=0.5).
"""

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES_DIR = os.path.join(ROOT_DIR, "results")
PAPER_FIG_DIR = os.path.join(ROOT_DIR, "paper", "figures")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)


def main():
    with open(os.path.join(RES_DIR, "real_video_aloha_3seed.json"), "r", encoding="utf-8") as fp:
        data = json.load(fp)
    S = data["summary"]

    regimes = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    reg_labels = ["Clean\nReal Cam", "Partial Occ.\n(39% Box)", "Blackout\n(16f / 1.0s)", "OOD Snow\n(0.85, 0-Shot)", "Glitch Decoy\n(12f Real)"]
    models = ["DINO-WM (K=1)", "EMA-Smooth (K=0.5)", "Kalman-DINO-WM"]
    colors = ["#e05252", "#e09f3e", "#2da44e"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Real-World Physical Robot Video Validation (Stanford ALOHA 14-DoF + Frozen Meta DINOv2 ViT-S/14, 3 Seeds)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )

    x = np.arange(len(regimes))
    w = 0.26

    # Panel A: Frozen Visual 14-DoF Real Robot Joint-State Probe R^2 (Higher = Better)
    ax = axes[0, 0]
    for i, (m, col) in enumerate(zip(models, colors)):
        means = [S[m]["regimes"][r]["probe_r2_mean"] for r in regimes]
        stds = [S[m]["regimes"][r]["probe_r2_std"] for r in regimes]
        bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3, label=m, color=col, edgecolor="#222", linewidth=0.6)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1a6f33")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=8.8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Visual 14-DoF Joint-State Probe R²  (↑)")
    ax.set_title("(A) Real 14-DoF Robot Joint Tracking from DINOv2 Tokens")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.8, loc="lower left")

    # Panel B: Frozen Visual Action-Chunk BC Policy MSE (Lower = Better)
    ax = axes[0, 1]
    for i, (m, col) in enumerate(zip(models, colors)):
        means = [S[m]["regimes"][r]["bc_action_mse_mean"] for r in regimes]
        stds = [S[m]["regimes"][r]["bc_action_mse_std"] for r in regimes]
        bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3, label=m, color=col, edgecolor="#222", linewidth=0.6)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1a6f33")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=8.8)
    ax.set_ylim(0.0, 0.80)
    ax.set_ylabel("Frozen Visual BC Action-Chunk MSE  (↓)")
    ax.set_title("(B) Zero-Retraining Drop-In Impact on Frozen Real-Robot Policy")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Native 384D Clean-Latent DINOv2 MSE (Lower = Better)
    ax = axes[1, 0]
    for i, (m, col) in enumerate(zip(models, colors)):
        means = [S[m]["regimes"][r]["clean_latent_mse_mean"] for r in regimes]
        stds = [S[m]["regimes"][r]["clean_latent_mse_std"] for r in regimes]
        bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3, label=m, color=col, edgecolor="#222", linewidth=0.6)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1a6f33")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=8.8)
    ax.set_ylim(0.0, 3.05)
    ax.set_ylabel("Standardized 384D DINOv2 Latent MSE  (↓)")
    ax.set_title("(C) Native 384D DINOv2 Latent Fidelity vs True Real Camera")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel D: Zero-Label Spatial Patch-AUROC, Frame-AUROC & Gate Dynamics (Kalman-DINO-WM)
    ax = axes[1, 1]
    cor_regs = ["partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    cor_lbls = ["Partial Occ.\n(39% Box)", "Blackout\n(16f / 1.0s)", "OOD Snow\n(0.85, 0-Shot)", "Glitch Decoy\n(12f Real)"]
    xc = np.arange(len(cor_regs))
    w4 = 0.19
    f_auroc = [S["Kalman-DINO-WM"]["regimes"][r]["frame_auroc_r_mean"] for r in cor_regs]
    p_auroc = [S["Kalman-DINO-WM"]["regimes"][r]["patch_auroc_rsens_mean"] for r in cor_regs]
    k_occ = [S["Kalman-DINO-WM"]["regimes"][r]["K_occ_mean"] for r in cor_regs]
    k_rec = [S["Kalman-DINO-WM"]["regimes"][r]["K_recovery_mean"] for r in cor_regs]

    b1 = ax.bar(xc - 1.5 * w4, f_auroc, w4, label="Frame-AUROC (Zero-Label)", color="#1f6feb", edgecolor="#222", linewidth=0.6)
    b2 = ax.bar(xc - 0.5 * w4, p_auroc, w4, label="Local 8×8 Patch-AUROC", color="#8957e5", edgecolor="#222", linewidth=0.6)
    b3 = ax.bar(xc + 0.5 * w4, k_occ, w4, label="Gain K (Corrupted)", color="#cf222e", edgecolor="#222", linewidth=0.6)
    b4 = ax.bar(xc + 1.5 * w4, k_rec, w4, label="Gain K (Post-Recovery)", color="#2da44e", edgecolor="#222", linewidth=0.6)
    for bars in (b1, b2, b3, b4):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cor_lbls, fontsize=8.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("AUROC / Kalman Gain K")
    ax.set_title("(D) Zero-Label Anomaly Detection & Zero-Lockout Recovery")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_res = os.path.join(RES_DIR, "fig10_real_robot_video_dinov2.png")
    fig.savefig(out_res, dpi=300)
    plt.close(fig)

    shutil.copy2(out_res, os.path.join(PAPER_FIG_DIR, "fig10_real_robot_video_dinov2.png"))
    print(f"[*] Saved fig10 -> {out_res} + paper/figures!", flush=True)


if __name__ == "__main__":
    main()
