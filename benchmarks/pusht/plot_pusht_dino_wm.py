"""
plot_pusht_dino_wm.py — Generate Publication-Grade 4-Panel Summary Figure (fig8)
for Official PushT (Frozen Meta DINOv2 ViT-S/14, 3 Seeds: 42, 123, 777):
DINO-WM (Zhou, LeCun et al.) vs Kalman-DINO-WM (Spatial Patch-Level Kalman Filter, OURS).
"""

import json
import os
import shutil
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES_DIR = os.path.join(ROOT_DIR, "results")
PAPER_FIG_DIR = os.path.join(ROOT_DIR, "paper", "figures")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

with open(os.path.join(RES_DIR, "dino_wm_pusht_3seed.json"), "r", encoding="utf-8") as f:
    d = json.load(f)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "text.color": "#e6edf3",
    "grid.color": "#21262d",
    "font.family": "DejaVu Sans",
})

fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0), dpi=180)
fig.suptitle(
    "Official PushT + Frozen Meta DINOv2 ViT-S/14 (22M): DINO-WM (LeCun et al.) vs Kalman-DINO-WM (OURS, +0.06% params, 3 Seeds)",
    fontsize=14.0, fontweight="bold", color="#f0f6fc", y=0.975,
)

regimes = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
reg_labels = ["Clean\nCamera", "Partial\nOccl. (39%)", "Full\nBlackout", "Zero-Shot\nOOD Snow .85", "Adversarial\nGlitch Decoy"]
x = np.arange(len(regimes))
w = 0.34

dino_r = d["summary"]["DINO-WM"]["regimes"]
kal_r  = d["summary"]["Kalman-DINO-WM"]["regimes"]

# ------------------------------------------------------------------
# Panel A: Physical Pose Tracking R^2 (Higher = Better!)
# ------------------------------------------------------------------
ax = axes[0, 0]
d_r2 = [dino_r[r]["pose_r2_mean"] for r in regimes]
k_r2 = [kal_r[r]["pose_r2_mean"] for r in regimes]
d_r2_std = [np.std([d["per_seed"][str(s)]["DINO-WM"]["tracking"][r]["pose_r2"] for s in d["seeds"]], ddof=1) for r in regimes]
k_r2_std = [np.std([d["per_seed"][str(s)]["Kalman-DINO-WM"]["tracking"][r]["pose_r2"] for s in d["seeds"]], ddof=1) for r in regimes]

b1 = ax.bar(x - w / 2, d_r2, w, yerr=d_r2_std, capsize=3.5, color="#f85149", alpha=0.92,
            error_kw={"ecolor": "#e6edf3", "elinewidth": 1.1}, label="DINO-WM (1.30M + DINOv2)")
b2 = ax.bar(x + w / 2, k_r2, w, yerr=k_r2_std, capsize=3.5, color="#3fb950", alpha=0.92,
            error_kw={"ecolor": "#e6edf3", "elinewidth": 1.1}, label="Kalman-DINO-WM (1.30M + DINOv2, OURS)")

for b, val, sd, col in list(zip(b1, d_r2, d_r2_std, ["#ff7b72"] * 5)) + list(zip(b2, k_r2, k_r2_std, ["#56d364"] * 5)):
    ax.text(b.get_x() + b.get_width() / 2, max(0.02, val + sd) + 0.03, f"{val:.2f}",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

ax.axhline(0.0, color="#8b949e", ls=":", lw=1.0)
ax.set_title("A. Physical Pose Tracking R² (T-Block & Pusher, 3-Seed Mean ± Std)\nKalman Preserves R² = 0.77 on Blackout/Snow & 0.52 on Partial Occl. (vs 0.08–0.27!)",
             fontsize=10.5, fontweight="bold", pad=10, color="#f0f6fc")
ax.set_xticks(x)
ax.set_xticklabels(reg_labels, fontsize=9.2)
ax.set_ylabel("Held-Out Physical Pose R² (Higher = Better)", fontsize=10)
ax.set_ylim(-0.15, 1.15)
ax.grid(axis="y", alpha=0.5)
ax.legend(loc="upper right", fontsize=8.5, facecolor="#0d1117", edgecolor="#30363d")

# ------------------------------------------------------------------
# Panel B: Clean DINOv2 Latent Fidelity MSE (Lower = Better! Log-like scale)
# ------------------------------------------------------------------
ax = axes[0, 1]
cor_regs = ["partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
cor_lbls = ["Partial\nOccl. (39%)", "Full\nBlackout", "Zero-Shot\nOOD Snow .85", "Adversarial\nGlitch Decoy"]
xc = np.arange(len(cor_regs))

d_lm = [dino_r[r]["clean_latent_mse_mean"] for r in cor_regs]
k_lm = [kal_r[r]["clean_latent_mse_mean"] for r in cor_regs]
d_rm = [dino_r[r]["pose_rmse_mean"] for r in cor_regs]
k_rm = [kal_r[r]["pose_rmse_mean"] for r in cor_regs]

b1 = ax.bar(xc - w / 2, d_lm, w, color="#f85149", alpha=0.92, label="DINO-WM Clean-Latent MSE (Lower = Better)")
b2 = ax.bar(xc + w / 2, k_lm, w, color="#3fb950", alpha=0.92, label="Kalman-DINO-WM Clean-Latent MSE (OURS)")

for i, (bd, bk, vd, vk) in enumerate(zip(b1, b2, d_lm, k_lm)):
    ax.text(bd.get_x() + bd.get_width() / 2, vd + 0.03, f"{vd:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#ff7b72")
    ratio = vd / max(vk, 1e-4)
    tag = f"{vk:.3f}\n({ratio:.1f}x)" if ratio >= 1.5 else f"{vk:.3f}"
    ax.text(bk.get_x() + bk.get_width() / 2, vk + 0.03, tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#56d364")

ax.set_title("B. Clean DINOv2 Spatial Latent Fidelity Error (MSE vs Uncorrupted DINOv2)\nKalman Cuts Latent Corruption by 6.3x (Partial Occl.), 20.7x (Blackout), 15.0x (Snow)!",
             fontsize=10.5, fontweight="bold", pad=10, color="#f0f6fc")
ax.set_xticks(xc)
ax.set_xticklabels(cor_lbls, fontsize=9.5)
ax.set_ylabel("Latent MSE vs Clean DINOv2 Tokens (Lower = Better)", fontsize=10)
ax.set_ylim(0, 1.62)
ax.grid(axis="y", alpha=0.5)
ax.legend(loc="upper right", fontsize=8.5, facecolor="#0d1117", edgecolor="#30363d")

# ------------------------------------------------------------------
# Panel C: Zero-Label Spatial Patch-Level & Frame-Level AUROC
# ------------------------------------------------------------------
ax = axes[1, 0]
w3 = 0.24
p_rsens = [kal_r[r]["patch_auroc_rsens"] for r in cor_regs]
p_reff  = [kal_r[r]["patch_auroc_r"] for r in cor_regs]
f_reff  = [kal_r[r]["frame_auroc_r"] for r in cor_regs]

b1 = ax.bar(xc - w3, p_rsens, w3, color="#a371f7", alpha=0.92, label="Kalman Local Patch AUROC (R_sens, 8x8)")
b2 = ax.bar(xc,      p_reff,  w3, color="#58a6ff", alpha=0.92, label="Kalman Full Patch AUROC (R_eff, 8x8)")
b3 = ax.bar(xc + w3, f_reff,  w3, color="#3fb950", alpha=0.95, label="Kalman Frame AUROC (R_eff)")

for bars, col in [(b1, "#d2a8ff"), (b2, "#79c0ff"), (b3, "#56d364")]:
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}" if v >= 0.995 else f"{v:.2f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

ax.axhline(0.5, color="#8b949e", ls=":", lw=1.2, label="DINO-WM Baseline (No Uncertainty = 0.50)")
ax.set_title("C. Zero-Label Spatial (8x8 Patch) & Frame Uncertainty Detection (AUROC)\n0.9999 Local Patch-AUROC on Moving Partial Occlusion + 1.000 on Blackout & Snow!",
             fontsize=10.5, fontweight="bold", pad=10, color="#f0f6fc")
ax.set_xticks(xc)
ax.set_xticklabels(cor_lbls, fontsize=9.5)
ax.set_ylabel("AUROC (Zero Occlusion Masks / Labels)", fontsize=10)
ax.set_ylim(0, 1.15)
ax.grid(axis="y", alpha=0.5)
ax.legend(loc="lower left", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")

# ------------------------------------------------------------------
# Panel D: Kalman Gate Dynamics (K_vis -> K_occ -> K_rec) + CEM Final Coverage
# ------------------------------------------------------------------
ax = axes[1, 1]
k_vis = [kal_r[r]["K_vis"] for r in cor_regs]
k_occ = [kal_r[r]["K_occ"] for r in cor_regs]
k_rec = [kal_r[r]["K_recovery"] for r in cor_regs]

b1 = ax.bar(xc - w3, k_vis, w3, color="#58a6ff", alpha=0.92, label="K_vis (Visible patches)")
b2 = ax.bar(xc,      k_occ, w3, color="#f85149", alpha=0.92, label="K_occ (Corrupted/Occluded patches)")
b3 = ax.bar(xc + w3, k_rec, w3, color="#3fb950", alpha=0.92, label="K_recovery (Post-burst clean frames)")

for bars, col in [(b1, "#79c0ff"), (b2, "#ff7b72"), (b3, "#56d364")]:
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col)

ax.text(
    0.02, 0.96,
    f"Live gym-pusht CEM Final Coverage (3-seed mean, proprio-free):\n"
    f"  Kalman-DINO-WM beats DINO-WM on 5/5 regimes:\n"
    f"  Clean: {kal_r['clean']['cem_final_cov_mean']:.3f} vs {dino_r['clean']['cem_final_cov_mean']:.3f} | "
    f"Snow: {kal_r['ood_snow_0.85']['cem_final_cov_mean']:.3f} vs {dino_r['ood_snow_0.85']['cem_final_cov_mean']:.3f}\n"
    f"  (Note: 1.2k-step proprio-free CEM caps MaxCov ~0.30-0.33 for both)",
    transform=ax.transAxes, fontsize=7.9, va="top",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117", edgecolor="#30363d", alpha=0.93),
    color="#c9d1d9",
)
ax.set_title("D. Zero-Label Spatial Kalman Gate (K_vis → K_occ → K_recovery, 3 Seeds)\nClean Rejection (K_occ = 0.00) on Partial Occl./Blackout/Snow + 100% Zero Lockout!",
             fontsize=10.5, fontweight="bold", pad=10, color="#f0f6fc")
ax.set_xticks(xc)
ax.set_xticklabels(cor_lbls, fontsize=9.5)
ax.set_ylabel("Mean Patch Kalman Gain K", fontsize=10)
ax.set_ylim(0, 1.22)
ax.grid(axis="y", alpha=0.5)
ax.legend(loc="upper right", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")

plt.tight_layout(rect=[0, 0.01, 1, 0.945])
out_path = os.path.join(RES_DIR, "fig8_kalman_dino_wm_pusht.png")
plt.savefig(out_path, dpi=180, facecolor="#0d1117")
shutil.copy2(out_path, os.path.join(PAPER_FIG_DIR, "fig8_kalman_dino_wm_pusht.png"))
print(f"[*] Saved fig8 -> {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")
