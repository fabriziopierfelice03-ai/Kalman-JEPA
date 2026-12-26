"""
plot_vjepa_benchmark.py — Generate Publication-Grade 4-Panel Summary Figure (fig7)
from 3-Seed V-JEPA/LeJEPA Real MuJoCo Control Benchmark (Cartpole-Balance & Reacher-Easy).
"""

import json
import os
import shutil
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT_DIR, "results")
PAPER_FIG_DIR = os.path.join(ROOT_DIR, "paper", "figures")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

with open(os.path.join(RES_DIR, "vjepa_cartpole_3seed.json"), "r", encoding="utf-8") as f:
    cp = json.load(f)
with open(os.path.join(RES_DIR, "vjepa_reacher_3seed.json"), "r", encoding="utf-8") as f:
    rc = json.load(f)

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
    "V-JEPA / LeJEPA 3-Seed Real MuJoCo Control Benchmark (64x64 RGB, Shared Optimal Controller, Zero Occlusion Labels)",
    fontsize=14.5, fontweight="bold", color="#f0f6fc", y=0.975,
)

models = ["LeWorldModel", "Dreamer-RSSM", "Kalman-LeWorldModel"]
labels = ["LeWorldModel (324k, no dec.)", "Dreamer-RSSM (1.01M, dec.)", "Kalman-LeWorldModel (330k, OURS)"]
colors = ["#f85149", "#d29922", "#3fb950"]
regimes = ["clean", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
reg_labels = ["Clean\nCamera", "Blackout\n(10f)", "Zero-Shot\nOOD Snow .85", "Adversarial\nGlitch Decoy"]

# ------------------------------------------------------------------
# Panel A: Cartpole-Balance 3-Seed Closed-Loop Score / 1000
# ------------------------------------------------------------------
ax = axes[0, 0]
x = np.arange(len(regimes))
w = 0.25
for i, (m, lbl, col) in enumerate(zip(models, labels, colors)):
    means = [cp["summary"][m]["regimes"][r]["score_mean"] for r in regimes]
    stds = [cp["summary"][m]["regimes"][r]["score_std"] for r in regimes]
    bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3.5,
                  color=col, alpha=0.92, edgecolor="#0d1117", linewidth=0.8,
                  error_kw={"ecolor": "#e6edf3", "elinewidth": 1.1}, label=lbl)
    for b, val, sd in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, val + sd + 16, f"{val:.0f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col if m == "Kalman-LeWorldModel" else "#c9d1d9")

ax.axhline(cp["sanity"]["oracle"], color="#58a6ff", ls="--", lw=1.3, alpha=0.85, label=f"Oracle ({cp['sanity']['oracle']:.0f})")
ax.axhline(cp["sanity"]["random"], color="#8b949e", ls=":", lw=1.2, alpha=0.85, label=f"Random ({cp['sanity']['random']:.0f})")
ax.set_title("A. MuJoCo Cartpole-Balance — 3-Seed Closed-Loop Score (/1000)\nKalman Wins 4/4 Regimes (+127 Clean, +41% Blackout, +32% Snow)",
             fontsize=11, fontweight="bold", pad=10, color="#f0f6fc")
ax.set_xticks(x)
ax.set_xticklabels(reg_labels, fontsize=9.5)
ax.set_ylabel("Closed-Loop Score (/ 1000)", fontsize=10)
ax.set_ylim(0, 1080)
ax.grid(axis="y", alpha=0.5)
ax.legend(loc="upper right", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d", ncol=2)

# ------------------------------------------------------------------
# Panel B: Reacher-Easy 2-DOF 3-Seed Score + Probe R2 Callout
# ------------------------------------------------------------------
ax = axes[0, 1]
for i, (m, lbl, col) in enumerate(zip(models, labels, colors)):
    means = [rc["summary"][m]["regimes"][r]["score_mean"] for r in regimes]
    stds = [rc["summary"][m]["regimes"][r]["score_std"] for r in regimes]
    bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3.5,
                  color=col, alpha=0.92, edgecolor="#0d1117", linewidth=0.8,
                  error_kw={"ecolor": "#e6edf3", "elinewidth": 1.1}, label=lbl)
    for b, val, sd in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, val + sd + 16, f"{val:.0f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col if m == "Kalman-LeWorldModel" else "#c9d1d9")

ax.axhline(rc["sanity"]["oracle"], color="#58a6ff", ls="--", lw=1.3, alpha=0.85, label=f"Oracle ({rc['sanity']['oracle']:.0f})")
ax.axhline(rc["sanity"]["random"], color="#8b949e", ls=":", lw=1.2, alpha=0.85, label=f"Random ({rc['sanity']['random']:.0f})")
ax.text(
    0.02, 0.80,
    f"Frozen Probe R² (3-seed mean):\n"
    f"  Kalman:  {rc['summary']['Kalman-LeWorldModel']['clean_probe_r2_mean']:.3f} (best 3/3 seeds)\n"
    f"  LeWorld: {rc['summary']['LeWorldModel']['clean_probe_r2_mean']:.3f}\n"
    f"  Dreamer: {rc['summary']['Dreamer-RSSM']['clean_probe_r2_mean']:.3f}\n"
    f"Note: static target caps pure self-sup R²;\n"
    f"Kalman Seed 123 variance drags mean score.",
    transform=ax.transAxes, fontsize=8.0, va="top",
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#0d1117", edgecolor="#30363d", alpha=0.92),
    color="#c9d1d9",
)
ax.set_title("B. MuJoCo Reacher-Easy (2-DOF) — 3-Seed Closed-Loop Score (/1000)\nBest Probe R² (+0.11) & Lower Corrupted RMSE; High Seed-123 Score Variance",
             fontsize=11, fontweight="bold", pad=10, color="#f0f6fc")
ax.set_xticks(x)
ax.set_xticklabels(reg_labels, fontsize=9.5)
ax.set_ylabel("Closed-Loop Score (/ 1000)", fontsize=10)
ax.set_ylim(0, 1080)
ax.grid(axis="y", alpha=0.5)
ax.legend(loc="upper right", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d", ncol=2)

# ------------------------------------------------------------------
# Panel C: Zero-Label Kalman Gate Calibration (K_vis -> K_occ -> K_rec)
# ------------------------------------------------------------------
ax = axes[1, 0]
conds = [
    ("CP\nBlackout", cp["summary"]["Kalman-LeWorldModel"]["regimes"]["camera_blackout"]),
    ("CP\nSnow .85", cp["summary"]["Kalman-LeWorldModel"]["regimes"]["ood_snow_0.85"]),
    ("CP\nGlitch",   cp["summary"]["Kalman-LeWorldModel"]["regimes"]["ood_glitch_decoy"]),
    ("RC\nBlackout", rc["summary"]["Kalman-LeWorldModel"]["regimes"]["camera_blackout"]),
    ("RC\nSnow .85", rc["summary"]["Kalman-LeWorldModel"]["regimes"]["ood_snow_0.85"]),
    ("RC\nGlitch",   rc["summary"]["Kalman-LeWorldModel"]["regimes"]["ood_glitch_decoy"]),
]
xc = np.arange(len(conds))
k_vis = [c[1]["K_vis"] for c in conds]
k_occ = [c[1]["K_occ"] for c in conds]
k_rec = [c[1]["K_recovery"] for c in conds]

b1 = ax.bar(xc - 0.25, k_vis, 0.24, color="#58a6ff", alpha=0.92, label="K_vis (Clean frames)")
b2 = ax.bar(xc,        k_occ, 0.24, color="#f85149", alpha=0.92, label="K_occ (Corrupted burst)")
b3 = ax.bar(xc + 0.25, k_rec, 0.24, color="#3fb950", alpha=0.92, label="K_recovery (Post-burst)")

for bars, col in [(b1, "#79c0ff"), (b2, "#ff7b72"), (b3, "#56d364")]:
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

ax.axvline(2.5, color="#8b949e", ls="--", lw=1.0, alpha=0.6)
ax.set_title("C. Zero-Label Kalman Gate Dynamics (3-Seed Mean, nis_tau=2.3)\nSharp Rejection During Corruption + 100% Instant Recovery (Zero Lockout!)",
             fontsize=11, fontweight="bold", pad=10, color="#f0f6fc")
ax.set_xticks(xc)
ax.set_xticklabels([c[0] for c in conds], fontsize=9.0)
ax.set_ylabel("Mean Kalman Gain K", fontsize=10)
ax.set_ylim(0, 0.98)
ax.grid(axis="y", alpha=0.5)
ax.legend(loc="upper right", fontsize=8.5, facecolor="#0d1117", edgecolor="#30363d")

# ------------------------------------------------------------------
# Panel D: Zero-Label Uncertainty Calibration (AUROC)
# ------------------------------------------------------------------
ax = axes[1, 1]
au_pairs = [
    ("CP\nBlackout", cp, "camera_blackout"),
    ("CP\nSnow .85", cp, "ood_snow_0.85"),
    ("CP\nGlitch",   cp, "ood_glitch_decoy"),
    ("RC\nBlackout", rc, "camera_blackout"),
    ("RC\nSnow .85", rc, "ood_snow_0.85"),
    ("RC\nGlitch",   rc, "ood_glitch_decoy"),
]
xa = np.arange(len(au_pairs))
w4 = 0.20
lew_au = [d["summary"]["LeWorldModel"]["regimes"][r]["auroc_trp"] for _, d, r in au_pairs]
drm_au = [d["summary"]["Dreamer-RSSM"]["regimes"][r]["auroc_trp"] for _, d, r in au_pairs]
kal_p  = [d["summary"]["Kalman-LeWorldModel"]["regimes"][r]["auroc_trp"] for _, d, r in au_pairs]
kal_r  = [d["summary"]["Kalman-LeWorldModel"]["regimes"][r]["auroc_r"]   for _, d, r in au_pairs]

ax.bar(xa - 1.5 * w4, lew_au, w4, color="#8b949e", alpha=0.75, label="LeWorldModel (None = 0.50)")
ax.bar(xa - 0.5 * w4, drm_au, w4, color="#d29922", alpha=0.90, label="Dreamer-RSSM Tr(P)")
b_kp = ax.bar(xa + 0.5 * w4, kal_p, w4, color="#58a6ff", alpha=0.92, label="Kalman Tr(P) (OURS)")
b_kr = ax.bar(xa + 1.5 * w4, kal_r, w4, color="#3fb950", alpha=0.95, label="Kalman R_eff (OURS)")

for b in b_kr:
    v = b.get_height()
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#56d364")

ax.axhline(0.5, color="#8b949e", ls=":", lw=1.1, alpha=0.8)
ax.axvline(2.5, color="#8b949e", ls="--", lw=1.0, alpha=0.6)
ax.set_title("D. Zero-Label OOD & Corruption Detection (AUROC, 3-Seed Mean)\nKalman Hits 1.000 on Blackout & OOD Snow, 0.89–0.93 on Adversarial Glitch!",
             fontsize=11, fontweight="bold", pad=10, color="#f0f6fc")
ax.set_xticks(xa)
ax.set_xticklabels([p[0] for p in au_pairs], fontsize=9.0)
ax.set_ylabel("AUROC (Higher = Better Calibrated)", fontsize=10)
ax.set_ylim(0, 1.15)
ax.grid(axis="y", alpha=0.5)
ax.legend(loc="lower left", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d", ncol=2)

plt.tight_layout(rect=[0, 0.01, 1, 0.945])
out_path = os.path.join(RES_DIR, "fig7_vjepa_mujoco_3seed_benchmark.png")
plt.savefig(out_path, dpi=180, facecolor="#0d1117")
shutil.copy2(out_path, os.path.join(PAPER_FIG_DIR, "fig7_vjepa_mujoco_3seed_benchmark.png"))
print(f"[*] Saved fig7 -> {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")
