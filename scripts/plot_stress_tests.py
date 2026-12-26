"""
plot_stress_tests.py — Generates GitHub-Dark Publication-Grade Figures for Stress Tests 1 & 2:
  - results/fig3_stress1_multiseed_ood_and_ablation.png
      Panel A: Continuous OOD Noise Sweep (sigma = 0.03 -> 1.40) with 3-seed +/-1 std bands
      Panel B: Zero-Shot Unseen Corruptions & Adversarial Decoy (3-seed mean +/- std bars)
      Panel C: 2x2 Factorial Ablation — Zero-Label Anomaly Detection AUROC(Tr P) & Calibration r
  - results/fig4_stress2_2ball_collisions.png (when stress_test_2_2ball_results.json exists)
      Panel A: Nonlinear 2-Ball Elastic Collisions across 5 regimes + Post-Collision slice
      Panel B: 2-Ball Zero-Label AUROC & Uncertainty Calibration (Var-JEPA vs Kalman vs EKF)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT_DIR, "results")

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"

COLORS = {
    "LeJEPA (k=8)":               "#f85149",  # red
    "GRU-LeJEPA (k=8)":           "#d29922",  # amber
    "Var-JEPA (k=8)":             "#bc8cff",  # purple
    "Kalman (Stationary)":        "#6e7681",  # slate gray
    "Kalman (Learned R, No NIS)": "#58a6ff",  # blue
    "Kalman (Fixed R + NIS)":     "#39c5cf",  # cyan
    "Robust Kalman-LeJEPA":       "#3fb950",  # emerald green
    "Robust EKF-LeJEPA":          "#f778ba",  # magenta/pink
}


def _style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(GRID)
    ax.grid(True, color=GRID, linestyle="--", alpha=0.45, linewidth=0.7)


def plot_stress_test_1():
    path = os.path.join(OUT_DIR, "stress_test_1_results.json")
    if not os.path.exists(path):
        print("[!] stress_test_1_results.json not found.")
        return

    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)["models"]

    # Print continuous curves to stdout for full audit
    snow_regs = ["snow_0.20", "snow_0.40", "snow_0.60", "snow_0.85", "snow_1.10", "snow_1.40"]
    bo_regs = ["blackout_5", "blackout_10", "blackout_15"]
    print("\n=== STRESS TEST 1: CONTINUOUS SNOW CURVE (Mean +/- Std px, 3 seeds) ===")
    print(f"{'Model':27s} | " + " | ".join(f"{r:>11s}" for r in snow_regs))
    for m, md in data.items():
        vals = [f"{md['regimes'][r]['occ_pos_px_mlp']['mean']:5.2f}±{md['regimes'][r]['occ_pos_px_mlp']['std']:4.2f}" for r in snow_regs]
        print(f"{m:27s} | " + " | ".join(f"{v:>11s}" for v in vals))

    print("\n=== STRESS TEST 1: ESCALATING BLACKOUTS (Mean +/- Std px, 3 seeds) ===")
    print(f"{'Model':27s} | " + " | ".join(f"{r:>11s}" for r in bo_regs))
    for m, md in data.items():
        vals = [f"{md['regimes'][r]['occ_pos_px_mlp']['mean']:5.2f}±{md['regimes'][r]['occ_pos_px_mlp']['std']:4.2f}" for r in bo_regs]
        print(f"{m:27s} | " + " | ".join(f"{v:>11s}" for v in vals))

    fig = plt.figure(figsize=(17.5, 10.5), facecolor=BG)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.22)

    # --- Panel A: Continuous OOD Snow Sweep ---
    axA = fig.add_subplot(gs[0, 0])
    _style_ax(axA)
    sigmas = [0.03, 0.20, 0.40, 0.60, 0.85, 1.10, 1.40]
    curve_models = [
        "LeJEPA (k=8)",
        "GRU-LeJEPA (k=8)",
        "Var-JEPA (k=8)",
        "Kalman (Learned R, No NIS)",
        "Kalman (Fixed R + NIS)",
        "Robust Kalman-LeJEPA",
    ]
    for m in curve_models:
        means, stds = [], []
        for s in sigmas:
            if s == 0.03:
                d = data[m]["regimes"]["clean"]["all_pos_px_mlp"]
            else:
                d = data[m]["regimes"][f"snow_{s:.2f}"]["occ_pos_px_mlp"]
            means.append(d["mean"])
            stds.append(d["std"])
        means = np.array(means)
        stds = np.array(stds)
        lw = 3.0 if m == "Robust Kalman-LeJEPA" else 1.9
        ls = "-" if "Kalman" in m else "--"
        zord = 10 if m == "Robust Kalman-LeJEPA" else 4
        axA.plot(sigmas, means, marker="o", markersize=5.5, linewidth=lw, linestyle=ls,
                 color=COLORS[m], label=m, zorder=zord)
        axA.fill_between(sigmas, np.maximum(0, means - stds), means + stds,
                         color=COLORS[m], alpha=0.14, zorder=zord - 1)

    axA.axvspan(0.45, 1.45, color="#f85149", alpha=0.07)
    axA.axvline(0.45, color="#f85149", linestyle=":", linewidth=1.3)
    axA.text(0.48, 26.2, "Zero-Shot OOD Regime\n(Never Seen in Training!)", color="#ff7b72", fontsize=8.5, fontweight="bold")
    axA.set_ylim(0, 31)
    axA.set_xlabel("Sensor Noise Level σ (Gaussian Snow Burst)", color=TEXT, fontsize=10, fontweight="bold")
    axA.set_ylabel("Position Error (px, Mean ± 1σ, 3 Seeds)", color=TEXT, fontsize=10, fontweight="bold")
    axA.set_title("A. Continuous Zero-Shot OOD Noise Degradation (σ = 0.03 → 1.40)", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    axA.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.2, loc="upper left")

    # --- Panel B: Hard Occlusions + Unseen OOD Corruptions + Adversarial Decoy ---
    axB = fig.add_subplot(gs[0, 1])
    _style_ax(axB)
    bar_regimes = [
        ("blackout_10", "10f Blackout"),
        ("blackout_15", "15f Blackout"),
        ("salt_pepper", "Salt & Pepper\n(35% OOD)"),
        ("contrast_drop", "Dim Fog\n(-85% OOD)"),
        ("distractor_flash", "Fake Decoy\n(Adversarial)"),
    ]
    bar_models = [
        "LeJEPA (k=8)",
        "GRU-LeJEPA (k=8)",
        "Var-JEPA (k=8)",
        "Kalman (Learned R, No NIS)",
        "Robust Kalman-LeJEPA",
    ]
    x = np.arange(len(bar_regimes))
    w = 0.155
    for idx, m in enumerate(bar_models):
        means = [data[m]["regimes"][r]["occ_pos_px_mlp"]["mean"] for r, _ in bar_regimes]
        stds = [data[m]["regimes"][r]["occ_pos_px_mlp"]["std"] for r, _ in bar_regimes]
        # Cap visual display at 24px (annotate LeJEPA Dim Fog explosion!)
        disp_m = [min(v, 23.5) for v in means]
        disp_s = [s if v <= 23.5 else 0.0 for v, s in zip(means, stds)]
        offs = (idx - (len(bar_models) - 1) / 2.0) * w
        bars = axB.bar(x + offs, disp_m, width=w * 0.92, yerr=disp_s, capsize=2.5,
                       color=COLORS[m], edgecolor=BG, linewidth=0.6, error_kw={"ecolor": TEXT, "elinewidth": 1.0},
                       label=m)
        for bi, (real_v, dm) in enumerate(zip(means, disp_m)):
            if real_v > 23.5:
                axB.text(x[bi] + offs, 20.5, f"{real_v:.0f}px ↑", color="#ff7b72", fontsize=7.6,
                         ha="center", va="center", fontweight="bold", rotation=90,
                         bbox=dict(boxstyle="round,pad=0.18", facecolor=BG, edgecolor="#f85149", alpha=0.9))
            elif m == "Robust Kalman-LeJEPA":
                axB.text(x[bi] + offs, dm + stds[bi] + 0.35, f"{real_v:.1f}", color="#3fb950",
                         fontsize=8.0, ha="center", va="bottom", fontweight="bold")

    axB.set_ylim(0, 25.5)
    axB.set_xticks(x)
    axB.set_xticklabels([lbl for _, lbl in bar_regimes], color=TEXT, fontsize=9)
    axB.set_ylabel("Occluded / Corrupted Error (px, ↓ Better)", color=TEXT, fontsize=10, fontweight="bold")
    axB.set_title("B. Multi-Seed Stress Suite: Blackouts, Unseen OOD & Adversarial Decoy", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    axB.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0, loc="upper left")

    # --- Panel C (Bottom Left): 2x2 Ablation — Zero-Label Anomaly Detection AUROC(Tr P) ---
    axC = fig.add_subplot(gs[1, 0])
    _style_ax(axC)
    auroc_regs = [
        ("wall_occlusion", "Wall Occ\n(In-Dist)"),
        ("blackout_10", "10f Blackout\n(In-Dist)"),
        ("snow_0.85", "Snow 0.85\n(OOD)"),
        ("salt_pepper", "Salt & Pepper\n(OOD)"),
        ("distractor_flash", "Fake Decoy\n(Adversarial)"),
    ]
    unc_models = [
        "Var-JEPA (k=8)",
        "Kalman (Learned R, No NIS)",
        "Kalman (Fixed R + NIS)",
        "Robust Kalman-LeJEPA",
    ]
    x2 = np.arange(len(auroc_regs))
    w2 = 0.19
    for idx, m in enumerate(unc_models):
        means = [data[m]["regimes"][r]["uncertainty"]["auroc_TrP"]["mean"] for r, _ in auroc_regs]
        stds = [data[m]["regimes"][r]["uncertainty"]["auroc_TrP"]["std"] for r, _ in auroc_regs]
        offs = (idx - (len(unc_models) - 1) / 2.0) * w2
        axC.bar(x2 + offs, means, width=w2 * 0.92, yerr=stds, capsize=2.5,
                color=COLORS[m], edgecolor=BG, linewidth=0.6, error_kw={"ecolor": TEXT, "elinewidth": 1.0},
                label=m)
        if m == "Robust Kalman-LeJEPA":
            for bi, mv in enumerate(means):
                axC.text(x2[bi] + offs, min(1.03, mv + stds[bi] + 0.02), f"{mv:.2f}",
                         color="#3fb950", fontsize=8.2, ha="center", va="bottom", fontweight="bold")

    axC.axhline(0.50, color=MUTED, linestyle=":", linewidth=1.2, label="Random Chance (0.50)")
    axC.set_ylim(0.18, 1.24)
    axC.set_xticks(x2)
    axC.set_xticklabels([lbl for _, lbl in auroc_regs], color=TEXT, fontsize=9)
    axC.set_ylabel("Zero-Label AUROC using Tr(P_filt) (↑ Better)", color=TEXT, fontsize=10, fontweight="bold")
    axC.set_title("C. Dual-Defense Synergy: Zero-Label Anomaly Detection AUROC (3 Seeds)", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    axC.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.8, loc="upper center", ncol=3, framealpha=0.92)

    # --- Panel D (Bottom Right): Uncertainty Calibration Pearson r(sqrt(Tr P), Pixel Error) ---
    axD = fig.add_subplot(gs[1, 1])
    _style_ax(axD)
    for idx, m in enumerate(unc_models):
        means = [data[m]["regimes"][r]["uncertainty"]["corr_sqrtTrP_posErr"]["mean"] for r, _ in auroc_regs]
        stds = [data[m]["regimes"][r]["uncertainty"]["corr_sqrtTrP_posErr"]["std"] for r, _ in auroc_regs]
        offs = (idx - (len(unc_models) - 1) / 2.0) * w2
        axD.bar(x2 + offs, means, width=w2 * 0.92, yerr=stds, capsize=2.5,
                color=COLORS[m], edgecolor=BG, linewidth=0.6, error_kw={"ecolor": TEXT, "elinewidth": 1.0},
                label=m)
        if m == "Robust Kalman-LeJEPA":
            for bi, mv in enumerate(means):
                axD.text(x2[bi] + offs, mv + stds[bi] + 0.03, f"{mv:+.2f}",
                         color="#3fb950", fontsize=8.2, ha="center", va="bottom", fontweight="bold")

    axD.axhline(0.0, color=MUTED, linestyle="-", linewidth=1.0)
    axD.set_ylim(-0.38, 1.18)
    axD.set_xticks(x2)
    axD.set_xticklabels([lbl for _, lbl in auroc_regs], color=TEXT, fontsize=9)
    axD.set_ylabel("Pearson r(√Tr(P), True Pixel Error) (↑ Better)", color=TEXT, fontsize=10, fontweight="bold")
    axD.set_title("D. Zero-Label Uncertainty Calibration vs True Error (Var-JEPA vs Kalman)", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    axD.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.8, loc="upper center", ncol=2, framealpha=0.92)

    fig.suptitle(
        "Kalman-LeJEPA Stress Test 1: 3-Seed Benchmark vs Var-JEPA & 2×2 Factorial Ablation (Zero Decoder, Zero Occlusion Labels)",
        color=TEXT, fontsize=13.5, fontweight="bold", y=0.975,
    )
    out_file = os.path.join(OUT_DIR, "fig3_stress1_multiseed_ood_and_ablation.png")
    fig.savefig(out_file, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved Stress Test 1 figure -> {out_file}")


def plot_stress_test_2():
    path = os.path.join(OUT_DIR, "stress_test_2_2ball_results.json")
    if not os.path.exists(path):
        print("[!] stress_test_2_2ball_results.json not found yet (skipping fig4).")
        return

    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)["models"]

    print("\n=== STRESS TEST 2 (2-BALL): ZERO-LABEL AUROC & CALIBRATION (Mean over 3 seeds) ===")
    for m in ("Var-JEPA (k=8)", "Robust Kalman-LeJEPA", "Robust EKF-LeJEPA"):
        print(f"  >>> {m}:")
        for r in ("wall_occlusion", "blackout_10", "snow_0.85", "salt_pepper"):
            u = data[m]["regimes"][r].get("uncertainty", {})
            ar = u.get("auroc_R", {}).get("mean", float("nan"))
            ap = u.get("auroc_TrP", {}).get("mean", float("nan"))
            cr = u.get("corr_sqrtTrP_posErr", {}).get("mean", float("nan"))
            print(f"      {r:15s} | AUROC(R)={ar:.3f} | AUROC(TrP)={ap:.3f} | r(sqrt(TrP), err)={cr:+.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.0), facecolor=BG, gridspec_kw={"width_ratios": [1.45, 1.0]})
    _style_ax(ax1)
    _style_ax(ax2)

    cols = [
        ("clean", "all_pos_px_mlp", "Clean"),
        ("clean", "post_coll_pos_px_mlp", "Post-Collision\n(Elastic Impact)"),
        ("wall_occlusion", "occ_pos_px_mlp", "Wall Occ"),
        ("blackout_10", "occ_pos_px_mlp", "10f Blackout"),
        ("snow_0.85", "occ_pos_px_mlp", "OOD Snow\n(σ=0.85)"),
        ("salt_pepper", "occ_pos_px_mlp", "Salt & Pepper\n(35% OOD)"),
    ]
    models_2b = ["LeJEPA (k=8)", "GRU-LeJEPA (k=8)", "Var-JEPA (k=8)", "Robust Kalman-LeJEPA", "Robust EKF-LeJEPA"]
    x = np.arange(len(cols))
    w = 0.155
    for idx, m in enumerate(models_2b):
        means = [data[m]["regimes"][r][k]["mean"] for r, k, _ in cols]
        stds = [data[m]["regimes"][r][k]["std"] for r, k, _ in cols]
        disp_m = [min(v, 28.5) for v in means]
        disp_s = [s if v <= 28.5 else 0.0 for v, s in zip(means, stds)]
        offs = (idx - (len(models_2b) - 1) / 2.0) * w
        ax1.bar(x + offs, disp_m, width=w * 0.92, yerr=disp_s, capsize=2.5,
                color=COLORS[m], edgecolor=BG, linewidth=0.6, error_kw={"ecolor": TEXT, "elinewidth": 1.0},
                label=m)
        for bi, (real_v, dm) in enumerate(zip(means, disp_m)):
            if real_v > 28.5:
                ax1.text(x[bi] + offs, 24.5, f"{real_v:.0f}px ↑", color="#ff7b72", fontsize=7.5,
                         ha="center", va="center", fontweight="bold", rotation=90,
                         bbox=dict(boxstyle="round,pad=0.16", facecolor=BG, edgecolor="#f85149", alpha=0.9))
            elif m in ("Robust Kalman-LeJEPA", "Robust EKF-LeJEPA"):
                ax1.text(x[bi] + offs, dm + stds[bi] + 0.35, f"{real_v:.1f}", color=COLORS[m],
                         fontsize=7.3, ha="center", va="bottom", fontweight="bold")
    ax1.set_ylim(0, 31.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in cols], color=TEXT, fontsize=9)
    ax1.set_ylabel("Mean 2-Ball Position Error (px, Mean ± 1σ, 3 Seeds)", color=TEXT, fontsize=10, fontweight="bold")
    ax1.set_title("A. Nonlinear 2-Ball Elastic Collisions (87.5% Collision Rate)", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.3, loc="upper left")

    # Panel B: Zero-Label AUROC(Tr P) on 2-Ball world
    unc_regs = [
        ("wall_occlusion", "Wall Occ"),
        ("blackout_10", "10f Blackout"),
        ("snow_0.85", "Snow 0.85"),
        ("salt_pepper", "Salt & Pepper"),
    ]
    unc_m = ["Var-JEPA (k=8)", "Robust Kalman-LeJEPA", "Robust EKF-LeJEPA"]
    x2 = np.arange(len(unc_regs))
    w2 = 0.25
    for idx, m in enumerate(unc_m):
        means = [data[m]["regimes"][r]["uncertainty"]["auroc_TrP"]["mean"] for r, _ in unc_regs]
        stds = [data[m]["regimes"][r]["uncertainty"]["auroc_TrP"]["std"] for r, _ in unc_regs]
        offs = (idx - (len(unc_m) - 1) / 2.0) * w2
        ax2.bar(x2 + offs, means, width=w2 * 0.90, yerr=stds, capsize=2.5,
                color=COLORS[m], edgecolor=BG, linewidth=0.6, error_kw={"ecolor": TEXT, "elinewidth": 1.0},
                label=m)
        for bi, mv in enumerate(means):
            y_txt = min(1.06, mv + stds[bi] + 0.025)
            ax2.text(x2[bi] + offs, y_txt, f"{mv:.2f}",
                     color=COLORS[m], fontsize=7.8, ha="center", va="bottom", fontweight="bold")

    ax2.axhline(0.50, color=MUTED, linestyle=":", linewidth=1.2)
    ax2.set_ylim(0.20, 1.18)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in unc_regs], color=TEXT, fontsize=9)
    ax2.set_ylabel("Zero-Label Anomaly Detection AUROC(Tr P)", color=TEXT, fontsize=10, fontweight="bold")
    ax2.set_title("B. 2-Ball Zero-Label Uncertainty AUROC (3 Seeds)", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0, loc="upper left", ncol=1, framealpha=0.92)

    fig.suptitle(
        "Kalman-LeJEPA Stress Test 2: Multi-Object Nonlinear 2-Ball Elastic Collisions (3 Seeds, Zero Decoder)",
        color=TEXT, fontsize=13.0, fontweight="bold", y=0.99,
    )
    out_file = os.path.join(OUT_DIR, "fig4_stress2_2ball_collisions.png")
    fig.savefig(out_file, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved Stress Test 2 figure -> {out_file}")


if __name__ == "__main__":
    plot_stress_test_1()
    plot_stress_test_2()
