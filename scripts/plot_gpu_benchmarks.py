"""
plot_gpu_benchmarks.py — Audits & Renders Publication Figure 5 for ALL 3 Colab PRO GPU Benchmarks:
  - results/gpu_exp1_2ball.json     : 2-Ball Elastic Collisions (32x32, 2-ch, SpatialCNN, 3 seeds)
  - results/gpu_exp2_mnist64.json   : REAL Occluded & OOD Moving MNIST (64x64, disjoint test digits, 3 seeds)
  - results/gpu_exp3_action64.json  : Action-Conditioned Control World (64x64, F s_t + G u_t, 3 seeds)
Saves: results/fig5_colab_gpu_paper_benchmarks.png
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
    "LeJEPA (k=8)":            "#f85149",
    "Action-LeJEPA (k=8)":     "#f85149",
    "GRU-LeJEPA (k=8)":        "#d29922",
    "Action-GRU-LeJEPA (k=8)": "#d29922",
    "Var-JEPA (k=8)":          "#bc8cff",
    "Action-Var-JEPA (k=8)":   "#bc8cff",
    "Robust Kalman (R-only)":  "#3fb950",
    "Robust Kalman-LeJEPA":    "#3fb950",
    "Action-Kalman-LeJEPA":    "#3fb950",
    "Dual-QR Kalman-LeJEPA":   "#58a6ff",
    "Dual-QR EKF-LeJEPA":      "#f778ba",
}


def _style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=8.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(GRID)
    ax.grid(True, color=GRID, linestyle="--", alpha=0.45, linewidth=0.7)


def print_audit(title, data, cols, unc_models, unc_regs):
    print("\n" + "=" * 106)
    print(f"  {title}")
    print("=" * 106)
    hdr = f"{'Model':25s} | " + " | ".join(f"{lbl:>12s}" for _, _, lbl in cols)
    print(hdr)
    print("-" * len(hdr))
    for m, md in data.items():
        cells = []
        for r, k, _ in cols:
            d = md["regimes"][r][k]
            cells.append(f"{d['mean']:5.2f}±{d['std']:4.2f}")
        print(f"{m:25s} | " + " | ".join(f"{c:>12s}" for c in cells))
    print("-" * len(hdr))
    print("  Zero-Label AUROC(TrP) / AUROC(R) / Pearson r:")
    for m in unc_models:
        if m not in data:
            continue
        parts = []
        for r in unc_regs:
            u = data[m]["regimes"][r].get("uncertainty", {})
            ap = u.get("auroc_TrP", {}).get("mean", float("nan"))
            ar = u.get("auroc_R", {}).get("mean", float("nan"))
            cr = u.get("corr_sqrtTrP_posErr", {}).get("mean", float("nan"))
            parts.append(f"{r}: TrP={ap:.3f}/R={ar:.3f}/r={cr:+.2f}")
        print(f"    {m:23s} | " + " ; ".join(parts))


def main():
    e1 = json.load(open(os.path.join(OUT_DIR, "gpu_exp1_2ball.json"), encoding="utf-8"))["models"]
    e2 = json.load(open(os.path.join(OUT_DIR, "gpu_exp2_mnist64.json"), encoding="utf-8"))["models"]
    e3 = json.load(open(os.path.join(OUT_DIR, "gpu_exp3_action64.json"), encoding="utf-8"))["models"]

    print_audit(
        "GPU EXP 1: 2-BALL ELASTIC COLLISIONS (32x32 SpatialCNN, 3 Seeds)", e1,
        [("clean", "all_pos_px", "Clean"), ("clean", "post_coll_pos_px", "Post-Coll"),
         ("wall_occlusion", "occ_pos_px", "Wall Occ"), ("blackout_10", "occ_pos_px", "BO-10f"),
         ("snow_0.85", "occ_pos_px", "Snow .85"), ("salt_pepper", "occ_pos_px", "SaltPep"),
         ("distractor_flash", "occ_pos_px", "Decoy")],
        ["Var-JEPA (k=8)", "Robust Kalman (R-only)", "Dual-QR Kalman-LeJEPA", "Dual-QR EKF-LeJEPA"],
        ["blackout_10", "snow_0.85", "distractor_flash"],
    )
    print_audit(
        "GPU EXP 2: REAL MOVING MNIST 64x64 (Disjoint Handwritten Test Digits, 3 Seeds)", e2,
        [("clean", "all_pos_px", "Clean"), ("wall_occlusion", "occ_pos_px", "Wall 20px"),
         ("blackout_10", "occ_pos_px", "BO-10f"), ("snow_0.85", "occ_pos_px", "Snow .85"),
         ("salt_pepper", "occ_pos_px", "SaltPep"), ("distractor_flash", "occ_pos_px", "Decoy")],
        ["Var-JEPA (k=8)", "Robust Kalman-LeJEPA"],
        ["wall_occlusion", "blackout_10", "snow_0.85", "distractor_flash"],
    )
    print_audit(
        "GPU EXP 3: ACTION-CONDITIONED CONTROL 64x64 (s_{t+1} = F s_t + G u_t, 3 Seeds)", e3,
        [("clean", "all_pos_px", "Clean"), ("blackout_12", "occ_pos_px", "12f Blind u"),
         ("snow_0.85", "occ_pos_px", "Snow .85"), ("salt_pepper", "occ_pos_px", "SaltPep"),
         ("open_loop_plan_12", "all_pos_px", "12f PlanAvg"), ("open_loop_plan_12", "step12_pos_px", "Plan@t+12")],
        ["Action-Var-JEPA (k=8)", "Action-Kalman-LeJEPA"],
        ["blackout_12", "snow_0.85", "salt_pepper"],
    )

    # ==========================================================================
    # RENDER 2x2 PUBLICATION FIGURE 5 (GitHub Dark)
    # ==========================================================================
    fig = plt.figure(figsize=(17.8, 10.6), facecolor=BG)
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.20)

    # --- Panel A: EXP 1 (2-Ball Elastic Collisions, 7/7 Sweep!) ---
    axA = fig.add_subplot(gs[0, 0])
    _style(axA)
    e1_cols = [
        ("clean", "all_pos_px", "Clean"),
        ("clean", "post_coll_pos_px", "Post-Coll"),
        ("wall_occlusion", "occ_pos_px", "Wall Occ"),
        ("blackout_10", "occ_pos_px", "BO-10f"),
        ("snow_0.85", "occ_pos_px", "Snow .85"),
        ("salt_pepper", "occ_pos_px", "SaltPep"),
        ("distractor_flash", "occ_pos_px", "Decoy"),
    ]
    e1_models = ["LeJEPA (k=8)", "GRU-LeJEPA (k=8)", "Var-JEPA (k=8)", "Robust Kalman (R-only)"]
    e1_labels = ["LeJEPA (k=8)", "GRU-LeJEPA (k=8)", "Var-JEPA (k=8)", "Robust Kalman-LeJEPA"]
    x1 = np.arange(len(e1_cols))
    w1 = 0.195
    for idx, (m, lbl) in enumerate(zip(e1_models, e1_labels)):
        means = [e1[m]["regimes"][r][k]["mean"] for r, k, _ in e1_cols]
        stds = [e1[m]["regimes"][r][k]["std"] for r, k, _ in e1_cols]
        offs = (idx - 1.5) * w1
        axA.bar(x1 + offs, means, width=w1 * 0.90, yerr=stds, capsize=2.3,
                color=COLORS[m], edgecolor=BG, linewidth=0.5, error_kw={"ecolor": TEXT, "elinewidth": 0.9}, label=lbl)
        if m == "Robust Kalman (R-only)":
            for bi, mv in enumerate(means):
                axA.text(x1[bi] + offs, mv + stds[bi] + 0.35, f"{mv:.2f}" if mv < 1.5 else f"{mv:.1f}",
                         color="#3fb950", fontsize=7.6, ha="center", va="bottom", fontweight="bold")
    axA.set_ylim(0, 23.5)
    axA.set_xticks(x1)
    axA.set_xticklabels([lbl for _, _, lbl in e1_cols], color=TEXT, fontsize=8.8)
    axA.set_ylabel("Mean 2-Ball Error (px on 32×32, ↓ Better)", color=TEXT, fontsize=9.8, fontweight="bold")
    axA.set_title("A. GPU EXP 1: 2-Ball Elastic Collisions (7/7 Sweep, Sub-Pixel 0.96px Post-Collision!)", color=TEXT, fontsize=11.0, fontweight="bold", pad=10)
    axA.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.2, loc="upper left", ncol=2)

    # --- Panel B: EXP 2 (REAL Moving MNIST 64x64) ---
    axB = fig.add_subplot(gs[0, 1])
    _style(axB)
    e2_cols = [
        ("clean", "all_pos_px", "Clean"),
        ("wall_occlusion", "occ_pos_px", "Wall 20px"),
        ("blackout_10", "occ_pos_px", "BO-10f"),
        ("snow_0.85", "occ_pos_px", "Snow .85"),
        ("salt_pepper", "occ_pos_px", "SaltPep"),
        ("distractor_flash", "occ_pos_px", "Decoy"),
    ]
    e2_models = ["LeJEPA (k=8)", "GRU-LeJEPA (k=8)", "Var-JEPA (k=8)", "Robust Kalman-LeJEPA"]
    x2 = np.arange(len(e2_cols))
    w2 = 0.195
    ymax2 = 0.0
    for idx, m in enumerate(e2_models):
        means = [e2[m]["regimes"][r][k]["mean"] for r, k, _ in e2_cols]
        stds = [e2[m]["regimes"][r][k]["std"] for r, k, _ in e2_cols]
        ymax2 = max(ymax2, max(m_ + s_ for m_, s_ in zip(means, stds)))
        offs = (idx - 1.5) * w2
        axB.bar(x2 + offs, means, width=w2 * 0.90, yerr=stds, capsize=2.3,
                color=COLORS[m], edgecolor=BG, linewidth=0.5, error_kw={"ecolor": TEXT, "elinewidth": 0.9}, label=m)
        if m == "Robust Kalman-LeJEPA":
            for bi, mv in enumerate(means):
                axB.text(x2[bi] + offs, mv + stds[bi] + 0.45, f"{mv:.1f}",
                         color="#3fb950", fontsize=8.0, ha="center", va="bottom", fontweight="bold")
    axB.set_ylim(0, max(42.5, ymax2 * 1.12))
    axB.set_xticks(x2)
    axB.set_xticklabels([lbl for _, _, lbl in e2_cols], color=TEXT, fontsize=8.8)
    axB.set_ylabel("Mean 2-Digit Error (px on 64×64, ↓ Better)", color=TEXT, fontsize=9.8, fontweight="bold")
    axB.set_title("B. GPU EXP 2: Real Moving MNIST 64×64 (Unseen Test Digits, 3 Seeds)", color=TEXT, fontsize=11.0, fontweight="bold", pad=10)
    axB.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.2, loc="upper left", ncol=2)

    # --- Panel C: EXP 3 (Action-Conditioned Control 64x64 + 12-Step Open-Loop Planning!) ---
    axC = fig.add_subplot(gs[1, 0])
    _style(axC)
    e3_cols = [
        ("clean", "all_pos_px", "Clean"),
        ("blackout_12", "occ_pos_px", "12f Blind u"),
        ("snow_0.85", "occ_pos_px", "Snow .85"),
        ("salt_pepper", "occ_pos_px", "SaltPep"),
        ("open_loop_plan_12", "all_pos_px", "12f PlanAvg"),
        ("open_loop_plan_12", "step12_pos_px", "Plan@t+12"),
    ]
    e3_models = ["Action-LeJEPA (k=8)", "Action-GRU-LeJEPA (k=8)", "Action-Var-JEPA (k=8)", "Action-Kalman-LeJEPA"]
    x3 = np.arange(len(e3_cols))
    w3 = 0.195
    for idx, m in enumerate(e3_models):
        means = [e3[m]["regimes"][r][k]["mean"] for r, k, _ in e3_cols]
        stds = [e3[m]["regimes"][r][k]["std"] for r, k, _ in e3_cols]
        offs = (idx - 1.5) * w3
        axC.bar(x3 + offs, means, width=w3 * 0.90, yerr=stds, capsize=2.3,
                color=COLORS[m], edgecolor=BG, linewidth=0.5, error_kw={"ecolor": TEXT, "elinewidth": 0.9}, label=m)
        if m == "Action-Kalman-LeJEPA":
            for bi, mv in enumerate(means):
                axC.text(x3[bi] + offs, mv + stds[bi] + 0.45, f"{mv:.1f}",
                         color="#3fb950", fontsize=8.0, ha="center", va="bottom", fontweight="bold")
    axC.set_ylim(0, 38.0)
    axC.set_xticks(x3)
    axC.set_xticklabels([lbl for _, _, lbl in e3_cols], color=TEXT, fontsize=8.8)
    axC.set_ylabel("Position Error (px on 64×64, ↓ Better)", color=TEXT, fontsize=9.8, fontweight="bold")
    axC.set_title("C. GPU EXP 3: Action Control 64×64 (F s + G u) & 12-Step Planning", color=TEXT, fontsize=11.0, fontweight="bold", pad=10)
    axC.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.2, loc="upper left", ncol=2)

    # --- Panel D: Cross-Benchmark Zero-Label AUROC(TrP) (Var-JEPA vs Kalman-LeJEPA across ALL 3 GPU Worlds!) ---
    axD = fig.add_subplot(gs[1, 1])
    _style(axD)
    auroc_items = [
        ("2-Ball\nBO-10f",     e1["Var-JEPA (k=8)"]["regimes"]["blackout_10"]["uncertainty"]["auroc_TrP"],
                               e1["Robust Kalman (R-only)"]["regimes"]["blackout_10"]["uncertainty"]["auroc_TrP"]),
        ("2-Ball\nDecoy",      e1["Var-JEPA (k=8)"]["regimes"]["distractor_flash"]["uncertainty"]["auroc_TrP"],
                               e1["Robust Kalman (R-only)"]["regimes"]["distractor_flash"]["uncertainty"]["auroc_TrP"]),
        ("MNIST 64\nBO-10f",   e2["Var-JEPA (k=8)"]["regimes"]["blackout_10"]["uncertainty"]["auroc_TrP"],
                               e2["Robust Kalman-LeJEPA"]["regimes"]["blackout_10"]["uncertainty"]["auroc_TrP"]),
        ("MNIST 64\nSnow .85", e2["Var-JEPA (k=8)"]["regimes"]["snow_0.85"]["uncertainty"]["auroc_TrP"],
                               e2["Robust Kalman-LeJEPA"]["regimes"]["snow_0.85"]["uncertainty"]["auroc_TrP"]),
        ("MNIST 64\nDecoy",    e2["Var-JEPA (k=8)"]["regimes"]["distractor_flash"]["uncertainty"]["auroc_TrP"],
                               e2["Robust Kalman-LeJEPA"]["regimes"]["distractor_flash"]["uncertainty"]["auroc_TrP"]),
        ("Action 64\nBO-12f",  e3["Action-Var-JEPA (k=8)"]["regimes"]["blackout_12"]["uncertainty"]["auroc_TrP"],
                               e3["Action-Kalman-LeJEPA"]["regimes"]["blackout_12"]["uncertainty"]["auroc_TrP"]),
        ("Action 64\nSnow .85",e3["Action-Var-JEPA (k=8)"]["regimes"]["snow_0.85"]["uncertainty"]["auroc_TrP"],
                               e3["Action-Kalman-LeJEPA"]["regimes"]["snow_0.85"]["uncertainty"]["auroc_TrP"]),
    ]
    x4 = np.arange(len(auroc_items))
    w4 = 0.34
    v_m = [it[1]["mean"] for it in auroc_items]
    v_s = [it[1]["std"] for it in auroc_items]
    k_m = [it[2]["mean"] for it in auroc_items]
    k_s = [it[2]["std"] for it in auroc_items]

    axD.bar(x4 - w4 / 2, v_m, width=w4 * 0.92, yerr=v_s, capsize=2.5,
            color="#bc8cff", edgecolor=BG, linewidth=0.6, error_kw={"ecolor": TEXT, "elinewidth": 0.9},
            label="Var-JEPA (Amortized ELBO + KL)")
    axD.bar(x4 + w4 / 2, k_m, width=w4 * 0.92, yerr=k_s, capsize=2.5,
            color="#3fb950", edgecolor=BG, linewidth=0.6, error_kw={"ecolor": TEXT, "elinewidth": 0.9},
            label="Robust Kalman-LeJEPA (Ours)")
    for bi, (vm, vs, km, ks) in enumerate(zip(v_m, v_s, k_m, k_s)):
        axD.text(x4[bi] + w4 / 2, min(1.06, km + ks + 0.02), f"{km:.2f}",
                 color="#3fb950", fontsize=8.0, ha="center", va="bottom", fontweight="bold")
        axD.text(x4[bi] - w4 / 2, min(1.04, vm + vs + 0.02), f"{vm:.2f}",
                 color="#bc8cff", fontsize=7.6, ha="center", va="bottom")

    axD.axhline(0.50, color=MUTED, linestyle=":", linewidth=1.2, label="Random Chance (0.50)")
    axD.set_ylim(0.15, 1.22)
    axD.set_xticks(x4)
    axD.set_xticklabels([it[0] for it in auroc_items], color=TEXT, fontsize=8.4)
    axD.set_ylabel("Zero-Label Anomaly Detection AUROC(Tr P)", color=TEXT, fontsize=9.8, fontweight="bold")
    axD.set_title("D. Zero-Label Uncertainty AUROC Across ALL 3 GPU Worlds (Var-JEPA vs Kalman)", color=TEXT, fontsize=11.0, fontweight="bold", pad=10)
    axD.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0, loc="upper center", ncol=2)

    fig.suptitle(
        "Kalman-LeJEPA Colab PRO GPU Suite: 2-Ball Collisions, Real Moving MNIST 64×64 & Action-Conditioned Control (3 Seeds Each)",
        color=TEXT, fontsize=13.2, fontweight="bold", y=0.975,
    )
    out_file = os.path.join(OUT_DIR, "fig5_colab_gpu_paper_benchmarks.png")
    fig.savefig(out_file, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[*] Saved GPU Publication Figure 5 -> {out_file}")


if __name__ == "__main__":
    main()
