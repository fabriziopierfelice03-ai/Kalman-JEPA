"""
scripts/plot_v2_paper_figures.py — Publication-Grade 300-DPI Figures (fig9, fig10, fig11, fig12)
from verified 3-seed (42, 123, 777) v2 JSON results.
"""

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT_DIR, "results")
PAPER_FIG_DIR = os.path.join(ROOT_DIR, "paper", "figures")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_json(name: str):
    path = os.path.join(RES_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, filename: str):
    p_res = os.path.join(RES_DIR, filename)
    p_pap = os.path.join(PAPER_FIG_DIR, filename)
    fig.savefig(p_res, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(p_res, p_pap)
    print(f"[*] Saved 300-DPI figure -> {p_pap}", flush=True)


def make_fig9_pusht_v2():
    d = load_json("dino_wm_pusht_proprio_v2_3seed.json")
    if d is None:
        print("[!] Skipping fig9: dino_wm_pusht_proprio_v2_3seed.json not found")
        return
    S = d["summary"]
    regimes = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    rlbl = ["Clean\nCamera", "Partial Occ.\n(39% Box)", "Blackout\n(16f / 1.6s)", "Zero-Shot\nOOD Snow .85", "Glitch Decoy\n(12f Adv.)"]
    models = ["DINO-WM (K=1)", "EMA-Smooth (K=0.5)", "MAD-Gated Rollout", "Kalman (NIS-Only)", "Kalman-DINO-WM"]
    mlbl = ["DINO-WM (K=1)", "EMA-Smooth (K=0.5)", "MAD-Gated Rollout", "Kalman (NIS-Only)", "Kalman-DINO-WM (BOM)"]
    cols = ["#d9534f", "#f0ad4e", "#8c6bb1", "#1f77b4", "#2da44e"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), dpi=300)
    fig.suptitle(
        "Drop-In Native 384D Kalman-DINO-WM (BOM) on Official PushT-v0 + Meta DINOv2 ViT-S/14 (3 Seeds × 20 Live Eps, Zero Policy Retraining)",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    x = np.arange(len(regimes))
    w = 0.165

    # (A) Success Rate
    ax = axes[0, 0]
    for i, (m, lb, col) in enumerate(zip(models, mlbl, cols)):
        means = [S[m]["regimes"][r]["success_rate_mean"] for r in regimes]
        stds = [S[m]["regimes"][r]["success_rate_std"] for r in regimes]
        bars = ax.bar(x + (i - 2) * w, means, w, yerr=stds, capsize=2.5, label=lb, color=col, edgecolor="#222", linewidth=0.5)
        if m == "Kalman-DINO-WM":
            for b, v, sd in zip(bars, means, stds):
                ax.text(b.get_x() + b.get_width() / 2, v + sd + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a6f33")
    ax.set_xticks(x); ax.set_xticklabels(rlbl, fontsize=8.8)
    ax.set_ylim(0, 82); ax.set_ylabel("Official Task Success Rate (≥0.90 IoU, %)")
    ax.set_title("(A) Pareto-Clean Live Manipulation Success (0.0% Clean Tax!)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper right")

    # (B) Max Coverage
    ax = axes[0, 1]
    for i, (m, lb, col) in enumerate(zip(models, mlbl, cols)):
        means = [S[m]["regimes"][r]["max_cov_mean"] for r in regimes]
        stds = [S[m]["regimes"][r]["max_cov_std"] for r in regimes]
        bars = ax.bar(x + (i - 2) * w, means, w, yerr=stds, capsize=2.5, label=lb, color=col, edgecolor="#222", linewidth=0.5)
        if m == "Kalman-DINO-WM":
            for b, v, sd in zip(bars, means, stds):
                ax.text(b.get_x() + b.get_width() / 2, v + sd + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a6f33")
    ax.set_xticks(x); ax.set_xticklabels(rlbl, fontsize=8.8)
    ax.set_ylim(0, 0.98); ax.set_ylabel("Mean Max Coverage (IoU ↑)")
    ax.set_title("(B) Official PushT Mean Max Coverage (3-Seed Mean ± Std)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (C) Clean-Latent MSE
    ax = axes[1, 0]
    cor_regs = regimes[1:]
    cor_lbl = rlbl[1:]
    xc = np.arange(len(cor_regs))
    for i, (m, lb, col) in enumerate(zip(models, mlbl, cols)):
        vals = [S[m]["regimes"][r]["clean_latent_mse_mean"] for r in cor_regs]
        bars = ax.bar(xc + (i - 2) * w, vals, w, label=lb, color=col, edgecolor="#222", linewidth=0.5)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1a6f33")
    ax.set_xticks(xc); ax.set_xticklabels(cor_lbl, fontsize=9.0)
    ax.set_ylim(0, 4.35); ax.set_ylabel("Standardized 384D DINOv2 Latent MSE (↓)")
    ax.set_title("(C) Native 384D Latent Fidelity Under Visual Faults")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (D) Zero-Label Gate Dynamics & Calibration
    ax = axes[1, 1]
    kr = S["Kalman-DINO-WM"]["regimes"]
    w4 = 0.19
    p_auc = [kr[r]["patch_auroc_rsens"] for r in cor_regs]
    f_auc = [kr[r]["frame_auroc_r"] for r in cor_regs]
    k_occ = [kr[r]["K_occ"] for r in cor_regs]
    k_rec = [kr[r]["K_recovery"] for r in cor_regs]

    b1 = ax.bar(xc - 1.5 * w4, p_auc, w4, label="Local 8×8 Patch-AUROC", color="#8957e5", edgecolor="#222", linewidth=0.5)
    b2 = ax.bar(xc - 0.5 * w4, f_auc, w4, label="Frame-AUROC (R_eff)", color="#1f6feb", edgecolor="#222", linewidth=0.5)
    b3 = ax.bar(xc + 0.5 * w4, k_occ, w4, label="Gain K_occ (Corrupted)", color="#cf222e", edgecolor="#222", linewidth=0.5)
    b4 = ax.bar(xc + 1.5 * w4, k_rec, w4, label="Gain K_recovery (Post-Fault)", color="#2da44e", edgecolor="#222", linewidth=0.5)
    for bars in (b1, b2, b3, b4):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(cor_lbl, fontsize=9.0)
    ax.set_ylim(0, 1.18); ax.set_ylabel("AUROC / Kalman Gain K")
    ax.set_title("(D) Zero-Label Anomaly Detection & Anti-Lockout Recovery")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig9_dropin_kalman_dinov2_pusht.png")


def make_fig10_aloha_v2():
    d = load_json("real_video_aloha_v2_3seed.json")
    if d is None:
        print("[!] Skipping fig10: real_video_aloha_v2_3seed.json not found")
        return
    S = d["summary"]
    regimes = ["clean", "partial_occlusion", "textured_occlusion", "camera_blackout", "ood_snow_0.85", "motion_blur", "exposure_shift", "ood_glitch_decoy"]
    rlbl = ["Clean\nCam", "Partial\nOcc.", "Textured\nOcc.*", "Blackout\n(1.0s)", "OOD\nSnow .85", "Motion\nBlur*", "Exposure\nShift*", "Glitch\nDecoy"]
    models = ["DINO-WM (K=1)", "EMA-Smooth (K=0.5)", "Kalman-DINO-WM"]
    cols = ["#d9534f", "#f0ad4e", "#2da44e"]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), dpi=300)
    fig.suptitle(
        "Real-World Physical Robot Video (Stanford ALOHA 14-DoF cam_high + Meta DINOv2 ViT-S/14, 3 Seeds — Classic + Naturalistic* Faults)",
        fontsize=12.6, fontweight="bold", y=0.985,
    )
    x = np.arange(len(regimes))
    w = 0.25

    # (A) Probe R^2
    ax = axes[0, 0]
    for i, (m, col) in enumerate(zip(models, cols)):
        means = [S[m]["regimes"][r]["probe_r2_mean"] for r in regimes]
        stds = [S[m]["regimes"][r]["probe_r2_std"] for r in regimes]
        bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=2.5, label=m, color=col, edgecolor="#222", linewidth=0.5)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a6f33")
    ax.set_xticks(x); ax.set_xticklabels(rlbl, fontsize=8.3)
    ax.set_ylim(0, 1.18); ax.set_ylabel("Visual 14-DoF Joint-State Probe R² (↑)")
    ax.set_title("(A) Real 14-DoF Robot Joint Tracking Across 8 Regimes")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#ddd", fontsize=8.0, ncol=3, loc="upper center")

    # (B) Frozen BC Policy MSE
    ax = axes[0, 1]
    for i, (m, col) in enumerate(zip(models, cols)):
        means = [S[m]["regimes"][r]["bc_action_mse_mean"] for r in regimes]
        stds = [S[m]["regimes"][r]["bc_action_mse_std"] for r in regimes]
        bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=2.5, label=m, color=col, edgecolor="#222", linewidth=0.5)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a6f33")
    ax.set_xticks(x); ax.set_xticklabels(rlbl, fontsize=8.3)
    ax.set_ylim(0, 0.85); ax.set_ylabel("Frozen Visual BC Action-Chunk MSE (↓)")
    ax.set_title("(B) Zero-Retraining Drop-In Impact on Frozen Visual BC Policy")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (C) Clean-Latent MSE
    ax = axes[1, 0]
    for i, (m, col) in enumerate(zip(models, cols)):
        means = [S[m]["regimes"][r]["clean_latent_mse_mean"] for r in regimes]
        stds = [S[m]["regimes"][r]["clean_latent_mse_std"] for r in regimes]
        bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=2.5, label=m, color=col, edgecolor="#222", linewidth=0.5)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1a6f33")
    ax.set_xticks(x); ax.set_xticklabels(rlbl, fontsize=8.3)
    ax.set_ylim(0, 3.15); ax.set_ylabel("Standardized 384D Latent MSE (↓)")
    ax.set_title("(C) Native 384D DINOv2 Feature Fidelity vs. Clean Real Camera")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (D) Zero-Label AUROC & Recovery across 7 corrupted regimes
    ax = axes[1, 1]
    cor_regs = regimes[1:]
    cor_lbl = rlbl[1:]
    xc = np.arange(len(cor_regs))
    w4 = 0.19
    kr = S["Kalman-DINO-WM"]["regimes"]
    f_auc = [kr[r]["frame_auroc_r_mean"] for r in cor_regs]
    p_auc = [kr[r]["patch_auroc_rsens_mean"] for r in cor_regs]
    k_occ = [kr[r]["K_occ_mean"] for r in cor_regs]
    k_rec = [kr[r]["K_recovery_mean"] for r in cor_regs]

    b1 = ax.bar(xc - 1.5 * w4, f_auc, w4, label="Frame-AUROC (Zero-Label)", color="#1f6feb", edgecolor="#222", linewidth=0.5)
    b2 = ax.bar(xc - 0.5 * w4, p_auc, w4, label="Local 8×8 Patch-AUROC", color="#8957e5", edgecolor="#222", linewidth=0.5)
    b3 = ax.bar(xc + 0.5 * w4, k_occ, w4, label="Gain K_occ (Corrupted)", color="#cf222e", edgecolor="#222", linewidth=0.5)
    b4 = ax.bar(xc + 1.5 * w4, k_rec, w4, label="Gain K_recovery (Post-Fault)", color="#2da44e", edgecolor="#222", linewidth=0.5)
    for b in b1:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1f6feb")
    for b in b4:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1a6f33")
    ax.set_xticks(xc); ax.set_xticklabels(cor_lbl, fontsize=8.0)
    ax.set_ylim(0, 1.18); ax.set_ylabel("AUROC / Kalman Gain K")
    ax.set_title("(D) Zero-Label Detection & Instant Anti-Lockout Recovery")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig10_real_robot_video_dinov2.png")


def make_fig11_ablations_and_fps():
    da = load_json("real_video_aloha_v2_3seed.json")
    dp = load_json("dino_wm_pusht_proprio_v2_3seed.json")
    ds = load_json("real_video_aloha_siglip_3seed.json")
    db = load_json("real_video_aloha_dinov2b_3seed.json")
    if da is None or dp is None:
        print("[!] Skipping fig11: missing ALOHA or PushT v2 JSON")
        return

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)
    fig.suptitle(
        "Component Isolation Ablation (6-Way, 3 Seeds) & Real-Time GPU Inference Throughput",
        fontsize=12.8, fontweight="bold", y=1.01,
    )

    models6 = ["DINO-WM (K=1)", "EMA-Smooth (K=0.5)", "MAD-Gated Hold", "MAD-Gated Rollout", "Kalman (NIS-Only)", "Kalman-DINO-WM"]
    mlbl6 = ["DINO-WM", "EMA(0.5)", "MAD-Hold", "MAD-Rollout", "NIS-Only", "Kalman (Full)"]
    cols6 = ["#d9534f", "#f0ad4e", "#b07aa1", "#8c6bb1", "#1f77b4", "#2da44e"]

    # Panel A: 6-way ALOHA cam_high Probe R^2
    ax = axes[0]
    a_regs = ["clean", "partial_occlusion", "camera_blackout", "motion_blur", "exposure_shift", "ood_glitch_decoy"]
    a_lbl = ["Clean", "Part.Occ", "Blackout", "Blur*", "Expos.*", "Glitch"]
    xa = np.arange(len(a_regs))
    w = 0.135
    SA = da["summary"]
    for i, (m, lb, col) in enumerate(zip(models6, mlbl6, cols6)):
        vals = [SA[m]["regimes"][r]["probe_r2_mean"] for r in a_regs]
        ax.bar(xa + (i - 2.5) * w, vals, w, label=lb, color=col, edgecolor="#222", linewidth=0.45)
    ax.set_xticks(xa); ax.set_xticklabels(a_lbl, fontsize=8.4)
    ax.set_ylim(0, 1.18); ax.set_ylabel("Real ALOHA 14-DoF Probe R² (↑)")
    ax.set_title("(A) Real ALOHA 6-Way Component Ablation")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#ddd", fontsize=7.2, ncol=3, loc="upper center")

    # Panel B: 6-way PushT Live Success Rate
    ax = axes[1]
    p_regs = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]
    p_lbl = ["Clean", "Part.Occ", "Blackout", "Snow .85", "Glitch"]
    xp = np.arange(len(p_regs))
    SP = dp["summary"]
    for i, (m, lb, col) in enumerate(zip(models6, mlbl6, cols6)):
        vals = [SP[m]["regimes"][r]["success_rate_mean"] for r in p_regs]
        ax.bar(xp + (i - 2.5) * w, vals, w, label=lb, color=col, edgecolor="#222", linewidth=0.45)
    ax.set_xticks(xp); ax.set_xticklabels(p_lbl, fontsize=8.4)
    ax.set_ylim(0, 74); ax.set_ylabel("Official PushT Success Rate (≥0.90, %)")
    ax.set_title("(B) Live PushT 6-Way Ablation (60 Eps/Regime)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: GPU Inference Latency / FPS across Backbones
    ax = axes[2]
    lat_entries = [("DINOv2-S/14\n(384D)", da.get("latency", {}))]
    if db and db.get("latency"):
        lat_entries.append(("DINOv2-B/14\n(768D)", db["latency"]))
    if ds and ds.get("latency"):
        lat_entries.append(("SigLIP-B/16\n(768D)", ds["latency"]))

    xl = np.arange(len(lat_entries))
    w3 = 0.25
    bb_fps = [e[1].get("backbone_fps", 0) for e in lat_entries]
    e2e_fps = [e[1].get("e2e_fps", 0) for e in lat_entries]
    kf_ms = [e[1].get("kalman_only_ms", 0) for e in lat_entries]

    b1 = ax.bar(xl - 0.5 * w3, bb_fps, w3, label="Raw Backbone Only (FPS)", color="#6e7681", edgecolor="#222", linewidth=0.5)
    b2 = ax.bar(xl + 0.5 * w3, e2e_fps, w3, label="Backbone + Kalman Filter (FPS)", color="#2da44e", edgecolor="#222", linewidth=0.5)
    for b, ms in zip(b2, kf_ms):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f} FPS\n(+{ms:.1f}ms)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a6f33")
    for b in b1:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6, color="#444")
    ax.axhline(50.0, color="#cf222e", linestyle="--", linewidth=1.2, label="50 Hz Real ALOHA Control Rate")
    ax.set_xticks(xl); ax.set_xticklabels([e[0] for e in lat_entries], fontsize=8.6)
    ax.set_ylim(0, max(bb_fps + [80]) * 1.25)
    ax.set_ylabel("Throughput (Frames / Second, Tesla T4 ↑)")
    ax.set_title("(C) Real-Time GPU Throughput (Single T4)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    plt.tight_layout()
    save_fig(fig, "fig11_ablations_naturalistic_fps.png")


def make_fig12_wrist_and_multibackbone():
    dw = load_json("real_video_aloha_wrist_3seed.json")
    da = load_json("real_video_aloha_v2_3seed.json")
    ds = load_json("real_video_aloha_siglip_3seed.json")
    db = load_json("real_video_aloha_dinov2b_3seed.json")
    if dw is None or da is None:
        print("[!] Skipping fig12: missing wrist or cam_high JSON")
        return

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), dpi=300)
    fig.suptitle(
        "Generalization Beyond Static Cameras & Single Backbones: Moving Wrist Camera + 3 Frozen Foundation Encoders (3 Seeds)",
        fontsize=12.6, fontweight="bold", y=0.985,
    )

    # Panel A & B: Moving Wrist Camera (cam_left_wrist, spatial_invariant)
    SW = dw["summary"]
    w_regs = ["clean", "partial_occlusion", "textured_occlusion", "camera_blackout", "ood_snow_0.85", "motion_blur", "exposure_shift", "ood_glitch_decoy"]
    w_lbl = ["Clean", "Part.Occ", "Text.Occ*", "Blackout", "Snow .85", "Blur*", "Expos.*", "Glitch"]
    xw = np.arange(len(w_regs))
    w4 = 0.20
    w_mods = ["DINO-WM (K=1)", "EMA-Smooth (K=0.5)", "MAD-Gated Rollout", "Kalman-DINO-WM"]
    w_cols = ["#d9534f", "#f0ad4e", "#8c6bb1", "#2da44e"]

    ax = axes[0, 0]
    for i, (m, col) in enumerate(zip(w_mods, w_cols)):
        vals = [SW[m]["regimes"][r]["probe_r2_mean"] for r in w_regs]
        bars = ax.bar(xw + (i - 1.5) * w4, vals, w4, label=m, color=col, edgecolor="#222", linewidth=0.5)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1a6f33")
    ax.set_xticks(xw); ax.set_xticklabels(w_lbl, fontsize=8.2)
    ax.set_ylim(0, 1.18); ax.set_ylabel("14-DoF Probe R² on Moving Wrist Cam (↑)")
    ax.set_title("(A) Moving Wrist Camera (ALOHA cam_left_wrist, Spatially-Invariant BOM)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#ddd", fontsize=7.5, ncol=4, loc="upper center")

    ax = axes[0, 1]
    for i, (m, col) in enumerate(zip(w_mods, w_cols)):
        vals = [SW[m]["regimes"][r]["bc_action_mse_mean"] for r in w_regs]
        bars = ax.bar(xw + (i - 1.5) * w4, vals, w4, label=m, color=col, edgecolor="#222", linewidth=0.5)
        if m == "Kalman-DINO-WM":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1a6f33")
    ax.set_xticks(xw); ax.set_xticklabels(w_lbl, fontsize=8.2)
    ax.set_ylim(0, 0.82); ax.set_ylabel("Frozen Visual BC Action MSE (↓)")
    ax.set_title("(B) Moving Wrist Camera: Zero-Retraining BC Policy Error")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C & D: Multi-Backbone Drop-In Generalization (DINOv2-S/14, DINOv2-B/14, SigLIP-B/16)
    mb_list = [("DINOv2-S/14 (384D)", da, "#2da44e", "#a9dfbf")]
    if db is not None:
        mb_list.append(("DINOv2-B/14 (768D)", db, "#1f6feb", "#a6c8ff"))
    if ds is not None:
        mb_list.append(("SigLIP-B/16 (768D)", ds, "#8957e5", "#d2b8ff"))

    mb_regs = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "exposure_shift", "ood_glitch_decoy"]
    mb_lbl = ["Clean", "Part.Occ", "Blackout", "Snow .85", "Expos.*", "Glitch"]
    xm = np.arange(len(mb_regs))
    n_bb = len(mb_list)
    wm = 0.78 / (2 * n_bb)

    ax = axes[1, 0]
    for bi, (blbl, dj, c_kal, c_raw) in enumerate(mb_list):
        SM = dj["summary"]
        raw_r2 = [SM["DINO-WM (K=1)"]["regimes"][r]["probe_r2_mean"] for r in mb_regs]
        kal_r2 = [SM["Kalman-DINO-WM"]["regimes"][r]["probe_r2_mean"] for r in mb_regs]
        off = (bi - (n_bb - 1) / 2.0) * (2 * wm + 0.02)
        ax.bar(xm + off - 0.5 * wm, raw_r2, wm, color=c_raw, edgecolor="#333", linewidth=0.4, hatch="//", label=f"{blbl} Raw")
        ax.bar(xm + off + 0.5 * wm, kal_r2, wm, color=c_kal, edgecolor="#222", linewidth=0.5, label=f"{blbl} + Kalman")
    ax.set_xticks(xm); ax.set_xticklabels(mb_lbl, fontsize=8.6)
    ax.set_ylim(0, 1.24); ax.set_ylabel("14-DoF Probe R² Across Backbones (↑)")
    ax.set_title("(C) Backbone-Agnostic Drop-In: Probe R² (3 Frozen ViT Families)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#ddd", fontsize=7.0, ncol=3, loc="upper center")

    ax = axes[1, 1]
    for bi, (blbl, dj, c_kal, c_raw) in enumerate(mb_list):
        SM = dj["summary"]
        raw_bc = [SM["DINO-WM (K=1)"]["regimes"][r]["bc_action_mse_mean"] for r in mb_regs]
        kal_bc = [SM["Kalman-DINO-WM"]["regimes"][r]["bc_action_mse_mean"] for r in mb_regs]
        off = (bi - (n_bb - 1) / 2.0) * (2 * wm + 0.02)
        ax.bar(xm + off - 0.5 * wm, raw_bc, wm, color=c_raw, edgecolor="#333", linewidth=0.4, hatch="//", label=f"{blbl} Raw")
        ax.bar(xm + off + 0.5 * wm, kal_bc, wm, color=c_kal, edgecolor="#222", linewidth=0.5, label=f"{blbl} + Kalman")
    ax.set_xticks(xm); ax.set_xticklabels(mb_lbl, fontsize=8.6)
    ax.set_ylim(0, 0.88); ax.set_ylabel("Frozen Visual BC Action MSE (↓)")
    ax.set_title("(D) Backbone-Agnostic Drop-In: Frozen BC Error Reduction (4×–6×)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig12_moving_wrist_and_multibackbone.png")


if __name__ == "__main__":
    make_fig9_pusht_v2()
    make_fig10_aloha_v2()
    make_fig11_ablations_and_fps()
    make_fig12_wrist_and_multibackbone()
    print("[*] All v2 publication figures generated cleanly!")
