"""
make_demo_gif.py — Generates an animated side-by-side GIF of REAL trained models
(Robust Kalman-LeJEPA vs GRU-LeJEPA vs LeJEPA) across Wall Occlusion, 10-Frame Blackout,
and Zero-Shot OOD Snow (sigma=0.85) -> results/kalman_jepa_demo.gif
"""

import base64
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACE_PATH = os.environ.get("KALMAN_JEPA_TRACES", os.path.join(ROOT_DIR, "results", "demo_traces.json"))
OUT_GIF = os.path.join(ROOT_DIR, "results", "kalman_jepa_demo.gif")

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"


def render_gif():
    data = json.load(open(TRACE_PATH, "r"))
    pil_frames = []

    regimes = [
        ("wall_occlusion", "REGIME 1: Central Wall Occlusion"),
        ("random_blackout", "REGIME 2: 10-Frame Total Camera Blackout"),
        ("ood_sensor_noise", "REGIME 3: Zero-Shot OOD Snow (sigma = 0.85)"),
    ]

    for rkey, rtitle in regimes:
        tr = data[rkey]
        raw = np.frombuffer(base64.b64decode(tr["frames_b64"]), dtype=np.uint8).reshape(36, 32, 32)
        T = 36
        # Show frames 2..35 (after initial 2-frame lock)
        for t in range(2, T):
            fig = plt.figure(figsize=(10.4, 4.3), facecolor=BG, dpi=110)
            gs = fig.add_gridspec(2, 3, height_ratios=[2.3, 1.0], width_ratios=[1.0, 1.15, 1.15], hspace=0.35, wspace=0.25)

            # Left: Actual 32x32 Camera Feed seen by CNN
            ax0 = fig.add_subplot(gs[0, 0])
            ax0.set_facecolor("#000000")
            ax0.imshow(raw[t], cmap="gray", vmin=0, vmax=255, origin="upper", interpolation="nearest")
            if rkey == "wall_occlusion":
                ax0.add_patch(Rectangle((9.5, -0.5), 12.0, 32.0, fill=False, edgecolor="#f85149", linestyle="--", linewidth=1.2))
            status = "OCCLUDED / OOD!" if tr["occ"][t] else "VISIBLE"
            scol = "#ff7b72" if tr["occ"][t] else "#3fb950"
            ax0.set_title(f"Camera Input (32x32)\nt={t:02d} [{status}]", color=scol, fontsize=9.5, fontweight="bold")
            ax0.set_xticks([]); ax0.set_yticks([])

            # Middle: Latent World Belief (True vs LeJEPA vs GRU vs Robust Kalman + P-halo!)
            ax1 = fig.add_subplot(gs[0, 1])
            ax1.set_facecolor(PANEL)
            if rkey == "wall_occlusion":
                ax1.axvspan(10, 22, color="#f85149", alpha=0.14)
            t0 = max(2, t - 10)
            ax1.plot(tr["xt"][t0:t+1], tr["yt"][t0:t+1], color="#ffffff", linewidth=1.6, alpha=0.55)
            ax1.plot(tr["xk"][t0:t+1], tr["yk"][t0:t+1], color="#3fb950", linewidth=2.0, alpha=0.85)
            ax1.plot(tr["xg"][t0:t+1], tr["yg"][t0:t+1], color="#d29922", linewidth=1.3, linestyle="--", alpha=0.75)

            # Kalman uncertainty halo proportional to sqrt(Tr P)
            rad = float(np.clip(np.sqrt(max(tr["P"][t], 0.1)) * 2.2, 1.2, 6.5))
            ax1.add_patch(Circle((tr["xk"][t], tr["yk"][t]), rad, facecolor="#3fb950", alpha=0.18, edgecolor="#3fb950", linewidth=1.2, linestyle=":"))

            ax1.scatter([tr["xt"][t]], [tr["yt"][t]], s=75, color="#ffffff", edgecolor="#0d1117", zorder=8, label="True Ball")
            ax1.scatter([tr["xl"][t]], [tr["yl"][t]], s=52, marker="x", color="#f85149", linewidths=2.0, zorder=9, label=f"LeJEPA ({tr['el'][t]:.1f}px)")
            ax1.scatter([tr["xg"][t]], [tr["yg"][t]], s=52, marker="^", color="#d29922", zorder=9, label=f"GRU k=8 ({tr['eg'][t]:.1f}px)")
            ax1.scatter([tr["xk"][t]], [tr["yk"][t]], s=65, color="#3fb950", edgecolor="#0d1117", zorder=10, label=f"Kalman ({tr['ek'][t]:.1f}px)")

            ax1.set_xlim(0, 32); ax1.set_ylim(32, 0)
            ax1.set_title("Latent State + Kalman Uncertainty Halo", color=TEXT, fontsize=9.5, fontweight="bold")
            ax1.tick_params(colors=TEXT, labelsize=7.5)
            ax1.grid(True, color=GRID, alpha=0.35, linewidth=0.6)
            ax1.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.0, loc="lower left")

            # Right: Live Emergent Kalman Gain K_t & Noise R_t
            ax2 = fig.add_subplot(gs[0, 2])
            ax2.set_facecolor(PANEL)
            ts = np.arange(T)
            occ_arr = np.array(tr["occ"])
            ax2.fill_between(ts, 0, 1.05, where=(occ_arr > 0.5), color="#f85149", alpha=0.14)
            ax2.plot(ts[:t+1], tr["K"][:t+1], color="#58a6ff", linewidth=2.2, label="Kalman Gain K_t")
            p_norm = np.array(tr["P"]) / max(2.2, max(tr["P"]))
            ax2.plot(ts[:t+1], p_norm[:t+1], color="#3fb950", linewidth=2.0, linestyle="--", label="Uncertainty Tr(P) (norm)")
            ax2.axvline(t, color="#ffffff", linestyle=":", linewidth=1.0, alpha=0.7)
            ax2.set_xlim(0, T - 1); ax2.set_ylim(0, 1.08)
            ax2.set_title(f"Emergent Gating (Zero Labels!)\nR={tr['R'][t]:.2f} | K={tr['K'][t]:.2f} | Tr(P)={tr['P'][t]:.2f}", color=TEXT, fontsize=9.0, fontweight="bold")
            ax2.tick_params(colors=TEXT, labelsize=7.5)
            ax2.grid(True, color=GRID, alpha=0.35, linewidth=0.6)
            ax2.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.2, loc="upper right")

            # Bottom wide strip: Pixel Error timeline
            ax3 = fig.add_subplot(gs[1, :])
            ax3.set_facecolor(PANEL)
            ax3.fill_between(ts, 0, 24, where=(occ_arr > 0.5), color="#f85149", alpha=0.14)
            ax3.plot(ts[:t+1], tr["el"][:t+1], color="#f85149", linewidth=1.4, alpha=0.8, label="LeJEPA")
            ax3.plot(ts[:t+1], tr["eg"][:t+1], color="#d29922", linewidth=1.6, alpha=0.85, label="GRU-LeJEPA (k=8)")
            ax3.plot(ts[:t+1], tr["ek"][:t+1], color="#3fb950", linewidth=2.3, label="Robust Kalman-LeJEPA (Ours)")
            ax3.axvline(t, color="#ffffff", linestyle=":", linewidth=1.0, alpha=0.7)
            ax3.set_xlim(0, T - 1); ax3.set_ylim(0, max(14.0, min(25.0, max(tr["eg"] + tr["el"]) * 1.1)))
            ax3.set_ylabel("Error (px)", color=TEXT, fontsize=8.0)
            ax3.set_xlabel("Frame t", color=TEXT, fontsize=8.0)
            ax3.tick_params(colors=TEXT, labelsize=7.5)
            ax3.grid(True, color=GRID, alpha=0.35, linewidth=0.6)
            ax3.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.5, loc="upper left", ncol=3)

            fig.suptitle(f"Kalman-LeJEPA Live Rollout — {rtitle}", color=TEXT, fontsize=11.0, fontweight="bold", y=0.98)
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            pil_frames.append(Image.fromarray(buf))
            plt.close(fig)

    pil_frames[0].save(OUT_GIF, save_all=True, append_images=pil_frames[1:], duration=150, loop=0, optimize=True)
    print(f"[*] Saved animated demo GIF ({len(pil_frames)} frames) -> {OUT_GIF} ({os.path.getsize(OUT_GIF)/1024:.0f} KB)")


if __name__ == "__main__":
    render_gif()
