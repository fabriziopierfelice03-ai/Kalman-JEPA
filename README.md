<div align="center">

# Kalman-LeJEPA / Kalman-DINO-WM

### Differentiable $O(d_z)$ Joseph-Form Latent Kalman Filtering for Uncertainty-Aware Decoder-Free World Models

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-LaTeX%20Source-b31b1b?style=flat-square)](paper/kalman_lejepa_paper.tex)
[![Zero Pixel Decoder](https://img.shields.io/badge/Decoder--Free-Zero%20Pixel%20Decoder-2ea043?style=flat-square)](#key-contributions)
[![PushT Pareto-Clean](https://img.shields.io/badge/PushT%20Clean%20Tax-0.0%25%20(56.7%25%20vs%2056.7%25)-2ea043?style=flat-square)](#1-official-pusht-v0-manipulation-pareto-clean-drop-in--6-way-ablation)
[![Real-Time GPU](https://img.shields.io/badge/Single%20T4%20GPU-64.7%20FPS%20(%2B4.0ms)-58a6ff?style=flat-square)](#2-real-world-physical-aloha-video-classic--naturalistic-faults-cam_high-3-seeds)
[![Multi-Backbone](https://img.shields.io/badge/Backbones-DINOv2--S%2FB%20%7C%20SigLIP--B-8957e5?style=flat-square)](#3-moving-wrist-cameras--backbone-agnostic-generalization-3-seeds-each)

*A lightweight, backbone-agnostic PyTorch drop-in wrapper (`kalman_jepa`) that equips frozen foundation visual encoders (`DINOv2`, `SigLIP`) and `LeJEPA` world models with principled Bayesian epistemic/aleatoric uncertainty, zero-label occlusion localization, and instant anti-lockout recovery — **zero pixel decoder, zero corruption labels, zero policy retraining**.*

</div>

---

## Live Drop-In Visual Demos (Zero Policy Retraining)

<table>
<tr>
  <td align="center" width="50%">
    <b>Official <code>PushT-v0</code> — 39% Moving Partial Occlusion</b><br/>
    <img src="results/pusht_v2_partial_occlusion.gif" width="100%"/>
    <sub>DINO-WM (K=1): <code>0.0%</code> → <b>Kalman-DINO-WM: <code>36.7%</code> (1.0000 Patch-AUROC)</b></sub>
  </td>
  <td align="center" width="50%">
    <b>Official <code>PushT-v0</code> — Zero-Shot OOD Snow (&sigma;=0.85)</b><br/>
    <img src="results/pusht_v2_ood_snow.gif" width="100%"/>
    <sub>DINO-WM (K=1): <code>0.0%</code> → <b>Kalman-DINO-WM: <code>48.3%</code> (85% clean retention)</b></sub>
  </td>
</tr>
<tr>
  <td align="center" width="50%">
    <b>Real Physical ALOHA (<code>cam_high</code>) — Textured Natural Occlusion</b><br/>
    <img src="results/real_aloha_v2_textured_occlusion.gif" width="100%"/>
    <sub>Real lab camera: 14-DoF Probe R² <code>0.475 → 0.734</code>, BC MSE <code>1.8×</code> lower</sub>
  </td>
  <td align="center" width="50%">
    <b>Real Moving Wrist Camera (<code>ALOHA cam_left_wrist</code>) — OOD Snow</b><br/>
    <img src="results/real_aloha_wrist_ood_snow.gif" width="100%"/>
    <sub>Moving wrist cam (<code>spatial_invariant</code>): R² <code>0.287 → 0.852</code>, BC MSE <code>4.8×</code> lower</sub>
  </td>
</tr>
</table>

---

## 5-Line Drop-In Usage (`kalman_jepa`)

```bash
pip install -e .
```

```python
import torch
from kalman_jepa import FrozenBackboneExtractor, KalmanLatentWrapper

device = torch.device("cuda")
# Works drop-in with "dinov2_vits14" (384D), "dinov2_vitb14" (768D), or "siglip_vitb16" (768D)
backbone = FrozenBackboneExtractor("dinov2_vits14", device=device)
kf = KalmanLatentWrapper(
    token_dim=backbone.token_dim,
    action_dim=14,
    sensor_mode="spatial_invariant",  # "patch_static" | "spatial_invariant" (wrist cam) | "latent_only"
).to(device).eval()

state = kf.init_online_state(batch_size=1, device=device)
tokens, sensor_stats = backbone(rgb_frame)  # rgb_frame: (1, 3, H, W) in [0, 1]
state, filtered_tokens, diag = kf.step_online(state, tokens, sensor_stats, prev_action)
# Feed `filtered_tokens` (exact native shape & scale!) directly into ANY frozen visuomotor policy!
# diag["K_map"] -> live 8x8 Kalman gain map | diag["LocalAnom_map"] -> zero-label 8x8 occlusion heatmap
```

---

## Key Contributions

1. **Geometry-Matched $O(d_z)$ Joseph-Form Latent Kalman Filter:** Factorizes latent position-velocity dynamics into $64 \times D$ independent $2\times 2$ blocks updated via stabilized Joseph covariance equations (`kalman_jepa/filter.py`), adding only **`+4.0 ms`** (**249 FPS** filter / **64.7 FPS** end-to-end on a single Tesla T4, `+0.5 MB` VRAM).
2. **Open-Loop Rollout Innovation MLE:** Resolves the neural fixed-point collapse trap by calibrating observation noise $R_{\text{enc}}$ against blind multi-step open-loop rollouts ($K \equiv 0$) with a self-supervised median error floor — **zero corruption labels or segmentation masks**.
3. **Unified Bayesian Outlier-Mixture (BOM) Gate & Anti-Lockout Guarantee (`kalman_jepa/gating.py`):** Derives effective variance $R^{\text{eff}} = (w_t / R_{\text{base}} + (1-w_t)/R_{\max})^{-1} \le R_{\max}$ analytically from a 2-component Gaussian outlier mixture combining undiluted dynamics NIS with two-sided running-MAD evidence across 3 camera modes (`patch_static`, `spatial_invariant`, `latent_only`), provably preventing post-occlusion lockout.
4. **Pareto-Clean, Moving-Camera & Backbone-Agnostic:** Eliminates clean-regime degradation (`0.0%` tax on PushT), transfers to moving wrist cameras (`cam_left_wrist`), and wraps `DINOv2-S/14`, `DINOv2-B/14`, and non-DINO `SigLIP-B/16` out of the box.

---

## Headline 3-Seed Results (`42, 123, 777`)

### 1. Official `PushT-v0` Manipulation (Pareto-Clean Drop-In & 6-Way Ablation)
*Unmodified `gym_pusht/PushT-v0` + frozen Meta `DINOv2 ViT-S/14` + real human demos (`lerobot/pusht`) + shared frozen 1D-UNet Rectified Flow Policy (**zero policy retraining**, 60 live episodes/regime).*

| Front-End (Frozen Policy) | **Clean** | **Partial Occ. (39%)** | **Blackout (1.6s)** | **OOD Snow (0.85)** | **Glitch Decoy (12f)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DINO-WM (K=1)` | `56.7%` (`0.69`) | `0.0%` (`0.11`) | `0.0%` (`0.28`) | `0.0%` (`0.18`) | `8.3%` (`0.48`) |
| `EMA-Smooth (K=0.5)` | `61.7%` (`0.71`) | `0.0%` (`0.13`) | `1.7%` (`0.26`) | `0.0%` (`0.16`) | `21.7%` (`0.53`) |
| `MAD-Gated Hold` | `36.7%` (`0.50`) | `10.0%` (`0.40`) | `11.7%` (`0.37`) | `15.0%` (`0.38`) | `1.7%` (`0.27`) |
| `MAD-Gated Rollout` | `20.0%` (`0.41`) | `21.7%` (`0.45`) | `25.0%` (`0.51`) | `21.7%` (`0.44`) | `3.3%` (`0.26`) |
| **`Kalman (NIS-Only, 0 pixel stats)`** | **`58.3%`** (`0.70`) | `0.0%` (`0.24`) | **`58.3%`** (`0.76`) | `20.0%` (`0.56`) | **`15.0%`** (`0.53`) |
| **`Kalman-DINO-WM (Full BOM)`** | **`56.7%`** (**`0.71`**) | **`36.7%`** (**`0.65`**) | **`50.0%`** (`0.71`) | **`48.3%`** (**`0.71`**) | `11.7%` (`0.38`) |

*(Entries: Official Success Rate ≥ 0.90 IoU and Mean Max Coverage in parentheses. `Kalman-DINO-WM` achieves `1.0000` Local Patch-AUROC on Partial Occ., Blackout, and Snow with `0.0%` clean tax.)*

<p align="center">
  <img src="paper/figures/fig9_dropin_kalman_dinov2_pusht.png" width="96%"/>
</p>

---

### 2. Real-World Physical ALOHA Video: Classic + Naturalistic Faults (`cam_high`, 3 Seeds)
*100% real physical bimanual ALOHA camera footage (`lerobot/aloha_static_cups_open`), 40 train / 10 unseen test episodes, pure 14-DoF action conditioning (zero proprioception leak, zero retraining of frozen 14-DoF Probe & Visual BC Policy).*

| Real Camera Regime | `DINO-WM (K=1)` (R² / BC MSE) | `MAD-Rollout` (R² / BC MSE) | `Kalman NIS-Only` (R² / BC MSE) | **`Kalman-DINO-WM (BOM)` (R² / BC MSE)** |
| :--- | :---: | :---: | :---: | :---: |
| **Clean Real Cam** | `0.927 / 0.101` | `0.919 / 0.104` | **`0.928 / 0.101`** | `0.926 / 0.102` |
| **Partial Occ. (39%)** | `0.083 / 0.598` | `0.881 / 0.120` | `0.383 / 0.423` | **`0.900 / 0.115`** (`5.2×`) |
| **Textured Occ.\* (39% real)** | `0.475 / 0.436` | **`0.760 / 0.225`** | `0.520 / 0.415` | `0.734 / 0.245` (`1.8×`) |
| **Blackout (1.0s)** | `0.281 / 0.601` | `0.888 / 0.123` | `0.848 / 0.157` | **`0.902 / 0.116`** (`5.2×`) |
| **OOD Snow 0.85 (0-Shot)** | `0.309 / 0.711` | `0.888 / 0.123` | `0.628 / 0.394` | **`0.902 / 0.117`** (`6.1×`) |
| **Motion Blur\* (15 px)** | `0.712 / 0.460` | `0.728 / 0.419` | `0.760 / 0.380` | **`0.773 / 0.359`** |
| **Exposure Shift\* (Glare/Dim)** | `0.839 / 0.235` | `0.888 / 0.123` | `0.864 / 0.175` | **`0.903 / 0.116`** (`2.0×`) |
| **Glitch Decoy (12f real)** | `0.039 / 0.535` | `0.139 / 0.554` | **`0.685`** `/ 0.251` | `0.659 /` **`0.250`** (`2.1×`) |

<p align="center">
  <img src="paper/figures/fig11_ablations_naturalistic_fps.png" width="96%"/>
</p>

---

### 3. Moving Wrist Cameras & Backbone-Agnostic Generalization (3 Seeds Each)

| Camera / Foundation Backbone | Front-End | **Clean** | **Partial Occ.** | **Blackout** | **OOD Snow .85** | **Exposure\*** | **Glitch Decoy** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Moving Wrist Cam** (`cam_left_wrist`, 384D) | Raw / **+Kalman** | `0.862` → **`0.866`** | `0.655` → **`0.857`** | `0.202` → **`0.852`** | `0.287` → **`0.852`** | `0.809` → **`0.839`** | `0.000` → **`0.700`** |
| **DINOv2 ViT-S/14** (22M, 384D) | Raw / **+Kalman** | `0.927` → `0.926` | `0.083` → **`0.900`** | `0.281` → **`0.902`** | `0.309` → **`0.902`** | `0.839` → **`0.903`** | `0.039` → **`0.659`** |
| **DINOv2 ViT-B/14** (86M, 768D) | Raw / **+Kalman** | `0.929` → `0.924` | `0.235` → **`0.818`** | `0.185` → **`0.874`** | `-0.064` → **`0.874`** | `0.783` → **`0.885`** | `0.036` → **`0.504`** |
| **SigLIP ViT-B/16** (86M, 768D, Non-DINO) | Raw / **+Kalman** | `0.901` → **`0.902`** | `-0.196` → **`0.712`** | `-0.066` → **`0.829`** | `0.378` → **`0.846`** | `0.723` → **`0.852`** | `0.025` → **`0.575`** |

<p align="center">
  <img src="paper/figures/fig12_moving_wrist_and_multibackbone.png" width="96%"/>
</p>

---

## Repository Structure & Reproduction

```text
Kalman-JEPA/
├── kalman_jepa/                # Reusable drop-in PyTorch package (`pip install -e .`)
│   ├── filter.py               # O(d) Joseph-form 2x2 latent Kalman wrapper & baselines
│   ├── gating.py               # Unified Bayesian Outlier-Mixture (BOM) gate (3 camera modes)
│   ├── backbones.py            # Frozen ViT extractors (DINOv2-S/14, DINOv2-B/14, SigLIP-B/16)
│   ├── predictors.py           # Action-conditioned Spatial ViT residual dynamics predictor
│   └── sigreg.py               # Sketched Isotropic Gaussian Regularization (SIGReg)
├── benchmarks/
│   ├── pusht/                  # Official gym_pusht/PushT-v0 drop-in manipulation & 6-way ablation
│   ├── aloha_real_video/       # Real Stanford ALOHA 14-DoF overhead & moving wrist camera suite
│   ├── mujoco/                 # MuJoCo continuous control (V-JEPA / LeWM / Dreamer / Kalman)
│   └── diagnostic_2d/          # Controlled 2-Ball collisions, Moving MNIST-64 & Action-64 ablations
├── scripts/                    # Figure generation, result tables, GIF rendering & LaTeX audit
├── tests/                      # Unit tests (SPD Joseph stability, BOM gate, SIGReg, backbones)
├── paper/                      # LaTeX manuscript, BibTeX references & 12 figures (300 DPI)
├── docs/                       # Mathematical handbook (`MATH_HANDBOOK.md` / `.pdf`)
└── results/                    # Verified 3-seed JSON benchmark logs & visual demos
```

### Quick Reproduction
- **PushT Drop-In 384D + 6-way ablation:**
  ```bash
  python benchmarks/pusht/run_pusht_proprio_benchmark.py --use-v2-bom --run-ablations
  ```
- **Real ALOHA (static `cam_high`, moving `cam_left_wrist`, multi-backbone `dinov2_vits14` / `dinov2_vitb14` / `siglip_vitb16`):**
  ```bash
  python benchmarks/aloha_real_video/run_real_video_benchmark.py --camera cam_high --backbone dinov2_vits14 --regimes full8 --run-ablations --bench-latency
  ```
- **MuJoCo Continuous Control:**
  ```bash
  python benchmarks/mujoco/run_vjepa_mujoco_benchmark.py
  ```
- **Unit Tests & Paper Audit:**
  ```bash
  pytest -v
  python scripts/validate_paper.py
  ```

---

## Citation

If you find `kalman_jepa` or this paper useful in your research, please cite:

```bibtex
@article{pierfelice2026kalmanlejepa,
  title   = {Kalman-LeJEPA: Differentiable Latent Kalman Filtering for Uncertainty-Aware World Models Without Pixel Decoders},
  author  = {Fabrizio Pierfelice},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
