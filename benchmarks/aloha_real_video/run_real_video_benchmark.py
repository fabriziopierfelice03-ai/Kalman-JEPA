"""
run_real_video_benchmark.py — REAL-WORLD PHYSICAL ROBOT RGB VIDEO VALIDATION (v2):
  Backbone-Agnostic Drop-In Latent Kalman Filter (`KalmanLatentWrapper` with Bayesian Outlier-Mixture)
  on Official HuggingFace `lerobot/aloha_static_cups_open` (14-DoF Bimanual ALOHA Physical Robot).

Supports:
  - Cameras      : cam_high (static overhead), cam_left_wrist / cam_right_wrist (moving wrist!), cam_low
  - Backbones    : dinov2_vits14 (384D), dinov2_vitb14 (768D), siglip_vitb16 (768D)
  - Sensor modes : patch_static, spatial_invariant (moving cameras), latent_only (zero pixel stats!)
  - Regimes      : core5 + naturalistic (textured_occlusion, motion_blur, exposure_shift)
  - Ablations    : 6-way component isolation (DINO-WM, EMA, MAD-Hold, MAD-Rollout, Kalman NIS-Only, Kalman Full)
  - Profiling    : Exact GPU inference latency (ms/frame, FPS) & peak VRAM benchmark
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
OUT_DIR = os.path.join(ROOT_DIR, "results")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

from kalman_jepa import (
    BACKBONE_SPECS,
    EMASmoothBaseline,
    FrozenBackboneExtractor,
    GatedHoldBaseline,
    GatedRolloutBaseline,
    KalmanLatentWrapper,
    KalmanNISOnlyView,
    PassthroughBaseline,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def compute_r2(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2)
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


# ==============================================================================
# 1. REAL-VIDEO CORRUPTION PROTOCOL (5 CLASSIC + 3 NATURALISTIC ZERO-SHOT!)
# ==============================================================================
def corrupt_real_frame(
    hwc_u8: np.ndarray,
    regime: str,
    t: int,
    rng: np.random.Generator,
    decoy_bank: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool, np.ndarray]:
    H, W, _ = hwc_u8.shape
    mask = np.zeros((8, 8), dtype=np.int32)
    if regime == "clean":
        return hwc_u8.copy(), False, mask.reshape(-1)

    if regime == "partial_occlusion":
        if t >= 8 and ((t - 8) % 28) < 20:
            out = hwc_u8.copy()
            phase = ((t - 8) // 28) % 3
            if phase == 0:
                r0, r1, c0, c1 = 1, 6, 1, 6
            elif phase == 1:
                r0, r1, c0, c1 = 2, 7, 2, 7
            else:
                r0, r1, c0, c1 = 1, 6, 3, 8
            y0, y1 = r0 * H // 8, r1 * H // 8
            x0, x1 = c0 * W // 8, c1 * W // 8
            out[y0:y1, x0:x1, :] = rng.integers(18, 42, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)
            mask[r0:r1, c0:c1] = 1
            return out, True, mask.reshape(-1)
        return hwc_u8.copy(), False, mask.reshape(-1)

    if regime == "textured_occlusion":
        if t >= 8 and ((t - 8) % 28) < 20 and decoy_bank is not None and len(decoy_bank) > 0:
            out = hwc_u8.copy()
            phase = ((t - 8) // 28) % 3
            if phase == 0:
                r0, r1, c0, c1 = 1, 6, 1, 6
            elif phase == 1:
                r0, r1, c0, c1 = 2, 7, 2, 7
            else:
                r0, r1, c0, c1 = 1, 6, 3, 8
            y0, y1 = r0 * H // 8, r1 * H // 8
            x0, x1 = c0 * W // 8, c1 * W // 8
            # 180-deg rotated real ALOHA scene pasted as a textured natural occluder (real edges & textures!)
            src = decoy_bank[int((phase * 97 + ((t - 8) // 28) * 31) % len(decoy_bank))]
            src_rot = src[::-1, ::-1, :]
            out[y0:y1, x0:x1, :] = src_rot[y0:y1, x0:x1, :]
            mask[r0:r1, c0:c1] = 1
            return out, True, mask.reshape(-1)
        return hwc_u8.copy(), False, mask.reshape(-1)

    if regime == "camera_blackout":
        if t >= 10 and ((t - 10) % 32) < 16:
            blk = rng.integers(0, 6, size=hwc_u8.shape, dtype=np.uint8)
            mask[:, :] = 1
            return blk, True, mask.reshape(-1)
        return hwc_u8.copy(), False, mask.reshape(-1)

    if regime == "ood_snow_0.85":
        if t >= 10 and ((t - 10) % 32) < 16:
            f = hwc_u8.astype(np.float32) / 255.0
            noisy = np.clip(f + rng.normal(0.0, 0.85, size=f.shape).astype(np.float32), 0.0, 1.0)
            mask[:, :] = 1
            return np.rint(noisy * 255.0).astype(np.uint8), True, mask.reshape(-1)
        return hwc_u8.copy(), False, mask.reshape(-1)

    if regime == "motion_blur":
        if t >= 10 and ((t - 10) % 32) < 16:
            import cv2
            ksize = 15
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            kernel[ksize // 2, :] = 1.0 / ksize
            blurred = cv2.filter2D(hwc_u8, -1, kernel)
            mask[:, :] = 1
            return blurred, True, mask.reshape(-1)
        return hwc_u8.copy(), False, mask.reshape(-1)

    if regime == "exposure_shift":
        if t >= 10 and ((t - 10) % 32) < 16:
            burst_id = (t - 10) // 32
            f = hwc_u8.astype(np.float32) / 255.0
            if burst_id % 2 == 0:
                shifted = np.clip(f * 2.5 + 0.35, 0.0, 1.0)  # sudden over-exposure / glare
            else:
                shifted = np.clip(f * 0.20, 0.0, 1.0)        # sudden under-exposure / shadow drop
            mask[:, :] = 1
            return np.rint(shifted * 255.0).astype(np.uint8), True, mask.reshape(-1)
        return hwc_u8.copy(), False, mask.reshape(-1)

    if regime == "ood_glitch_decoy":
        if t >= 10 and ((t - 10) % 28) < 12 and decoy_bank is not None and len(decoy_bank) > 0:
            burst_id = (t - 10) // 28
            idx = int((burst_id * 173 + t * 7) % len(decoy_bank))
            mask[:, :] = 1
            return decoy_bank[idx].copy(), True, mask.reshape(-1)
        return hwc_u8.copy(), False, mask.reshape(-1)

    return hwc_u8.copy(), False, mask.reshape(-1)


def _inject_unlabeled_train_corruption(ep_frames_hwc: np.ndarray, rng: np.random.Generator):
    """Unlabeled self-supervised training bursts (ZERO labels; NEVER snow 0.85, glitch, textured, blur, exposure!)."""
    T, H, W, _ = ep_frames_hwc.shape
    if T < 30:
        return
    for _ in range(2):
        p = rng.random()
        if p < 0.16:
            dur = int(rng.integers(6, 13))
            t0 = int(rng.integers(6, max(7, T - dur - 4)))
            ep_frames_hwc[t0 : t0 + dur] = rng.integers(0, 6, size=(dur, H, W, 3), dtype=np.uint8)
        elif p < 0.36:
            dur = int(rng.integers(8, 16))
            t0 = int(rng.integers(6, max(7, T - dur - 4)))
            r0 = int(rng.integers(0, 4))
            c0 = int(rng.integers(0, 4))
            rh = int(rng.integers(3, 6))
            cw = int(rng.integers(3, 6))
            y0, y1 = r0 * H // 8, min(H, (r0 + rh) * H // 8)
            x0, x1 = c0 * W // 8, min(W, (c0 + cw) * W // 8)
            lo = int(rng.integers(10, 45))
            ep_frames_hwc[t0 : t0 + dur, y0:y1, x0:x1, :] = rng.integers(
                lo, lo + 25, size=(dur, y1 - y0, x1 - x0, 3), dtype=np.uint8
            )
        elif p < 0.46:
            dur = int(rng.integers(6, 13))
            t0 = int(rng.integers(6, max(7, T - dur - 4)))
            sig = float(rng.uniform(0.18, 0.34))
            sub = ep_frames_hwc[t0 : t0 + dur].astype(np.float32) / 255.0
            sub = np.clip(sub + rng.normal(0.0, sig, size=sub.shape).astype(np.float32), 0.0, 1.0)
            ep_frames_hwc[t0 : t0 + dur] = np.rint(sub * 255.0).astype(np.uint8)


# ==============================================================================
# 2. LOAD OFFICIAL REAL-WORLD PHYSICAL ROBOT `lerobot/aloha_static_cups_open`
# ==============================================================================
def decode_video_strided_224(mp4_path: str, keep_indices_set: set, total_rows: int) -> np.ndarray:
    import cv2
    frames_out: List[np.ndarray] = []
    used_backend = "av"
    try:
        import av
        container = av.open(mp4_path)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        idx = 0
        for frame in container.decode(video=0):
            if idx >= total_rows:
                break
            if idx in keep_indices_set:
                rgb = frame.to_ndarray(format="rgb24")
                rgb224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                frames_out.append(rgb224)
            idx += 1
        container.close()
    except Exception as e:
        print(f"  [!] PyAV decode fallback to cv2 ({e})", flush=True)
        used_backend = "cv2"
        frames_out = []
        cap = cv2.VideoCapture(mp4_path)
        idx = 0
        while idx < total_rows:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in keep_indices_set:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                frames_out.append(rgb224)
            idx += 1
        cap.release()
    print(f"  [Video Decode | {used_backend}] Decoded {len(frames_out):,} strided 224x224 real RGB frames", flush=True)
    return np.stack(frames_out, axis=0)


def encode_frames_backbone(
    arr_hwc: np.ndarray, ext: FrozenBackboneExtractor, device: torch.device, bs: int = 128
) -> Tuple[np.ndarray, np.ndarray]:
    N = len(arr_hwc)
    D = ext.token_dim
    d_out = np.zeros((N, 64, D), dtype=np.float16)
    s_out = np.zeros((N, 64, 12), dtype=np.float32)
    for i in range(0, N, bs):
        bx = torch.from_numpy(arr_hwc[i : i + bs]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        df, st = ext(bx)
        d_out[i : i + bs] = df.cpu().half().numpy()
        s_out[i : i + bs] = st.cpu().float().numpy()
    return d_out, s_out


def load_real_aloha_dataset(
    ext: FrozenBackboneExtractor,
    device: torch.device,
    camera: str = "cam_high",
    stride: int = 3,
    n_train_eps: int = 40,
) -> Dict[str, Any]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo_id = "lerobot/aloha_static_cups_open"
    t0 = time.time()
    pq_path = hf_hub_download(repo_id, "data/chunk-000/file-000.parquet", repo_type="dataset")
    mp4_path = hf_hub_download(
        repo_id, f"videos/observation.images.{camera}/chunk-000/file-000.mp4", repo_type="dataset"
    )

    tab = pq.read_table(pq_path)
    states_raw = np.stack(tab["observation.state"].to_pylist()).astype(np.float32)
    actions_raw = np.stack(tab["action"].to_pylist()).astype(np.float32)
    ep_raw = np.array(tab["episode_index"].to_pylist(), dtype=np.int32)
    n_eps = int(ep_raw.max()) + 1
    total_raw = len(ep_raw)

    keep_indices: List[int] = []
    ep_bounds: List[Tuple[int, int]] = []
    cur = 0
    for e in range(n_eps):
        ids = np.where(ep_raw == e)[0]
        sub = ids[::stride]
        keep_indices.extend(sub.tolist())
        ep_bounds.append((cur, cur + len(sub)))
        cur += len(sub)

    keep_arr = np.array(keep_indices, dtype=np.int64)
    frames_clean = decode_video_strided_224(mp4_path, set(keep_indices), total_raw)
    if len(frames_clean) != len(keep_arr):
        m = min(len(frames_clean), len(keep_arr))
        frames_clean = frames_clean[:m]
        keep_arr = keep_arr[:m]
        ep_bounds = [(s0, min(s1, m)) for (s0, s1) in ep_bounds if s0 < m]
        n_eps = len(ep_bounds)

    states = states_raw[keep_arr]
    actions = actions_raw[keep_arr]

    # For single-arm wrist cameras, evaluate both all 14 joints and arm-relevant joints seamlessly
    tr_end = ep_bounds[n_train_eps - 1][1]
    q_mu = states[:tr_end].mean(axis=0)
    q_std = np.maximum(states[:tr_end].std(axis=0), 0.05)
    a_mu = actions[:tr_end].mean(axis=0)
    a_std = np.maximum(actions[:tr_end].std(axis=0), 0.05)

    q_norm = ((states - q_mu) / q_std).astype(np.float32)
    a_norm = ((actions - a_mu) / a_std).astype(np.float32)

    frames_wm = frames_clean[:tr_end].copy()
    rng_c = np.random.default_rng(2026)
    for e in range(n_train_eps):
        s0, s1 = ep_bounds[e]
        _inject_unlabeled_train_corruption(frames_wm[s0:s1], rng_c)

    t1 = time.time()
    clean_toks, clean_stats = encode_frames_backbone(frames_clean, ext, device)
    wm_toks_tr, wm_stats_tr = encode_frames_backbone(frames_wm, ext, device)

    D = ext.token_dim
    sample_cl = torch.from_numpy(clean_toks[:tr_end:2]).float().reshape(-1, D)
    tok_mu = sample_cl.mean(dim=0)
    tok_std = sample_cl.std(dim=0).clamp(min=0.1)

    decoy_bank = frames_clean[:tr_end:12].copy()
    print(
        f"[Data | {repo_id} | {camera} | {ext.display_name}] {n_eps} eps ({len(frames_clean):,} frames @ {50.0/stride:.1f}Hz, "
        f"train={n_train_eps}, test={n_eps-n_train_eps}) decoded in {t1-t0:.1f}s | encoded in {time.time()-t1:.1f}s",
        flush=True,
    )
    return {
        "repo_id": repo_id,
        "camera": camera,
        "token_dim": D,
        "fps_effective": round(50.0 / stride, 2),
        "n_eps": n_eps,
        "n_train_eps": n_train_eps,
        "frames_clean": frames_clean,
        "clean_toks": torch.from_numpy(clean_toks),
        "clean_stats": torch.from_numpy(clean_stats),
        "wm_toks_tr": torch.from_numpy(wm_toks_tr),
        "wm_stats_tr": torch.from_numpy(wm_stats_tr),
        "tok_mu": tok_mu,
        "tok_std": tok_std,
        "states_raw": states,
        "actions_raw": actions,
        "q_mu": q_mu,
        "q_std": q_std,
        "a_mu": a_mu,
        "a_std": a_std,
        "q_norm": torch.from_numpy(q_norm),
        "a_norm": torch.from_numpy(a_norm),
        "ep_bounds": ep_bounds,
        "decoy_bank": decoy_bank,
    }


# ==============================================================================
# 3. FROZEN CLEAN-TRAINED DOWNSTREAM EVALUATORS (STATE PROBE + ACTION-CHUNK BC)
# ==============================================================================
class SpatialJointStateProbe(nn.Module):
    def __init__(self, d_in: int = 384, out_dim: int = 14):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(d_in, 128, kernel_size=3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 16, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, out_dim),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        g = f.reshape(f.shape[0], 8, 8, -1).permute(0, 3, 1, 2)
        return self.net(g)


class VisualActionChunkBCPolicy(nn.Module):
    def __init__(self, d_in: int = 384, act_dim: int = 14, horizon: int = 8):
        super().__init__()
        self.act_dim = act_dim
        self.horizon = horizon
        self.vis = nn.Sequential(
            nn.Conv2d(d_in, 128, kernel_size=3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 16, 256), nn.LayerNorm(256), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(512, 384), nn.LayerNorm(384), nn.GELU(),
            nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, horizon * act_dim),
        )

    def _enc(self, f: torch.Tensor) -> torch.Tensor:
        g = f.reshape(f.shape[0], 8, 8, -1).permute(0, 3, 1, 2)
        return self.vis(g)

    def forward(self, f_prev: torch.Tensor, f_cur: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self._enc(f_prev), self._enc(f_cur)], dim=-1)
        return self.head(h).reshape(f_cur.shape[0], self.horizon, self.act_dim)


def train_frozen_evaluators(
    ds: Dict[str, Any], device: torch.device, seed: int = 42, probe_steps: int = 1600, bc_steps: int = 2400
) -> Tuple[nn.Module, nn.Module]:
    set_seed(seed)
    t0 = time.time()
    D = ds["token_dim"]
    n_tr = ds["n_train_eps"]
    tr_end = ds["ep_bounds"][n_tr - 1][1]
    F_tr = ds["clean_toks"][:tr_end].to(device)
    Q_tr = ds["q_norm"][:tr_end].to(device)
    A_tr = ds["a_norm"][:tr_end].to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"
    scaler_p = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    probe = SpatialJointStateProbe(D, 14).to(device)
    opt_p = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=probe_steps, eta_min=5e-5)
    probe.train()
    for _ in range(probe_steps):
        idx = torch.randint(0, tr_end, (128,), device=device)
        opt_p.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss_p = F.mse_loss(probe(F_tr[idx].float()), Q_tr[idx])
        scaler_p.scale(loss_p).backward()
        scaler_p.step(opt_p)
        scaler_p.update()
        sch_p.step()
    probe.eval()

    H = 8
    v_idx = []
    for e in range(n_tr):
        s0, s1 = ds["ep_bounds"][e]
        for t in range(s0 + 1, s1 - H):
            v_idx.append(t)
    v_idx_t = torch.tensor(v_idx, dtype=torch.long, device=device)
    offs = torch.arange(H, device=device)

    scaler_b = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    bc = VisualActionChunkBCPolicy(D, 14, H).to(device)
    opt_b = torch.optim.AdamW(bc.parameters(), lr=8e-4, weight_decay=1e-4)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=bc_steps, eta_min=3e-5)
    bc.train()
    for _ in range(bc_steps):
        sel = v_idx_t[torch.randint(0, len(v_idx_t), (128,), device=device)]
        opt_b.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred_a = bc(F_tr[sel - 1].float(), F_tr[sel].float())
            tgt_a = A_tr[sel[:, None] + offs[None, :]]
            loss_b = F.mse_loss(pred_a, tgt_a)
        scaler_b.scale(loss_b).backward()
        scaler_b.step(opt_b)
        scaler_b.update()
        sch_b.step()
    bc.eval()

    print(
        f"  [Frozen Evaluators | D={D}] Probe ({probe_steps}s, mse={loss_p.item():.4f}) + "
        f"BC ({bc_steps}s, mse={loss_b.item():.4f}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return probe, bc


def train_kalman_real(
    model: KalmanLatentWrapper,
    ds: Dict[str, Any],
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 24,
    seq_chunk: int = 20,
    lr: float = 8e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    model = model.to(device)
    model.set_token_norm(ds["tok_mu"].to(device), ds["tok_std"].to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    starts = []
    for e in range(ds["n_train_eps"]):
        s0, s1 = ds["ep_bounds"][e]
        if s1 - s0 >= seq_chunk + 2:
            for t in range(s0, s1 - seq_chunk):
                starts.append(t)
    starts_np = np.array(starts, dtype=np.int64)
    offs = np.arange(seq_chunk, dtype=np.int64)

    D_all = ds["wm_toks_tr"]
    S_all = ds["wm_stats_tr"]
    U_all = ds["a_norm"]  # Pure 14-DoF motor action conditioning (ZERO proprioception leak!)

    t0 = time.time()
    model.train()
    acc: Dict[str, float] = {}
    cnt = 0
    last = {}

    for s in range(1, steps + 1):
        sel = starts_np[np.random.randint(0, len(starts_np), size=batch_size)]
        idx = sel[:, None] + offs[None, :]
        bd = D_all[idx].to(device, non_blocking=True).float()
        bs_st = S_all[idx].to(device, non_blocking=True).float()
        bu = U_all[idx].to(device, non_blocking=True).float()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss, st = model.compute_loss(bd, bs_st, bu)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        for k, v in st.items():
            acc[k] = acc.get(k, 0.0) + v
        cnt += 1
        if s % 300 == 0 or s == steps:
            last = {k: v / max(1, cnt) for k, v in acc.items()}
            print(
                f"  [WM Kalman-{model.token_dim}D | {ds['camera']} | {model.gate.sensor_mode}] "
                f"step {s:4d}/{steps} ({time.time()-t0:5.1f}s) | pred={last['pred']:.3f} roll={last['roll']:.3f} "
                f"| R={last['R']:.3f} K={last['K']:.2f} W={last['W']:.2f}",
                flush=True,
            )
            acc = {}
            cnt = 0

    return {"train_sec": round(time.time() - t0, 1), "params": count_params(model), "final_stats": last}


# ==============================================================================
# 4. GPU INFERENCE LATENCY, FPS & PEAK VRAM BENCHMARK
# ==============================================================================
@torch.no_grad()
def benchmark_gpu_latency(
    ext: FrozenBackboneExtractor,
    kalman_wm: KalmanLatentWrapper,
    device: torch.device,
    warmup: int = 50,
    iters: int = 300,
) -> Dict[str, Any]:
    ext.eval()
    kalman_wm.eval()
    rgb = torch.rand(1, 3, 224, 224, device=device)
    act = torch.zeros(1, kalman_wm.action_dim, device=device)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # 1. Backbone alone
    for _ in range(warmup):
        toks, stats = ext(rgb)
    _sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        toks, stats = ext(rgb)
    _sync()
    bb_ms = (time.perf_counter() - t0) * 1000.0 / iters
    bb_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0

    # 2. Kalman filter step alone
    st = kalman_wm.init_online_state(1, device)
    for _ in range(warmup):
        st, _, _ = kalman_wm.step_online(st, toks, stats, act)
    _sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        st, _, _ = kalman_wm.step_online(st, toks, stats, act)
    _sync()
    kf_ms = (time.perf_counter() - t0) * 1000.0 / iters

    # 3. End-to-end Backbone + KalmanLatentWrapper
    st = kalman_wm.init_online_state(1, device)
    for _ in range(warmup):
        tk, ps = ext(rgb)
        st, _, _ = kalman_wm.step_online(st, tk, ps, act)
    _sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        tk, ps = ext(rgb)
        st, _, _ = kalman_wm.step_online(st, tk, ps, act)
    _sync()
    e2e_ms = (time.perf_counter() - t0) * 1000.0 / iters
    e2e_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    out = {
        "device": gpu_name,
        "backbone": ext.display_name,
        "token_dim": ext.token_dim,
        "kalman_params": count_params(kalman_wm),
        "backbone_ms": round(bb_ms, 3),
        "backbone_fps": round(1000.0 / max(bb_ms, 1e-6), 1),
        "kalman_only_ms": round(kf_ms, 3),
        "kalman_only_fps": round(1000.0 / max(kf_ms, 1e-6), 1),
        "e2e_ms": round(e2e_ms, 3),
        "e2e_fps": round(1000.0 / max(e2e_ms, 1e-6), 1),
        "backbone_peak_vram_mb": round(bb_mem_mb, 1),
        "e2e_peak_vram_mb": round(e2e_mem_mb, 1),
    }
    print(
        f"  [LATENCY | {gpu_name} | {ext.display_name}] Backbone: {out['backbone_ms']:.2f}ms ({out['backbone_fps']:.0f} FPS) "
        f"| Kalman-Only: {out['kalman_only_ms']:.2f}ms ({out['kalman_only_fps']:.0f} FPS) "
        f"| End-to-End: {out['e2e_ms']:.2f}ms ({out['e2e_fps']:.0f} FPS, {out['e2e_peak_vram_mb']:.0f} MB)",
        flush=True,
    )
    return out


# ==============================================================================
# 5. PRE-ENCODE CORRUPTED HELD-OUT TEST EPISODES & EVALUATE
# ==============================================================================
@torch.no_grad()
def build_heldout_corrupted_cache(
    ds: Dict[str, Any], ext: FrozenBackboneExtractor, device: torch.device, regimes: List[str], base_seed: int = 9000
) -> Dict[str, List[Dict[str, Any]]]:
    cache: Dict[str, List[Dict[str, Any]]] = {}
    test_eps = list(range(ds["n_train_eps"], ds["n_eps"]))
    for r_i, regime in enumerate(regimes):
        ep_list = []
        for ep_local, e in enumerate(test_eps):
            s0, s1 = ds["ep_bounds"][e]
            T = s1 - s0
            rng = np.random.default_rng(base_seed + r_i * 1000 + ep_local)
            cor_frames = np.empty((T, 224, 224, 3), dtype=np.uint8)
            is_occs = np.zeros(T, dtype=np.int32)
            p_masks = np.zeros((T, 64), dtype=np.int32)
            for t in range(T):
                cf, occ, pm = corrupt_real_frame(ds["frames_clean"][s0 + t], regime, t, rng, ds["decoy_bank"])
                cor_frames[t] = cf
                is_occs[t] = 1 if occ else 0
                p_masks[t] = pm
            if regime == "clean":
                cor_toks = ds["clean_toks"][s0:s1].numpy()
                cor_stats = ds["clean_stats"][s0:s1].numpy()
            else:
                cor_toks, cor_stats = encode_frames_backbone(cor_frames, ext, device)
            ep_list.append({
                "ep_id": e,
                "s0": s0,
                "s1": s1,
                "T": T,
                "cor_frames": cor_frames if ep_local == 0 else None,
                "cor_toks": torch.from_numpy(cor_toks),
                "cor_stats": torch.from_numpy(cor_stats),
                "clean_toks": ds["clean_toks"][s0:s1],
                "q_norm": ds["q_norm"][s0:s1],
                "a_norm": ds["a_norm"][s0:s1],
                "is_occ": is_occs,
                "p_mask": p_masks,
            })
        cache[regime] = ep_list
    return cache


@torch.no_grad()
def evaluate_real_video_models(
    name: str,
    wm_filter: nn.Module,
    probe: nn.Module,
    bc_policy: nn.Module,
    ds: Dict[str, Any],
    test_cache: Dict[str, List[Dict[str, Any]]],
    device: torch.device,
    regimes: List[str],
    record_regimes: Tuple[str, ...] = ("partial_occlusion", "textured_occlusion", "ood_snow_0.85", "motion_blur"),
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    wm_filter.eval()
    probe.eval()
    bc_policy.eval()
    D = ds["token_dim"]
    inv_var = (1.0 / ds["tok_std"].to(device).pow(2)).view(1, 1, D)
    q_std_np = ds["q_std"].astype(np.float64)
    H = 8

    results: Dict[str, Any] = {}
    traces: Dict[str, Dict[str, Any]] = {}

    for regime in regimes:
        ep_list = test_cache[regime]
        lat_mses: List[float] = []
        lat_mses_occ: List[float] = []
        q_preds_all, q_trues_all = [], []
        q_preds_occ, q_trues_occ = [], []
        bc_preds_all, bc_trues_all = [], []
        bc_preds_occ, bc_trues_occ = [], []

        p_masks, p_r, p_local, p_trp = [], [], [], []
        f_lbls, f_r, f_trp = [], [], []
        vis_Ks, occ_Ks, rec_Ks = [], [], []
        ep0_trace = None

        for ep_i, epd in enumerate(ep_list):
            T = epd["T"]
            cor_d = epd["cor_toks"].to(device).float()
            cor_s = epd["cor_stats"].to(device).float()
            cln_d = epd["clean_toks"].to(device).float()
            a_seq = epd["a_norm"].to(device).float()
            q_seq_np = epd["q_norm"].numpy()
            a_seq_np = epd["a_norm"].numpy()

            state = wm_filter.init_online_state(1, device)
            f_seq = torch.empty((T, 64, D), device=device, dtype=torch.float32)
            k_maps = np.zeros((T, 8, 8), dtype=np.float32)
            loc_maps = np.zeros((T, 8, 8), dtype=np.float32)
            seen_occ = False

            for t in range(T):
                prev_u = a_seq[t - 1 : t] if t > 0 else None
                state, f_cur, diag = wm_filter.step_online(state, cor_d[t : t + 1], cor_s[t : t + 1], prev_u)
                f_seq[t] = f_cur[0]
                k_np = diag["K_map"][0].cpu().numpy()
                r_np = diag["R_map"][0].cpu().numpy()
                loc_np = diag.get("LocalAnom_map", diag.get("R_sens_map", diag["R_map"]))[0].cpu().numpy()
                tp_np = diag["TrP_map"][0].cpu().numpy()
                k_maps[t] = k_np.reshape(8, 8)
                loc_maps[t] = loc_np.reshape(8, 8)

                if t >= 4 and regime != "clean":
                    pm = epd["p_mask"][t]
                    is_o = int(epd["is_occ"][t])
                    p_masks.append(pm)
                    p_r.append(r_np)
                    p_local.append(loc_np)
                    p_trp.append(tp_np)
                    f_lbls.append(is_o)
                    f_r.append(float(r_np.mean()))
                    f_trp.append(float(tp_np.mean()))
                    if pm.sum() > 0:
                        seen_occ = True
                        occ_Ks.append(float(k_np[pm == 1].mean()))
                        if (pm == 0).sum() > 0:
                            vis_Ks.append(float(k_np[pm == 0].mean()))
                    else:
                        kv = float(k_np.mean())
                        vis_Ks.append(kv)
                        if seen_occ:
                            rec_Ks.append(kv)

            per_t_mse = ((f_seq - cln_d).pow(2) * inv_var).mean(dim=(1, 2)).cpu().numpy()
            q_hat = probe(f_seq).cpu().numpy()
            bc_hat = bc_policy(f_seq[:-H], f_seq[1 : T - H + 1]).cpu().numpy()

            t_sl = slice(4, T)
            lat_mses.extend(per_t_mse[t_sl].tolist())
            q_preds_all.append(q_hat[t_sl])
            q_trues_all.append(q_seq_np[t_sl])

            for t in range(4, T - H):
                bc_preds_all.append(bc_hat[t - 1])
                bc_trues_all.append(a_seq_np[t : t + H])
                if epd["is_occ"][t] == 1:
                    bc_preds_occ.append(bc_hat[t - 1])
                    bc_trues_occ.append(a_seq_np[t : t + H])

            occ_idx = np.where((epd["is_occ"] == 1) & (np.arange(T) >= 4))[0]
            if len(occ_idx) > 0:
                lat_mses_occ.extend(per_t_mse[occ_idx].tolist())
                q_preds_occ.append(q_hat[occ_idx])
                q_trues_occ.append(q_seq_np[occ_idx])

            if ep_i == 0 and regime in record_regimes:
                ep0_trace = {
                    "cor_frames": epd["cor_frames"],
                    "clean_frames": ds["frames_clean"][epd["s0"] : epd["s1"]],
                    "kmap": k_maps,
                    "rmap": loc_maps,
                    "lat_mse": per_t_mse,
                    "q_err_rad": np.sqrt(np.mean(((q_hat - q_seq_np) * q_std_np) ** 2, axis=-1)),
                    "is_occ": epd["is_occ"],
                }

        qp_all = np.concatenate(q_preds_all, axis=0)
        qt_all = np.concatenate(q_trues_all, axis=0)
        probe_r2 = compute_r2(qp_all, qt_all)
        probe_rmse_rad = float(np.sqrt(np.mean(((qp_all - qt_all) * q_std_np) ** 2)))

        bp_all = np.stack(bc_preds_all, axis=0)
        bt_all = np.stack(bc_trues_all, axis=0)
        bc_mse = float(np.mean((bp_all - bt_all) ** 2))
        bc_r2 = compute_r2(bp_all.reshape(-1, 14), bt_all.reshape(-1, 14))

        rec: Dict[str, Any] = {
            "clean_latent_mse": round(float(np.mean(lat_mses)), 4),
            "probe_r2": round(probe_r2, 4),
            "probe_rmse_rad": round(probe_rmse_rad, 4),
            "bc_action_mse": round(bc_mse, 4),
            "bc_action_r2": round(bc_r2, 4),
        }
        if lat_mses_occ:
            qp_o = np.concatenate(q_preds_occ, axis=0)
            qt_o = np.concatenate(q_trues_occ, axis=0)
            bp_o = np.stack(bc_preds_occ, axis=0)
            bt_o = np.stack(bc_trues_occ, axis=0)
            rec["occ_only_latent_mse"] = round(float(np.mean(lat_mses_occ)), 4)
            rec["occ_only_probe_r2"] = round(compute_r2(qp_o, qt_o), 4)
            rec["occ_only_bc_mse"] = round(float(np.mean((bp_o - bt_o) ** 2)), 4)

        if regime != "clean" and p_masks:
            rec["K_vis"] = round(float(np.mean(vis_Ks)), 3) if vis_Ks else 1.0
            rec["K_occ"] = round(float(np.mean(occ_Ks)), 3) if occ_Ks else 1.0
            rec["K_recovery"] = round(float(np.mean(rec_Ks)), 3) if rec_Ks else 1.0
            rec["patch_auroc_r"] = round(compute_auroc(np.stack(p_r), np.stack(p_masks)), 4)
            rec["patch_auroc_rsens"] = round(compute_auroc(np.stack(p_local), np.stack(p_masks)), 4)
            rec["patch_auroc_trp"] = round(compute_auroc(np.stack(p_trp), np.stack(p_masks)), 4)
            rec["frame_auroc_r"] = round(compute_auroc(np.array(f_r), np.array(f_lbls)), 4)
            rec["frame_auroc_trp"] = round(compute_auroc(np.array(f_trp), np.array(f_lbls)), 4)

        results[regime] = rec
        if ep0_trace is not None:
            traces[regime] = ep0_trace

        extra = (
            f" | K:{rec['K_vis']:.2f}->{rec['K_occ']:.2f}(rec={rec['K_recovery']:.2f}) "
            f"| LP={rec['patch_auroc_rsens']:.4f} Fr={rec['frame_auroc_r']:.3f}"
            if regime != "clean"
            else ""
        )
        print(
            f"  [ALOHA-{ds['camera']:14s} | {name:18s} | {regime:18s}] LatMSE={rec['clean_latent_mse']:.3f} "
            f"R2={rec['probe_r2']:.3f} BC={rec['bc_action_mse']:.3f}{extra}",
            flush=True,
        )
    return results, traces


def render_real_aloha_battle_gif(
    tr_dino: Dict[str, Any],
    tr_ema: Dict[str, Any],
    tr_kal: Dict[str, Any],
    out_path: str,
    title: str,
):
    T = len(tr_kal["lat_mse"])
    S = 224
    pad = 16
    top_h = 46
    plot_h = 150
    W = 3 * S + 4 * pad
    H = top_h + S + 28 + plot_h + pad
    frames_pil = []

    mse_max = float(max(np.percentile(tr_dino["lat_mse"], 98), np.percentile(tr_ema["lat_mse"], 98), 1.5))

    for t in range(0, T, 2):
        canvas = Image.new("RGB", (W, H), (13, 17, 23))
        draw = ImageDraw.Draw(canvas)
        occ_tag = " [CORRUPTED CAMERA]" if tr_kal["is_occ"][t] else " [CLEAN REAL CAMERA]"
        tag_col = (248, 81, 73) if tr_kal["is_occ"][t] else (63, 185, 80)
        draw.text((pad, 10), f"{title} | t={t:03d}/{T}", fill=(240, 246, 252))
        draw.text((W - 220, 10), occ_tag.strip(), fill=tag_col)

        x1, x2, x3 = pad, 2 * pad + S, 3 * pad + 2 * S
        y_top = top_h

        cam_im = Image.fromarray(tr_kal["cor_frames"][t])
        kmap = np.clip(tr_kal["kmap"][t], 0.0, 1.0)
        unc = np.clip(1.0 - kmap, 0.0, 1.0)
        unc_224 = np.array(Image.fromarray((unc * 255).astype(np.uint8)).resize((S, S), Image.NEAREST)) / 255.0
        base_np = np.array(cam_im, dtype=np.float32)
        alpha = np.clip(unc_224 * 0.72, 0.0, 0.72)[..., None]
        red_col = np.array([248.0, 40.0, 40.0], dtype=np.float32)[None, None, :]
        heat_im = Image.fromarray(np.clip(base_np * (1.0 - alpha) + red_col * alpha, 0, 255).astype(np.uint8))

        grid_rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        grid_rgb[..., 0] = np.rint(np.clip(245 * (1.0 - kmap) + 30 * kmap, 0, 255)).astype(np.uint8)
        grid_rgb[..., 1] = np.rint(np.clip(45 * (1.0 - kmap) + 215 * kmap, 0, 255)).astype(np.uint8)
        grid_rgb[..., 2] = np.rint(np.clip(55 * (1.0 - kmap) + 95 * kmap, 0, 255)).astype(np.uint8)
        k_im = Image.fromarray(grid_rgb).resize((S, S), Image.NEAREST)

        canvas.paste(cam_im, (x1, y_top))
        canvas.paste(heat_im, (x2, y_top))
        canvas.paste(k_im, (x3, y_top))

        draw.text((x1, y_top - 16), "Real ALOHA Physical Camera", fill=(210, 216, 224))
        draw.text((x2, y_top - 16), "Zero-Label 8x8 Rejection Map", fill=(88, 166, 255))
        draw.text((x3, y_top - 16), f"8x8 Kalman Gain K (mean={kmap.mean():.2f})", fill=(63, 185, 80))

        px0, py0 = pad, y_top + S + 28
        pw, ph = W - 2 * pad, plot_h
        draw.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(22, 27, 34), outline=(48, 54, 61))
        for tt in range(T):
            if tr_kal["is_occ"][tt]:
                xx = px0 + int(tt / max(1, T - 1) * pw)
                draw.line([(xx, py0 + 1), (xx, py0 + ph - 1)], fill=(55, 28, 32), width=2)

        def _plot_curve(vals, col):
            pts = []
            for tt in range(0, t + 1):
                xx = px0 + int(tt / max(1, T - 1) * pw)
                yy = py0 + ph - 6 - int(min(vals[tt] / mse_max, 1.0) * (ph - 26))
                pts.append((xx, yy))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)

        _plot_curve(tr_dino["lat_mse"], (248, 81, 73))
        _plot_curve(tr_ema["lat_mse"], (210, 153, 34))
        _plot_curve(tr_kal["lat_mse"], (63, 185, 80))

        draw.text(
            (px0 + 8, py0 + 4),
            f"Native Latent MSE (Lower=Better) | DINO-WM: {tr_dino['lat_mse'][t]:.2f} | "
            f"EMA(0.5): {tr_ema['lat_mse'][t]:.2f} | Kalman: {tr_kal['lat_mse'][t]:.2f}",
            fill=(235, 240, 245),
        )
        frames_pil.append(canvas)

    frames_pil[0].save(out_path, save_all=True, append_images=frames_pil[1:], duration=120, loop=0)
    print(f"[*] Saved Real ALOHA Robot GIF -> {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    parser.add_argument("--wm-steps", type=int, default=1200)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--camera", type=str, default="cam_high", choices=["cam_high", "cam_left_wrist", "cam_right_wrist", "cam_low"])
    parser.add_argument("--backbone", type=str, default="dinov2_vits14", choices=list(BACKBONE_SPECS.keys()))
    parser.add_argument("--sensor-mode", type=str, default="patch_static", choices=["patch_static", "spatial_invariant", "latent_only"])
    parser.add_argument("--log-r-target", type=float, default=-5.0)
    parser.add_argument("--regimes", type=str, default="full8", choices=["core5", "full8"])
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--bench-latency", action="store_true")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--resume-checkpoints", action="store_true")
    parser.add_argument("--gif-prefix", type=str, default="real_aloha_v2_")
    parser.add_argument("--out-name", type=str, default="real_video_aloha_v2_3seed.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 116)
    print(
        f"  REAL ALOHA v2 | cam={args.camera} | backbone={args.backbone} | sensor={args.sensor_mode} "
        f"| regimes={args.regimes} | ablations={args.run_ablations} | {device}"
    )
    print("=" * 116, flush=True)

    t_all = time.time()
    ext = FrozenBackboneExtractor(args.backbone, device=device, grid_size=8, pretrained=True)
    D = ext.token_dim
    ds = load_real_aloha_dataset(ext, device, camera=args.camera, stride=args.stride, n_train_eps=40)

    if args.regimes == "full8":
        regimes = [
            "clean",
            "partial_occlusion",
            "textured_occlusion",
            "camera_blackout",
            "ood_snow_0.85",
            "motion_blur",
            "exposure_shift",
            "ood_glitch_decoy",
        ]
    else:
        regimes = ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]

    if args.run_ablations:
        model_names = [
            "DINO-WM (K=1)",
            "EMA-Smooth (K=0.5)",
            "MAD-Gated Hold",
            "MAD-Gated Rollout",
            "Kalman (NIS-Only)",
            "Kalman-DINO-WM",
        ]
    else:
        model_names = ["DINO-WM (K=1)", "EMA-Smooth (K=0.5)", "Kalman-DINO-WM"]

    test_cache = build_heldout_corrupted_cache(ds, ext, device, regimes, base_seed=9000)

    out_json = os.path.join(OUT_DIR, args.out_name)
    all_res: Dict[str, Any] = {
        "dataset": "huggingface lerobot/aloha_static_cups_open",
        "camera": args.camera,
        "backbone": args.backbone,
        "backbone_display": ext.display_name,
        "token_dim": D,
        "sensor_mode": args.sensor_mode,
        "gating": f"BayesianOutlierGate (log_r_target={args.log_r_target})",
        "fps_effective": ds["fps_effective"],
        "n_train_eps": ds["n_train_eps"],
        "n_test_eps": ds["n_eps"] - ds["n_train_eps"],
        "action_dim": 14,
        "state_dim": 14,
        "seeds": args.seeds,
        "regimes": regimes,
        "model_names": model_names,
        "latency": {},
        "per_seed": {},
        "summary": {},
    }
    seed0_traces: Dict[str, Dict[str, Any]] = {}

    for si, seed in enumerate(args.seeds):
        print(f"\n{'='*116}\n  [REAL ALOHA | {args.camera} | {args.backbone}] SEED {seed} ({si+1}/{len(args.seeds)})\n{'='*116}", flush=True)
        ckpt_path = os.path.join(CKPT_DIR, f"aloha_{args.camera}_{args.backbone}_{args.sensor_mode}_seed{seed}.pt")
        if args.resume_checkpoints and os.path.exists(ckpt_path):
            print(f"  [*] Resuming saved ALOHA checkpoint -> {ckpt_path}", flush=True)
            ck = torch.load(ckpt_path, map_location=device)
            probe = SpatialJointStateProbe(D, 14).to(device); probe.load_state_dict(ck["probe_state_dict"]); probe.eval()
            bc_policy = VisualActionChunkBCPolicy(D, 14, 8).to(device); bc_policy.load_state_dict(ck["bc_state_dict"]); bc_policy.eval()
            kalman_wm = KalmanLatentWrapper(
                token_dim=D, action_dim=14, n_patches=64, rollout_k=6,
                sensor_mode=args.sensor_mode, log_r_target=args.log_r_target,
            ).to(device)
            kalman_wm.load_state_dict(ck["kalman_state_dict"])
            k_train_info = {"train_sec": 0.0, "params": count_params(kalman_wm), "resumed": True}
        else:
            probe, bc_policy = train_frozen_evaluators(ds, device, seed=seed)

            kalman_wm = KalmanLatentWrapper(
                token_dim=D,
                action_dim=14,
                n_patches=64,
                rollout_k=6,
                sensor_mode=args.sensor_mode,
                log_r_target=args.log_r_target,
            )
            k_train_info = train_kalman_real(
                kalman_wm, ds, device, steps=args.wm_steps, batch_size=24, seq_chunk=20, lr=8e-4, seed=seed
            )

            if args.save_checkpoints:
                torch.save(
                    {
                        "seed": seed,
                        "camera": args.camera,
                        "backbone": args.backbone,
                        "sensor_mode": args.sensor_mode,
                        "token_dim": D,
                        "kalman_state_dict": kalman_wm.state_dict(),
                        "probe_state_dict": probe.state_dict(),
                        "bc_state_dict": bc_policy.state_dict(),
                        "tok_mu": ds["tok_mu"].cpu(),
                        "tok_std": ds["tok_std"].cpu(),
                    },
                    ckpt_path,
                )
                print(f"  [*] Saved ALOHA checkpoint -> {ckpt_path}", flush=True)

        if si == 0 and args.bench_latency:
            all_res["latency"] = benchmark_gpu_latency(ext, kalman_wm, device)

        if args.run_ablations:
            specs = [
                ("DINO-WM (K=1)",      PassthroughBaseline(D, 64),       {"params": 0}),
                ("EMA-Smooth (K=0.5)", EMASmoothBaseline(0.5, D, 64),    {"params": 0}),
                ("MAD-Gated Hold",     GatedHoldBaseline(kalman_wm),     {"params": count_params(kalman_wm.gate.r_head)}),
                ("MAD-Gated Rollout",  GatedRolloutBaseline(kalman_wm),  {"params": count_params(kalman_wm.predictor)}),
                ("Kalman (NIS-Only)",  KalmanNISOnlyView(kalman_wm),     {"params": count_params(kalman_wm)}),
                ("Kalman-DINO-WM",     kalman_wm,                        k_train_info),
            ]
        else:
            specs = [
                ("DINO-WM (K=1)",      PassthroughBaseline(D, 64),       {"params": 0}),
                ("EMA-Smooth (K=0.5)", EMASmoothBaseline(0.5, D, 64),    {"params": 0}),
                ("Kalman-DINO-WM",     kalman_wm,                        k_train_info),
            ]

        seed_rec: Dict[str, Any] = {}
        for name, mod, t_info in specs:
            rec_regs = (
                ("partial_occlusion", "textured_occlusion", "ood_snow_0.85", "motion_blur")
                if (si == 0 and name in ("DINO-WM (K=1)", "EMA-Smooth (K=0.5)", "Kalman-DINO-WM"))
                else ()
            )
            ev_res, trs = evaluate_real_video_models(
                name, mod, probe, bc_policy, ds, test_cache, device, regimes, record_regimes=rec_regs
            )
            seed_rec[name] = {"train": t_info, "eval": ev_res}
            if si == 0 and trs:
                seed0_traces[name] = trs

        all_res["per_seed"][str(seed)] = seed_rec
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(all_res, fp, indent=2)

    # Aggregate multi-seed summary
    summary: Dict[str, Any] = {}
    for name in model_names:
        ms: Dict[str, Any] = {
            "params": all_res["per_seed"][str(args.seeds[0])][name]["train"]["params"],
            "regimes": {},
        }
        for reg in regimes:
            def _agg(key: str) -> Tuple[float, float]:
                vals = [all_res["per_seed"][str(sd)][name]["eval"][reg][key] for sd in args.seeds]
                return round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)

            lm_m, lm_s = _agg("clean_latent_mse")
            r2_m, r2_s = _agg("probe_r2")
            rm_m, rm_s = _agg("probe_rmse_rad")
            bm_m, bm_s = _agg("bc_action_mse")
            br_m, br_s = _agg("bc_action_r2")
            rd: Dict[str, Any] = {
                "clean_latent_mse_mean": lm_m, "clean_latent_mse_std": lm_s,
                "probe_r2_mean": r2_m, "probe_r2_std": r2_s,
                "probe_rmse_rad_mean": rm_m, "probe_rmse_rad_std": rm_s,
                "bc_action_mse_mean": bm_m, "bc_action_mse_std": bm_s,
                "bc_action_r2_mean": br_m, "bc_action_r2_std": br_s,
            }
            if reg != "clean":
                for k in [
                    "occ_only_latent_mse", "occ_only_probe_r2", "occ_only_bc_mse",
                    "K_vis", "K_occ", "K_recovery",
                    "patch_auroc_rsens", "patch_auroc_r", "patch_auroc_trp",
                    "frame_auroc_r", "frame_auroc_trp",
                ]:
                    if k in all_res["per_seed"][str(args.seeds[0])][name]["eval"][reg]:
                        m_, s_ = _agg(k)
                        rd[f"{k}_mean"] = m_
                        rd[f"{k}_std"] = s_
            ms["regimes"][reg] = rd
        summary[name] = ms

    all_res["summary"] = summary
    all_res["total_wall_sec"] = round(time.time() - t_all, 1)
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(all_res, fp, indent=2)

    # Render Real Physical ALOHA Battle GIFs
    if seed0_traces and args.gif_prefix:
        for reg, suffix, title in [
            ("partial_occlusion", "partial_occlusion.gif", f"Real ALOHA ({args.camera}) | 39% Partial Occlusion"),
            ("textured_occlusion", "textured_occlusion.gif", f"Real ALOHA ({args.camera}) | Natural Textured Occlusion"),
            ("ood_snow_0.85", "ood_snow.gif", f"Real ALOHA ({args.camera}) | Zero-Shot OOD Snow 0.85"),
            ("motion_blur", "motion_blur.gif", f"Real ALOHA ({args.camera}) | Zero-Shot Motion Blur"),
        ]:
            if reg in seed0_traces.get("Kalman-DINO-WM", {}):
                render_real_aloha_battle_gif(
                    seed0_traces["DINO-WM (K=1)"][reg],
                    seed0_traces["EMA-Smooth (K=0.5)"][reg],
                    seed0_traces["Kalman-DINO-WM"][reg],
                    os.path.join(OUT_DIR, f"{args.gif_prefix}{suffix}"),
                    title,
                )

    print(f"\n[*] COMPLETED {args.camera} | {args.backbone} ({len(args.seeds)} seeds) in {all_res['total_wall_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
