"""
tests/test_kalman_v2_package.py — Mathematical & Numerical Verification for `kalman_jepa` v2.
"""

import torch
import pytest

from kalman_jepa import (
    BayesianOutlierGate,
    EMASmoothBaseline,
    FrozenBackboneExtractor,
    GatedHoldBaseline,
    GatedRolloutBaseline,
    KalmanLatentWrapper,
    KalmanNISOnlyView,
    PassthroughBaseline,
    SIGRegLoss,
)


def test_joseph_2x2_strict_spd_over_100_steps_384d_and_768d():
    torch.manual_seed(0)
    for token_dim in (384, 768):
        m = KalmanLatentWrapper(token_dim=token_dim, action_dim=4, n_patches=64, d_model=128, n_heads=4, n_layers=2)
        m.eval()
        st = m.init_online_state(2, torch.device("cpu"))
        for t in range(100):
            # Alternate clean and huge-noise steps to stress numerical stability
            feats = torch.randn(2, 64, token_dim) * (10.0 if (20 <= t < 40) else 0.5)
            p_stats = torch.rand(2, 64, 12)
            act = torch.randn(2, 4).clamp(-1, 1) if t > 0 else None
            st, out, diag = m.step_online(st, feats, p_stats, act)
            assert torch.isfinite(out).all()
            p00, p01, p11 = st["p00"], st["p01"], st["p11"]
            det = p00 * p11 - p01 * p01
            assert float(p00.min().item()) > 0.0
            assert float(p11.min().item()) > 0.0
            assert float(det.min().item()) > 0.0, f"Non-SPD determinant {det.min().item()} at t={t}, D={token_dim}"


def test_bom_gate_pareto_clean_rejection_and_antilockout():
    torch.manual_seed(42)
    gate = BayesianOutlierGate(n_patches=64, sensor_mode="patch_static", log_r_init=-5.0)
    r_clean = torch.full((2, 64, 1), 0.0067)
    p00_clean = torch.full((2, 64, 384), 0.13)

    # 1. Clean innovation (unit-variance NIS ~ 1.0) -> w_inlier > 0.99, K_vis >= 0.94!
    innov_clean = torch.randn(2, 64, 384) * (0.1367 ** 0.5)
    r_eff_cl, info_cl = gate.compute_r_eff(innov_clean, p00_clean, r_clean, enable_gate=True)
    K_vis = float((p00_clean / (p00_clean + r_eff_cl + 1e-4)).mean().item())
    assert float(info_cl["w_inlier"].mean().item()) > 0.99, f"Expected clean w_inlier > 0.99, got {info_cl['w_inlier'].mean()}"
    assert K_vis >= 0.93, f"Expected Pareto-clean K_vis >= 0.93, got {K_vis}"

    # 2. High-NIS fault (glitch / textured occlusion, NIS ~ 8.0) -> w_inlier < 0.01, K_occ < 0.01!
    innov_bad = torch.randn(2, 64, 384) * ((0.1367 * 8.0) ** 0.5)
    r_eff_bad, info_bad = gate.compute_r_eff(innov_bad, p00_clean, r_clean, enable_gate=True)
    K_occ = float((p00_clean / (p00_clean + r_eff_bad + 1e-4)).mean().item())
    assert float(info_bad["w_inlier"].mean().item()) < 0.01, f"Expected fault w_inlier < 0.01, got {info_bad['w_inlier'].mean()}"
    assert K_occ < 0.01, f"Expected fault K_occ < 0.01, got {K_occ}"

    # 3. Anti-lockout recovery after 16-step blackout: p00 grew to ~0.90, clean frame arrives with moderate drift!
    p00_after_bo = torch.full((2, 64, 384), 0.90)
    innov_rec = torch.randn(2, 64, 384) * (0.90 ** 0.5)  # realistic open-loop drift matching p00
    r_eff_rec, info_rec = gate.compute_r_eff(innov_rec, p00_after_bo, r_clean, enable_gate=True)
    K_rec = float((p00_after_bo / (p00_after_bo + r_eff_rec + 1e-4)).mean().item())
    assert float(info_rec["w_inlier"].mean().item()) > 0.99, f"Lockout detected! w_rec={info_rec['w_inlier'].mean()}"
    assert K_rec >= 0.95, f"Expected instant high recovery gain >= 0.95, got {K_rec}"

    # 4. Worst-case boundedness even under infinite innovation: R_eff <= r_max -> K > 0 strictly
    innov_inf = torch.full((2, 64, 384), 100.0)
    r_eff_inf, _ = gate.compute_r_eff(innov_inf, p00_after_bo, r_clean, enable_gate=True)
    assert float(r_eff_inf.max().item()) <= gate.r_max + 1e-3
    K_bound = float((p00_after_bo / (p00_after_bo + r_eff_inf + 1e-4)).min().item())
    assert K_bound > 0.002


@pytest.mark.parametrize("sensor_mode", ["patch_static", "spatial_invariant", "latent_only"])
def test_all_sensor_modes_train_and_eval(sensor_mode: str):
    torch.manual_seed(7)
    m = KalmanLatentWrapper(
        token_dim=192, action_dim=6, n_patches=64, rollout_k=4,
        d_model=128, n_heads=4, n_layers=2, sensor_mode=sensor_mode,
    )
    feats = torch.randn(2, 10, 64, 192)
    stats = torch.rand(2, 10, 64, 12)
    acts = torch.randn(2, 10, 6).clamp(-1, 1)

    loss, info = m.compute_loss(feats, stats, acts)
    assert torch.isfinite(loss)
    loss.backward()
    grad_sum = sum(float(p.grad.abs().sum().item()) for p in m.parameters() if p.grad is not None)
    assert grad_sum > 0.0

    m.eval()
    st = m.init_online_state(1, torch.device("cpu"))
    for t in range(5):
        st, out, diag = m.step_online(st, feats[:1, t], stats[:1, t], acts[:1, t - 1] if t > 0 else None)
    assert out.shape == (1, 64, 192)
    assert diag["LocalAnom_map"].shape == (1, 64)


def test_ablation_baselines_and_sensor_stats_extractor():
    torch.manual_seed(13)
    rgb = torch.rand(3, 3, 224, 224)
    p_stats = FrozenBackboneExtractor.extract_patch_sensor_stats(rgb, grid_size=8)
    assert p_stats.shape == (3, 64, 12)
    assert torch.isfinite(p_stats).all()

    kal = KalmanLatentWrapper(token_dim=128, action_dim=4, n_patches=64, d_model=64, n_heads=4, n_layers=1).eval()
    baselines = [
        PassthroughBaseline(128, 64),
        EMASmoothBaseline(0.5, 128, 64),
        GatedHoldBaseline(kal),
        GatedRolloutBaseline(kal),
        KalmanNISOnlyView(kal),
        kal,
    ]
    feats = torch.randn(2, 5, 64, 128)
    stats = torch.rand(2, 5, 64, 12)
    acts = torch.randn(2, 5, 4)

    for b in baselines:
        st = b.init_online_state(2, torch.device("cpu"))
        for t in range(5):
            st, out, diag = b.step_online(st, feats[:, t], stats[:, t], acts[:, t - 1] if t > 0 else None)
            assert out.shape == (2, 64, 128)
            assert torch.isfinite(out).all()
            for key in ("K_map", "R_map", "R_sens_map", "LocalAnom_map", "TrP_map"):
                assert key in diag and diag[key].shape == (2, 64)
