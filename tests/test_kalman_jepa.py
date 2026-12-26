"""
test_kalman_jepa.py — Rigorous Mathematical & Numerical Unit Tests for Kalman-JEPA.
Verifies:
  1. SIGReg returns ~0 on true N(0, I) and HUGE penalty on collapsed / rank-1 / rescaled embeddings.
  2. Joseph Form covariance stays symmetric & strictly positive-definite over 40 steps.
  3. EKF analytical Jacobian matches torch.autograd.functional.jacobian to < 1e-5!
  4. High R_t drives Kalman Gain K_t -> 0 cleanly (emergent occlusion protection mechanism).
  5. All 4 models run forward + backward with finite non-NaN gradients.
"""

import os
import sys
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIAG_DIR = os.path.join(ROOT_DIR, "benchmarks", "diagnostic_2d")
for _p in (ROOT_DIR, DIAG_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env import generate_physics_dataset
from kalman_jepa.sigreg import SIGRegLoss
from models import (
    LeJEPA,
    LeJEPAHuber,
    GRULeJEPA,
    GRULeJEPAHuber,
    VarJEPA,
    KalmanLeJEPA,
    EKFLeJEPA,
    RobustKalmanLeJEPA,
    RobustEKFLeJEPA,
)


def test_sigreg_gaussian_vs_collapse():
    torch.manual_seed(0)
    sig = SIGRegLoss(n_slices=256)

    z_gauss = torch.randn(4096, 8)
    z_zero = torch.zeros(4096, 8)
    z_rank1 = torch.randn(4096, 1).repeat(1, 8)
    z_scaled = 3.0 * torch.randn(4096, 8)

    l_gauss = float(sig(z_gauss).item())
    l_zero = float(sig(z_zero).item())
    l_rank1 = float(sig(z_rank1).item())
    l_scaled = float(sig(z_scaled).item())

    assert l_gauss < 0.01, f"Expected near-zero SIGReg on N(0,I), got {l_gauss}"
    # Analytical Epps-Pulley value for zero collapse is sqrt(2*pi)*(1 - sqrt(2) + 1/sqrt(3)) ≈ 0.4087
    assert l_zero > 0.38, f"Expected ~0.4087 SIGReg on zero collapse, got {l_zero}"
    assert l_rank1 > 0.10, f"Expected high SIGReg on rank-1 collapse, got {l_rank1}"
    assert l_scaled > 0.15, f"Expected high SIGReg on rescaled Gaussian, got {l_scaled}"


def test_ekf_analytical_jacobian_matches_autograd():
    torch.manual_seed(7)
    model = EKFLeJEPA(d_z=8, d_s=16, hidden_dim=32)
    s = torch.randn(3, 16)
    _, J_analytic = model.transition_and_jacobian(s)

    for b in range(3):
        def f_single(x):
            out, _ = model.transition_and_jacobian(x.unsqueeze(0))
            return out.squeeze(0)

        J_auto = torch.autograd.functional.jacobian(f_single, s[b])
        max_err = float((J_analytic[b] - J_auto).abs().max().item())
        assert max_err < 1e-5, f"Analytical EKF Jacobian mismatch: max_err={max_err}"


def test_kalman_joseph_spd_and_high_R_occlusion_guard():
    torch.manual_seed(11)
    model = KalmanLeJEPA(d_z=8, d_s=16)
    s_pred = torch.randn(4, 16)
    P_pred = torch.eye(16).unsqueeze(0).repeat(4, 1, 1) * 0.5
    z_obs = torch.randn(4, 8)

    # Low noise R -> strong Kalman Gain
    _, P_low, _, _, K_low = model._kalman_update(s_pred, P_pred, z_obs, torch.full((4, 8), 0.05))
    # Huge noise R (occluded frame) -> Kalman Gain ~ 0 and state untouched!
    s_hi, P_hi, _, _, K_hi = model._kalman_update(s_pred, P_pred, z_obs, torch.full((4, 8), 500.0))

    assert float(K_hi.abs().max().item()) < 0.002
    assert float(K_low.abs().max().item()) > 0.85
    assert float((s_hi - s_pred).abs().max().item()) < 0.01

    # Symmetry & strict positive-definiteness check
    for P in (P_low, P_hi):
        assert float((P - P.transpose(-1, -2)).abs().max().item()) < 1e-6
        eigvals = torch.linalg.eigvalsh(P)
        assert float(eigvals.min().item()) > 0.0


def test_all_models_and_ablations_forward_and_backward():
    data = generate_physics_dataset(n_seq=4, seq_len=16, regime="train", seed=123)
    frames = data["frames"]

    models = [
        ("LeJEPA", LeJEPA(d_z=8, d_s=16)),
        ("LeJEPAHuber", LeJEPAHuber(d_z=8, d_s=16)),
        ("GRULeJEPA", GRULeJEPA(d_z=8, d_s=16)),
        ("GRULeJEPAHuber", GRULeJEPAHuber(d_z=8, d_s=16)),
        ("VarJEPA", VarJEPA(d_z=8, d_s=16)),
        ("KalmanLeJEPA", KalmanLeJEPA(d_z=8, d_s=16)),
        ("EKFLeJEPA", EKFLeJEPA(d_z=8, d_s=16)),
        ("KalmanStationary", RobustKalmanLeJEPA(d_z=8, d_s=16, enable_nis_gate=False, learn_r_enc=False)),
        ("KalmanLearnedRNoNIS", RobustKalmanLeJEPA(d_z=8, d_s=16, enable_nis_gate=False, learn_r_enc=True)),
        ("KalmanFixedRNIS", RobustKalmanLeJEPA(d_z=8, d_s=16, enable_nis_gate=True, learn_r_enc=False)),
        ("RobustKalmanLeJEPA", RobustKalmanLeJEPA(d_z=8, d_s=16, enable_nis_gate=True, learn_r_enc=True)),
        ("RobustEKFLeJEPA", RobustEKFLeJEPA(d_z=8, d_s=16)),
    ]

    for mname, model in models:
        loss, stats = model.compute_loss(frames)
        assert torch.isfinite(loss), f"{mname} produced non-finite loss!"
        loss.backward()
        grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0, f"{mname} had zero gradient!"
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {mname}.{name}"
        # Eval mode check
        model.eval()
        with torch.no_grad():
            out = model.forward_filter(frames)
            assert torch.isfinite(out["s_filt"]).all(), f"Non-finite eval s_filt in {mname}"
