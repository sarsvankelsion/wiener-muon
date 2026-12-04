"""Unit tests for WienerMuon optimizer and Gram-space Tikhonov-polar solver."""

import torch

from wiener_muon import WienerMuon, tikhonov_polar_ns


def test_deterministic_zero_innovation():
    w = torch.nn.Parameter(torch.randn(16, 32))
    opt = WienerMuon([w], lr=1e-2, scale_mode="mp")
    for _ in range(5):
        opt.zero_grad()
        w.grad = torch.ones_like(w) * 0.5
        opt.step()
    v_in = opt.state[w]["v_innov"]
    assert v_in < 1e-12, f"Expected ~0 innovation for constant grad, got {v_in}"


def test_tau_bounds_validation():
    w = torch.nn.Parameter(torch.randn(8, 16))
    try:
        WienerMuon([w], tau_min=0.0)
        raise AssertionError("Expected ValueError for tau_min=0.0")
    except ValueError:
        pass


def test_conv_bf16_mixed_group():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(8, 16, 3).bfloat16()
    opt = WienerMuon(conv.parameters(), lr=1e-2, rms_scale=True)
    x = torch.randn(4, 8, 8, 8).bfloat16()
    for _ in range(3):
        conv.zero_grad()
        conv(x).sum().backward()
        opt.step()
    assert torch.isfinite(conv.weight).all() and torch.isfinite(conv.bias).all()


def test_tikhonov_polar_exactness():
    torch.manual_seed(1)
    mat = torch.randn(32, 96)
    u, s, vt = torch.linalg.svd(mat, full_matrices=False)
    for tau in [0.1, 1.0, 5.0]:
        exact = (u * (s / torch.sqrt(s * s + tau * tau))) @ vt
        approx = tikhonov_polar_ns(mat, tau=tau, max_steps=10, tol=1e-6)
        rel_err = float((exact - approx).norm() / exact.norm())
        assert rel_err < 1e-4, f"tau={tau} rel_err={rel_err}"


if __name__ == "__main__":
    test_deterministic_zero_innovation()
    test_tau_bounds_validation()
    test_conv_bf16_mixed_group()
    test_tikhonov_polar_exactness()
    print("All WienerMuon unit tests PASSED.")
