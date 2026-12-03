"""Benchmark 5: bfloat16 numerical fidelity and rectangular-matrix wall-clock runtime."""

import time
import torch

from wiener_muon import newton_schulz_muon, tikhonov_polar_ns


def run_bf16_and_speed() -> None:
    torch.manual_seed(42)
    print("=== bfloat16 Fidelity & Rectangular Matrix Wall-Clock Speed ===")
    for m, n in [(64, 1024), (128, 2048), (256, 2048)]:
        mat32 = torch.randn(m, n)
        mat16 = mat32.bfloat16()
        u, s, vt = torch.linalg.svd(mat32.double(), full_matrices=False)
        for tau in [0.5, 2.0]:
            ref = ((u * (s / torch.sqrt(s * s + tau * tau))) @ vt).float()
            out_bf16 = tikhonov_polar_ns(mat16, tau=tau, max_steps=8).float()
            err = (ref - out_bf16).norm() / ref.norm()
            print(f"  BF16 ({m:3d}x{n:4d}) tau={tau:.1f} rel_err={err:.2e}")

        ref_polar = (u @ vt).float()
        out_muon_bf16 = newton_schulz_muon(mat16, steps=5).float()
        err_muon = (ref_polar - out_muon_bf16).norm() / ref_polar.norm()
        print(f"  BF16 ({m:3d}x{n:4d}) Muon-5 polar rel_err={err_muon:.2e}")

        _ = newton_schulz_muon(mat32, steps=5)
        _ = tikhonov_polar_ns(mat32, tau=1.0, max_steps=8)
        t0 = time.perf_counter()
        for _ in range(30):
            _ = newton_schulz_muon(mat32, steps=5)
        t_muon = (time.perf_counter() - t0) / 30 * 1000

        t0 = time.perf_counter()
        for _ in range(30):
            _ = tikhonov_polar_ns(mat32, tau=1.0, max_steps=8)
        t_wiener = (time.perf_counter() - t0) / 30 * 1000
        print(f"  Time ({m:3d}x{n:4d}): Muon-5={t_muon:.2f}ms | Wiener-Gram-NS={t_wiener:.2f}ms (speedup={t_muon / t_wiener:.2f}x)")


if __name__ == "__main__":
    run_bf16_and_speed()
