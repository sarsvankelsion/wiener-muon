"""Benchmark 2: Stationary excess risk vs. matrix dimension near W* = 0."""

import numpy as np

from experiments.matrix_regression import _ns_muon_np, _soft_musec_svd, _tikhonov_polar_np


def measure_stationary_floor(
    m: int,
    n: int,
    lr: float = 0.01,
    sigma_total: float = 0.5,
    steps: int = 1200,
    burn_in: int = 600,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    mat_a = np.diag(np.geomspace(1.0, 0.2, m))
    hess = mat_a.T @ mat_a

    def run_method(mode: str, param: float = 0.0) -> float:
        w = np.zeros((m, n))
        mom = np.zeros((m, n))
        beta1, beta2 = 0.95, 0.98
        v_innov = 0.0
        losses = []
        sig_entry = sigma_total / np.sqrt(m * n)
        for t in range(1, steps + 1):
            g = hess @ w + rng.standard_normal((m, n)) * sig_entry
            if mode == "wiener":
                if t >= 3:
                    v_hat = v_innov / (1.0 - beta2 ** (t - 2))
                    tau = param * np.sqrt(((1.0 - beta1) / 2.0) * v_hat)
                else:
                    tau = 0.0
                if t >= 2:
                    m_hat_prev = mom / (1.0 - beta1 ** (t - 1))
                    diff = g - m_hat_prev
                    v_innov = beta2 * v_innov + (1.0 - beta2) * float(np.sum(diff * diff))
            mom = beta1 * mom + (1.0 - beta1) * g
            u_in = beta1 * mom + (1.0 - beta1) * g
            if mode == "muon":
                upd = _ns_muon_np(u_in, steps=5)
            elif mode == "musec":
                upd = _soft_musec_svd(u_in, param)
            else:
                upd = _tikhonov_polar_np(u_in, tau=tau, max_steps=8)
            w = w - lr * upd
            if t > burn_in:
                losses.append(0.5 * float(np.sum((mat_a @ w) ** 2)))
        return float(np.mean(losses))

    return (
        run_method("muon"),
        run_method("musec", 0.05),
        run_method("musec", 0.25),
        run_method("wiener", 1.0 / np.sqrt(m) + 1.0 / np.sqrt(n)),
        run_method("wiener", 1.0),
    )


if __name__ == "__main__":
    print("=== Stationary Excess Risk vs. Matrix Dimension (sigma=0.5, lr=0.01) ===")
    for m in [16, 32, 64]:
        n = 2 * m
        arr = np.array([measure_stationary_floor(m, n, seed=s) for s in (0, 1, 2)])
        means = arr.mean(axis=0)
        print(
            f"  dim=({m:2d}x{n:3d}) | Muon={means[0]:.3e} | Musec(0.05)={means[1]:.3e} | "
            f"Musec(0.25)={means[2]:.3e} | Wiener-MP={means[3]:.3e} | Wiener-Frob={means[4]:.3e} "
            f"(Muon/Wiener-Frob={means[0] / means[4]:.1f}x)",
            flush=True,
        )
