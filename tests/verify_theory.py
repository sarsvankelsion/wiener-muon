"""Symbolic and numerical verification of Theorems 1-4 for Wiener-Muon."""

import numpy as np
import sympy as sp


def main() -> None:
    print("=== 1. Symbolic Verification (SymPy) ===")
    s, tau = sp.symbols("s tau", positive=True, real=True)
    psi = sp.sqrt(s ** 2 + tau ** 2) - tau
    phi = sp.diff(psi, s)
    phi_prime = sp.diff(phi, s)
    print("psi'(s)  =", sp.simplify(phi))
    print("psi''(s) =", sp.simplify(phi_prime))

    x_sym = sp.Symbol("x_sym", positive=True, real=True)
    s_opt = tau * x_sym / sp.sqrt(1 - x_sym ** 2)
    psi_star = sp.simplify(s_opt * x_sym - (sp.sqrt(s_opt ** 2 + tau ** 2) - tau))
    print(
        "Fenchel conjugate psi*(0.6, 2.0):",
        float(psi_star.subs({x_sym: 0.6, tau: 2.0})),
        "vs closed-form:",
        float((tau * (1 - sp.sqrt(1 - x_sym ** 2))).subs({x_sym: 0.6, tau: 2.0})),
    )

    low, high = sp.symbols("low high", positive=True)
    r = high ** 2 + high * low + low ** 2
    s_star = sp.sqrt(r / 3)
    a_coeff = 2 / (low - low ** 3 / r + sp.Rational(2, 3) * s_star)
    b_coeff = -a_coeff / r
    p_cub = lambda z: a_coeff * z + b_coeff * z ** 3
    print("OptCubic p(low) - p(high) =", sp.simplify(p_cub(low) - p_cub(high)))
    print("OptCubic p(low) + p(s*)   =", sp.simplify(p_cub(low) + p_cub(s_star)))

    print("\n=== 2. Daleckii-Krein Hessian Bounds & Lipschitzness ===")
    rng = np.random.default_rng(123)
    m, n, tau_val = 12, 16, 0.75

    def phi_mat(mat: np.ndarray) -> np.ndarray:
        u, sv, vt = np.linalg.svd(mat, full_matrices=False)
        return (u * (sv / np.sqrt(sv ** 2 + tau_val ** 2))) @ vt

    max_lip_ratio = 0.0
    min_sc_ratio = 1e9
    for _ in range(200):
        m1 = rng.standard_normal((m, n)) * 0.8
        m2 = rng.standard_normal((m, n)) * 0.8
        dm = m1 - m2
        dphi = phi_mat(m1) - phi_mat(m2)
        max_lip_ratio = max(max_lip_ratio, float(np.linalg.norm(dphi) / np.linalg.norm(dm)))
        s_max = max(np.linalg.norm(m1, 2), np.linalg.norm(m2, 2))
        mu_bound = (tau_val ** 2) / ((s_max ** 2 + tau_val ** 2) ** 1.5)
        sc_val = float(np.sum(dphi * dm)) / (np.linalg.norm(dm) ** 2)
        min_sc_ratio = min(min_sc_ratio, sc_val / mu_bound)

    assert max_lip_ratio <= 1.0 / tau_val + 1e-12
    assert min_sc_ratio >= 1.0 - 1e-12
    print(f"Max ||Phi(M1)-Phi(M2)||_F / ||M1-M2||_F = {max_lip_ratio:.6f} <= 1/tau = {1.0 / tau_val:.6f}")
    print(f"Min observed <dPhi, dM> / (mu_bound ||dM||^2) = {min_sc_ratio:.6f} >= 1.0")


if __name__ == "__main__":
    main()
