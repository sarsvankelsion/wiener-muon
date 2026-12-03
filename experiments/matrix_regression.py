"""Benchmark 1: Ill-conditioned stochastic matrix regression across noise scales."""

import numpy as np


def _ns_muon_np(mat: np.ndarray, steps: int = 5) -> np.ndarray:
    transpose = mat.shape[0] > mat.shape[1]
    x = mat.T if transpose else mat
    x = x / (np.linalg.norm(x) + 1e-8)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if transpose else x


def _optimal_cubic_coeffs(low: float, high: float):
    r = high * high + high * low + low * low
    s_star = np.sqrt(r / 3.0)
    a = 2.0 / (low - (low ** 3) / r + (2.0 / 3.0) * s_star)
    b = -a / r
    eps = (2.0 / 3.0) * a * s_star - 1.0
    return a, b, max(1e-12, 1.0 - eps), 1.0 + eps


def _tikhonov_polar_np(mat: np.ndarray, tau: float, max_steps: int = 8, tol: float = 1e-4) -> np.ndarray:
    if tau <= 0.0:
        return _ns_muon_np(mat, steps=5)
    transpose = mat.shape[0] > mat.shape[1]
    x = mat.T if transpose else mat
    m, _ = x.shape

    gram = x @ x.T
    gram[np.diag_indices(m)] += tau * tau
    row_norms = np.sum(gram * gram, axis=1)
    v = gram[int(np.argmax(row_norms))].copy()
    vn = np.linalg.norm(v)
    if vn > 0:
        v /= vn
    for _ in range(10):
        v = gram @ v
        vn = np.linalg.norm(v)
        if vn > 0:
            v /= vn

    gv = gram @ v
    theta = float(v @ gv)
    res = float(np.linalg.norm(gv - theta * v))
    lam_inf = float(np.max(np.sum(np.abs(gram), axis=1)))
    lam_max = min(lam_inf, max(1.05 * (theta + res), tau * tau + 1e-12))

    ak = gram / lam_max
    low = max(float(np.sqrt((tau * tau) / lam_max)), 1e-4)
    high = 1.0
    b_rel = np.eye(m)
    eye = np.eye(m)
    for _ in range(max_steps):
        if high - low < tol:
            break
        a, b, low_next, high_next = _optimal_cubic_coeffs(low, high)
        poly = a * eye + b * ak
        b_rel = poly @ b_rel
        ak = (poly @ poly) @ ak
        low, high = low_next, high_next
    out = (b_rel / np.sqrt(lam_max)) @ x
    return out.T if transpose else out


def _soft_musec_svd(mat: np.ndarray, gamma: float) -> np.ndarray:
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    return (u * (s / np.sqrt(s * s + gamma * gamma))) @ vt


def run_matrix_regression(seed: int = 42, steps: int = 1500, noise_std: float = 0.5) -> None:
    rng = np.random.default_rng(seed)
    m, n = 32, 64
    ua, _ = np.linalg.qr(rng.standard_normal((m, m)))
    va, _ = np.linalg.qr(rng.standard_normal((m, m)))
    mat_a = ua @ np.diag(np.geomspace(1.0, 0.05, m)) @ va.T

    ub, _ = np.linalg.qr(rng.standard_normal((n, n)))
    vb, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sb = np.concatenate([np.geomspace(2.0, 0.3, 8), np.full(n - 8, 0.02)])
    mat_b = ub @ np.diag(sb) @ vb.T

    w_star = rng.standard_normal((m, n)) / np.sqrt(m * n) * 2.0
    target = mat_a @ w_star @ mat_b

    def loss_fn(w):
        res = mat_a @ w @ mat_b - target
        return 0.5 * float(np.sum(res * res))

    def stoch_grad(w):
        res = mat_a @ w @ mat_b - target
        return mat_a.T @ res @ mat_b.T + rng.standard_normal((m, n)) * (noise_std / np.sqrt(m * n))

    w0 = rng.standard_normal((m, n)) * 0.5
    results = {}

    for lr in [0.1, 0.3, 0.5, 1.0]:
        w, mom = w0.copy(), np.zeros_like(w0)
        hist = []
        for t in range(1, steps + 1):
            g = stoch_grad(w)
            mom = 0.9 * mom + 0.1 * g
            w = w - lr * mom
            if t % 50 == 0:
                hist.append(loss_fn(w))
        results[f"SGD-M(lr={lr})"] = hist

    for lr in [0.005, 0.01, 0.02, 0.05]:
        w, mom, v = w0.copy(), np.zeros_like(w0), np.zeros_like(w0)
        hist = []
        for t in range(1, steps + 1):
            g = stoch_grad(w)
            mom = 0.9 * mom + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            w = w - lr * (mom / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            if t % 50 == 0:
                hist.append(loss_fn(w))
        results[f"Adam(lr={lr})"] = hist

    for sched in ["const", "cos"]:
        for lr in [0.01, 0.02, 0.05, 0.1]:
            w, mom = w0.copy(), np.zeros_like(w0)
            hist = []
            for t in range(1, steps + 1):
                g = stoch_grad(w)
                mom = 0.95 * mom + 0.05 * g
                u_in = 0.95 * mom + 0.05 * g
                eta = lr if sched == "const" else lr * 0.5 * (1 + np.cos(np.pi * t / steps))
                w = w - eta * _ns_muon_np(u_in, steps=5)
                if t % 50 == 0:
                    hist.append(loss_fn(w))
            results[f"Muon({sched},lr={lr})"] = hist

    for sched in ["const", "cos"]:
        for gamma in [0.02, 0.1, 0.5]:
            for lr in [0.02, 0.05, 0.1]:
                w, mom = w0.copy(), np.zeros_like(w0)
                hist = []
                for t in range(1, steps + 1):
                    g = stoch_grad(w)
                    mom = 0.95 * mom + 0.05 * g
                    u_in = 0.95 * mom + 0.05 * g
                    eta = lr if sched == "const" else lr * 0.5 * (1 + np.cos(np.pi * t / steps))
                    w = w - eta * _soft_musec_svd(u_in, gamma)
                    if t % 50 == 0:
                        hist.append(loss_fn(w))
                results[f"SoftMusec(g={gamma},{sched},lr={lr})"] = hist

    beta1, beta2 = 0.95, 0.98
    for sched in ["const", "cos"]:
        for c_tau in [1.0, 2.0]:
            for lr in [0.02, 0.05, 0.1]:
                w, mom = w0.copy(), np.zeros_like(w0)
                v_innov = 0.0
                hist = []
                for t in range(1, steps + 1):
                    g = stoch_grad(w)
                    if t >= 3:
                        v_hat = v_innov / (1.0 - beta2 ** (t - 2))
                        mom_var = ((1.0 - beta1) / 2.0) * v_hat
                        tau = c_tau * np.sqrt(mom_var) * (1.0 / np.sqrt(m) + 1.0 / np.sqrt(n))
                    else:
                        tau = 0.0
                    if t >= 2:
                        m_hat_prev = mom / (1.0 - beta1 ** (t - 1))
                        diff = g - m_hat_prev
                        v_innov = beta2 * v_innov + (1.0 - beta2) * float(np.sum(diff * diff))
                    mom = beta1 * mom + (1.0 - beta1) * g
                    u_in = beta1 * mom + (1.0 - beta1) * g
                    eta = lr if sched == "const" else lr * 0.5 * (1 + np.cos(np.pi * t / steps))
                    w = w - eta * _tikhonov_polar_np(u_in, tau, max_steps=8)
                    if t % 50 == 0:
                        hist.append(loss_fn(w))
                results[f"WienerMuon(MP,c={c_tau},{sched},lr={lr})"] = hist

    print(f"=== Matrix Regression (noise_std={noise_std}) ===")
    for fam in ["SGD-M", "Adam", "Muon", "SoftMusec", "WienerMuon"]:
        fam_items = sorted([kv for kv in results.items() if kv[0].startswith(fam)], key=lambda kv: kv[1][-1])
        best_n, best_h = fam_items[0]
        print(f"  Best {fam:11s}: {best_n:38s} | final={best_h[-1]:.4e}")
    for fam in ["Muon", "SoftMusec", "WienerMuon"]:
        fam_items = sorted([kv for kv in results.items() if kv[0].startswith(fam) and "const" in kv[0]], key=lambda kv: kv[1][-1])
        best_n, best_h = fam_items[0]
        print(f"    Const {fam:10s}: {best_n:38s} | final={best_h[-1]:.4e}")


if __name__ == "__main__":
    for ns in [0.05, 0.5, 2.0]:
        run_matrix_regression(seed=42, steps=1500, noise_std=ns)
