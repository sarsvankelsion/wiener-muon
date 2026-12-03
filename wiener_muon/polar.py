"""SVD-free matrix polar and Tikhonov-polar solvers."""

import math
import torch


def _optimal_cubic_coeffs(low: float, high: float) -> tuple[float, float, float, float]:
    """Return minimax odd-cubic coefficients (a, b) on [low, high] and next bounds."""
    r = high * high + high * low + low * low
    s_star = math.sqrt(r / 3.0)
    f_low = low - (low ** 3) / r
    f_star = (2.0 / 3.0) * s_star
    a = 2.0 / (f_low + f_star)
    b = -a / r
    eps = f_star * a - 1.0
    return a, b, max(1e-12, 1.0 - eps), 1.0 + eps


@torch.no_grad()
def newton_schulz_muon(mat: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute the standard 5-step quintic Newton-Schulz polar approximation."""
    orig_dtype = mat.dtype
    transpose = mat.shape[0] > mat.shape[1]
    x = (mat.T if transpose else mat).float()
    x = x / (x.norm() + 1e-7)

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x

    out = x.T if transpose else x
    return out.to(orig_dtype)


@torch.no_grad()
def tikhonov_polar_ns(
    mat: torch.Tensor,
    tau: float,
    max_steps: int = 10,
    tol: float = 1e-4,
    power_iters: int = 10,
) -> torch.Tensor:
    """Approximate (M M^T + tau^2 I)^(-1/2) M in m x m Gram space without SVD."""
    if tau <= 1e-12:
        return newton_schulz_muon(mat, steps=5)

    orig_dtype = mat.dtype
    transpose = mat.shape[0] > mat.shape[1]
    x = (mat.T if transpose else mat).float()
    m, _ = x.shape

    gram = x @ x.T
    gram.diagonal().add_(tau * tau)

    # Start power iteration from the heaviest row to avoid poor random overlap,
    # then cap with ||G||_inf so no eigenvalue exceeds u0 = 1 and flips sign.
    row_norm2 = (gram * gram).sum(dim=1)
    v = gram[int(torch.argmax(row_norm2))].clone()
    v_norm = v.norm()
    if v_norm > 0:
        v.div_(v_norm)
    for _ in range(power_iters):
        v = gram @ v
        v_norm = v.norm()
        if v_norm > 0:
            v.div_(v_norm)

    gv = gram @ v
    theta = float(torch.dot(v, gv).item())
    res = float((gv - theta * v).norm().item())
    lam_inf = float(gram.abs().sum(dim=1).max().item())
    lam_max = min(lam_inf, max(1.05 * (theta + res), tau * tau + 1e-12))

    a_k = gram / lam_max
    low = max(math.sqrt((tau * tau) / lam_max), 1e-4)
    high = 1.0

    eye = torch.eye(m, device=x.device, dtype=torch.float32)
    b_rel = eye.clone()

    for _ in range(max_steps):
        if high - low < tol:
            break
        a, b, low_next, high_next = _optimal_cubic_coeffs(low, high)
        poly = a * eye + b * a_k
        b_rel = poly @ b_rel
        a_k = (poly @ poly) @ a_k
        low, high = low_next, high_next

    out = (b_rel / math.sqrt(lam_max)) @ x
    if transpose:
        out = out.T
    return out.to(orig_dtype)
