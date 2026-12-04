"""PyTorch implementations of Wiener-Muon and baseline Muon / Soft-Musec."""

import math
import torch
from torch.optim.optimizer import Optimizer

from .polar import newton_schulz_muon, tikhonov_polar_ns


def _adamw_1d_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> None:
    """Apply an in-place AdamW update to vector or excluded parameters."""
    if len(state) == 0:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(param)
        state["exp_avg_sq"] = torch.zeros_like(param)

    state["step"] += 1
    step = state["step"]
    b1, b2 = betas
    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

    exp_avg.mul_(b1).add_(grad, alpha=1.0 - b1)
    exp_avg_sq.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
    m_hat = exp_avg / (1.0 - b1 ** step)
    v_hat = exp_avg_sq / (1.0 - b2 ** step)

    if weight_decay != 0.0:
        param.mul_(1.0 - lr * weight_decay)
    param.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)


class WienerMuon(Optimizer):
    """Online noise-adaptive Tikhonov-polar optimizer for 2D weight matrices.

    Non-matrix parameters (< 2D) fall back to decoupled AdamW using `adam_lr`.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-2,
        momentum: float = 0.95,
        beta_var: float = 0.98,
        c_tau: float = 1.0,
        scale_mode: str = "mp",
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 10,
        ns_tol: float = 1e-4,
        tau_min: float = 1e-6,
        tau_max: float = 1e2,
        rms_scale: bool = False,
        adam_lr: float | None = None,
        adam_betas: tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
    ):
        if scale_mode not in ("mp", "frob"):
            raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected 'mp' or 'frob'.")
        if not (0.0 < tau_min <= tau_max):
            raise ValueError(f"Expected 0 < tau_min <= tau_max, got ({tau_min}, {tau_max}).")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta_var=beta_var,
            c_tau=c_tau,
            scale_mode=scale_mode,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            ns_tol=ns_tol,
            tau_min=tau_min,
            tau_max=tau_max,
            rms_scale=rms_scale,
            adam_lr=lr if adam_lr is None else adam_lr,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1 = group["momentum"]
            beta2 = group["beta_var"]
            c_tau = group["c_tau"]
            scale_mode = group["scale_mode"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            ns_tol = group["ns_tol"]
            tau_min = group["tau_min"]
            tau_max = group["tau_max"]
            rms_scale = group["rms_scale"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if p.ndim < 2:
                    _adamw_1d_step(
                        p,
                        grad,
                        state,
                        group["adam_lr"],
                        group["adam_betas"],
                        group["adam_eps"],
                        wd,
                    )
                    continue

                orig_shape = p.shape
                g_mat = grad.reshape(orig_shape[0], -1)
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum_buffer"] = torch.zeros_like(g_mat)
                    state["v_innov"] = 0.0

                state["step"] += 1
                t = state["step"]
                m_buf = state["momentum_buffer"]

                # Compute tau_t strictly from history up to step t-1 (F_t-measurable).
                if t >= 3:
                    v_hat = state["v_innov"] / (1.0 - beta2 ** (t - 2))
                    mom_var = max(0.0, ((1.0 - beta1) / 2.0) * v_hat)
                    m_dim, n_dim = min(g_mat.shape), max(g_mat.shape)
                    if scale_mode == "mp":
                        tau = c_tau * math.sqrt(mom_var) * (1.0 / math.sqrt(m_dim) + 1.0 / math.sqrt(n_dim))
                    else:
                        tau = c_tau * math.sqrt(mom_var)
                    tau = min(max(tau, tau_min), tau_max)
                else:
                    tau = 0.0

                # Update innovation tracker after setting tau_t using bias-corrected M_{t-1}.
                if t >= 2:
                    m_hat_prev = m_buf / (1.0 - beta1 ** (t - 1))
                    diff = g_mat - m_hat_prev
                    innov_sq = float((diff.float() * diff.float()).sum().item())
                    state["v_innov"] = beta2 * state["v_innov"] + (1.0 - beta2) * innov_sq

                m_buf.mul_(beta1).add_(g_mat, alpha=1.0 - beta1)
                u_in = (beta1 * m_buf + (1.0 - beta1) * g_mat) if nesterov else m_buf

                upd = tikhonov_polar_ns(u_in, tau=tau, max_steps=ns_steps, tol=ns_tol)
                if rms_scale:
                    upd = upd * math.sqrt(max(1.0, orig_shape[0] / g_mat.shape[1]))

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.reshape(orig_shape), alpha=-lr)

        return loss


class BaselineMuon(Optimizer):
    """Standard 5-step Newton-Schulz Muon (or fixed-gamma Soft-Musec when fixed_gamma > 0)."""

    def __init__(
        self,
        params,
        lr: float = 1e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        rms_scale: bool = False,
        adam_lr: float | None = None,
        adam_betas: tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
        fixed_gamma: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            rms_scale=rms_scale,
            adam_lr=lr if adam_lr is None else adam_lr,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            fixed_gamma=fixed_gamma,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, beta1 = group["lr"], group["momentum"]
            nesterov, wd = group["nesterov"], group["weight_decay"]
            rms_scale, gamma = group["rms_scale"], group["fixed_gamma"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if p.ndim < 2:
                    _adamw_1d_step(
                        p,
                        grad,
                        state,
                        group["adam_lr"],
                        group["adam_betas"],
                        group["adam_eps"],
                        wd,
                    )
                    continue

                orig_shape = p.shape
                g_mat = grad.reshape(orig_shape[0], -1)
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(g_mat)
                m_buf = state["momentum_buffer"]
                m_buf.mul_(beta1).add_(g_mat, alpha=1.0 - beta1)
                u_in = (beta1 * m_buf + (1.0 - beta1) * g_mat) if nesterov else m_buf

                if gamma > 0.0:
                    upd = tikhonov_polar_ns(u_in, tau=gamma, max_steps=8)
                else:
                    upd = newton_schulz_muon(u_in, steps=5)

                if rms_scale:
                    upd = upd * math.sqrt(max(1.0, orig_shape[0] / g_mat.shape[1]))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.reshape(orig_shape), alpha=-lr)

        return loss
