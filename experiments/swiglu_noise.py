"""Benchmark 3: Deep Residual SwiGLU generalization under moderate and high label noise."""

import torch
import torch.nn.functional as F

from wiener_muon import BaselineMuon, WienerMuon
from experiments.models import SwiGLUNet


def run_swiglu_noise_ablation(
    label_noise: float,
    seeds: tuple[int, ...] = (0, 1, 2),
    steps: int = 400,
    batch_size: int = 64,
) -> None:
    print(f"=== SwiGLU Ablation (label_noise={label_noise}, steps={steps}, 3 seeds) ===", flush=True)
    torch.manual_seed(999)
    teacher = SwiGLUNet(d_in=48, d_hid=96, d_out=12, depth=2)
    for p in teacher.parameters():
        p.requires_grad_(False)

    scales = torch.logspace(0, -1.5, 48)
    x_train = torch.randn(4096, 48) * scales
    with torch.no_grad():
        y_clean = teacher(x_train)
        y_train = y_clean + label_noise * torch.randn_like(y_clean)
    x_test = torch.randn(1024, 48) * scales
    with torch.no_grad():
        y_test = teacher(x_test)

    configs = [
        ("AdamW(lr=3e-3)", lambda ps: torch.optim.AdamW(ps, lr=3e-3, weight_decay=1e-4)),
        ("Muon(lr=1e-2)", lambda ps: BaselineMuon(ps, lr=1e-2, rms_scale=True, adam_lr=3e-3)),
        ("Muon(lr=2e-2)", lambda ps: BaselineMuon(ps, lr=2e-2, rms_scale=True, adam_lr=3e-3)),
        ("SoftMusec(g=0.05,lr=2e-2)", lambda ps: BaselineMuon(ps, lr=2e-2, rms_scale=True, fixed_gamma=0.05, adam_lr=3e-3)),
        ("WienerMuon(mp,c=1.0,lr=2e-2)", lambda ps: WienerMuon(ps, lr=2e-2, c_tau=1.0, scale_mode="mp", rms_scale=True, adam_lr=3e-3)),
        ("WienerMuon(mp,c=1.5,lr=2e-2)", lambda ps: WienerMuon(ps, lr=2e-2, c_tau=1.5, scale_mode="mp", rms_scale=True, adam_lr=3e-3)),
    ]

    for name, opt_fn in configs:
        tr_list, te_list = [], []
        for s in seeds:
            torch.manual_seed(s)
            model = SwiGLUNet(d_in=48, d_hid=96, d_out=12, depth=2)
            opt = opt_fn(model.parameters())
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            gen = torch.Generator().manual_seed(100 + s)
            for _ in range(steps):
                idx = torch.randint(0, x_train.shape[0], (batch_size,), generator=gen)
                opt.zero_grad()
                loss = F.mse_loss(model(x_train[idx]), y_train[idx])
                loss.backward()
                opt.step()
                sched.step()
            with torch.no_grad():
                tr_list.append(F.mse_loss(model(x_train), y_clean).item())
                te_list.append(F.mse_loss(model(x_test), y_test).item())
        tr_t, te_t = torch.tensor(tr_list), torch.tensor(te_list)
        print(
            f"  {name:30s} | clean_train={tr_t.mean():.4f}+-{tr_t.std():.4f} | test={te_t.mean():.4f}+-{te_t.std():.4f}",
            flush=True,
        )


if __name__ == "__main__":
    run_swiglu_noise_ablation(0.15)
    run_swiglu_noise_ablation(0.45)
