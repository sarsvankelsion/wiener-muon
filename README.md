# Wiener-Muon

**Online Noise-Adaptive Tikhonov Polar Optimization without Singular Value Decomposition**

Official PyTorch implementation, theoretical verification scripts, and LaTeX manuscript for **Wiener-Muon** ([paper/main.tex](paper/main.tex)).

## Overview

Matrix-orthogonalized optimizers like **Muon** project momentum $M_t \in \mathbb{R}^{m \times n}$ ($m \le n$) onto its polar factor $\operatorname{msign}(M_t) = UV^\top$. While effective in high signal-to-noise regimes, flat polar projection amplifies pure-noise singular directions and produces a stationary excess-risk floor that grows linearly with matrix dimension $m$.

**Wiener-Muon** replaces exact polar projection with the Tikhonov-regularized polar map:

$$\Phi_{\tau_t}(M_t) = \left(M_t M_t^\top + \tau_t^2 I_m\right)^{-1/2} M_t,$$

coupled with two practical components:
1. **Zero-overhead online noise tracking:** Estimates $\tau_t$ per layer from a lagged, $\mathcal{F}_t$-measurable bias-corrected innovation tracker of $G_t - \hat{M}_{t-1}$, adapting automatically across layers and noise regimes without manual threshold tuning.
2. **SVD-free $m \times m$ Gram solver:** Computes $\Phi_{\tau_t}(U_t)$ via closed-form equioscillating odd-cubic iterations solely in $m \times m$ Gram space with certified Krylov–Gershgorin spectral upper bounds, reducing arithmetic cost from $10m^2 n + 5m^3$ to $2m^2 n + \mathcal{O}(Km^3)$ FLOPs ($2.77\times$–$3.68\times$ wall-clock speedup on $256\times 2048$ and $128\times 2048$ matrices) at $\sim 2.37\times 10^{-3}$ `bfloat16` relative error.

## Installation

```bash
git clone https://github.com/sarsvankelsion/wiener-muon.git
cd wiener-muon
pip install -e .
```

## Quick Start

```python
import torch
from wiener_muon import WienerMuon

model = torch.nn.Sequential(
    torch.nn.Linear(128, 512, bias=False),
    torch.nn.GELU(),
    torch.nn.Linear(512, 64, bias=False),
)

optimizer = WienerMuon(
    model.parameters(),
    lr=2e-2,
    momentum=0.95,
    beta_var=0.98,
    c_tau=1.0,
    scale_mode="mp",  # "mp" (Marchenko-Pastur) or "frob" (Frobenius)
    rms_scale=True,
)
```

## Repository Layout

```text
wiener-muon/
├── wiener_muon/
│   ├── __init__.py
│   ├── optimizer.py          # WienerMuon and BaselineMuon / Soft-Musec optimizers
│   └── polar.py              # Gram-space equioscillating cubic solver & baseline NS
├── experiments/
│   ├── models.py             # SwiGLUNet and TinyTransformer architectures
│   ├── matrix_regression.py  # Ill-conditioned stochastic matrix regression
│   ├── stationary_floor.py   # Stationary excess-risk scaling vs. matrix dimension
│   ├── swiglu_noise.py       # Deep Residual SwiGLU under moderate/high label noise
│   ├── shakespeare_lm.py     # TinyShakespeare causal Transformer language modeling
│   └── bf16_benchmark.py     # bfloat16 numerical fidelity & rectangular speedups
├── tests/
│   ├── test_optimizer.py     # Unit tests for optimizer & polar solver
│   └── verify_theory.py      # SymPy & Daleckii-Krein bound verification
├── paper/
│   ├── main.tex              # Complete arXiv-ready LaTeX manuscript
│   └── ARXIV_SUBMISSION.md   # arXiv / Zenodo submission checklist
├── CITATION.cff
├── .zenodo.json
└── pyproject.toml
```

## Reproducing Paper Results

```bash
# Unit tests and symbolic/numerical theorem checks
python -m tests.test_optimizer
python -m tests.verify_theory

# Benchmarks (Tables 2-6 and Figures 1-2 in paper/main.tex)
python -m experiments.matrix_regression
python -m experiments.stationary_floor
python -m experiments.swiglu_noise
python -m experiments.shakespeare_lm
python -m experiments.bf16_benchmark
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{nguyen2026wienermuon,
  author       = {Nguy{\~{\^e}}n, Duy V{\u{u}}{\o}ng},
  title        = {Wiener-Muon: Online Noise-Adaptive Tikhonov Polar Optimization without Singular Value Decomposition},
  year         = {2026},
  howpublished = {\url{https://github.com/sarsvankelsion/wiener-muon}}
}
```

## License

MIT License — see [LICENSE](LICENSE).
