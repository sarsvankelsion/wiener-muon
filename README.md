# Wiener-Muon

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24807290.svg)](https://doi.org/10.5281/zenodo.24807290)
[![Paper](https://img.shields.io/badge/Zenodo-Preprint%20v2%20PDF-blue.svg)](https://zenodo.org/records/24818666)
[![CI](https://github.com/sarsvankelsion/wiener-muon/actions/workflows/ci.yml/badge.svg)](https://github.com/sarsvankelsion/wiener-muon/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Official PyTorch implementation, theoretical proofs, and reproducible benchmarks for:

> **Wiener-Muon: An SVD-Free Polar Matrix Optimizer with Adaptive Tikhonov Regularization** *(Preprint v2)*  
> **Author:** Nguyễn Duy Vương (Duy Vuong Nguyen), Song Lo Secondary School  
> **Paper (Zenodo v2):** [https://zenodo.org/records/24818666](https://zenodo.org/records/24818666)  
> **DOI (Latest / All Versions):** [`10.5281/zenodo.24807290`](https://doi.org/10.5281/zenodo.24807290) · **v2 DOI:** [`10.5281/zenodo.24818666`](https://doi.org/10.5281/zenodo.24818666)  
> **LaTeX Source:** [paper/main.tex](paper/main.tex)

---

## Abstract

Matrix-orthogonalized optimizers such as **Muon** accelerate deep neural network training by projecting the momentum matrix $M_t \in \mathbb{R}^{m \times n}$ ($m \le n$) onto its polar factor $\mathrm{msign}(M_t) = UV^\top$. However, pure spectral flattening amplifies stochastic noise in low signal-to-noise (SNR) singular modes and induces a stationary excess-risk floor that grows linearly with matrix dimension $m$. Static clipping methods such as **Soft-Musec** and **Soren** require manually tuned thresholds that vary by orders of magnitude across noise levels and layer widths.

**Wiener-Muon** replaces exact polar projection with the **Tikhonov-regularized polar map**:

$$\Phi_{\tau_t}(M_t) = \left(M_t M_t^\top + \tau_t^2 I_m\right)^{-1/2} M_t,$$

combining two core mechanisms:
1. **Zero-Overhead Online Noise Estimation:** Estimates $\tau_t$ per layer from a lagged, $\mathcal{F}_t$-measurable bias-corrected gradient innovation variance tracker ($G_t - \hat{M}_{t-1}$) with zero extra backward passes and $\mathcal{O}(1)$ scalar state per layer.
2. **SVD-Free $m \times m$ Gram Minimax Cubic Solver:** Computes $\Phi_{\tau_t}(U_t)$ via closed-form equioscillating odd-cubic iterations purely in $m \times m$ Gram space ($m = \min(\text{rows}, \text{cols})$) with certified Krylov–Gershgorin spectral upper bounds, reducing arithmetic cost from $20m^2 n + 10m^3$ to $4m^2 n + 6Km^3 + \mathcal{O}(Pm^2)$ FLOPs ($5\times$ reduction in the $m^2 n$ term for rectangular layers; $2.77\times$–$3.68\times$ wall-clock speedup on $256\times 2048$ and $128\times 2048$ matrices) at $\sim 2.37\times 10^{-3}$ `bfloat16` relative error.

---

## Key Results

| Benchmark | Key Finding |
| :--- | :--- |
| **Stationary Floor Scaling** ($16\times 32 \to 64\times 128$) | Standard Muon excess risk climbs $2.35\times 10^{-2} \to 4.23\times 10^{-2}$; **Wiener-Frob stays flat at $\sim 7.1$–$7.4\times 10^{-3}$** (**$5.7\times$ lower** at $64\times 128$) |
| **Ill-Conditioned Matrix Regression** ($\sigma \in \{0.05, 0.5, 2.0\}$) | Soft-Musec optimal $\gamma^*$ shifts **$25\times$** ($0.02 \to 0.50$); **Wiener-Muon (MP)** adapts automatically and lowers constant-LR floor to $3.50\times 10^{-2}$ at $\sigma=2.0$ |
| **Deep Residual SwiGLU** ($\sigma_y = 0.15$ & $0.45$, 3 seeds) | Soft-Musec ($\gamma=0.05$) degrades to $0.0477$ at $\sigma_y=0.15$; Muon degrades to $0.0814$ at $\sigma_y=0.45$; **Wiener-Muon (MP)** achieves **$0.0327$** and **$0.0652$** across both regimes |
| **TinyShakespeare Causal Transformer** (500 steps, 3 seeds) | Soft-Musec ($\gamma=0.05$) collapses at $2.6770$ val CE; **Wiener-Muon (MP, $c_\tau=0.5$)** tracks $\tau_t \in [0.88, 1.60]\times 10^{-3}$ and reaches **$2.0896$** (vs. AdamW $2.1976$) |
| **`bfloat16` & Rectangular Wall-Clock Speed** ($128\times 2048$, $256\times 2048$) | **$2.36$–$2.38\times 10^{-3}$** `bfloat16` relative error vs. `float64` SVD and **$2.77\times$–$3.68\times$ wall-clock speedup** over 5-step Newton–Schulz Muon |

---

## Installation

```bash
git clone https://github.com/sarsvankelsion/wiener-muon.git
cd wiener-muon
pip install -e .
```

For running all benchmarks and symbolic theorem checks:

```bash
pip install -e ".[dev]"
```

---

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

---

## Repository Structure

```text
wiener-muon/
├── .github/workflows/ci.yml  # Automated unit tests & theorem verification
├── wiener_muon/
│   ├── __init__.py           # Public API exports
│   ├── optimizer.py          # WienerMuon and BaselineMuon / Soft-Musec optimizers
│   └── polar.py              # SVD-free m x m Gram equioscillating cubic solver
├── experiments/
│   ├── models.py             # SwiGLUNet and TinyTransformer architectures
│   ├── matrix_regression.py  # Ill-conditioned stochastic matrix regression
│   ├── stationary_floor.py   # Stationary excess-risk scaling vs. matrix dimension
│   ├── swiglu_noise.py       # Deep Residual SwiGLU under moderate/high label noise
│   ├── shakespeare_lm.py     # TinyShakespeare causal Transformer language modeling
│   └── bf16_benchmark.py     # bfloat16 numerical fidelity & rectangular speedups
├── tests/
│   ├── test_optimizer.py     # PyTorch unit tests
│   └── verify_theory.py      # SymPy & Daleckii-Krein bound verification
├── paper/
│   ├── main.tex              # Complete arXiv-ready LaTeX manuscript
│   └── ARXIV_SUBMISSION.md   # Compilation & submission guide
├── CITATION.cff              # Machine-readable citation (linked to Zenodo DOI)
├── .zenodo.json              # Zenodo archive metadata
├── pyproject.toml            # Python packaging & URLs
└── LICENSE                   # MIT License
```

---

## Reproducing Paper Results

```bash
# Unit tests and symbolic/numerical theorem checks
python -m tests.test_optimizer
python -m tests.verify_theory

# Paper benchmarks
python -m experiments.matrix_regression
python -m experiments.stationary_floor
python -m experiments.swiglu_noise
python -m experiments.shakespeare_lm
python -m experiments.bf16_benchmark
```

---

## Citation

If you use this codebase or reference the paper, please cite the Zenodo record:

```bibtex
@misc{nguyen2026wienermuon,
  author       = {Nguy{\~{\^e}}n, Duy V{\u{u}}{\o}ng},
  title        = {Wiener-Muon: An SVD-Free Polar Matrix Optimizer with Adaptive Tikhonov Regularization},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24818666},
  url          = {https://zenodo.org/records/24818666}
}
```

## License

- **Code:** [MIT License](LICENSE)
- **Paper Preprint (`Wiener-Muon-v2.pdf`):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) via [Zenodo](https://zenodo.org/records/24818666)
