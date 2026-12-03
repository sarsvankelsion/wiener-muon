"""Wiener-Muon: Online Noise-Adaptive Tikhonov Polar Optimization without SVD."""

from .optimizer import BaselineMuon, WienerMuon
from .polar import newton_schulz_muon, tikhonov_polar_ns

__all__ = [
    "WienerMuon",
    "BaselineMuon",
    "tikhonov_polar_ns",
    "newton_schulz_muon",
]
__version__ = "1.0.0"
