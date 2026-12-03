"""Shared neural architectures for Wiener-Muon benchmarks."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUNet(nn.Module):
    """Pre-norm residual MLP with SwiGLU blocks."""

    def __init__(self, d_in: int = 48, d_hid: int = 96, d_out: int = 12, depth: int = 2):
        super().__init__()
        self.inp = nn.Linear(d_in, d_hid, bias=False)
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(d_hid),
                nn.Linear(d_hid, d_hid * 2, bias=False),
                nn.Linear(d_hid, d_hid, bias=False),
            ])
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_hid)
        self.head = nn.Linear(d_hid, d_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for ln, w_up, w_dn in self.blocks:
            u, v = w_up(ln(h)).chunk(2, dim=-1)
            h = h + w_dn(F.silu(u) * v)
        return self.head(self.norm(h))


class TinyTransformer(nn.Module):
    """Minimal pre-norm causal Transformer for character-level language modeling."""

    def __init__(
        self,
        vocab_size: int = 65,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        seq_len: int = 64,
    ):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model),
                "qkv": nn.Linear(d_model, 3 * d_model, bias=False),
                "proj": nn.Linear(d_model, d_model, bias=False),
                "ln2": nn.LayerNorm(d_model),
                "fc1": nn.Linear(d_model, 4 * d_model, bias=False),
                "fc2": nn.Linear(4 * d_model, d_model, bias=False),
            })
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.register_buffer("mask", torch.tril(torch.ones(seq_len, seq_len)).bool())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        bsz, t_len = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(t_len, device=idx.device))
        for blk in self.layers:
            h = blk["ln1"](x)
            q, k, v = blk["qkv"](h).chunk(3, dim=-1)
            q = q.view(bsz, t_len, self.n_heads, self.d_head).transpose(1, 2)
            k = k.view(bsz, t_len, self.n_heads, self.d_head).transpose(1, 2)
            v = v.view(bsz, t_len, self.n_heads, self.d_head).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
            att = att.masked_fill(~self.mask[:t_len, :t_len], float("-inf"))
            att = F.softmax(att, dim=-1)
            out = (att @ v).transpose(1, 2).contiguous().view(bsz, t_len, -1)
            x = x + blk["proj"](out)
            x = x + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](x))))
        return self.head(self.ln_f(x))
