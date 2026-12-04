"""Benchmark 4: TinyShakespeare character-level Causal Transformer (3 seeds)."""

import math
from pathlib import Path
import requests
import torch
import torch.nn.functional as F

from wiener_muon import BaselineMuon, WienerMuon
from experiments.models import TinyTransformer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_shakespeare(data_dir: Path = DEFAULT_DATA_DIR):
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "tinyshakespeare.txt"
    if not path.exists():
        resp = requests.get(DATA_URL, timeout=20)
        resp.raise_for_status()
        path.write_text(resp.text, encoding="utf-8")

    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(data))
    return data[:split], data[split:], len(chars)


def get_batch(data: torch.Tensor, seq_len: int, batch_size: int, gen: torch.Generator):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + seq_len] for i in ix])
    return x, y


def run_shakespeare(seeds: tuple[int, ...] = (0, 1, 2), steps: int = 500, batch_size: int = 32, seq_len: int = 64) -> None:
    train_data, val_data, vocab_size = load_shakespeare()
    print(f"=== TinyShakespeare Causal Transformer (vocab={vocab_size}, seq={seq_len}, steps={steps}, 3 seeds) ===", flush=True)

    val_gen = torch.Generator().manual_seed(4242)
    val_batches = [get_batch(val_data, seq_len, 32, val_gen) for _ in range(16)]

    def eval_val(model: torch.nn.Module) -> float:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for vx, vy in val_batches:
                logits = model(vx)
                total += F.cross_entropy(logits.view(-1, vocab_size), vy.reshape(-1)).item()
        model.train()
        return total / len(val_batches)

    configs = [
        ("AdamW(lr=3e-3)", lambda ps: torch.optim.AdamW(ps, lr=3e-3, weight_decay=1e-2)),
        ("Muon(lr=2e-2)", lambda ps: BaselineMuon(ps, lr=2e-2, rms_scale=True, adam_lr=3e-3)),
        ("SoftMusec(g=0.05,lr=2e-2)", lambda ps: BaselineMuon(ps, lr=2e-2, rms_scale=True, fixed_gamma=0.05, adam_lr=3e-3)),
        ("WienerMuon(mp,c=0.5,lr=2e-2)", lambda ps: WienerMuon(ps, lr=2e-2, c_tau=0.5, scale_mode="mp", rms_scale=True, adam_lr=3e-3)),
        ("WienerMuon(mp,c=1.0,lr=2e-2)", lambda ps: WienerMuon(ps, lr=2e-2, c_tau=1.0, scale_mode="mp", rms_scale=True, adam_lr=3e-3)),
    ]

    log_steps = [50, 100, 200, 300, 400, 500]
    for name, opt_fn in configs:
        final_vals, curves, tau_traj = [], [], []
        for s in seeds:
            torch.manual_seed(s)
            model = TinyTransformer(vocab_size=vocab_size, d_model=64, n_heads=4, n_layers=2, seq_len=seq_len)
            matrix_params = [p for n, p in model.named_parameters() if p.ndim >= 2 and "tok" not in n and "pos" not in n and "head" not in n]
            other_params = [p for n, p in model.named_parameters() if p.ndim < 2 or "tok" in n or "pos" in n or "head" in n]
            if name.startswith("AdamW"):
                opt = opt_fn(model.parameters())
            else:
                opt = opt_fn([{"params": matrix_params}, {"params": other_params, "lr": 3e-3}])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            gen = torch.Generator().manual_seed(1000 + s)
            curve, taus_seed = [], []
            for st in range(1, steps + 1):
                bx, by = get_batch(train_data, seq_len, batch_size, gen)
                opt.zero_grad()
                logits = model(bx)
                loss = F.cross_entropy(logits.view(-1, vocab_size), by.reshape(-1))
                loss.backward()
                opt.step()
                sched.step()
                if st in log_steps:
                    curve.append(eval_val(model))
                    if s == 0 and name == "WienerMuon(mp,c=0.5,lr=2e-2)":
                        t_vals = []
                        for p in matrix_params:
                            pst = opt.state[p]
                            if "v_innov" in pst and pst["step"] >= 3:
                                v_hat = pst["v_innov"] / (1.0 - 0.98 ** (pst["step"] - 2))
                                m_d, n_d = min(p.shape), max(p.shape)
                                t_vals.append(0.5 * math.sqrt(0.025 * v_hat) * (1.0 / math.sqrt(m_d) + 1.0 / math.sqrt(n_d)))
                        taus_seed.append(sum(t_vals) / len(t_vals) if t_vals else 0.0)
            final_vals.append(curve[-1])
            curves.append(curve)
            if taus_seed:
                tau_traj = taus_seed
        ft = torch.tensor(final_vals)
        ct = torch.tensor(curves).mean(dim=0)
        print(f"  {name:30s} | final_val_ce={ft.mean():.4f}+-{ft.std():.4f} | curve={[round(v, 4) for v in ct.tolist()]}", flush=True)
        if tau_traj:
            print(f"    -> mean layer tau_t at {log_steps}: {[round(x, 5) for x in tau_traj]}", flush=True)


if __name__ == "__main__":
    run_shakespeare()
