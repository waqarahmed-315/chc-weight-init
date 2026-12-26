"""One experiment seed. Block identifiers produce distinct initial states."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import hashlib
import math
import numpy as np
import torch.nn as nn
from .dynamical_systems import SYSTEMS, _INTEGRATOR, sampling_stride

SEED = 42
IC_SD = 1e-3
MAX_STREAM = 2 ** 19    # largest block per stream (values)
REFERENCE_ROWS = 720          # internal generation size before selecting 24 rows
GATES = {"lstm": ("i", "f", "g", "o"), "gru": ("r", "z", "n")}

def hash_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "little")


def hc_stream(source, n_values, q, return_traj=False):
    """HCStream(N, q): seeded start u* + N(0, 1e-6 I), RK4, burn-in, one state every m Lyapunov times,
    per-coordinate z-score, interleaving; first N values."""
    s = SYSTEMS[source]
    d = s["d"]
    T = max(2, int(math.ceil(n_values / d)))
    rng = np.random.default_rng(hash_seed(SEED, q))
    u0 = np.array(s["u_star"], float) + IC_SD * rng.standard_normal(d)
    traj = _INTEGRATOR[source](u0, s["burn_in_steps"], T, sampling_stride(source), s["dt"],
                               np.array(s["params"], float))
    if not np.all(np.isfinite(traj)):
        raise FloatingPointError(f"{source} stream '{q}' diverged (seed {SEED})")
    v = ((traj - traj.mean(0)) / (traj.std(0) + 1e-12)).reshape(-1)[:n_values]
    return (v, traj) if return_traj else v

_QKV = ("query_projection", "key_projection", "value_projection")


def _skip_weight(name):
    # positional encoding is a fixed buffer; temporal embeddings keep their PyTorch initialization
    return ("temporal_embedding" in name) or ("position_embedding" in name)


def _targets(model):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, (nn.Linear, nn.Conv1d)) and not _skip_weight(n)]


def attention_specs(model, n_heads):
    specs = []
    for n, m in _targets(model):
        D_o, D_i = m.weight.shape[0], int(np.prod(m.weight.shape[1:]))
        if n.endswith(_QKV):
            D_h = D_o // n_heads
            specs += [(f"{n}.weight.head_{h}", D_h * D_i) for h in range(n_heads)]
        else:
            specs.append((f"{n}.weight", D_o * D_i))
    return specs

def model_kind(model):
    for m in model.modules():
        if isinstance(m, nn.LSTM):
            return "lstm"
        if isinstance(m, nn.GRU):
            return "gru"
    return "cnn"


def _output_layer(model):
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]


def _row_groups(rows, cols):
    """Smallest number of equal row groups (dividing `rows`) with at most MAX_STREAM values each."""
    need = max(1, math.ceil(rows * cols / MAX_STREAM))
    for g in range(need, rows + 1):
        if rows % g == 0:
            return g
    return rows


def blocks(model):
    """Every initialized block: (stream name, tensor name, role, row slice, rows, cols, stream rows).
    stream rows > rows only for the output layer (stream generated for REFERENCE_ROWS rows)."""
    kind = model_kind(model)
    out_name = _output_layer(model)
    out = []
    for n, m in model.named_modules():
        if isinstance(m, (nn.LSTM, nn.GRU)):
            gates = GATES[kind]
            for pn, p in m.named_parameters():
                if not pn.startswith("weight_"):
                    continue
                H = p.shape[0] // len(gates)
                role = "recurrent_input" if pn.startswith("weight_ih") else "recurrent_hidden"
                for gi, g in enumerate(gates):
                    out.append((f"{n}.{pn}.gate_{g}", f"{n}.{pn}", role, slice(gi * H, (gi + 1) * H), H,
                                p.shape[1], H))
        elif isinstance(m, (nn.Linear, nn.Conv1d)):
            D_o, D_i = m.weight.shape[0], int(np.prod(m.weight.shape[1:]))
            if n == out_name:
                out.append((f"{n}.weight", f"{n}.weight", "output", slice(0, D_o), D_o, D_i, REFERENCE_ROWS))
                continue
            g = _row_groups(D_o, D_i)
            r = D_o // g
            for k in range(g):
                q = f"{n}.weight" if g == 1 else f"{n}.weight.rows_{k}"
                out.append((q, f"{n}.weight", "hidden", slice(k * r, (k + 1) * r), r, D_i, r))
    return out


def stream_specs(model):
    seen, specs = set(), []
    for q, _, _, _, _, cols, srows in blocks(model):
        if q not in seen:
            seen.add(q)
            specs.append((q, srows * cols))
    return specs


def streams(model, source, is_attention, cache, heads=8):
    specs = attention_specs(model, heads) if is_attention else stream_specs(model)
    folder = Path(cache)
    folder.mkdir(parents=True, exist_ok=True)
    key = repr((source, SEED, specs, SYSTEMS[source], IC_SD))
    path = folder / (hashlib.sha256(key.encode()).hexdigest() + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            return {q: f[q] for q, _ in specs}
    def generate(spec):
        q, n = spec
        return hc_stream(source, n, q).astype(np.float32)
    print(f"Generating {len(specs)} {source} streams at stride {sampling_stride(source)}", flush=True)
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        result = dict(zip((q for q, _ in specs), pool.map(generate, specs)))
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **result)
    tmp.replace(path)
    return result
