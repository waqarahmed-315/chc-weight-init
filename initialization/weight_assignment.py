import numpy as np
import torch
from torch import nn
from .sequence_generator import streams as generate, blocks, model_kind, _targets, _QKV, GATES, hc_stream
from .normalization import _std_clip_std
from .weight_scaling import _sigma, _role_gain, direct_scale


def _attention(model, streams, n_heads):
    for n, m in _targets(model):
        W = m.weight
        D_o, D_i = W.shape[0], int(np.prod(W.shape[1:]))
        if n.endswith(_QKV):
            D_h = D_o // n_heads
            Z = np.concatenate([
                _std_clip_std(streams[f"{n}.weight.head_{h}"].astype(np.float64).reshape(D_h, D_i))
                for h in range(n_heads)], axis=0)
        else:
            Z = _std_clip_std(streams[f"{n}.weight"].astype(np.float64).reshape(D_o, D_i), axis=1)
        W.copy_(torch.as_tensor(_role_gain(n) * _sigma(n, W) * Z, dtype=W.dtype,
                                device=W.device).reshape(W.shape))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def _direct(model, streams, source):
    kind = model_kind(model)
    params = dict(model.named_parameters())
    for q, tname, role, sl, rows, cols, srows in blocks(model):
        W = params[tname]
        raw = streams[q].astype(np.float64).reshape(srows, cols)[:rows]
        B = direct_scale(role, rows, cols) * _std_clip_std(raw, axis=1)
        W[sl].copy_(torch.as_tensor(B, dtype=W.dtype, device=W.device).reshape(W[sl].shape))
    if kind in ("lstm", "gru"):                             # recurrent biases at the default variance 1/(3H)
        for n, m in model.named_modules():
            if isinstance(m, (nn.LSTM, nn.GRU)):
                for pn, p in m.named_parameters():
                    if pn.startswith("bias_"):
                        H = p.shape[0] // len(GATES[kind])
                        v = hc_stream(source, p.numel(), f"bias|{n}.{pn}")
                        B = direct_scale("recurrent", H, 1) * _std_clip_std(v)
                        p.copy_(torch.as_tensor(B, dtype=p.dtype, device=p.device))


@torch.no_grad()
def initialize(model, name, source, cache):
    if source not in ("chaotic", "hyperchaotic"):
        raise ValueError(source)
    attention = name == "Informer"
    values = generate(model, source, attention, cache)
    for layer in model.modules():
        if isinstance(layer, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)
        if not attention and isinstance(layer, (nn.Linear, nn.Conv1d)) and layer.bias is not None:
            nn.init.zeros_(layer.bias)
    if attention:
        _attention(model, values, 8)
    else:
        _direct(model, values, source)
    return model
