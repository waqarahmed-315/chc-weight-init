import torch
import torch.nn as nn
from layers.RevIN import RevIN
from layers.ConvBlocks import conv_blocks

class CNN(nn.Module):
    """1D CNN: 7 -> 64 -> 256 -> 512 (kernel 3), max-pooling after conv 2 and 3, FC 512 -> 256 -> pred_len, ReLU."""

    def __init__(self, input_dim=7, seq_len=96, pred_len=24, dropout=0.05, revin=False):
        super().__init__()
        self.revin = RevIN(input_dim) if revin else None
        self.conv_layers = conv_blocks(input_dim, dropout)
        flat = 512 * (seq_len // 4)
        self.fc_layers = nn.Sequential(nn.Linear(flat, 512), nn.ReLU(), nn.Dropout(dropout),
                                       nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
                                       nn.Linear(256, pred_len))
        self.pred_len = pred_len

    def forward(self, x, y=None, xm=None, ym=None):
        if self.revin is not None:
            x, = self.revin.normalize(x)
        h = self.conv_layers(x.permute(0, 2, 1))
        out = self.fc_layers(h.flatten(1)).unsqueeze(-1)
        return self.revin.denormalize(out) if self.revin is not None else out
