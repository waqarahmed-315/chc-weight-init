import torch
import torch.nn as nn
from layers.RevIN import RevIN

class LSTM(nn.Module):
    """LSTM: 3 x 512 hidden units, FC head 512 -> 256 -> pred_len, ReLU."""

    def __init__(self, input_dim=7, pred_len=24, hidden_dim=512, num_layers=3, dropout=0.05,
                 revin=False):
        super().__init__()
        self.revin = RevIN(input_dim) if revin else None
        RNN = nn.LSTM
        self.rnn = RNN(input_dim, hidden_dim, num_layers, batch_first=True,
                       dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 512), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(256, pred_len))
        self.pred_len = pred_len

    def forward(self, x, y=None, xm=None, ym=None):
        if self.revin is not None:
            x, = self.revin.normalize(x)
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :]).unsqueeze(-1)
        return self.revin.denormalize(out) if self.revin is not None else out
