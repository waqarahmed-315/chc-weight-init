import torch.nn as nn

def conv_blocks(input_dim, dropout):
    return nn.Sequential(
            nn.Conv1d(input_dim, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(64, 256, 3, padding=1), nn.BatchNorm1d(256), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(dropout),
            nn.Conv1d(256, 512, 3, padding=1), nn.BatchNorm1d(512), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(dropout))
