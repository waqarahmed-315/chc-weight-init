import random
import numpy as np
import torch
from initialization.sequence_generator import SEED
from initialization.weight_assignment import initialize
from models.Informer import Informer
from models.LSTM import LSTM
from models.GRU import GRU
from models.CNN import CNN

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
MODELS = dict(Informer=Informer, LSTM=LSTM, GRU=GRU, CNN=CNN)

def reset_rng():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def build(args):
    reset_rng()
    if args.model == 'Informer':
        model = Informer(7, 7, 1, args.seq_len, args.label_len, args.pred_len,
                         d_model=256, n_heads=8, e_layers=2, d_layers=1, d_ff=512,
                         dropout=0.1, freq=args.freq, device=DEVICE)
    else:
        model = MODELS[args.model](pred_len=args.pred_len, revin=True)
    initialize(model, args.model, args.init_method, args.output / 'streams' / args.model)
    return model.float().to(DEVICE)

def forward(args, model, batch):
    x, y, xm, ym = batch
    x, y = x.float().to(DEVICE), y.float().to(DEVICE)
    if args.model == 'Informer':
        known = y[:, :args.label_len, :].repeat(1, 1, 7)
        zeros = x.new_zeros(x.size(0), args.pred_len, 7)
        pred = model(x, xm.float().to(DEVICE), torch.cat([known, zeros], 1), ym.float().to(DEVICE))
    else:
        pred = model(x)
    return pred, y[:, -args.pred_len:, -1:]
