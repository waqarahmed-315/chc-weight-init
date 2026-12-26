import json
import numpy as np
import torch
from data_provider.data_factory import loaders
from utils.metrics import MSE, MAE
from utils.tools import EarlyStopping
from .exp_basic import build, forward, reset_rng, DEVICE

def run(args):
    train, val, test = loaders(args)
    directory = args.output / args.model / args.data / args.init_method
    directory.mkdir(exist_ok=True, parents=True)
    model = build(args)
    reset_rng()
    lr = 5e-4 if args.model in ('LSTM', 'GRU') else 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedules = torch.optim.lr_scheduler
    warm = schedules.LinearLR(opt, start_factor=0.1, total_iters=3)
    cosine = schedules.CosineAnnealingLR(opt, T_max=7, eta_min=1e-6)
    scheduler = schedules.SequentialLR(opt, [warm, cosine], milestones=[3])
    stop = EarlyStopping(patience=5)
    criterion = torch.nn.MSELoss()
    for epoch in range(10):
        model.train()
        for batch in train:
            opt.zero_grad(set_to_none=True)
            loss = criterion(*forward(args, model, batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            score = float(np.mean([criterion(*forward(args, model, b)).item() for b in val]))
        if not np.isfinite(score):
            raise RuntimeError('Non-finite validation loss')
        print(f'Epoch {epoch+1} validation MSE {score:.6f}', flush=True)
        stop(score, model, str(directory))
        if stop.early_stop:
            break
        scheduler.step()
    model.load_state_dict(torch.load(directory/'checkpoint.pth', map_location=DEVICE, weights_only=True))
    model.eval()
    with torch.no_grad():
        pairs = [tuple(x.cpu().numpy() for x in forward(args, model, b)) for b in test]
    pred, truth = (np.concatenate(items) for items in zip(*pairs))
    metrics = dict(mse=float(MSE(pred, truth)), mae=float(MAE(pred, truth)))
    result = dict(vars(args), **metrics)
    (directory/'results.json').write_text(json.dumps(result, default=str, indent=2))
    print(metrics)
    return metrics
