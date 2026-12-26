"""Selected ETT experiment, fixed at seed 42 and 24 forecast steps."""
import argparse
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from initialization.sequence_generator import SEED
from exp.exp_basic import MODELS
from exp.exp_main import run

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--data', default='ETTm2', choices=['ETTh1','ETTh2','ETTm1','ETTm2'])
    p.add_argument('--seq_len', type=int, choices=[96], default=96)
    p.add_argument('--label_len', type=int, choices=[48], default=48)
    p.add_argument('--pred_len', type=int, choices=[24], default=24)
    p.add_argument('--seed', type=int, choices=[SEED], default=SEED)
    p.add_argument('--init_method', choices=['chaotic','hyperchaotic'], default='hyperchaotic')
    p.add_argument('--download', action='store_true')
    p.add_argument('--output', type=Path, default=Path('outputs'))
    args = p.parse_args(argv)
    args.freq = 'h' if args.data.startswith('ETTh') else 't'
    return args

if __name__ == '__main__':
    run(parse())
