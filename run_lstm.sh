#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python run.py --model LSTM --data ETTm2 --seq_len 96 --label_len 48 --pred_len 24 --seed 42 --init_method "${1:-hyperchaotic}" --download
