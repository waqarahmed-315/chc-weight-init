# Dynamical weight initialization for time series forecasting

Selected implementation for *A Cross-Architectural Weight Initialization Framework Driven by Chaotic and Hyperchaotic Dynamics for Long-Term Time Series Forecasting*.

Choose one source per run. Chaotic initialization uses the Lorenz system. Hyperchaotic initialization uses the four-dimensional system described in the paper. Both methods generate a separate trajectory for each parameter block.

## Experiment

Each model uses 96 observations of seven variables to forecast oil temperature (OT) for the next **24 steps**, with **seed 42**. The Informer decoder receives 48 observed target values. The default ETTm2 example forecasts six hours. For hourly datasets the same horizon covers one day.

## Run

Use Python 3.12 in a fresh environment. Run commands from the directory containing `run.py`. For GPU support install a compatible [PyTorch](https://pytorch.org/get-started/locally/) build first.

```bash
python -m pip install -r requirements.txt
python run.py --model Informer --data ETTm2 --seq_len 96 --label_len 48 --pred_len 24 --init_method hyperchaotic --seed 42 --download
```

Replace `Informer` with `LSTM`, `GRU` or `CNN`. Use `--init_method chaotic` to select the Lorenz source. The download flag fetches a missing CSV from [ETDataset](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small). For offline use place the selected ETTh1, ETTh2, ETTm1 or ETTm2 CSV in `data/ETT/` and omit the flag.

For Bash users each launcher accepts either method as its first argument. Run one command at a time.

```bash
bash scripts/run_informer.sh hyperchaotic
bash scripts/run_lstm.sh chaotic
bash scripts/run_gru.sh hyperchaotic
bash scripts/run_cnn.sh chaotic
```

## Implementation guide

| Directory | Contents |
|---|---|
| data_provider | ETT splits, training-set scaling, input windows and loaders |
| exp | Model construction, training, validation, checkpoint selection and evaluation |
| initialization | RK4 integration, block identifiers, sampling, caching, normalization, variance scaling and assignment |
| layers | Attention, encoder and decoder, embeddings, RevIN and convolutional blocks |
| models | Informer, LSTM, GRU and CNN |
| scripts | Four launchers |
| utils | Masks, time features, error metrics and training utilities |

The first run can take substantial CPU time. The two sources use sampling strides of 55,188 and 7,752 RK4 steps, respectively. Cached sequences are stored under `outputs/streams/`. The direct forecasting layers retain the first 24 rows of a 720-row reference stream to preserve the original initialization. The forecast length stays at 24.

Training uses AdamW, three warm-up epochs, cosine decay, gradient clipping and at most ten epochs. The model with the lowest validation MSE is evaluated on the test split. Each run writes `checkpoint.pth` and `results.json` under `outputs/<model>/<dataset>/<method>/`. MSE and MAE are reported on the dataset-standardized OT scale. Use a different `--output` directory to preserve previous results.

## Scope and citation

This single-seed example illustrates the two initialization methods. It does not reproduce the paper's aggregate results. Data, trained weights and experiment logs are excluded. See [CITATION.cff](CITATION.cff) for manuscript details. Architecture references include [Informer](https://github.com/zhouhaoyi/Informer2020) and [RevIN](https://github.com/ts-kim/RevIN).
