# PaySim training

Run from the repository root after `pip install -e .` and place the original
CSV at `data/raw/archive/PaySim.csv`.

```sh
python scripts/train_paysim.py
```

Use `--stage prepare`, `--stage validate`, or `--stage train` to run individual
stages. Existing output directories are preserved and cause an error; use new
paths in the JSON configurations for a fresh experiment.

`configs/datasets/PaySim.json` controls chunked schema validation, nonnegative
amount checks, categorical hashing, log amounts and temporal 70/15/15 splits.
Equal timestamps stay in the same split. Labels, fraud flags and balance columns
are excluded from model covariates.

`configs/validation/paysim.json` audits the raw input and builds 21 causal sender,
receiver and pair features from strictly earlier transactions (24-step long and
4-step short windows). Normalization uses training rows only. The implementation
is in `src/mugel/data/preprocess.py` and `src/mugel/data/features.py`.
The sidecar features drive sampling hardness; the current model encoder retains
its existing input dimensions and does not directly concatenate these 21 columns.

`configs/experiments/paysim_full.json` enables the existing `TargetSampler` in
`src/mugel/data/sampling.py`: 5% positive targets, at most four repetitions per
positive, bounded hardness weights, and an automatically sized epoch. Sampling
changes training targets only; historical graphs and validation/test distributions
stay intact. The trainer uses unit positive loss weight with this sampler to avoid
double class compensation and saves each epoch's sampled IDs.

PaySim has no reference laundering groups, so supervised group loss is disabled.
Semantic API calls are disabled by default. CPU is the portable default; set
`device` to `cuda` when available. Full-data training can be expensive; this
configuration does not assert measured performance or a completed training run.
