# PaySim training

Run from the repository root after `pip install -e ".[paysim-tabular]"`. Place
the original CSV at `data/archive/PaySim.csv`. For the graph control alone,
`pip install -e .` is sufficient.

```sh
python scripts/train_paysim.py --stage prepare
python scripts/train_paysim.py --stage validate
python scripts/run_paysim_no_balance.py
```

Use `--stage prepare`, `--stage validate`, or `--stage train` to run individual
stages. Existing output directories are preserved and cause an error; use new
paths in the JSON configurations for a fresh experiment.

`configs/datasets/PaySim.json` builds the formal no-balance profile in
`data/processed/paysim_no_balance/PaySim`. The CSV reader only selects the
transaction IDs' source fields, step, amount, type and `isFraud`. The label is
used for supervision and evaluation. Equal steps stay in the same split. The
audit checks the original chronology, labels and ordered transaction IDs
against the frozen split fingerprints.

`configs/validation/paysim.json` audits the raw input and builds 35 causal
features. History uses only earlier steps, with 4, 24 and 72 step windows.
The current transaction amount is compared to the training distribution for its
type. The sidecar is bound to the prepared manifest and records its feature names
and training-only normalization. Historical balance-based runs have a separate
schema and are unsuitable for comparison under the formal profile.

`configs/experiments/paysim_full.json` enables the existing `TargetSampler` in
`src/mugel/data/sampling.py`: 5% positive targets, at most four repetitions per
positive, bounded hardness weights, and 145,320 targets per epoch. Sampling
changes training targets only; historical graphs and validation/test distributions
stay intact. The trainer uses unit positive loss weight with this sampler to avoid
double class compensation and saves each epoch's sampled IDs.

The runner fits the CatBoost baseline, the graph control, the type-aware
sampler using chronological training-fold predictions, and the MLP residual.
It then evaluates CatBoost and the graph model chosen by validation AP once
on the test set using their frozen validation macro-F1 thresholds. If CatBoost
is unavailable, the runner fits the graph control and can be rerun after that
dependency is installed. Logs, predictions and metrics go to
`outputs/experiments/PaySim/no_balance`.
