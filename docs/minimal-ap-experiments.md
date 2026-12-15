# Minimal AP experiments

Run from the repository root after installing the package. Point each config's
`data_dir` and `data.feature_dir` to the existing prepared dataset and feature
sidecar. Use a fresh `run_dir` for every run.

| Configs in `configs/experiments` | Control |
| --- | --- |
| `li_small_coverage_baseline.json`, `li_small_coverage_wide.json` | One epoch of BCE at 5% and 2.5% positives. The automatic epoch size preserves the positive draw count and increases the negative draw count. |
| `hi_small_coverage_baseline.json`, `hi_small_coverage_wide.json` | Repeat the coverage comparison if LI-Small validation AP improves. Both runs use Focal with gamma 2 and positive weight 2. |
| `paysim_full.json`, `paysim_feature_residual.json` | Compare the graph model with and without the zero-initialized linear residual from the 21 causal features. Keep the same sampling, loss and training schedule. |

Use `python -m mugel.cli train --config <config>`. Reuse the saved PaySim baseline
only if the training settings, code and data fingerprints match. Both sides of
each comparison use full validation and test splits. For a saved baseline that
used a binary F1 threshold, recompute the macro-F1 threshold from its validation
scores when comparing results.

```sh
python scripts/compare_ap_runs.py <baseline-run-dir> <adjusted-run-dir>
```

Add `--paysim-csv <raw-csv>` for the `TRANSFER` AP. The comparison includes the
first epoch's training coverage, validation and test AP, precision@100, precision
at the first cutoff reaching 50% recall, and macro-F1 using a validation threshold
for each run. Record the validation AP decision before comparing test metrics.
