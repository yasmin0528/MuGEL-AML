"""Compare completed controls on the same splits with validation-only macro-F1 thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np

from mugel.evaluation.metrics import choose_threshold, ranked_counts, transaction_metrics


def read_config(run):
    return json.loads((run / 'config.json').read_text(encoding='utf-8'))


def first_draw(run, config, split_ids):
    data = Path(config['data_dir'])
    y = np.load(data / 'y.npy', mmap_mode='r', allow_pickle=False)
    draw = np.load(run / 'train_draw_epoch_1.npy', allow_pickle=False)
    if not np.isin(draw, split_ids).all():
        raise ValueError(f'Sample outside the labeled training pool: {run}')
    rows = np.unique(draw)
    n_pos = int(y[rows].sum())
    n_neg = len(rows) - n_pos
    return dict(positive_draws=int(y[draw].sum()), unique_positives=n_pos, unique_negatives=n_neg,
                negative_coverage=n_neg / int((y[split_ids] == 0).sum()))


def summarize(y, scores, threshold, transfer=None):
    metrics = transaction_metrics(y, scores, threshold, f1_average='macro')
    _, tp, fp, positives, _ = ranked_counts(y, scores)
    if positives == 0:
        raise ValueError('Precision at 50% recall requires positive labels')
    at_half = np.searchsorted(tp, (positives + 1) // 2)
    metrics['precision_at_50_percent_recall'] = float(tp[at_half] / (tp[at_half] + fp[at_half]))
    if transfer is not None:
        metrics['transfer_ap'] = transaction_metrics(y[transfer], scores[transfer], threshold)['auprc']
    return metrics


def transfer_masks(raw_csv, config, samples, predictions):
    import pandas as pd

    if config.get('dataset') != 'PaySim':
        raise ValueError('--paysim-csv can only be used with PaySim runs')
    raw = pd.read_csv(raw_csv, usecols=['type', 'isFraud'], dtype={'type': 'category', 'isFraud': 'int8'})
    data = Path(config['data_dir'])
    ids = np.load(data / 'transaction_id.npy', mmap_mode='r', allow_pickle=False)
    if len(raw) != len(ids):
        raise ValueError('Raw CSV row count differs from the prepared PaySim data')
    masks = {}
    for split in ('val', 'test'):
        tx = ids[samples[split]]
        if split == 'test' and not np.array_equal(tx, predictions['transaction_id']):
            raise ValueError('Test transaction order differs from the prepared PaySim data')
        if not np.array_equal(raw['isFraud'].to_numpy()[tx], predictions['y_' + split]):
            raise ValueError(f'Raw labels differ from saved {split} predictions')
        masks[split] = raw['type'].to_numpy()[tx] == 'TRANSFER'
    return masks


def compare(baseline, adjusted, raw_csv=None):
    runs = (baseline, adjusted)
    configs = [read_config(run) for run in runs]
    for key in ('source_sha256', 'data_fingerprint', 'torch', 'numpy'):
        original, changed = (config['provenance'][key] for config in configs)
        if original != changed:
            raise ValueError(f'Runs have different {key}')

    with (np.load(baseline / 'sample_ids.npz', allow_pickle=False) as ids0,
          np.load(adjusted / 'sample_ids.npz', allow_pickle=False) as ids1,
          np.load(baseline / 'predictions.npz', allow_pickle=False) as p0,
          np.load(adjusted / 'predictions.npz', allow_pickle=False) as p1):
        for key in ('labeled_train', 'val', 'test'):
            if not np.array_equal(ids0[key], ids1[key]):
                raise ValueError(f'Runs have different {key} rows or ordering')
        for key in ('transaction_id', 'y_val', 'y_test'):
            if not np.array_equal(p0[key], p1[key]):
                raise ValueError(f'Prediction files differ in {key}')

        masks = transfer_masks(raw_csv, configs[0], ids0, p0) if raw_csv else {}
        result = {}
        for name, run, config, samples, preds in zip(
                ('baseline', 'adjusted'), runs, configs, (ids0, ids1), (p0, p1)):
            threshold = choose_threshold(preds['y_val'], preds['val'], average='macro')
            result[name] = dict(
                run=str(run),
                first_draw=first_draw(run, config, samples['labeled_train']),
                validation=summarize(preds['y_val'], preds['val'], threshold, masks.get('val')),
                test=summarize(preds['y_test'], preds['test'], threshold, masks.get('test')),
            )
        result['ap_delta'] = {
            split: result['adjusted'][split]['auprc'] - result['baseline'][split]['auprc']
            for split in ('validation', 'test')
        }
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('adjusted', type=Path)
    parser.add_argument('--paysim-csv', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.adjusted, args.paysim_csv), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
