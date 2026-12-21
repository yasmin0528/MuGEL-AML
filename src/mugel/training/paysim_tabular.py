"""Full-distribution CatBoost control and chronological out-of-fold scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..config import load_config, resolve
from ..data.features import FeatureStore, NO_BALANCE_PROFILE, fit_type_amount, type_amount_features
from ..evaluation.metrics import binary_metrics, choose_threshold
from ..evaluation.paysim import report, save_evaluation
from .progress import Progress


class PaySimTable:
    def __init__(self, config):
        self.folder = Path(config['data_dir'])
        self.meta = json.loads((self.folder/'meta.json').read_text(encoding='utf-8'))
        self.features = FeatureStore(self.folder, config['data']['feature_dir'], NO_BALANCE_PROFILE)
        self.vocabulary = self.meta['transaction_types']
        keys = ('split', 'y', 'transaction_type', 'transaction_id', 'amount', 'timestamp')
        self.a = {key: np.load(self.folder/f'{key}.npy', mmap_mode='r') for key in keys}
        self.onehot = np.eye(len(self.vocabulary), dtype=np.float32)

    def matrix(self, rows, reference=None):
        data = self.a
        kinds = data['transaction_type'][rows]
        amount = np.log1p(data['amount'][rows, 0])
        width = len(self.features.names)
        out = np.empty((len(rows), width+1+len(self.vocabulary)), dtype=np.float32)
        out[:, :width] = self.features.raw[rows]
        if reference is not None:
            out[:, width-2:width] = type_amount_features(amount, kinds, reference)
        out[:, width] = amount
        out[:, width+1:] = self.onehot[kinds]
        return out

    def evaluate(self, rows, scores, threshold, out, split):
        labels = self.a['y'][rows]
        result = report(labels, scores, threshold, self.a['transaction_type'][rows], self.vocabulary)
        save_evaluation(out, split, rows, self.a['transaction_id'][rows], labels, scores, result)
        return result


def classifier(config, iterations):
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError('Install the optional paysim-tabular dependencies to run CatBoost') from exc
    return CatBoostClassifier(iterations=iterations, depth=6, learning_rate=.05,
                              loss_function='Logloss', random_seed=config.get('seed', 42),
                              thread_count=config.get('tabular_threads', 4),
                              task_type='CPU', allow_writing_files=False, verbose=100)


def fit(config):
    from importlib.metadata import version

    model = classifier(config, 800)
    out = Path(config['run_dir'])
    out.mkdir(parents=True, exist_ok=False)
    progress = Progress(out/'progress.log', 1, 60)
    table = PaySimTable(config)
    data = table.a
    train, val = (np.flatnonzero(data['split'] == code) for code in (0, 1))
    progress.event('catboost_fit', state='start', rows=len(train))
    model.fit(table.matrix(train), data['y'][train])
    progress.event('catboost_fit', state='complete')
    validation = table.matrix(val)
    best_ap, best_scores, best_trees = -1., None, 0
    history = []
    for trees, values in enumerate(model.staged_predict_proba(validation, eval_period=100), 1):
        scores = values[:, 1].copy()
        ap = binary_metrics(data['y'][val], scores)['auprc']
        history.append({'trees': trees*100, 'validation_ap': ap})
        progress.event('catboost_validation', trees=trees*100, validation_ap=f'{ap:.6f}')
        if ap > best_ap:
            best_ap, best_scores, best_trees = ap, scores, trees*100
    threshold = choose_threshold(data['y'][val], best_scores, average='macro')
    model.shrink(best_trees)
    model.save_model(str(out/'best.cbm'))
    table.evaluate(val, best_scores, threshold, out, 'validation')
    saved = dict(config=config, feature_manifest=table.features.metadata, type_vocabulary=table.vocabulary,
                 catboost_version=version('catboost'), best_trees=best_trees, threshold=threshold, history=history)
    (out/'frozen.json').write_text(json.dumps(saved, indent=2), encoding='utf-8')
    progress.event('run', state='complete', metrics='validation_metrics.json')


def fit_oof(config, output):
    table = PaySimTable(config)
    data = table.a
    training = data['split'] == 0
    ids = np.flatnonzero(training)
    scores = np.full(len(ids), np.nan, np.float32)
    for start, end in ((161, 240), (241, 322)):
        earlier = np.flatnonzero(training & (data['timestamp'] < start))
        later = np.flatnonzero(training & (data['timestamp'] >= start) & (data['timestamp'] <= end))
        reference = fit_type_amount(np.log1p(data['amount'][earlier, 0]), data['transaction_type'][earlier])
        model = classifier(config, 200)
        print(f'Out-of-fold fit through step {start-1}, score steps {start} through {end}', flush=True)
        model.fit(table.matrix(earlier, reference), data['y'][earlier])
        scores[np.searchsorted(ids, later)] = model.predict_proba(table.matrix(later, reference))[:, 1]
    with Path(output).open('xb') as stream:
        np.savez(stream, ids=ids, scores=scores, data_identity=table.features.metadata['data_identity'],
                 feature_profile=NO_BALANCE_PROFILE)


def evaluate(run, output):
    run, output = Path(run), Path(output)
    frozen = json.loads((run/'frozen.json').read_text(encoding='utf-8'))
    table = PaySimTable(frozen['config'])
    if frozen['feature_manifest'] != table.features.metadata or frozen['type_vocabulary'] != table.vocabulary:
        raise ValueError('Prepared data and feature manifest must match the frozen model')
    model = classifier(frozen['config'], frozen['best_trees'])
    model.load_model(str(run/'best.cbm'))
    output.mkdir(parents=True, exist_ok=False)
    test = np.flatnonzero(table.a['split'] == 2)
    scores = model.predict_proba(table.matrix(test))[:, 1]
    print(json.dumps(table.evaluate(test, scores, frozen['threshold'], output, 'test')), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('train').add_argument('--config', required=True)
    oof = commands.add_parser('oof')
    oof.add_argument('--config', required=True)
    oof.add_argument('--output', required=True)
    test = commands.add_parser('evaluate')
    test.add_argument('--run', required=True)
    test.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'evaluate':
        evaluate(args.run, args.output)
        return
    config = resolve(load_config(args.config))
    if args.command == 'train':
        fit(config)
    else:
        fit_oof(config, args.output)


if __name__ == '__main__':
    main()
