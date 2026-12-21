"""Run matched, validation-only AMLworld residual experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mugel.config import load_config, merge, resolve, validate
from mugel.data.features import BASE_FEATURE_COUNT, FeatureStore
from mugel.evaluation.metrics import choose_threshold, ranked_counts, transaction_metrics
from mugel.evaluation.paysim import save_evaluation
from mugel.training.trainer import Trainer, write


def fixed_fp_recall(prediction, budget):
    with np.load(prediction) as data:
        _, tp, fp, positives, _ = ranked_counts(data['y'],data['score'])
    return float(np.max(tp[fp <= budget], initial=0)/positives)


def diagnose(config, draw):
    """Reuse the existing CatBoost setup with AMLworld-only covariates."""
    from mugel.training.paysim_tabular import classifier
    folder, out = Path(config['data_dir']), Path(config['run_dir'])
    model = classifier(config,800)
    features = FeatureStore(folder, config['data']['feature_dir'])
    y, split, native, x, kinds = (
        np.load(folder/f'{key}.npy',mmap_mode='r')
        for key in ('y','split','transaction_id','x','categories'))

    def matrix(rows):
        # One-hot codes avoid an arbitrary ordinal relationship among transaction categories.
        columns = [features.raw[rows,:BASE_FEATURE_COUNT], x[rows,:4]]
        for col in range(kinds.shape[1]):
            values = kinds[rows,col]
            known = np.unique(kinds[draw,col])
            columns.append((values[:,None] == known).astype(np.float32))
        return np.column_stack(columns)

    out.mkdir(parents=True,exist_ok=False)
    model.fit(matrix(draw), y[draw])
    val = np.flatnonzero(split == 1)
    values = matrix(val)
    best = None
    for i, probabilities in enumerate(model.staged_predict_proba(values,eval_period=100),1):
        probability = probabilities[:,1]
        metrics = transaction_metrics(y[val],probability,choose_threshold(y[val],probability,'macro'),
                                      f1_average='macro')
        if best is None or (metrics['auprc'],metrics['f1']) > (best[0]['auprc'],best[0]['f1']):
            best = metrics, probability.copy(), i*100
    metrics, probability, trees = best
    model.shrink(trees)
    model.save_model(str(out/'best.cbm'))
    save_evaluation(out,'validation',val,native[val],y[val],probability,metrics)
    write(out/'metrics.json',dict(validation=metrics,best_trees=trees))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=('hi','li'),required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--feature-dir',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment')
    base = load_config(Path(__file__).resolve().parents[1]/f'configs/experiments/{args.dataset}_small_rank.json')
    config = resolve(merge(base,dict(data_dir=str(args.data_dir.resolve()),device=args.device,
                                     data=dict(feature_dir=str(args.feature_dir.resolve())))))
    # Check before creating outputs so invalid sidecars can be rebuilt with mugel.cli validate.
    FeatureStore(config['data_dir'],config['data']['feature_dir'])
    root = args.run_dir.resolve()
    root.mkdir(parents=True,exist_ok=False)
    results, dirs = {}, {}
    for name, residual in [('baseline',False),('feature_residual','linear')]:
        path = root/name
        variant = merge(config,dict(run_dir=str(path),model=dict(feature_residual=residual)))
        results[name] = Trainer(validate(variant,'train')).fit()['validation']
        dirs[name] = path
    draws = [np.load(path/'train_draw_epoch_1.npy') for path in dirs.values()]
    np.testing.assert_array_equal(*draws)
    baseline, residual = results.values()
    selected = 'baseline'
    if residual['auprc'] > baseline['auprc'] and residual['f1'] >= baseline['f1']:
        selected = 'feature_residual'
        path = root/'feature_residual_3epoch'
        variant = merge(config,dict(epochs=3,run_dir=str(path),model=dict(feature_residual='linear'),
                                    resume_checkpoint=str(dirs[selected]/'last_graph.pt')))
        results[path.name] = Trainer(validate(variant,'train')).fit()['validation']
        if results[path.name]['f1'] >= baseline['f1']:
            selected = path.name
        dirs[path.name] = path
    else:
        path = root/'feature_diagnostic'
        results[path.name] = diagnose(dict(config,run_dir=str(path)),draws[0])
        dirs[path.name] = path
    fp = baseline['confusion_matrix']['fp']
    threshold_recall = {name:fixed_fp_recall(path/'validation_predictions.npz',fp) for name,path in dirs.items()}
    report = dict(validation=results, selected_checkpoint=str(dirs[selected]/'best.pt'),
                  identical_first_epoch_draws=True, first_epoch_draws=len(draws[0]),
                  false_positive_budget=fp, recall_at_budget=threshold_recall)
    write(root/'comparison.json',report)
    print(json.dumps(report,ensure_ascii=False))


if __name__ == '__main__':
    main()
