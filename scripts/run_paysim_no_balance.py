"""Run the audited PaySim experiment in validation order and evaluate frozen winners."""
import json
from pathlib import Path

from mugel.config import load_config, resolve
from mugel.data.features import FeatureStore, NO_BALANCE_PROFILE
from mugel.evaluation.checkpoint import evaluate_checkpoint
from mugel.training import paysim_tabular
from mugel.training.trainer import Trainer


CONFIGS = Path('configs/experiments')
OUTPUT = Path('outputs/experiments/PaySim/no_balance')


def config(name):
    return resolve(load_config(CONFIGS / f'{name}.json'))


def require_validation(graph):
    path = Path(graph['validation_dir'])/'validation.json'
    checks = json.loads(path.read_text(encoding='utf-8'))
    if checks.get('raw_audit') != 'passed' or checks.get('reference_split') != 'passed':
        raise ValueError('Formal training requires the raw audit and reference split checks')
    store = FeatureStore(graph['data_dir'], graph['data']['feature_dir'], NO_BALANCE_PROFILE)
    if checks.get('feature_manifest') != store.metadata:
        raise ValueError('Formal sidecar differs from the audited feature manifest')


def graph_fit(cfg):
    run = Path(cfg['run_dir'])
    if not (run/'metrics.json').exists():
        result = Trainer(cfg).fit()
    else:
        result = json.loads((run/'metrics.json').read_text(encoding='utf-8'))
    return result['validation']['auprc']


def main():
    graph = config('paysim_feature_residual')
    tabular = config('paysim_no_balance_catboost')
    require_validation(graph)
    try:
        import catboost  # noqa: F401
    except (ImportError, OSError) as exc:
        print(f'CatBoost unavailable ({exc}); running the formal linear/static graph control.', flush=True)
        graph_fit(graph)
        return
    tabular_run = Path(tabular['run_dir'])
    if not (tabular_run/'frozen.json').exists():
        paysim_tabular.fit(tabular)
    static_ap = graph_fit(graph)
    hard = config('paysim_no_balance_hard')
    oof = Path(hard['sampling_oof'])
    if not oof.exists():
        paysim_tabular.fit_oof(tabular, oof)
    hard_ap = graph_fit(hard)
    mlp = hard.copy() if hard_ap > static_ap else graph.copy()
    mlp['model'] = dict(mlp['model'], feature_residual='mlp')
    suffix = 'hard' if hard_ap > static_ap else 'static'
    mlp['run_dir'] = str(OUTPUT/f'mlp_{suffix}'/'seed42')
    mlp_ap = graph_fit(mlp)
    candidates = [(static_ap, graph), (hard_ap, hard), (mlp_ap, mlp)]
    selected_ap, selected = max(candidates, key=lambda item: item[0])
    output = OUTPUT/'frozen_test'
    output.mkdir(exist_ok=True)
    selection = dict(catboost=str(tabular_run), graph=selected['run_dir'], graph_validation_ap=selected_ap)
    selection_path = output/'selection.json'
    if selection_path.exists():
        if json.loads(selection_path.read_text(encoding='utf-8')) != selection:
            raise ValueError('Frozen model selection already exists with different results')
    else:
        selection_path.write_text(json.dumps(selection, indent=2), encoding='utf-8')
    if not (output/'catboost'/'test_metrics.json').exists():
        paysim_tabular.evaluate(tabular_run, output/'catboost')
    if not (output/'graph'/'test_metrics.json').exists():
        result = evaluate_checkpoint(Path(selected['run_dir'])/'best.pt', selected, 'test', output/'graph')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
