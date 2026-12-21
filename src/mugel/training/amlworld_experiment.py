"""Launch AMLworld training, validation, and frozen testing from one run directory."""
import subprocess
import sys
from pathlib import Path

import torch

from ..config import load_config, merge, resolve, validate
from ..data.features import FeatureStore
from ..data.validation import validate_data
from ..llm.client import load_api_key
from .checkpoint import load_checkpoint
from .progress import Progress
from .semantic_stage import frozen_stage
from .trainer import Trainer, write


ROOT = Path(__file__).resolve().parents[3]


def train(args, root, progress):
    name = f'amlsim_{args.dataset}_small'
    data = load_config(ROOT/f'configs/datasets/{name}.json')
    folder = (args.data_dir or Path(data['data_dir'])).resolve()
    if not (folder/'meta.json').is_file():
        raise ValueError(f'Prepared data is missing at {folder}. Run mugel.cli prepare first.')
    features = args.feature_dir.resolve() if args.feature_dir else root/'data_validation/features'
    if args.feature_dir is None:
        progress.event('data_validation',state='start')
        validate_data({**data, 'data_dir':str(folder), 'validation_dir':str(features.parent)})
        progress.event('data_validation',state='complete')
    store = FeatureStore(folder,features)
    if store.metadata['dataset'] != name:
        raise ValueError(f'Expected {name} features, got {store.metadata["dataset"]}')
    del store

    template = load_config(ROOT/f'configs/experiments/{args.dataset}_small_rank.json')
    config = resolve(merge(template,dict(
        device=args.device, epochs=args.epochs, seed=args.seed, early_stopping_patience=2,
        data_dir=str(folder), run_dir=str(root/'gnn'), data=dict(feature_dir=str(features)),
        model=dict(feature_residual='linear'))))
    write(root/'train_config.json',config)
    progress.event('graph_training',state='start')
    result = Trainer(validate(config,'train')).fit()
    graph = root/'gnn/best.pt'
    progress.event('graph_training',state='complete')
    return graph, result['validation']


def fit_semantic(graph, args, root, progress):
    if args.semantic == 'off':
        return graph, 'disabled', None
    semantic = resolve(load_config(ROOT/'configs/experiments/amlworld_semantic.json')['semantic'])
    try:
        load_api_key(semantic)
    except RuntimeError:
        progress.event('semantic_pilot',state='skipped',reason='credentials_unavailable')
        return graph, 'credentials_unavailable', None
    common = dict(semantic=semantic, device=args.device)
    write(root/'semantic_config.json',common)
    progress.event('semantic_pilot',state='start')
    pilot = frozen_stage(graph,dict(common,run_dir=str(root/'pilot')),'pilot')
    progress.event('semantic_pilot',state='complete',passed=pilot['passed'])
    if not pilot['passed']:
        return graph, 'pilot_failed', None
    progress.event('semantic_fit',state='start')
    fitted = frozen_stage(graph,dict(common,run_dir=str(root/'semantic'),
                         pilot_metrics=str(root/'pilot/metrics.json')),'fit')
    progress.event('semantic_fit',state='complete',status=fitted['status'])
    return root/'semantic/best.pt', fitted['status'], fitted['validation']


def test(checkpoint, device, root, progress):
    state = load_checkpoint(checkpoint)
    if (state['config'].get('dataset') not in ('amlsim_hi_small','amlsim_li_small')
            or state['config'].get('limit') or state['config'].get('f1_average') != 'macro'):
        raise ValueError('Expected a full AMLworld Macro-F1 checkpoint from experiment train/full')
    for name in ('validation_predictions.npz','metrics.json'):
        if not (checkpoint.parent/name).is_file():
            raise ValueError(f'Keep {name} next to the frozen checkpoint')
    progress.event('test',state='start',checkpoint=checkpoint)
    result = frozen_stage(checkpoint,dict(device=device,run_dir=str(root/'test')),'test')
    subprocess.run([sys.executable,str(ROOT/'scripts/verify_xplore_metrics.py'),
                    str(root/'test'),'--frozen-semantic'],check=True)
    progress.event('test',state='complete',verified=True)
    return result


def run_experiment(args):
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Select a CUDA PyTorch environment or pass --device cpu.')
    root = args.run_dir.resolve()
    root.mkdir(parents=True,exist_ok=False)
    progress = Progress(root/'progress.log',1000,60)
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    summary = dict(mode=args.mode,device=args.device,checkpoint=str(checkpoint) if checkpoint else None)
    path = root/'experiment.json'
    write(path,dict(summary,status='running'))
    try:
        if args.mode != 'test':
            graph, validation = train(args,root,progress)
            checkpoint, status, fused = fit_semantic(graph,args,root,progress)
            summary.update(dataset=args.dataset,graph_validation=validation,
                           validation=fused if fused is not None else validation,
                           checkpoint=str(checkpoint),semantic_status=status)
            write(path,dict(summary,status='frozen'))
        if args.mode != 'train':
            summary['test'] = test(checkpoint,args.device,root,progress)['test']
        result = dict(summary,status='complete')
        write(path,result)
        return result
    except Exception as exc:
        write(path,dict(summary,status='failed',error_type=type(exc).__name__,error=str(exc)))
        raise
