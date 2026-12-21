"""Official preparation, validation, training and frozen evaluation entry point."""
import argparse
import json
import os
from pathlib import Path

from .config import load_config, resolve, validate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'validate', 'train', 'evaluate'):
        sub = cmds.add_parser(command)
        sub.add_argument('--config', type=Path, required=True)
        if command == 'train':
            sub.add_argument('--resume', type=Path)
        if command == 'evaluate':
            sub.add_argument('--checkpoint', type=Path, required=True)
            sub.add_argument('--split', choices=('val','test'), default='test')
            sub.add_argument('--output', type=Path)
    semantic = cmds.add_parser('semantic')
    semantic.add_argument('--config', type=Path, required=True)
    semantic.add_argument('--checkpoint', type=Path, required=True)
    semantic.add_argument('--phase', choices=('pilot', 'fit', 'test'), required=True)
    semantic.add_argument('--pilot-metrics', type=Path)
    semantic.add_argument('--pilot-ids', type=Path)
    experiment = cmds.add_parser('experiment', help='Run a complete or staged AMLworld experiment')
    experiment.add_argument('mode', nargs='?', choices=('full', 'train', 'test'), default='full')
    experiment.add_argument('--dataset', choices=('hi', 'li'))
    experiment.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    experiment.add_argument('--run-dir', type=Path, required=True)
    experiment.add_argument('--data-dir', type=Path)
    experiment.add_argument('--feature-dir', type=Path)
    experiment.add_argument('--epochs', type=int, default=3)
    experiment.add_argument('--seed', type=int, default=42)
    experiment.add_argument('--semantic', choices=('auto', 'off'), default='auto')
    experiment.add_argument('--checkpoint', type=Path)
    args = parser.parse_args(argv)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if args.command == 'experiment':
        from .training.amlworld_experiment import run_experiment
        if args.mode == 'test':
            if not args.checkpoint or args.dataset or args.data_dir or args.feature_dir:
                parser.error('experiment test requires --checkpoint and uses the checkpoint data and features')
            if args.semantic == 'off':
                parser.error('experiment test uses the checkpoint semantic policy; select a GNN checkpoint for a GNN-only test')
        elif not args.dataset or args.checkpoint or args.epochs < 1:
            parser.error('experiment full/train requires --dataset and --epochs >= 1')
        print(json.dumps(run_experiment(args), ensure_ascii=False), flush=True)
        return
    config = validate(resolve(load_config(args.config)), args.command)
    if args.command == 'prepare':
        from .data.preprocess import prepare
        print(prepare(config['dataset'],config['raw_root'],config['processed_root'],**config.get('preprocess',{})))
    elif args.command == 'validate':
        from .data.validation import validate_data
        print(json.dumps(validate_data(config), ensure_ascii=False))
    elif args.command == 'train':
        from .training.trainer import Trainer
        if args.resume:
            config['resume_checkpoint'] = str(args.resume)
        Trainer(config).fit()
    elif args.command == 'semantic':
        from .training.semantic_stage import frozen_stage
        if args.pilot_metrics:
            config['pilot_metrics'] = str(args.pilot_metrics)
        if args.pilot_ids:
            config['pilot_ids'] = str(args.pilot_ids)
        if args.phase == 'fit' and not config.get('pilot_metrics'):
            parser.error('semantic fit requires --pilot-metrics')
        print(json.dumps(frozen_stage(args.checkpoint, config, args.phase), ensure_ascii=False))
    else:
        from .evaluation.checkpoint import evaluate_checkpoint
        print(json.dumps(evaluate_checkpoint(args.checkpoint, config, args.split, args.output), ensure_ascii=False))


if __name__ == '__main__':
    main()
