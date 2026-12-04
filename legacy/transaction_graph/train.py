"""Train stage one; --smoke runs a deliberately small pipeline check."""
import argparse
import os
import sys
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from mugel.data.preprocess import DEFAULT_OUTPUT
from legacy.transaction_graph.trainer import fit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='amlsim_hi_small')
    parser.add_argument('--data-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--run-dir', type=Path, default=Path(__file__).resolve().parents[2] / 'outputs/stage1')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--embedding-dim', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=.1)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--weight-decay', type=float, default=.0001)
    parser.add_argument('--loss', choices=['bce', 'focal'], default='bce')
    parser.add_argument('--gamma', type=float, default=2.)
    for name in ('train', 'val', 'test'):
        parser.add_argument(f'--{name}-size', type=int, default=0, help='0 uses the full chronological split')
    parser.add_argument('--train-positives', type=int, default=0, help='Optional positive count in training subset only')
    parser.add_argument('--stage', type=int, choices=[1,2], default=1)
    parser.add_argument('--init-checkpoint')
    parser.add_argument('--risk-weight', type=float, default=.5)
    parser.add_argument('--member-weight', type=float, default=.5)
    parser.add_argument('--eval-positives', type=int, default=32)
    args = vars(parser.parse_args())
    if args['stage'] == 2:
        if not args['init_checkpoint']:
            parser.error('--stage 2 requires --init-checkpoint')
        if args['run_dir'] == parser.get_default('run_dir'):
            args['run_dir'] = Path(__file__).resolve().parents[2] / 'outputs/stage2'
        if args['smoke']:
            for key, default in [('train_size',256),('test_size',2048),('val_size',2048),('train_positives',32)]:
                args[key] = args[key] or default
    if args['epochs'] < 1 or args['batch_size'] < 1:
        parser.error('epochs and batch-size must be positive')
    if args['smoke']:
        for name, size in [('train', 512), ('val', 4096), ('test', 4096)]:
            if not args[f'{name}_size']:
                args[f'{name}_size'] = size
        if not args['train_positives']:
            args['train_positives'] = 64
    args['data_dir'] = str(args.pop('data_root') / args['dataset'])
    args['run_dir'] = str(args['run_dir'].resolve())
    fit(args)
