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
    args = parser.parse_args(argv)
    config = validate(resolve(load_config(args.config)), args.command)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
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
    else:
        from .evaluation.checkpoint import evaluate_checkpoint
        print(json.dumps(evaluate_checkpoint(args.checkpoint, config, args.split), ensure_ascii=False))


if __name__ == '__main__':
    main()
