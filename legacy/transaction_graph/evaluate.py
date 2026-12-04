"""Evaluate a saved checkpoint using its frozen validation threshold."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from legacy.transaction_graph.trainer import evaluate_checkpoint


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    parser.add_argument('--full', action='store_true', help='Evaluate full split instead of saved smoke subset')
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.split, args.full)
