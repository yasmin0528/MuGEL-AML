"""Run PaySim preparation, audited causal features, and weighted training."""
import argparse
from mugel.cli import main


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'validate', 'train', 'all'), default='all')
    args = parser.parse_args()
    configs = {'prepare': 'configs/datasets/PaySim.json',
               'validate': 'configs/validation/paysim.json',
               'train': 'configs/experiments/paysim_feature_residual.json'}
    for stage, config in configs.items():
        if args.stage in ('all', stage):
            main([stage, '--config', config])


if __name__ == '__main__':
    run()
