import unittest
from pathlib import Path
from mugel.config import load_config, validate
from mugel.data.sampling import SamplingConfig


class PaySimConfig(unittest.TestCase):
    def test_pipeline_contract(self):
        root = Path(__file__).resolve().parents[1]
        train = validate(load_config(root/'configs/experiments/paysim_full.json'), 'train')
        check = validate(load_config(root/'configs/validation/paysim.json'), 'validate')
        self.assertEqual(train['dataset'], 'PaySim')
        self.assertEqual(train['data_dir'], check['data_dir'])
        self.assertEqual(Path(train['data']['feature_dir']), Path(check['validation_dir'])/'features')
        self.assertIsNone(check['data']['feature_dir'])
        self.assertTrue(check['build_features'])
        self.assertTrue(check['audit_raw'])
        self.assertEqual(train['limit'], 0)
        self.assertEqual(train['group_weight'], 0)
        self.assertFalse(train['semantic']['enabled'])
        SamplingConfig(**train['sampling'])
        self.assertEqual(sum(train['preprocess']['ratios']), 1)
