import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mugel.config import load_config, resolve
from mugel.data.collate import as_pyg, collate_accounts
from mugel.data.dataset import Dataset
from mugel.evaluation.checkpoint import evaluate_checkpoint
from mugel.training.trainer import Trainer
from test_research import create_fixture


class RefactorTests(unittest.TestCase):
    def test_small_full_sampling_defaults(self):
        for name in ('hi', 'li'):
            dataset = f'amlsim_{name}_small'
            prep = load_config(f'configs/datasets/{dataset}.json')
            run = load_config(f'configs/experiments/{name}_small_full.json')
            self.assertTrue(prep['build_features'])
            self.assertEqual(run['dataset'], dataset)
            self.assertEqual(Path(run['data']['feature_dir']), Path(prep['validation_dir'])/'features')
            self.assertEqual(run['sampling']['positive_fraction'], .05)
            self.assertEqual(run['sampling']['positive_max_repeats'], 4)
            self.assertEqual(run['limit'], 0)
            self.assertIsNone(run.get('train_negative_ratio'))
            self.assertEqual(run['f1_average'], 'macro')

    def test_config_inheritance_and_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'base.json').write_text(json.dumps({'model':{'hidden':8,'eta':1}}))
            config = root/'variant.json'
            config.write_text(json.dumps({'extends':'base.json','model':{'ablation':'no_groups'}}))
            self.assertEqual(load_config(config)['model'], dict(hidden=8,eta=1,ablation='no_groups'))
            with self.assertRaisesRegex(ValueError, 'credentials'):
                resolve({'semantic':{'api_key':'fixture'}})

    def test_pyg_batch_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = root/'data'; folder.mkdir(); create_fixture(folder)
            ds = Dataset(folder, dict(cache_size=0))
            s0, s1 = [ds.sample(i) for i in (0,30)]
            self.assertEqual(s0['edge_index'].shape[1], 0)
            self.assertGreater(len(s1['groups']), 0)
            batch = collate_accounts([s0,s1])
            self.assertTrue(torch.equal(batch.edge_index, s1['edge_index']+len(s0['x'])))
            for raw, restored in zip((s0,s1),batch.to_data_list()):
                for k,v in as_pyg(raw):
                    if torch.is_tensor(v):
                        self.assertTrue(torch.equal(v,restored[k]), k)
            del ds
            defaults = dict(data_dir=str(folder),seed=42,model=dict(hidden=8,ablation='no_rules'),
                            batch_size=8,explain_count=0,scheduler=dict(step_size=1,gamma=.8))
            Trainer(dict(defaults,run_dir=str(root/'first'),epochs=1,save_resume=True)).fit()
            resumed = Trainer(dict(defaults,run_dir=str(root/'resumed'),epochs=2,
                                   resume_checkpoint=str(root/'first/last_graph.pt'))).fit()
            uninterrupted = Trainer(dict(defaults,run_dir=str(root/'reference'),epochs=2)).fit()
            self.assertEqual(resumed['test'], uninterrupted['test'])
            self.assertEqual(evaluate_checkpoint(root/'resumed/best.pt'), resumed['test'])
            with np.load(root/'resumed/predictions.npz') as a, np.load(root/'reference/predictions.npz') as b:
                np.testing.assert_array_equal(a['test'],b['test'])
