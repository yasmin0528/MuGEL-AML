import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_research import create_fixture

from mugel.data.features import build_features
from mugel.evaluation.checkpoint import evaluate_checkpoint
from mugel.llm.client import Client, parse_response
from mugel.llm.prompts import COMPACT_VERSION
from mugel.models.model import MuGELAML
from mugel.models.semantic import verify
from mugel.training.checkpoint import load_checkpoint
from mugel.training.amlworld_experiment import run_experiment
from mugel.training.semantic_stage import coverage, enough, frozen_stage, select_targets
from mugel.training.trainer import Trainer
from scripts.verify_xplore_metrics import verify_frozen


def response(content):
    return dict(status='completed', output=[dict(role='assistant', type='message',
                content=[dict(type='output_text', text=content)])])


class CompactSemanticTests(unittest.TestCase):
    def setUp(self):
        a = dict(transaction_id=7, src=1, dst=2, timestamp=9)
        b = dict(transaction_id=8, src=2, dst=3, timestamp=10)
        self.pack = dict(schema=COMPACT_VERSION, as_of=10, target=b, records=[a,b],
                         candidates=[dict(path_id=0, kind='chain', transactions=[7,8])])
        self.payload = dict(sufficient=True, score=.7, explanation='fixture',
                            reference_ids=[7,8], path_ids=[0])

    def test_causal_references(self):
        self.assertEqual(verify(self.payload,self.pack), (.7,'valid'))
        for patch, status in [(dict(reference_ids=[99,8]),'reference_mismatch'),
                              (dict(path_ids=[5]),'path_not_candidate'),
                              (dict(reference_ids=[8]),'no_historical_reference'),
                              (dict(reference_ids=[7]),'path_references'),
                              (dict(sufficient=False),'insufficient')]:
            self.assertEqual(verify({**self.payload,**patch},self.pack), (None,status))
        same = dict(transaction_id=9,src=1,dst=2,timestamp=10)
        p = dict(self.pack,records=self.pack['records']+[same])
        self.assertEqual(verify(dict(self.payload,reference_ids=[7,9],path_ids=[]),p),(None,'future_reference'))
        p = dict(self.pack,candidates=[dict(path_id=0,kind='chain',transactions=[8,7])])
        self.assertEqual(verify(self.payload,p),(None,'path_connection'))

    def test_provider_diagnostics_and_cache(self):
        self.assertEqual(parse_response({'status':'incomplete'},'soleapi')[1],'response_incomplete')
        self.assertEqual(parse_response(response(' '),'soleapi')[1],'empty_output')
        self.assertEqual(parse_response(response('{"score":NaN}'),'soleapi')[1],'json_parse_error')
        self.assertEqual(parse_response(response('{'),'soleapi')[1],'json_parse_error')
        with tempfile.TemporaryDirectory() as tmp:
            def transport(body):
                self.assertIn('reference_ids',body['instructions'])
                return response(json.dumps(self.payload))
            options = dict(backend='soleapi',model='fixture')
            client = Client(options,tmp,transport)
            self.assertEqual(client.score(self.pack)[0],.7)
            replay = Client(options,tmp,lambda body:self.fail('cache miss'))
            self.assertTrue(replay.score(self.pack)[1]['cache_hit'])
            def timeout(_):
                raise TimeoutError()
            failed = Client(dict(options,model='timeout'),tmp,timeout)
            self.assertEqual(failed.score(self.pack)[1]['status'],'request_timeout')

    def test_stratification_replays_and_coverage_counts_labels_after_scoring(self):
        ids = np.arange(110)
        p = np.linspace(0,1,len(ids))
        def snapshot(row):
            return {'group_kinds': [[],['chain'],['fan_in']][row%3]}
        a = select_targets(ids,p,.8,30,snapshot,42)
        self.assertEqual(a,select_targets(ids,p,.8,30,snapshot,42))
        self.assertEqual(len(set(a)),30)
        self.assertEqual({i%3 for i in a},{0,1,2})
        labels = ids%2
        report = coverage({i:{'status':'valid','parsed':True} for i in range(64)},
                          {i:.5 for i in range(64)},labels)
        self.assertTrue(enough(report))
        self.assertFalse(enough(dict(report,positives=4)))

    def test_matched_residual_and_frozen_fallback(self):
        untrained = MuGELAML(hidden=8,feature_residual='linear',feature_dim=21)
        self.assertEqual(float(untrained.feature_residual.weight.abs().sum()),0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'data'
            data.mkdir()
            create_fixture(data)
            f = data/'meta.json'
            meta = dict(json.loads(f.read_text()),dataset='amlsim_hi_small',group_names=['fixture'])
            f.write_text(json.dumps(meta))
            build_features(data,root/'features')
            common = dict(dataset=meta['dataset'],data_dir=str(data),data=dict(feature_dir=str(root/'features')),
                          sampling=dict(epoch_size=24,positive_fraction=.25),epochs=1,f1_average='macro',
                          validation_only=True)
            for name, residual in [('baseline',False),('residual','linear')]:
                Trainer(dict(common,run_dir=str(root/name),model=dict(hidden=8,feature_residual=residual))).fit()
            np.testing.assert_array_equal(*(np.load(root/n/'train_draw_epoch_1.npy') for n in ('baseline','residual')))
            path = root/'residual/best.pt'
            checkpoint = load_checkpoint(path)
            self.assertEqual(checkpoint['model_config']['feature_dim'],21)
            self.assertGreater(float(checkpoint['state']['feature_residual.weight'].abs().sum()),0)
            options = dict(backend='soleapi',model='fixture')
            pilot = root/'pilot.json'
            protocol = {k:options.get(k) for k in
                        ('backend','model','base_url','max_tokens','temperature','reasoning_effort')}
            protocol['evidence_schema'] = COMPACT_VERSION
            pilot.write_text(json.dumps(dict(passed=True,dataset=meta['dataset'],protocol=protocol)))
            def mock(body):
                pack = json.loads(body['input'])
                ids = [r['transaction_id'] for r in pack['records'] if r['timestamp'] < pack['as_of']]
                return response(json.dumps(dict(self.payload,sufficient=bool(ids),reference_ids=ids[:1],path_ids=[])))
            result = frozen_stage(path,dict(run_dir=str(root/'fit'),semantic=options,pilot_metrics=str(pilot)),
                                  'fit',mock)
            self.assertEqual(result['status'],'insufficient_training_coverage')
            self.assertEqual(result['validation'],result['base_validation'])
            result = frozen_stage(root/'fit/best.pt',dict(run_dir=str(root/'test')),'test')
            self.assertEqual(result['test'],result['base_test'])
            self.assertEqual(result['test'],evaluate_checkpoint(path))
            self.assertTrue(verify_frozen(root/'test')['verified'])
            direct = run_experiment(SimpleNamespace(device='cpu',mode='test',
                                                     run_dir=root/'standalone',checkpoint=path))
            self.assertEqual(direct['test'],result['test'])
            self.assertTrue((root/'standalone/test/metrics_verification.json').is_file())
            for mode in ('train','full'):
                args = SimpleNamespace(device='cpu',mode=mode,checkpoint=None,dataset='hi',
                                       data_dir=data,feature_dir=root/'features',epochs=1,seed=42,
                                       semantic='off',run_dir=root/f'launcher_{mode}')
                with patch('mugel.training.amlworld_experiment.load_config',
                           side_effect=[{},common]):
                    launch = run_experiment(args)
                self.assertEqual(launch['status'],'complete')
                self.assertEqual('test' in launch,mode=='full')
                self.assertEqual((args.run_dir/'test').exists(),mode=='full')
