import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from mugel.data.index import build_history
from mugel.data.dataset import Dataset
from mugel.models.model import MuGELAML as Model, ABLATIONS
from mugel.llm.client import Client
from mugel.models.semantic import evidence,verify,select_boundary
from mugel.training.trainer import run


def create_fixture(folder):
    n=60; ids=np.arange(n); src=ids%4; dst=(src+1)%4
    data=dict(src=src,dst=dst,timestamp=ids*10,amount=np.column_stack([ids+1.,ids+1.]),
              currency_paid=np.ones(n,dtype=np.int64),currency_received=np.ones(n,dtype=np.int64))
    cfg=dict(flow_window=200,temporal_window=50,frequency_window=100,top_k=8,min_frequency=2,
             dfs_depth=3,dfs_neighbors=16,max_group_size=32,max_candidates=8)
    for k,v in data.items(): np.save(folder/(k+'.npy'),v)
    for k,v in dict(x=np.column_stack([np.log1p(data['amount']),src==dst,np.ones(n)]).astype(np.float32),
                    categories=np.zeros((n,3),np.int64),y=ids%2,split=np.repeat([0,1,2],[36,12,12]),
                    transaction_id=ids+1000,reference_membership=np.array([[4,8,12],[0,0,0]])).items(): np.save(folder/(k+'.npy'),v)
    build_history(data,folder,cfg)
    (folder/'meta.json').write_text(json.dumps(dict(config=cfg,time_unit='second',reference_supported=True,synthetic_fixture=True)))


def mock(body):
    pack=json.loads(body['messages'][-1]['content'])
    return dict(model='mock-fixture-not-LLM',choices=[dict(message=dict(content=json.dumps(dict(
        score=.8,sufficient=True,explanation='Fixture only',references=[pack['target']],paths=[]))))],usage={'total_tokens':1})


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1); cls.tmp=tempfile.TemporaryDirectory(); cls.folder=Path(cls.tmp.name)/'data'; cls.folder.mkdir()
        create_fixture(cls.folder)
    @classmethod
    def tearDownClass(cls):
        import gc
        gc.collect()  # Release mmap views captured by recursive candidate-search closures on Windows.
        cls.tmp.cleanup()
    def test_causality_normalization_and_removal(self):
        ds=Dataset(self.folder); s=ds.sample(25)
        np.testing.assert_allclose(ds.mean,ds.a['x'][:36,:2].mean(0),rtol=1e-6)
        self.assertTrue((ds.history.data['timestamp'][s['evidence_ids']]<s['timestamp']).all())
        self.assertTrue(all(len(np.unique(np.r_[ds.history.data['src'][g],ds.history.data['dst'][g]]))<=ds.max_accounts for g in s['group_ids']))
        before=s['x'].clone(); removed=int(s['evidence_ids'][-1]); after=ds.sample(25,[removed])
        self.assertNotIn(removed,after['evidence_ids'])
        self.assertTrue(before.shape!=after['x'].shape or not torch.equal(before,after['x']))
        # Future append/value perturbation cannot change an earlier sample's inputs.
        original=ds.history.data['amount']; ds.history.data['amount']=np.array(original); ds.history.data['amount'][26:]*=100
        ds.cache.clear(); later=ds.sample(25)
        self.assertTrue(torch.equal(s['group_features'],later['group_features']))
    def test_model_all_branches_and_ssl(self):
        ds=Dataset(self.folder); s=ds.sample(25)
        for ablation in ABLATIONS:
            m=Model(ablation=ablation); out=m(s,.8); loss=out['logit']+m.ssl_loss(s); loss.backward()
            self.assertTrue(torch.isfinite(m.head.weight.grad).all(),ablation)
            self.assertLessEqual(float(out['delta'].detach().abs()),m.eta)
        self.assertTrue(torch.isfinite(Model()(ds.sample(0))['logit']))
    def test_semantic_validation_budget_cache(self):
        ds=Dataset(self.folder); pack=evidence(ds,ds.sample(25))
        payload=json.loads(mock({'messages':[{},dict(content=json.dumps(pack))]})['choices'][0]['message']['content'])
        self.assertEqual(verify(payload,pack)[0],.8)
        bad=copy.deepcopy(payload); bad['references'][0]['timestamp']+=1
        self.assertIsNone(verify(bad,pack)[0])
        bad=copy.deepcopy(payload); bad['paths']=[[1001,1000]]
        self.assertIsNone(verify(bad,pack)[0])
        client=Client(dict(model='fixture',budget=1),Path(self.tmp.name)/'cache',mock)
        self.assertEqual(client.score(pack)[0],.8); self.assertEqual(client.score(pack)[0],.8)
        self.assertEqual(client.calls,1); self.assertEqual(client.hits,1)
        changed=evidence(ds,ds.sample(25,[24])); self.assertIsNone(client.score(changed)[0])
        np.testing.assert_array_equal(select_boundary([.1,.49,.51,.9],.5,.1,1),[1])
    def test_end_to_end_two_stage(self):
        c=dict(data_dir=str(self.folder),run_dir=str(Path(self.tmp.name)/'run'),epochs=1,gate_epochs=1,
               batch_size=8,explain_count=1,timeout=120,log_every=5,model={'hidden':8},
               semantic=dict(enabled=True,model='fixture',budget=100,per_split_budget=12,boundary_fraction=1.))
        result=run(c,transport=mock)
        self.assertTrue(result['development_only']); self.assertTrue(result['semantic_enabled'])
        self.assertGreater(result['semantic_usage']['calls'],0)
        history=json.loads((Path(c['run_dir'])/'history.json').read_text())
        self.assertEqual([r['stage'] for r in history],[1,2])
        progress = (Path(c['run_dir'])/'progress.log').read_text(encoding='utf-8')
        self.assertIn('phase=graph_train state=running done=5 total=36', progress)
        self.assertIn('phase=semantic_rank_train state=complete done=36 total=36 percent=100.00', progress)
        self.assertIn('phase=semantic_request state=start split=train request=1', progress)
        self.assertIn('status=valid verified=', progress)
        self.assertIn('phase=gate_train state=complete', progress)
        self.assertIn('phase=graph_test state=complete done=12 total=12', progress)
        self.assertIn('phase=run state=complete metrics=metrics.json', progress)
        stage1=torch.load(Path(c['run_dir'])/'stage1.pt',weights_only=True)
        final=torch.load(Path(c['run_dir'])/'best.pt',weights_only=True)['state']
        for k,v in stage1.items():
            if not k.startswith(('gate.','correction.')): self.assertTrue(torch.equal(v,final[k]),k)
        self.assertTrue((Path(c['run_dir'])/'explanations.json').exists())

    def test_sampling_trainer_keeps_holdouts_and_releases_sidecar(self):
        from mugel.data.features import build_features
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'data'; folder.mkdir()
            create_fixture(folder)
            metadata = folder/'meta.json'
            meta = json.loads(metadata.read_text(encoding='utf-8'))
            meta['dataset'] = 'synthetic_sampling_test'
            metadata.write_text(json.dumps(meta), encoding='utf-8')
            build_features(folder, root/'features')
            result = run(dict(data_dir=str(folder), run_dir=str(root/'run'), epochs=1, explain_count=0,
                data=dict(feature_dir=str(root/'features')), sampling=dict(epoch_size=24, positive_fraction=.25)))
            draw = np.load(root/'run/train_draw_epoch_1.npy')
            labels, splits = [np.load(folder/f'{key}.npy') for key in ('y','split')]
            self.assertEqual((len(draw), int(labels[draw].sum()), int(splits[draw].sum())), (24, 6, 0))
            self.assertEqual(result['validation']['count'], int((splits == 1).sum()))
            self.assertEqual(result['test']['count'], int((splits == 2).sum()))

    def test_validation_only_residual_freezes_without_scoring_test(self):
        from mugel.data.features import build_features
        from mugel.evaluation.checkpoint import evaluate_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'data'
            data.mkdir()
            create_fixture(data)
            meta_path = data/'meta.json'
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            meta['dataset'] = 'synthetic_sampling_test'
            meta_path.write_text(json.dumps(meta), encoding='utf-8')
            build_features(data, root/'features')
            cfg = dict(data_dir=str(data), run_dir=str(root/'run'), epochs=1, validation_only=True,
                       f1_average='macro', data=dict(feature_dir=str(root/'features')),
                       model=dict(hidden=8, feature_residual='mlp'))
            result = run(cfg)
            self.assertNotIn('test', result)
            self.assertNotIn('graph_test', (root/'run/progress.log').read_text(encoding='utf-8'))
            self.assertTrue((root/'run/validation_predictions.npz').exists())
            frozen = evaluate_checkpoint(root/'run/best.pt', cfg, 'test', root/'test')
            self.assertEqual(frozen['count'], 12)
            self.assertEqual(frozen['threshold'], result['validation']['threshold'])

    def test_raw_injection_future_control(self):
        from mugel.evaluation.robustness import inject
        ds=Dataset(self.folder); source=ds.sample(50)
        future=Path(self.tmp.name)/'future_injection'
        past=Path(self.tmp.name)/'past_injection'
        inject(self.folder,future,1050,count=2,offset=1)
        inject(self.folder,past,1050,count=2,offset=-1)
        future_ds=Dataset(future); past_ds=Dataset(past)
        a=future_ds.sample(int(np.flatnonzero(future_ds.a['transaction_id']==1050)[0]))
        b=past_ds.sample(int(np.flatnonzero(past_ds.a['transaction_id']==1050)[0]))
        self.assertTrue(torch.equal(source['x'],a['x']))
        self.assertTrue(torch.equal(source['edge_index'],a['edge_index']))
        self.assertNotEqual(len(source['evidence_ids']),len(b['evidence_ids']))
        self.assertEqual(int((past_ds.a['split']==2).sum()),12)

    def test_explanation_reverification(self):
        from mugel.evaluation.explain import explain
        ds=Dataset(self.folder); model=Model(hidden=8)
        client=Client(dict(model='fixture',budget=20),Path(self.tmp.name)/'explain_cache',mock)
        result=explain(ds,model,25,.8,semantic_client=client)
        self.assertGreater(client.calls,3)
        self.assertTrue(all(r['semantic_reverification']['status']=='valid' for r in result['interventions']))
        self.assertTrue(any(r['kind']=='transaction' and r['semantic_cache_invalidated'] for r in result['interventions']))


if __name__=='__main__': unittest.main()
