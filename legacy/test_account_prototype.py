import unittest
import numpy as np
import torch
from legacy.account_prototype import AccountDataset, AccountModel, validate_semantic


class HistoryFixture:
    def __init__(self):
        # Two valid paths, a cycle, a same-time transaction and a future transaction.
        self.data = dict(src=np.array([0,1,2,0,1,0,0]), dst=np.array([1,2,0,2,3,4,5]),
                         timestamp=np.array([1,2,3,4,5,5,6]))

    def account_history(self, account, role, before, since):
        d = self.data
        return np.flatnonzero((d[role] == account) & (d['timestamp'] < before) & (d['timestamp'] >= since))


def fixture():
    ds = AccountDataset.__new__(AccountDataset)
    ds.meta = {'config': dict(flow_window=10, temporal_window=5, frequency_window=10,
                             dfs_neighbors=16, max_group_size=64, min_frequency=1)}
    ds.history = HistoryFixture()
    ds.a = dict(x=np.ones((7,4),np.float32), categories=np.zeros((7,3),np.int64), y=np.arange(7)%2)
    ds.budget, ds.depth, ds.k, ds.gap = 128, 3, 8, 10
    return ds


class ProposalTests(unittest.TestCase):
    def test_causal_and_label_invariance(self):
        ds = fixture(); s = ds.sample(4)
        self.assertTrue(np.all(ds.history.data['timestamp'][s['evidence_ids']] < 5))
        ds.a['y'][:] = 1
        t = ds.sample(4)
        self.assertTrue(torch.equal(s['x'], t['x']))
        for group, kind in zip(s['group_ids'], s['group_kinds']):
            if kind in ('chain','cycle'):
                self.assertTrue(np.all(np.diff(ds.history.data['timestamp'][group]) > 0))
                np.testing.assert_array_equal(ds.history.data['dst'][group[:-1]],ds.history.data['src'][group[1:]])
        self.assertFalse(1 in ds.sample(4, removed=[1])['evidence_ids'])

    def test_gradients_and_ablation(self):
        torch.set_num_threads(1)
        for ablation in ('full','mlp','gat','no_temporal','no_frequency','no_groups','uniform_groups'):
            model = AccountModel(ablation=ablation)
            out = model(fixture().sample(4))
            out['logit'].backward()
            self.assertTrue(torch.isfinite(model.head.weight.grad).all())
        s = fixture().sample(0)  # Empty historical context.
        self.assertTrue(torch.isfinite(AccountModel()(s)['logit']))

    def test_semantic_fail_closed_and_bound(self):
        record = dict(src=0,dst=1,timestamp=1,amount=2.)
        payload = dict(sufficient=True,score=.9,references=[dict(transaction_id=3,**record)])
        self.assertEqual(validate_semantic(payload,{3:record}),.9)
        payload['references'][0]['amount'] = 3.
        self.assertIsNone(validate_semantic(payload,{3:record}))
        model=AccountModel(); s=fixture().sample(4)
        result=model(s,.9)
        self.assertLessEqual(float(abs(result['logit']-result['initial']).detach()),1.)


if __name__ == '__main__':
    unittest.main()
