"""Run with: python -m unittest discover -s tests -p test_data_mvp.py -v"""
import json
import gc
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch
from mugel.data.index import build_history, STRUCTURAL
from legacy.transaction_graph.dataset import TransactionDataset
from legacy.transaction_graph.labels import candidate_labels, reference_labels
from mugel.data.labels import read_patterns, transaction_key
from mugel.data.preprocess import prepare


CFG = dict(flow_window=86400, temporal_window=3600, frequency_window=86400,
           top_k=2, min_frequency=3, dfs_depth=3, max_candidates=6,
           dfs_neighbors=16, max_group_size=64)


def fixture(folder, future=False, flip=False):
    # Rows 2/3 share timestamp; row 3 is invisible when predicting row 2.
    src = np.array([0, 0, 0, 2, 1, 1, 3], np.int64)
    dst = np.array([1, 1, 1, 0, 2, 3, 0], np.int64)
    ts = np.array([0, 600, 1200, 1200, 1800, 2400, 86400], np.int64)
    if future:
        src, dst, ts = np.r_[src, 0, 1], np.r_[dst, 1, 2], np.r_[ts, 90000, 100000]
    n = len(ts)
    y = np.zeros(n, np.int8)
    y[1] = 1
    if flip:
        y = 1 - y
    arrays = dict(src=src, dst=dst, timestamp=ts, amount=np.ones((n, 2)),
                  currency_paid=np.ones(n, np.int16), currency_received=np.ones(n, np.int16),
                  x=np.ones((n, 4), np.float32), categories=np.zeros((n, 3), np.int64),
                  transaction_id=np.arange(n), y=y, split=np.zeros(n, np.int8),
                  reference_membership=np.array([[1], [0]], np.int64))
    folder.mkdir()
    for k, v in arrays.items():
        np.save(folder / f'{k}.npy', v)
    build_history({k: arrays[k] for k in STRUCTURAL}, folder, CFG)
    (folder / 'meta.json').write_text(json.dumps(dict(config=CFG, reference_supported=True)))
    return TransactionDataset(folder, 'all')


class DataMVPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ds = fixture(self.root / 'base')

    def tearDown(self):
        self.ds = None
        gc.collect()
        self.tmp.cleanup()

    def test_causal_hyperedges_and_topk(self):
        s = self.ds.get_target_sample(2)
        self.assertNotIn(3, s.chronological_id.tolist())
        self.assertEqual(s.num_frequency, 1)
        self.assertEqual(s.frequency_hyperedge_index.shape[1], 3)
        self.assertEqual(self.ds.get_target_sample(1).num_frequency, 0)
        self.assertFalse(torch.any(s.y[s.context_mask] >= 0))
        h = self.ds.history
        for i in range(3):
            dest = h.flow_dst[h.flow_src == i].tolist()
            self.assertEqual(dest, [4, 5])
        # At the next fixed temporal window the old account edge is not reused.
        late = self.ds.get_target_sample(6)
        for edge in range(late.num_temporal):
            nodes = late.temporal_hyperedge_index[0, late.temporal_hyperedge_index[1] == edge]
            self.assertEqual(len(torch.unique(late.timestamp[nodes] // 3600)), 1)

    def test_append_future_and_shuffle_labels(self):
        more = fixture(self.root / 'future', future=True)
        flipped = fixture(self.root / 'flipped', flip=True)
        fields = ('x', 'categories', 'transaction_id', 'flow_edge_index', 'flow_edge_attr',
                  'temporal_hyperedge_index', 'frequency_hyperedge_index', 'candidate_membership_index')
        for target in (0, 2, 4, 6):
            a, b, c = [d.get_target_sample(target) for d in (self.ds, more, flipped)]
            for key in fields:
                self.assertTrue(torch.equal(a[key], b[key]), key)
                self.assertTrue(torch.equal(a[key], c[key]), key)

    def test_batch_offsets_and_roundtrip(self):
        a, b = self.ds[0], self.ds[4]
        batch = Batch.from_data_list([a, b])
        for old, restored in zip((a, b), batch.to_data_list()):
            for key, value in old:
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, restored[key]), key)
        n = a.num_nodes
        offset = torch.tensor([[n], [a.num_candidates]])
        torch.testing.assert_close(batch.candidate_membership_index[:, a.candidate_membership_index.shape[1]:], b.candidate_membership_index + offset)

    def test_partial_labels(self):
        y = np.array([0, 1, -1, 1])
        risk, mask = candidate_labels([np.array([0, 1]), np.array([0, 2]), np.array([0])], y)
        self.assertEqual(risk.tolist(), [1, -1, 0])
        self.assertEqual(mask.tolist(), [True, False, True])
        _, known, _ = reference_labels(np.arange(4), np.array([[1], [0]]), y, True)
        self.assertEqual(known.tolist(), [True, True, False, False])
        _, known, _ = reference_labels(np.arange(4), np.array([[1], [0]]), y, False)
        self.assertFalse(known.any())

    def test_patterns_and_cryptopia_gate(self):
        row = '2022/09/01 00:00,010,abc,020,def,1.00,USD,1.0,USD,ACH,1'
        path = self.root / 'patterns.txt'
        path.write_text('BEGIN LAUNDERING ATTEMPT - FAN-IN\n' + row + '\nEND LAUNDERING ATTEMPT - FAN-IN\n')
        lookup, names = read_patterns(path)
        self.assertEqual(lookup[transaction_key(row.split(','))], [0])
        self.assertEqual(len(names), 1)
        with self.assertRaises(NotImplementedError):
            prepare('CryptopiaHacker')

    def test_preprocess_adapters_and_split(self):
        root = self.root / 'raw'
        for sub in ('AMLSIM', 'XPloreML', 'archive'):
            (root / sub).mkdir(parents=True)
        rows = []
        for i in range(10):
            rows.append([f'2022/09/01 {i:02d}:00', '010', 'a', '020', 'b',
                         '1.00', 'USD', '1.0', 'USD', 'ACH', str(int(i == 1))])
        headers = ['Timestamp', 'From Bank', 'Account', 'To Bank', 'Account', 'Amount Received',
                   'Receiving Currency', 'Amount Paid', 'Payment Currency', 'Payment Format', 'Is Laundering']
        for name in ('HI-Small', 'LI-Small'):
            pd.DataFrame(rows, columns=headers).to_csv(root / 'AMLSIM' / f'{name}_Trans.csv', index=False)
            (root / 'AMLSIM' / f'{name}_Patterns.txt').write_text(
                'BEGIN LAUNDERING ATTEMPT - FAN-IN\n' + ','.join(rows[1]) + '\nEND LAUNDERING ATTEMPT - FAN-IN\n')
        pd.DataFrame(dict(TX_ID=np.arange(10), SENDER_ACCOUNT_ID=['a'] * 10,
                          RECEIVER_ACCOUNT_ID=['b'] * 10, TX_AMOUNT=np.ones(10), TX_TYPE=['TRANSFER'] * 10,
                          TIMESTAMP=np.arange(10), ALERT_ID=[-1, 5] + [-1] * 8,
                          IS_FRAUD=[False, True] + [False] * 8)).to_csv(root / 'XPloreML/AMLdataset.csv', index=False)
        pd.DataFrame(dict(step=np.arange(10), nameOrig=['a'] * 10, nameDest=['b'] * 10,
                          amount=np.ones(10), type=['TRANSFER'] * 10,
                          isFraud=[0, 1] + [0] * 8)).to_csv(root / 'archive/PaySim.csv', index=False)
        for name in ('amlsim_hi_small', 'amlsim_li_small', 'XploreML', 'PaySim'):
            path = prepare(name, root, self.root / 'out')
            ds = TransactionDataset(path, 'all')
            self.assertEqual(len(ds), 10)
            self.assertEqual(int(ds.arrays['y'].sum()), 1)
            self.assertEqual(ds.history.data['timestamp'][1] - ds.history.data['timestamp'][0], 3600 if name.startswith('amlsim') else 1)
            splits = ds.arrays['split']
            self.assertEqual(np.bincount(splits).tolist(), [7, 1, 2])
            ds.get_target_sample(8)
        old = TransactionDataset(self.root / 'out/amlsim_hi_small', 'all').get_target_sample(8)
        rows.append(['2022/09/01 23:00', '990', 'future', '010', 'a', '5', 'EUR', '5', 'EUR', 'NEW', '0'])
        pd.DataFrame(rows, columns=headers).to_csv(root / 'AMLSIM/HI-Small_Trans.csv', index=False)
        new_path = prepare('amlsim_hi_small', root, self.root / 'future_preprocessed')
        new = TransactionDataset(new_path, 'all').get_target_sample(8)
        for key in ('x', 'categories', 'src_account_id', 'dst_account_id', 'flow_edge_index',
                    'temporal_hyperedge_index', 'frequency_hyperedge_index', 'candidate_membership_index'):
            self.assertTrue(torch.equal(old[key], new[key]), key)


if __name__ == '__main__':
    unittest.main()
