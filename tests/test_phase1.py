"""Hand-calculated causality, multi-index batching and leakage regression tests."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from mugel.data.causal import CausalSampler, CausalDataset, SamplerConfig, fit_train_normalization
from mugel.data.graph_builder import build_history, STRUCTURAL


def fixture(folder, future=False, flip=False, dataset='amlsim_hi_small'):
    folder.mkdir()
    src, dst = np.array([0, 0, 0, 1, 0, 0, 3, 1]), np.array([1, 1, 1, 2, 2, 3, 0, 0])
    ts = np.array([0, 2, 2, 4, 5, 5, 7, 10])
    amount = np.repeat(np.arange(1., 9.)[:, None], 2, 1)
    if future:
        src[6:], dst[6:], ts[6:], amount[6:] = [4, 4], [4, 0], [20, 30], 999999
    y = np.array([0, 1, 0, 0, 1, 0, 0, 0], np.int8)
    if flip:
        y = 1-y
    a = dict(src=src, dst=dst, timestamp=ts, amount=amount, currency_paid=np.ones(8, np.int16),
             currency_received=np.ones(8, np.int16),
             x=np.column_stack([np.log1p(amount), src == dst, np.ones(8)]).astype(np.float32),
             categories=np.zeros((8, 3), np.int64), transaction_id=np.arange(100, 108), y=y,
             split=np.array([0, 0, 0, 0, 1, 1, 2, 2], np.int8),
             reference_membership=np.array([[1], [0]], np.int64))
    for key, value in a.items():
        np.save(folder/f'{key}.npy', value)
    cfg = dict(flow_window=3, temporal_window=3, frequency_window=3, top_k=4)
    build_history({k: a[k] for k in STRUCTURAL}, folder, cfg)
    (folder/'meta.json').write_text(json.dumps(dict(dataset=dataset, config=cfg, reference_supported=True)))


class Phase1Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fixture(self.root/'base')
        self.opened = []
        self.s = self.sampler('base')

    def sampler(self, name, config=None, normalization=None):
        s = CausalSampler(self.root/name, config or SamplerConfig(3, 3, 3), normalization)
        self.opened.append(s)
        return s

    def tearDown(self):
        for s in self.opened:
            s.close()
        self.temp.cleanup()

    def test_history_boundary_and_same_time_exclusion(self):
        graph = self.s.inputs(4)
        self.assertEqual(graph.chronological_id.tolist(), [1, 2, 3, 4])
        self.assertNotIn(0, graph.chronological_id.tolist())
        self.assertNotIn(5, graph.chronological_id.tolist())
        self.assertTrue(torch.all(graph.timestamp[graph.context_mask] < 5))

    def test_flow_direction_and_parallel_transactions(self):
        g = self.s.inputs(4)
        global_edges = g.account_id[g.flow_edge_index]
        self.assertEqual(global_edges.tolist(), [[0, 0, 1, 0], [1, 1, 2, 2]])
        self.assertEqual(g.flow_amount[:, 0].tolist(), [2., 3., 4., 5.])
        self.assertEqual(g.id.tolist(), [101, 102, 103, 104])

    def test_manual_frequency_full_window(self):
        g = self.s.inputs(4)
        self.assertEqual(g.frequency_stats[0].tolist(), [2, 2, 0, 1, 2, 0, 3])
        self.assertEqual(g.frequency_stats[1].tolist(), [3, 1, 2, 2, 2, 1, 1])
        mask = (g.frequency_amount_account == 0) & (g.frequency_amount_role == 0)
        self.assertEqual(g.frequency_amount_sum[mask].tolist(), [5.])
        self.assertTrue(torch.all(g.context_mask[g.frequency_hyperedge_index[0]]))

    def test_frequency_independent_of_sampling_cap(self):
        small = self.sampler('base', SamplerConfig(3, 3, 3, max_history=1)).inputs(4)
        self.assertEqual(small.num_nodes, 2)
        # Account 0 still had two historical transfers even when neither is sampled.
        self.assertEqual(small.frequency_stats[0, 0], 2)
        self.assertEqual(small.frequency_sampled_count[0], 0)

    def test_temporal_sequence_gaps_and_target_alignment(self):
        g = self.s.inputs(4)
        a, b = g.temporal_edge_index
        self.assertTrue(torch.all(g.timestamp[a] < g.timestamp[b]))
        torch.testing.assert_close(g.temporal_edge_attr[:, 0], g.timestamp[b]-g.timestamp[a])
        self.assertEqual(int(g.id[g.target_mask][0]), 104)
        torch.testing.assert_close(g.id, g.flow_id)

    def test_caps_and_config_validation(self):
        s = self.sampler('base', SamplerConfig(3, 3, 3, depth=1, max_accounts=2, max_history=1))
        g = s.inputs(4)
        self.assertLessEqual(len(g.account_id), 2)
        self.assertLessEqual(int(g.context_mask.sum()), 1)
        for kwargs in [dict(depth=4), dict(max_accounts=17), dict(max_history=65), dict(temporal_window=0)]:
            with self.assertRaises(ValueError):
                SamplerConfig(**kwargs)

    def test_future_perturbation(self):
        fixture(self.root/'future', future=True)
        other = self.sampler('future')
        for target in (0, 3, 4):
            original, changed = self.s.inputs(target), other.inputs(target)
            for key, value in original:
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, changed[key]), key)

    def test_labels_and_reference_do_not_change_inputs(self):
        fixture(self.root/'labels', flip=True)
        np.save(self.root/'labels/reference_membership.npy', np.array([[0, 4], [7, 8]]))
        other = self.sampler('labels')
        a, b = self.s.inputs(4), other.inputs(4)
        self.assertNotIn('y', a)
        for key, value in a:
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(value, b[key]), key)
        supervised = self.s.sample(4)
        self.assertTrue(torch.all(supervised.y[supervised.context_mask] == -1))
        self.assertEqual(self.s.supervision(4)['group_state'], 'unknown')
        self.assertEqual(self.s.supervision(1)['group_state'], 'confirmed')
        self.assertEqual(self.s.supervision(0)['group_state'], 'trusted_negative')

    def test_alert_sets_are_not_real_groups(self):
        fixture(self.root/'xplore', dataset='XploreML')
        state = self.sampler('xplore').supervision(1)
        self.assertEqual(state['reference_kind'], 'alert_set')
        self.assertEqual(state['group_state'], 'unknown')

    def test_train_only_normalization_and_frozen_future(self):
        fixture(self.root/'future', future=True)
        original = fit_train_normalization(self.root/'base', chunk_size=2)
        changed = fit_train_normalization(self.root/'future', chunk_size=3)
        np.testing.assert_allclose(original['mean'], changed['mean'])
        np.testing.assert_allclose(original['std'], changed['std'])
        self.assertEqual(original['count'], 4)
        a, b = self.sampler('base', normalization=original), self.sampler('future', normalization=original)
        torch.testing.assert_close(a.inputs(4).x, b.inputs(4).x)

    def test_native_lookup_and_directed_paths(self):
        self.assertEqual(self.s.row_for_id(104), 4)
        self.assertEqual(int(self.s.sample_id(104).id[-1]), 104)
        with self.assertRaises(KeyError):
            self.s.row_for_id(999)
        paths = self.s.paths(4)
        self.assertTrue(any(len(p) == 2 for p in paths))
        for path in paths:
            for a, b in zip(path, path[1:]):
                self.assertEqual(self.s.history.data['dst'][a], self.s.history.data['src'][b])
                self.assertLess(self.s.history.data['timestamp'][a], self.s.history.data['timestamp'][b])

    def test_pyg_batch_offsets_and_split_loaders(self):
        first, second = self.s.sample(0), self.s.sample(4)
        batch = Batch.from_data_list([first, second])
        torch.testing.assert_close(batch.flow_edge_index[:, first.num_nodes:], second.flow_edge_index+len(first.account_id))
        start = first.frequency_hyperedge_index.shape[1]
        expected = second.frequency_hyperedge_index + torch.tensor([[first.num_nodes], [first.num_frequency]])
        torch.testing.assert_close(batch.frequency_hyperedge_index[:, start:], expected)
        for original, restored in zip((first, second), batch.to_data_list()):
            for key, value in original:
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, restored[key]), key)
        for split in ('train', 'val', 'test'):
            ds = CausalDataset(self.root/'base', split, SamplerConfig(3, 3, 3))
            try:
                b = next(iter(DataLoader(ds, batch_size=2, num_workers=0))).to('cpu')
                self.assertEqual(int(b.target_mask.sum()), 2)
            finally:
                ds.close()


if __name__ == '__main__':
    unittest.main()
