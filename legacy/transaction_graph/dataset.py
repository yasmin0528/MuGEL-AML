"""Target-causal PyG samples. CPU only; no training performed here."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data, Batch
from torch.utils.data import Dataset
from mugel.data.preprocess import DEFAULT_OUTPUT, DATASETS
from .graph import TransactionHistory as History
from .group_builder import build_candidates
from .labels import candidate_labels, reference_labels, EventIndex, make_member_targets
from mugel.data.features import FeatureStore


class MultiViewTransactionData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        sizes = {'temporal_hyperedge_index': self.num_temporal,
                 'frequency_hyperedge_index': self.num_frequency,
                 'candidate_membership_index': self.num_candidates,
                 'reference_membership': self.num_reference}
        if key in sizes:
            return torch.tensor([[self.num_nodes], [int(sizes[key])]])
        if key == 'flow_edge_index':
            return self.num_nodes
        return 0

    def __cat_dim__(self, key, value, *args, **kwargs):
        return 1 if key.endswith('_index') or key == 'reference_membership' else 0


class TransactionDataset(Dataset):
    def __init__(self, folder, split='train', feature_dir=None):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / 'meta.json').read_text(encoding='utf-8'))
        self.history = History(folder, self.meta['config'])
        self.arrays = {k: np.load(self.folder / f'{k}.npy', mmap_mode='r')
                       for k in ('x', 'categories', 'transaction_id', 'y', 'split', 'reference_membership')}
        self.events = EventIndex(self.arrays['reference_membership'], self.history.data['timestamp'])
        self.features = FeatureStore(folder, feature_dir) if feature_dir is not None else None
        if split not in ('train', 'val', 'test', 'all'):
            raise ValueError(split)
        self.targets = np.arange(len(self.arrays['y'])) if split == 'all' else np.flatnonzero(self.arrays['split'] == ('train', 'val', 'test').index(split))

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.get_target_sample(int(self.targets[index]))

    def get_target_sample(self, target):
        """target is the chronological row index, not the source/native TX_ID."""
        candidates = build_candidates(self.history, target)
        anchors = np.concatenate(candidates) if candidates else np.array([target])
        nodes, flow, attr, temporal, frequency, nt, nf = self.history.views(target, anchors)
        member = (np.vstack([np.concatenate([np.searchsorted(nodes, c) for c in candidates]),
                             np.repeat(np.arange(len(candidates)), [len(c) for c in candidates])])
                  if candidates else np.empty((2, 0), np.int64))
        risk, risk_mask = candidate_labels(candidates, self.arrays['y'])
        ref, ref_mask, ref_ids = reference_labels(nodes, self.arrays['reference_membership'], self.arrays['y'], self.meta['reference_supported'])
        candidate_nodes = np.zeros(len(nodes), bool)
        candidate_nodes[member[0]] = True
        ref_mask &= candidate_nodes
        target_mask = nodes == target
        # Do not expose historical transaction labels through the public sample.
        y = np.full(len(nodes), -1, np.int64)
        y[target_mask] = self.arrays['y'][target]
        d = self.history.data
        tensor = lambda a: torch.from_numpy(np.array(a, copy=True))
        sample = MultiViewTransactionData(
            x=tensor(self.arrays['x'][nodes]), categories=tensor(self.arrays['categories'][nodes]),
            transaction_id=tensor(self.arrays['transaction_id'][nodes]),
            chronological_id=tensor(nodes), src_account_id=tensor(d['src'][nodes]),
            dst_account_id=tensor(d['dst'][nodes]), timestamp=tensor(d['timestamp'][nodes]),
            flow_edge_index=tensor(flow).long(), flow_edge_attr=tensor(attr),
            temporal_hyperedge_index=tensor(temporal).long(), frequency_hyperedge_index=tensor(frequency).long(),
            candidate_membership_index=tensor(member).long(), target_mask=tensor(target_mask),
            context_mask=tensor(~target_mask), y=tensor(y), y_mask=tensor(target_mask & (y >= 0)),
            candidate_risk_y=tensor(risk), candidate_risk_mask=tensor(risk_mask),
            reference_membership=tensor(ref).long(), reference_membership_mask=tensor(ref_mask),
            reference_group_id=tensor(ref_ids), as_of=torch.tensor([d['timestamp'][target]]),
            num_temporal=nt, num_frequency=nf, num_candidates=len(candidates), num_reference=len(ref_ids))
        for key, value in zip(("member_y", "member_mask", "matched_event_id", "match_status"),
                              make_member_targets(candidates, target, self.events, self.arrays["y"])):
            sample[key] = tensor(value)
        if self.features is not None:
            sample.engineered_x = tensor(self.features.take(nodes))
        self.check(sample)
        return sample

    @staticmethod
    def check(s):
        assert int(s.target_mask.sum()) == 1
        assert torch.all(s.timestamp[s.context_mask] < s.as_of[0])
        assert torch.all(s.y[s.context_mask] == -1)
        assert len(s.x) == len(s.y) == len(s.transaction_id)
        for key, size in [('flow_edge_index', s.num_nodes), ('temporal_hyperedge_index', s.num_temporal),
                          ('frequency_hyperedge_index', s.num_frequency), ('candidate_membership_index', s.num_candidates),
                          ('reference_membership', s.num_reference)]:
            v = s[key]
            assert v.shape[0] == 2
            if v.numel():
                assert v.min() >= 0 and v[0].max() < s.num_nodes and v[1].max() < size
        a, b = s.flow_edge_index
        assert torch.all(s.timestamp[a] < s.timestamp[b])
        assert torch.all(s.dst_account_id[a] == s.src_account_id[b])


def smoke_test(folder):
    ds = TransactionDataset(folder, 'all')
    # Real samples across the timeline, plus positive samples for group supervision.
    positives = np.flatnonzero(ds.arrays['y'] == 1)
    indices = np.unique(np.r_[np.linspace(0, len(ds) - 1, 12, dtype=int), positives[:12]])
    samples = [ds.get_target_sample(int(i)) for i in indices]
    batch = Batch.from_data_list(samples)
    recovered = batch.to_data_list()
    for original, restored in zip(samples, recovered):
        for key, value in original:
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, restored[key]), key
    for key in ('flow_edge_index', 'temporal_hyperedge_index', 'frequency_hyperedge_index', 'candidate_membership_index', 'reference_membership'):
        offset_n = offset_g = offset_e = 0
        count_key = {'temporal_hyperedge_index': 'num_temporal', 'frequency_hyperedge_index': 'num_frequency',
                     'candidate_membership_index': 'num_candidates', 'reference_membership': 'num_reference'}.get(key)
        for s in samples:
            v = s[key]
            expected = v + torch.tensor([[offset_n], [offset_n if count_key is None else offset_g]])
            assert torch.equal(batch[key][:, offset_e:offset_e + v.shape[1]], expected)
            offset_n += s.num_nodes
            offset_g += int(s[count_key]) if count_key else 0
            offset_e += v.shape[1]
    result = dict(samples=len(samples), sample_nodes=sum(s.num_nodes for s in samples),
                  sample_flow_edges=sum(s.flow_edge_index.shape[1] for s in samples),
                  sample_temporal_hyperedges=sum(s.num_temporal for s in samples),
                  sample_frequency_hyperedges=sum(s.num_frequency for s in samples),
                  sample_candidates=sum(s.num_candidates for s in samples), batch_test='passed')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--smoke-test', action='store_true', required=True)
    args = parser.parse_args()
    if args.dataset == 'CryptopiaHacker':
        raise NotImplementedError('CryptopiaHacker: unconfirmed axis-to-address mapping')
    smoke_test(args.output_root / args.dataset)
