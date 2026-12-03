"""Phase 1: bounded account multigraphs with aligned transaction views. No models."""
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from .graph_builder import History


@dataclass(frozen=True)
class SamplerConfig:
    flow_window: int = 24
    temporal_window: int = 24
    frequency_window: int = 24
    depth: int = 3
    max_accounts: int = 16
    max_history: int = 64

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()):
            raise ValueError('Sampler parameters must be integers')
        if not 1 <= self.depth <= 3 or not 2 <= self.max_accounts <= 16 or not 1 <= self.max_history <= 64:
            raise ValueError('Require depth 1..3, accounts 2..16, history 1..64')
        if min(self.flow_window, self.temporal_window, self.frequency_window) <= 0:
            raise ValueError('Windows must be positive')


class CausalData(Data):
    """num_nodes counts transaction rows; flow edges index account_id, not x."""
    def __inc__(self, key, value, *args, **kwargs):
        if key in ('accounts', 'flow_edge_index', 'temporal_account', 'frequency_account', 'frequency_amount_account'):
            return len(self.account_id)
        if key == 'temporal_edge_index':
            return self.num_nodes
        if key in ('temporal_hyperedge_index', 'frequency_hyperedge_index'):
            count = self.num_temporal if key.startswith('temporal') else self.num_frequency
            return torch.tensor([[self.num_nodes], [int(count)]])
        return 0

    def __cat_dim__(self, key, value, *args, **kwargs):
        return 1 if key == 'accounts' or key.endswith('_index') else 0


def tensor(values, dtype=None):
    return torch.tensor(np.array(values, copy=True), dtype=dtype)


def incidence(groups):
    if not groups:
        return np.empty((2, 0), np.int64)
    return np.vstack([np.concatenate(groups), np.repeat(np.arange(len(groups)), [len(g) for g in groups])])


def fit_train_normalization(folder, chunk_size=100000):
    """Independent frozen artifact. Never implicitly refit inside a sampler."""
    folder = Path(folder)
    x, split = [np.load(folder / f'{k}.npy', mmap_mode='r') for k in ('x', 'split')]
    count, mean, m2 = 0, np.zeros(2), np.zeros(2)
    try:
        for start in range(0, len(x), chunk_size):
            values = x[start:start + chunk_size, :2][split[start:start + chunk_size] == 0].astype(np.float64)
            if not len(values):
                continue
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite training features')
            n = len(values)
            delta = values.mean(0) - mean
            m2 += ((values - values.mean(0)) ** 2).sum(0) + delta ** 2 * count * n / (count + n)
            mean += delta * n / (count + n)
            count += n
        if not count:
            raise ValueError('Empty training split')
        return dict(fit_split='train', count=count, columns=[0, 1], mean=mean.tolist(),
                    std=np.sqrt(np.maximum(m2 / count, 1e-12)).tolist())
    finally:
        x._mmap.close()
        split._mmap.close()


class CausalSampler:
    def __init__(self, folder, config=None, normalization=None):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / 'meta.json').read_text(encoding='utf-8'))
        window = 86400 if self.meta['dataset'].startswith('amlsim_') else 7 if self.meta['dataset'] == 'XploreML' else 24
        self.config = config or SamplerConfig(window, window, window)
        self.history = History(folder, self.meta['config'], load_flow=False)
        self.a = {k: np.load(self.folder / f'{k}.npy', mmap_mode='r')
                  for k in ('x', 'categories', 'transaction_id', 'y', 'split', 'reference_membership')}
        self.normalization = normalization
        if normalization is not None:
            mean, std = np.asarray(normalization['mean']), np.asarray(normalization['std'])
            if mean.shape != (2,) or std.shape != (2,) or not np.isfinite([mean, std]).all() or np.any(std <= 0):
                raise ValueError('Invalid frozen normalization')
        self._frequency_cache = OrderedDict()
        self._native_order = None

    def close(self):
        for collection in (self.a, self.history.data, self.history.orders):
            for value in collection.values():
                if isinstance(value, np.memmap):
                    value._mmap.close()
        self._frequency_cache.clear()

    def row_for_id(self, transaction_id):
        """Lazy native-ID lookup; no ambiguity with chronological row positions."""
        ids = self.a['transaction_id']
        if self._native_order is None:
            self._native_order = np.argsort(ids, kind='stable')
        lo, hi = 0, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if ids[self._native_order[mid]] < transaction_id:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(ids) or ids[self._native_order[lo]] != transaction_id:
            raise KeyError(transaction_id)
        return int(self._native_order[lo])

    def sample_id(self, transaction_id):
        return self.sample(self.row_for_id(transaction_id))

    def _window(self, account, now, window, limit=None):
        return np.unique(np.concatenate([self.history.account_history(account, r, now, now-window, limit)
                                         for r in ('src', 'dst')]))

    def _select(self, target):
        d, c = self.history.data, self.config
        now = int(d['timestamp'][target])
        selected_accounts = set(map(int, (d['src'][target], d['dst'][target])))
        frontier, selected = sorted(selected_accounts), set()
        window = max(c.flow_window, c.temporal_window, c.frequency_window)
        for _ in range(c.depth):
            possible = set()
            for account in frontier:
                possible.update(self._window(account, now, window, c.max_history).tolist())
            # Explicit source-ID tie-break, independent of feature/label values.
            ranked = sorted(possible - selected, key=lambda i: (-int(d['timestamp'][i]), int(self.a['transaction_id'][i])))
            next_frontier = set()
            for i in ranked:
                endpoints = {int(d['src'][i]), int(d['dst'][i])}
                added = endpoints - selected_accounts
                if len(selected_accounts) + len(added) > c.max_accounts:
                    continue
                selected.add(i)
                selected_accounts.update(added)
                next_frontier.update(added)
                if len(selected) == c.max_history:
                    break
            if len(selected) == c.max_history or not next_frontier:
                break
            frontier = sorted(next_frontier)
        ids = sorted(selected, key=lambda i: (int(d['timestamp'][i]), int(self.a['transaction_id'][i])))
        return np.array(ids + [target], np.int64), np.array(sorted(selected_accounts), np.int64)

    def _frequency(self, account, now):
        """Full local window counts, gaps and per-currency role sums, cached by cutoff."""
        key = (account, now)
        if key in self._frequency_cache:
            self._frequency_cache.move_to_end(key)
            return self._frequency_cache[key]
        d, c = self.history.data, self.config
        ids = self._window(account, now, c.frequency_window)
        times = d['timestamp'][ids]
        other = np.where(d['src'][ids] == account, d['dst'][ids], d['src'][ids])
        _, counts = np.unique(other, return_counts=True)
        stats = [len(ids), int(np.sum(d['src'][ids] == account)), int(np.sum(d['dst'][ids] == account)),
                 len(counts), int(counts.max()) if len(counts) else 0,
                 float(np.diff(times).mean()) if len(times) > 1 else 0.,
                 int(now-times[-1]) if len(times) else 0]
        amounts = []
        for role, field in enumerate(('src', 'dst')):
            rows = ids[d[field][ids] == account]
            currencies = d['currency_paid' if role == 0 else 'currency_received'][rows]
            for currency in np.unique(currencies):
                amounts.append((role, int(currency), float(d['amount'][rows[currencies == currency], role].sum())))
        result = (stats, amounts)
        self._frequency_cache[key] = result
        if len(self._frequency_cache) > 128:
            self._frequency_cache.popitem(last=False)
        return result

    def inputs(self, target):
        """Only observable inputs. target is a chronological row, not native ID."""
        if not 0 <= target < len(self.a['x']):
            raise IndexError(target)
        d, c = self.history.data, self.config
        ids, accounts = self._select(target)
        now = int(d['timestamp'][target])
        local = np.searchsorted(accounts, np.vstack([d['src'][ids], d['dst'][ids]]))
        times = d['timestamp'][ids]
        core = np.array(self.a['x'][ids], copy=True)
        if self.normalization is not None:
            core[:, :2] = (core[:, :2] - self.normalization['mean']) / self.normalization['std']
        temporal, temporal_accounts, sequence, frequency, frequency_accounts = [], [], [], [], []
        stats, sampled_counts, amount_rows = [], [], []
        history_mask = ids != target
        for ai, account in enumerate(accounts):
            touching = (local == ai).any(0)
            valid = touching & history_mask & (times >= now-c.temporal_window)
            group = np.flatnonzero(valid)
            if len(group):
                temporal.append(group)
                temporal_accounts.append(ai)
                # Skip equal-time links; connect to nearest strictly earlier timestamp.
                chain = np.r_[group, len(ids)-1] if touching[-1] else group
                for end in chain:
                    earlier = group[times[group] < times[end]]
                    if len(earlier):
                        sequence.append((int(earlier[-1]), int(end)))
            group = np.flatnonzero(touching & history_mask & (times >= now-c.frequency_window))
            frequency.append(group)
            frequency_accounts.append(ai)
            st, amounts = self._frequency(int(account), now)
            stats.append(st)
            sampled_counts.append(len(group))
            amount_rows.extend((ai, *entry) for entry in amounts)
        seq = np.asarray(sequence, np.int64).T.reshape(2, -1)
        amounts = np.array(amount_rows, dtype=np.float64).reshape(-1, 4)
        sample = CausalData(
            num_nodes=len(ids), x=tensor(core), categories=tensor(self.a['categories'][ids], torch.long),
            id=tensor(self.a['transaction_id'][ids]), chronological_id=tensor(ids),
            account_id=tensor(accounts), accounts=tensor(local), timestamp=tensor(times),
            flow_edge_index=tensor(local), flow_edge_attr=tensor(np.column_stack([core, now-times]).astype(np.float32)),
            flow_id=tensor(self.a['transaction_id'][ids]), flow_amount=tensor(d['amount'][ids]),
            flow_categories=tensor(self.a['categories'][ids], torch.long),
            flow_active_mask=tensor(times >= now-c.flow_window),
            temporal_hyperedge_index=tensor(incidence(temporal)), temporal_account=tensor(temporal_accounts, torch.long),
            temporal_edge_index=tensor(seq), temporal_edge_attr=tensor((times[seq[1]]-times[seq[0]])[:, None]),
            frequency_hyperedge_index=tensor(incidence(frequency)), frequency_account=tensor(frequency_accounts),
            frequency_stats=tensor(np.array(stats, np.float64)), frequency_sampled_count=tensor(sampled_counts),
            frequency_amount_account=tensor(amounts[:, 0], torch.long),
            frequency_amount_role=tensor(amounts[:, 1], torch.long), frequency_amount_currency=tensor(amounts[:, 2], torch.long),
            frequency_amount_sum=tensor(amounts[:, 3]),
            target_mask=tensor(~history_mask), context_mask=tensor(history_mask), as_of=torch.tensor([now]),
            num_temporal=len(temporal), num_frequency=len(frequency),
            history_limit_reached=torch.tensor([len(ids)-1 == c.max_history]),
            account_limit_reached=torch.tensor([len(accounts) == c.max_accounts]))
        self.check(sample)
        return sample

    def supervision(self, target):
        """Offline metadata. XPloreML alert sets are not verified real groups."""
        membership = self.a['reference_membership']
        left, right = np.searchsorted(membership[0], target, side='left'), np.searchsorted(membership[0], target, side='right')
        groups = membership[1, left:right].tolist()
        label = int(self.a['y'][target])
        aml = self.meta['dataset'].startswith('amlsim_')
        status = 'confirmed' if aml and groups else 'trusted_negative' if aml and label == 0 else 'unknown'
        return dict(y=label, reference_ids=groups, group_state=status,
                    reference_kind='pattern' if aml else 'alert_set' if self.meta['dataset'] == 'XploreML' else 'unavailable')

    def sample(self, target):
        data = self.inputs(target)
        y = torch.full((data.num_nodes,), -1, dtype=torch.long)
        y[data.target_mask] = int(self.a['y'][target])
        data.y = y
        data.y_mask = data.target_mask & (y >= 0)
        return data

    def paths(self, target, max_paths=32):
        """Bounded directed, strictly time-increasing paths within the sampled flow view."""
        if max_paths < 1:
            raise ValueError('max_paths must be positive')
        s = self.inputs(target)
        ids = s.chronological_id.numpy()
        edges, times = s.accounts.numpy(), s.timestamp.numpy()
        valid = np.flatnonzero(s.context_mask.numpy() & s.flow_active_mask.numpy())
        paths = []
        def walk(account, last, path):
            if len(path) >= self.config.depth or len(paths) >= max_paths:
                return
            for i in valid[(edges[0, valid] == account) & (times[valid] > last)]:
                extended = path + [int(i)]
                paths.append(ids[extended].tolist())
                if len(paths) >= max_paths:
                    return
                walk(int(edges[1, i]), int(times[i]), extended)
        for account in np.unique(edges[:, -1]):
            walk(int(account), int(s.as_of[0])-self.config.flow_window-1, [])
        return paths

    def check(self, s):
        c = self.config
        assert int(s.target_mask.sum()) == 1 and s.num_nodes <= c.max_history + 1
        assert len(s.account_id) <= c.max_accounts
        assert torch.all(s.timestamp[s.context_mask] < s.as_of[0])
        assert torch.equal(s.id, s.flow_id)
        assert torch.all(s.accounts >= 0) and int(s.accounts.max()) < len(s.account_id)
        assert torch.equal(s.accounts, s.flow_edge_index)
        for key, n in [('temporal_hyperedge_index', s.num_temporal), ('frequency_hyperedge_index', s.num_frequency)]:
            index = s[key]
            assert index.shape[0] == 2
            if index.numel():
                assert index.min() >= 0 and index[0].max() < s.num_nodes and index[1].max() < n
                assert torch.all(s.context_mask[index[0]])
        if s.temporal_edge_index.numel():
            a, b = s.temporal_edge_index
            assert torch.all(s.timestamp[a] < s.timestamp[b])


class CausalDataset(Dataset):
    """Use num_workers=0 initially; each worker otherwise owns an index/cache."""
    def __init__(self, folder, split='train', config=None, normalization=None):
        self.sampler = CausalSampler(folder, config, normalization)
        if split not in ('train', 'val', 'test', 'all'):
            self.sampler.close()
            raise ValueError(split)
        self.targets = (np.arange(len(self.sampler.a['split'])) if split == 'all' else
                        np.flatnonzero(self.sampler.a['split'] == ('train', 'val', 'test').index(split)))

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.sampler.sample(int(self.targets[index]))

    def close(self):
        self.sampler.close()
