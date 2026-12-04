"""Label-free history indexes and target-causal multiview extraction."""
from pathlib import Path
import numpy as np

STRUCTURAL = ('src', 'dst', 'timestamp', 'amount', 'currency_paid', 'currency_received')


def build_history(data, out, config):
    if set(data) != set(STRUCTURAL):
        raise ValueError('History builder accepts only structural fields, never supervision')
    out = Path(out)
    src, dst, ts = (data[k] for k in ('src', 'dst', 'timestamp'))
    n = len(ts)
    orders = {}
    for key in ('src', 'dst'):
        orders[key] = np.argsort(data[key], kind='stable')
        np.save(out / f'{key}_order.npy', orders[key])
    # Lexicographic (account, time) search avoids enumerating account Cartesian products.
    dtype = np.dtype([('account', '<i8'), ('time', '<i8')])
    sorted_keys = np.empty(n, dtype=dtype)
    sorted_keys['account'] = src[orders['src']]
    sorted_keys['time'] = ts[orders['src']]
    edges_s, edges_d = [], []
    for start in range(0, n, 100000):
        stop = min(start + 100000, n)
        q = np.empty(stop - start, dtype=dtype)
        q['account'], q['time'] = dst[start:stop], ts[start:stop]
        positions = np.searchsorted(sorted_keys, q, side='right')
        positions = positions[:, None] + np.arange(config['top_k'])
        valid = positions < n
        successors = orders['src'][positions.clip(max=n - 1)]
        valid &= src[successors] == dst[start:stop, None]
        valid &= ts[successors] - ts[start:stop, None] <= config['flow_window']
        a, b = np.nonzero(valid)
        edges_s.append((a + start).astype(np.int32))
        edges_d.append(successors[a, b].astype(np.int32))
    a, b = np.concatenate(edges_s), np.concatenate(edges_d)
    del edges_s, edges_d
    order = np.argsort(b, kind='stable')
    np.save(out / 'flow_src.npy', a[order])
    np.save(out / 'flow_dst.npy', b[order])
    assert np.all(ts[a] < ts[b])
    print(f'History ready: {n:,} transactions, {len(a):,} full flow edges', flush=True)
    return {'num_flow_edges': len(a), 'history_index_entries': 2 * n}


class History:
    def __init__(self, folder, config, load_flow=True):
        folder = Path(folder)
        self.data = {k: np.load(folder / f'{k}.npy', mmap_mode='r') for k in STRUCTURAL}
        self.config = config
        self.orders = {k: np.load(folder / f'{k}_order.npy', mmap_mode='r') for k in ('src', 'dst')}
        # Boundaries indexed by compact account ID; no Python lists per account.
        self.bounds = {}
        count = max(int(self.data['src'].max()), int(self.data['dst'].max())) + 1
        for key in self.orders:
            counts = np.bincount(self.data[key], minlength=count)
            self.bounds[key] = np.r_[0, np.cumsum(counts)]
        if load_flow:
            self.flow_src = np.load(folder / 'flow_src.npy', mmap_mode='r')
            self.flow_dst = np.load(folder / 'flow_dst.npy', mmap_mode='r')

    def account_history(self, account, role, before, since, limit=None):
        a, b = self.bounds[role][account:account + 2]
        order, times = self.orders[role], self.data['timestamp']
        def lower_bound(time):
            lo, hi = int(a), int(b)
            while lo < hi:
                mid = (lo + hi) // 2
                if times[order[mid]] < time:
                    lo = mid + 1
                else:
                    hi = mid
            return lo
        start, stop = lower_bound(since), lower_bound(before)
        if limit is not None:
            if limit < 1:
                raise ValueError('limit must be positive')
            start = max(start, stop - limit)
        return order[start:stop]

    def visible_account(self, account, target, since, role=None):
        roles = ('src', 'dst') if role is None else (role,)
        t = self.data['timestamp'][target]
        pieces = [self.account_history(account, r, t, since) for r in roles]
        if any(self.data[r][target] == account for r in roles):
            pieces.append(np.array([target], dtype=np.int64))
        return np.unique(np.concatenate(pieces))
