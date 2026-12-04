"""Windowed, label-free transaction covariates and a train-fitted sidecar."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROLE_COLUMNS = ('count', 'short_count', 'opposite_count', 'gap', 'amount_mean',
                'amount_std', 'amount_deviation', 'amount_support')
FEATURE_NAMES = tuple(f'{role}_{name}' for role in ('sender', 'receiver') for name in ROLE_COLUMNS) + (
    'pair_count', 'reverse_pair_count', 'pair_share', 'sender_recent_neighbors', 'receiver_recent_neighbors')
BLOCK = 200_000
NEIGHBOR_CAP = 8


class WindowIndex:
    """Integer (group, time) keys. Queries always use [since, target_time)."""

    def __init__(self, keys, times, order=None):
        self.start = int(times[0])
        self.width = int(times[-1]) - self.start + 1
        if int(keys.max()) * self.width + self.width - 1 > np.iinfo(np.int64).max:
            raise ValueError('Account/time packing exceeds int64')
        self.order = np.argsort(keys, kind='stable') if order is None else order
        self.times = times[self.order]
        self.keys = self.pack(keys[self.order], self.times)

    def pack(self, keys, times):
        return keys * np.int64(self.width) + np.maximum(times - self.start, 0)

    def bounds(self, keys, times, window):
        left = np.searchsorted(self.keys, self.pack(keys, times - window))
        right = np.searchsorted(self.keys, self.pack(keys, times))
        return left, right


def compute_features(src, dst, times, amounts, paid, received, src_order, dst_order,
                     out, long_window, short_window, currency_required):
    """Write chronological rows to a float32 array; no labels or split accepted."""
    for role, (accounts, opposite, orders, other_orders, currency) in enumerate(
            ((src, dst, src_order, dst_order, paid), (dst, src, dst_order, src_order, received))):
        own = WindowIndex(accounts, times, orders)
        other = WindowIndex(opposite, times, other_orders)
        offset = role * len(ROLE_COLUMNS)
        for begin in range(0, len(times), BLOCK):
            s = slice(begin, begin + BLOCK)
            a, t = accounts[s], times[s]
            l, r = own.bounds(a, t, long_window)
            short, _ = own.bounds(a, t, short_window)
            ol, or_ = other.bounds(a, t, long_window)
            out[s, offset:offset+4] = np.column_stack((np.log1p(r-l), np.log1p(r-short),
                np.log1p(or_-ol), np.log1p(np.where(r>l, t-own.times[np.maximum(r-1, 0)], 0))))
            positions = r[:, None] - 1 - np.arange(NEIGHBOR_CAP)
            peers = opposite[own.order[np.maximum(positions, 0)]]
            peers[positions < l[:, None]] = -1
            peers.sort(axis=1)
            out[s, -2+role] = np.log1p((peers[:, 0] >= 0) +
                ((peers[:, 1:] >= 0) & (peers[:, 1:] != peers[:, :-1])).sum(1))
        del own, other

        currency_count = int(currency.max()) + 1
        codes = accounts * currency_count + currency
        index = WindowIndex(codes, times, orders if currency_count == 1 else None)
        values = np.log1p(amounts[index.order, role])
        total = np.r_[0., np.cumsum(values)]
        squared = np.r_[0., np.cumsum(values * values)]
        del values
        for begin in range(0, len(times), BLOCK):
            s = slice(begin, begin + BLOCK)
            l, r = index.bounds(codes[s], times[s], long_window)
            n = r - l
            if currency_required:
                n = np.where(currency[s] != 0, n, 0)
            mean = np.where(n > 0, (total[r]-total[l])/np.maximum(n, 1), 0.)
            variance = (squared[r]-squared[l])/np.maximum(n, 1) - mean**2
            std = np.where(n > 1, np.sqrt(np.maximum(variance, 0.)), 0.)
            deviation = (np.log1p(amounts[s, role])-mean)/np.maximum(std, .25)
            out[s, offset+4:offset+8] = np.column_stack((mean, std,
                np.where(n > 1, np.clip(deviation, -8., 8.), 0.), np.log1p(n)))
        del codes, index, total, squared

    account_count = max(int(src.max()), int(dst.max())) + 1
    pair = src * account_count + dst
    index = WindowIndex(pair, times)
    for begin in range(0, len(times), BLOCK):
        s = slice(begin, begin + BLOCK)
        l, r = index.bounds(pair[s], times[s], long_window)
        rl, rr = index.bounds(dst[s] * account_count + src[s], times[s], long_window)
        out[s, 16:19] = np.column_stack((np.log1p(r-l), np.log1p(rr-rl),
                                       (r-l)/np.maximum(np.expm1(out[s, 0]), 1.)))


def data_identity(folder):
    return hashlib.sha256((Path(folder) / 'meta.json').read_bytes()).hexdigest()


def build_features(folder, output, long_window=None, short_window=None):
    folder, output = Path(folder), Path(output)
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
    long = meta['config']['flow_window'] if long_window is None else long_window
    short = min(long, 3600 if meta['time_unit'] == 'second' else max(2, long // 6)) if short_window is None else short_window
    if not 0 < short <= long:
        raise ValueError('Expected 0 < short_window <= long_window')
    keys = ('src', 'dst', 'timestamp', 'amount', 'currency_paid', 'currency_received', 'src_order', 'dst_order')
    arrays = [np.load(folder / f'{k}.npy', mmap_mode='r') for k in keys]
    split = np.load(folder / 'split.npy', mmap_mode='r')
    output.mkdir(parents=True, exist_ok=False)
    out = np.lib.format.open_memmap(output / 'features.npy', mode='w+', dtype=np.float32,
                                   shape=(len(split), len(FEATURE_NAMES)))
    compute_features(*arrays, out, long, short, meta['time_unit'] == 'second')
    total = np.zeros(len(FEATURE_NAMES)); square = total.copy(); count = 0
    stats = {}
    for s, name in enumerate(('train', 'val', 'test')):
        stats[name] = dict(rows=0, nonfinite=np.zeros(out.shape[1], np.int64),
                           zero=np.zeros(out.shape[1], np.int64),
                           unknown_history=np.zeros(2, np.int64), insufficient_amount_history=np.zeros(2, np.int64),
                           minimum=np.full(out.shape[1], np.inf), maximum=np.full(out.shape[1], -np.inf))
    for begin in range(0, len(out), BLOCK):
        values, labels = out[begin:begin+BLOCK], split[begin:begin+BLOCK]
        for code, entry in enumerate(stats.values()):
            block = values[labels == code].astype(np.float64)
            if not len(block):
                continue
            entry['rows'] += len(block)
            entry['nonfinite'] += (~np.isfinite(block)).sum(0)
            entry['zero'] += (block == 0).sum(0)
            entry['unknown_history'] += (block[:, [0, 8]] == 0).sum(0)
            entry['insufficient_amount_history'] += (block[:, [7, 15]] < np.float32(np.log1p(2))).sum(0)
            entry['minimum'] = np.minimum(entry['minimum'], block.min(0))
            entry['maximum'] = np.maximum(entry['maximum'], block.max(0))
            if code == 0:
                count += len(block); total += block.sum(0); square += (block * block).sum(0)
    if not count or any(entry['nonfinite'].any() for entry in stats.values()):
        raise ValueError('Empty training split or nonfinite features')
    mean = total/count
    std = np.sqrt(np.maximum(square/count - mean**2, 0.))
    std[std < 1e-6] = 1.
    outside = np.zeros((3, out.shape[1]), np.int64)
    for begin in range(0, len(out), BLOCK):
        hit = np.abs((out[begin:begin+BLOCK]-mean)/std) > 5
        for code in range(3):
            outside[code] += hit[split[begin:begin+BLOCK] == code].sum(0)
    out.flush()
    stats = {k: {name: v.tolist() if isinstance(v, np.ndarray) else v for name, v in entry.items()}
             for k, entry in stats.items()}
    for code, entry in enumerate(stats.values()):
        entry['outside_train_5std'] = outside[code].tolist()
    inventory = dict(dataset=meta['dataset'], data_identity=data_identity(folder), shape=list(out.shape),
                     names=list(FEATURE_NAMES), long_window=long, short_window=short, unit=meta['time_unit'],
                     fit_split='train', neighbor_cap=NEIGHBOR_CAP, mean=mean.tolist(), std=std.tolist(), stats=stats)
    (output / 'features.json').write_text(json.dumps(inventory, indent=2, allow_nan=False), encoding='utf-8')
    return inventory


class FeatureStore:
    def __init__(self, folder, feature_dir):
        directory = Path(feature_dir)
        self.metadata = json.loads((directory / 'features.json').read_text(encoding='utf-8'))
        self.raw = np.load(directory / 'features.npy', mmap_mode='r')
        if (self.metadata['data_identity'] != data_identity(folder)
                or self.metadata['names'] != list(FEATURE_NAMES)
                or list(self.raw.shape) != self.metadata['shape']):
            raise ValueError('Feature sidecar does not match this prepared dataset')
        self.mean = np.asarray(self.metadata['mean'], np.float32)
        self.std = np.asarray(self.metadata['std'], np.float32)

    def take(self, ids):
        return np.clip((self.raw[ids] - self.mean) / self.std, -8., 8.)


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
