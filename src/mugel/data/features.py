"""Windowed, label-free transaction covariates and a train-fitted sidecar."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROLE_COLUMNS = ('count', 'short_count', 'opposite_count', 'gap', 'amount_mean',
                'amount_std', 'amount_deviation', 'amount_support')
FEATURE_NAMES = tuple(f'{role}_{name}' for role in ('sender', 'receiver') for name in ROLE_COLUMNS) + (
    'pair_count', 'reverse_pair_count', 'pair_share', 'sender_recent_neighbors', 'receiver_recent_neighbors',
    'sender_transfer_count_24', 'receiver_transfer_count_24',
    'sender_cash_out_count_24', 'receiver_cash_out_count_24',
    'sender_amount_sum_short', 'sender_amount_sum_long',
    'receiver_amount_sum_short', 'receiver_amount_sum_long',
    'oldbalance_orig_log', 'oldbalance_dest_log',
    'amount_to_oldbalance_orig_log', 'amount_to_oldbalance_dest_log',
    'oldbalance_orig_zero', 'oldbalance_dest_zero')
FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}
BASE_FEATURE_COUNT = 2 * len(ROLE_COLUMNS) + 5
FEATURE_SCHEMA_VERSION = 2
NO_BALANCE_PROFILE = 'paysim_no_balance'
NO_BALANCE_SCHEMA_VERSION = 3
NO_BALANCE_NAMES = FEATURE_NAMES[:-6] + (
    'sender_count_72', 'sender_amount_sum_72', 'receiver_count_72', 'receiver_amount_sum_72',
    'type_amount_percentile', 'type_amount_iqr_deviation')
PAYSIM_TYPE_HISTORY_WINDOW = 24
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
        # Type-specific indexes may cover a shorter time span than the queries.
        left = np.searchsorted(self.keys, keys * self.width + np.clip(times - window - self.start, 0, self.width))
        right = np.searchsorted(self.keys, keys * self.width + np.clip(times - self.start, 0, self.width))
        return left, right


def compute_features(src, dst, times, amounts, paid, received, src_order, dst_order,
                     out, long_window, short_window, currency_required,
                     type_codes=None, transfer_code=None, cash_out_code=None,
                     oldbalance_orig=None, oldbalance_dest=None, no_balance=False):
    """Write chronological rows to a float32 array; no labels or split accepted."""
    n = len(times)
    if out.shape != (n, len(FEATURE_NAMES)):
        raise ValueError(f'Expected feature output shape {(n, len(FEATURE_NAMES))}')
    out[:, BASE_FEATURE_COUNT:] = 0.
    if ((type_codes is None and (transfer_code is not None or cash_out_code is not None))
            or (type_codes is not None and (transfer_code is None or cash_out_code is None))):
        raise ValueError('Provide type_codes with both PaySim type IDs')
    if type_codes is not None and np.asarray(type_codes).shape != (n,):
        raise ValueError('PaySim type codes must align with transactions')
    if (oldbalance_orig is None) != (oldbalance_dest is None):
        raise ValueError('Provide both pre-transaction balance arrays')
    if no_balance and (type_codes is None or oldbalance_orig is not None):
        raise ValueError('Formal PaySim features need transaction types and exclude balance inputs')
    if oldbalance_orig is not None:
        oldbalance_orig = np.asarray(oldbalance_orig, dtype=np.float64)
        oldbalance_dest = np.asarray(oldbalance_dest, dtype=np.float64)
        if oldbalance_orig.shape != (n,) or oldbalance_dest.shape != (n,):
            raise ValueError('Pre-transaction balance arrays must align with transactions')
        if (not np.isfinite(oldbalance_orig).all() or not np.isfinite(oldbalance_dest).all()
                or (oldbalance_orig < 0).any() or (oldbalance_dest < 0).any()):
            raise ValueError('Pre-transaction balances must be finite and nonnegative')

    for role, (accounts, opposite, orders, other_orders, currency) in enumerate(
            ((src, dst, src_order, dst_order, paid), (dst, src, dst_order, src_order, received))):
        own = WindowIndex(accounts, times, orders)
        other = WindowIndex(opposite, times, other_orders)
        if type_codes is not None:
            rolling_values = amounts[own.order, role].astype(np.float64, copy=False)
            rolling_total_amount = np.r_[0., np.cumsum(rolling_values, dtype=np.float64)]
        offset = role * len(ROLE_COLUMNS)
        for begin in range(0, len(times), BLOCK):
            s = slice(begin, begin + BLOCK)
            a, t = accounts[s], times[s]
            l, r = own.bounds(a, t, long_window)
            short, _ = own.bounds(a, t, short_window)
            ol, or_ = other.bounds(a, t, long_window)
            out[s, offset:offset+4] = np.column_stack((np.log1p(r-l), np.log1p(r-short),
                np.log1p(or_-ol), np.log1p(np.where(r>l, t-own.times[np.maximum(r-1, 0)], 0))))
            # Rolling transaction volume complements the per-transaction amount
            # deviation above; the right search bound excludes the current step.
            if type_codes is not None:
                out[s, FEATURE_INDEX[f'{("sender", "receiver")[role]}_amount_sum_short']] = np.log1p(
                    np.maximum(rolling_total_amount[r] - rolling_total_amount[short], 0.))
                out[s, FEATURE_INDEX[f'{("sender", "receiver")[role]}_amount_sum_long']] = np.log1p(
                    np.maximum(rolling_total_amount[r] - rolling_total_amount[l], 0.))
                if no_balance:
                    left, right = own.bounds(a, t, 72)
                    start = len(FEATURE_NAMES) - 6 + 2 * role
                    out[s, start] = np.log1p(right-left)
                    out[s, start+1] = np.log1p(np.maximum(rolling_total_amount[right]-rolling_total_amount[left], 0.))
            positions = r[:, None] - 1 - np.arange(NEIGHBOR_CAP)
            peers = opposite[own.order[np.maximum(positions, 0)]]
            peers[positions < l[:, None]] = -1
            peers.sort(axis=1)
            neighbor_name = f'{("sender", "receiver")[role]}_recent_neighbors'
            out[s, FEATURE_INDEX[neighbor_name]] = np.log1p((peers[:, 0] >= 0) +
                ((peers[:, 1:] >= 0) & (peers[:, 1:] != peers[:, :-1])).sum(1))
        del own, other
        if type_codes is not None:
            del rolling_values, rolling_total_amount

        if type_codes is not None:
            type_ids = np.asarray(type_codes)
            for type_code, type_name in ((transfer_code, 'transfer'), (cash_out_code, 'cash_out')):
                selected = type_ids == type_code
                if not selected.any():
                    continue
                typed = WindowIndex(accounts[selected], times[selected])
                for begin in range(0, n, BLOCK):
                    s = slice(begin, begin + BLOCK)
                    left, right = typed.bounds(accounts[s], times[s], PAYSIM_TYPE_HISTORY_WINDOW)
                    name = f'{("sender", "receiver")[role]}_{type_name}_count_24'
                    out[s, FEATURE_INDEX[name]] = np.log1p(right-left)
                del typed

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
            support = r - l
            if currency_required:
                support = np.where(currency[s] != 0, support, 0)
            mean = np.where(support > 0, (total[r]-total[l])/np.maximum(support, 1), 0.)
            variance = (squared[r]-squared[l])/np.maximum(support, 1) - mean**2
            std = np.where(support > 1, np.sqrt(np.maximum(variance, 0.)), 0.)
            deviation = (np.log1p(amounts[s, role])-mean)/np.maximum(std, .25)
            out[s, offset+4:offset+8] = np.column_stack((mean, std,
                np.where(support > 1, np.clip(deviation, -8., 8.), 0.), np.log1p(support)))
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

    if oldbalance_orig is not None:
        for begin in range(0, n, BLOCK):
            s = slice(begin, begin + BLOCK)
            amount = amounts[s, 0]
            orig, dest = oldbalance_orig[s], oldbalance_dest[s]
            out[s, FEATURE_INDEX['oldbalance_orig_log']] = np.log1p(orig)
            out[s, FEATURE_INDEX['oldbalance_dest_log']] = np.log1p(dest)
            out[s, FEATURE_INDEX['amount_to_oldbalance_orig_log']] = np.log1p(amount / np.maximum(orig, 1.))
            out[s, FEATURE_INDEX['amount_to_oldbalance_dest_log']] = np.log1p(amount / np.maximum(dest, 1.))
            out[s, FEATURE_INDEX['oldbalance_orig_zero']] = (orig == 0)
            out[s, FEATURE_INDEX['oldbalance_dest_zero']] = (dest == 0)


def data_identity(folder):
    return hashlib.sha256((Path(folder) / 'meta.json').read_bytes()).hexdigest()


def fit_type_amount(log_amount, type_codes):
    """Reference distribution from the supplied training rows only."""
    reference = {}
    for kind in np.unique(type_codes):
        values = np.sort(log_amount[type_codes == kind])
        q1, median, q3 = np.quantile(values, [.25, .5, .75])
        reference[int(kind)] = (values, float(median), max(float(q3-q1), .25))
    return reference


def type_amount_features(log_amount, type_codes, reference):
    out = np.zeros((len(log_amount), 2), dtype=np.float32)
    out[:, 0] = .5
    for kind in np.unique(type_codes):
        if kind not in reference:
            continue
        mask = type_codes == kind
        values, median, scale = reference[kind]
        amount = log_amount[mask]
        out[mask, 0] = np.searchsorted(values, amount, side='right') / len(values)
        out[mask, 1] = np.clip((amount-median)/scale, -8., 8.)
    return out


def build_features(folder, output, long_window=None, short_window=None):
    folder, output = Path(folder), Path(output)
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
    long = meta['config']['flow_window'] if long_window is None else long_window
    short = min(long, 3600 if meta['time_unit'] == 'second' else max(2, long // 6)) if short_window is None else short_window
    if not 0 < short <= long:
        raise ValueError('Expected 0 < short_window <= long_window')
    keys = ('src', 'dst', 'timestamp', 'amount', 'currency_paid', 'currency_received', 'src_order', 'dst_order')
    arrays = [np.load(folder / f'{k}.npy', mmap_mode='r') for k in keys]
    clean = meta.get('feature_profile') == NO_BALANCE_PROFILE
    names = NO_BALANCE_NAMES if clean else FEATURE_NAMES
    version = NO_BALANCE_SCHEMA_VERSION if clean else FEATURE_SCHEMA_VERSION
    extra = {}
    if meta['dataset'] == 'PaySim':
        required = ('transaction_type',) if clean else ('oldbalance_orig', 'oldbalance_dest', 'transaction_type')
        absent = [key for key in required if not (folder / f'{key}.npy').exists()]
        if absent:
            raise ValueError(f'PaySim prepared data lacks feature inputs: {absent}; re-run prepare')
        vocab = meta.get('transaction_types', [])
        extra = dict(
            type_codes=np.load(folder / 'transaction_type.npy', mmap_mode='r'),
            transfer_code=vocab.index('TRANSFER') if 'TRANSFER' in vocab else -1,
            cash_out_code=vocab.index('CASH_OUT') if 'CASH_OUT' in vocab else -1, no_balance=clean)
        if not clean:
            for name in ('oldbalance_orig', 'oldbalance_dest'):
                extra[name] = np.load(folder / f'{name}.npy', mmap_mode='r')
    split = np.load(folder / 'split.npy', mmap_mode='r')
    output.mkdir(parents=True, exist_ok=False)
    out = np.lib.format.open_memmap(output / 'features.npy', mode='w+', dtype=np.float32,
                                   shape=(len(split), len(names)))
    compute_features(*arrays, out, long, short, meta['time_unit'] == 'second', **extra)
    reference_summary = None
    if clean:
        types = extra['type_codes']
        train = split == 0
        reference = fit_type_amount(np.log1p(arrays[3][train, 0]), types[train])
        for begin in range(0, len(out), BLOCK):
            rows = slice(begin, begin+BLOCK)
            out[rows, -2:] = type_amount_features(np.log1p(arrays[3][rows, 0]), types[rows], reference)
        reference_summary = {str(kind): {'count': len(values), 'median': median, 'iqr_scale': scale}
                             for kind, (values, median, scale) in reference.items()}
    total = np.zeros(len(names)); square = total.copy(); count = 0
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
    inventory = dict(dataset=meta['dataset'], feature_schema_version=version,
                     data_identity=data_identity(folder), shape=list(out.shape),
                     names=list(names), long_window=long, short_window=short, unit=meta['time_unit'],
                     fit_split='train', neighbor_cap=NEIGHBOR_CAP, mean=mean.tolist(), std=std.tolist(), stats=stats)
    if clean:
        inventory.update(feature_profile=NO_BALANCE_PROFILE, type_amount_reference=reference_summary)
    (output / 'features.json').write_text(json.dumps(inventory, indent=2, allow_nan=False), encoding='utf-8')
    return inventory


class FeatureStore:
    def __init__(self, folder, feature_dir, required_profile=None):
        directory = Path(feature_dir)
        self.metadata = json.loads((directory / 'features.json').read_text(encoding='utf-8'))
        prepared = json.loads((Path(folder) / 'meta.json').read_text(encoding='utf-8'))
        profile = prepared.get('feature_profile')
        clean = profile == NO_BALANCE_PROFILE
        if required_profile is not None and profile != required_profile:
            raise ValueError(f'Training requires prepared feature profile {required_profile}')
        if clean and (prepared.get('pretransaction_balance_columns') or
                      any('balance' in p.stem.casefold() or p.stem.casefold() == 'isflaggedfraud'
                          for p in Path(folder).glob('*.npy'))):
            raise ValueError('Formal PaySim data contains a balance or fraud flag')
        self.names = NO_BALANCE_NAMES if clean else FEATURE_NAMES
        version = NO_BALANCE_SCHEMA_VERSION if clean else FEATURE_SCHEMA_VERSION
        self.raw = np.load(directory / 'features.npy', mmap_mode='r')
        if (self.metadata['data_identity'] != data_identity(folder)
                or self.metadata.get('feature_profile') != profile
                or self.metadata['dataset'] != prepared['dataset']
                or self.metadata.get('feature_schema_version') != version
                or self.metadata['names'] != list(self.names)
                or self.raw.ndim != 2 or self.raw.shape[1] != len(self.names)
                or list(self.raw.shape) != self.metadata['shape']):
            raise ValueError('Feature sidecar does not match this prepared dataset')
        self.mean = np.asarray(self.metadata['mean'], np.float32)
        self.std = np.asarray(self.metadata['std'], np.float32)
        if self.mean.shape != (len(self.names),) or self.std.shape != self.mean.shape or (
                not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or (self.std <= 0).any()):
            raise ValueError('Invalid feature normalization')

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
