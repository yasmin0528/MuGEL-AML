"""One command for standardization, temporal split, and history indexing."""
import argparse
import json
import tempfile
import shutil
from functools import wraps
from pathlib import Path
import numpy as np
import pandas as pd
from .labels import read_patterns, transaction_key

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = Path('data/processed')
DATASETS = ('amlsim_hi_small', 'amlsim_li_small', 'XploreML', 'PaySim', 'CryptopiaHacker')
PAYSIM_COLUMNS = ('step', 'type', 'amount', 'nameOrig', 'nameDest', 'isFraud')
PAYSIM_BALANCE_COLUMNS = ('oldbalanceOrg', 'oldbalanceDest')


def integer_column(values, name, minimum=None):
    """Reject fractional, overflowing and missing integers before narrowing casts."""
    text = values.astype('string').str.strip()
    if text.isna().any() or not text.str.fullmatch(r'[+-]?\d+').all():
        raise ValueError(f'{name}: expected nonmissing integer values')
    try:
        result = text.to_numpy(dtype=np.int64)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'{name}: outside int64 range') from exc
    if minimum is not None and (result < minimum).any():
        raise ValueError(f'{name}: values must be >= {minimum}')
    return result


def binary_column(values, name):
    text = values.astype('string').str.strip().str.lower()
    result = text.map({'0': 0, '1': 1, 'false': 0, 'true': 1})
    if result.isna().any():
        raise ValueError(f'{name}: expected binary label (0/1/false/true)')
    return result.to_numpy(dtype=np.int8)


def safe_output(function):
    @wraps(function)
    def run(dataset, data_root=ROOT / 'data', output_root=DEFAULT_OUTPUT, *args, **kwargs):
        if dataset == 'CryptopiaHacker':
            raise NotImplementedError('CryptopiaHacker: account mapping is unconfirmed')
        if dataset not in DATASETS:
            raise ValueError(dataset)
        root = Path(output_root)
        root.mkdir(parents=True, exist_ok=True)
        target = root / dataset
        if target.exists():
            raise FileExistsError(f'Preserving existing output: {target}; choose a new --output-root')
        # Same-volume staging: only publish a complete, validated dataset.
        with tempfile.TemporaryDirectory(prefix='.preprocess-', dir=root) as staging:
            maps = []
            readers = []
            try:
                result = function(dataset, data_root, Path(staging), *args,
                                  _maps=maps, _readers=readers, **kwargs)
            finally:
                for reader in readers:
                    reader.close()
                for array in maps:
                    array._mmap.close()
            result.rename(target)
        return target
    return run


def encode(series):
    # Fixed hash buckets: no future-fitted vocabulary, deterministic across runs.
    return (pd.util.hash_pandas_object(series.astype(str), index=False).to_numpy() % 1024).astype(np.int64)


@safe_output
def prepare(dataset, data_root=ROOT / 'data', output_root=DEFAULT_OUTPUT,
            ratios=(.7, .15, .15), flow_window=None, temporal_window=None,
            frequency_window=None, top_k=16, min_frequency=3,
            dfs_depth=3, max_candidates=6, dfs_neighbors=16, max_group_size=64,
            chunksize=200000, balance_features=None, _maps=None, _readers=None):
    if dataset == 'CryptopiaHacker':
        raise NotImplementedError('CryptopiaHacker: cube axis-to-address mapping is unconfirmed; no graph or labels fabricated.')
    if dataset not in DATASETS:
        raise ValueError(dataset)
    if len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError('Three positive split ratios must sum to one')
    root = Path(data_root)
    if not isinstance(chunksize, int) or chunksize < 1:
        raise ValueError('chunksize must be a positive integer')
    if balance_features is None:
        balance_features = False
    if not isinstance(balance_features, bool):
        raise ValueError('balance_features must be a boolean')
    if dataset != 'PaySim' and balance_features:
        raise ValueError('balance_features is only supported for PaySim')
    out = Path(output_root) / dataset
    out.mkdir(parents=True, exist_ok=True)
    aml = dataset.startswith('amlsim_')
    step = not aml
    unit = 1 if step else 3600
    cfg = dict(flow_window=flow_window if flow_window is not None else 24 * unit,
               temporal_window=temporal_window if temporal_window is not None else unit,
               frequency_window=frequency_window if frequency_window is not None else 24 * unit,
               top_k=top_k, min_frequency=min_frequency, dfs_depth=dfs_depth,
               max_candidates=max_candidates, dfs_neighbors=dfs_neighbors, max_group_size=max_group_size)
    if any(v <= 0 for v in cfg.values()) or max_group_size < 2:
        raise ValueError('Parameters must be positive; max_group_size >= 2')
    lookup, group_names = {}, []
    if aml:
        prefix = 'HI-Small' if dataset == 'amlsim_hi_small' else 'LI-Small'
        path = root / 'AMLSIM' / f'{prefix}_Trans.csv'
        lookup, group_names = read_patterns(root / 'AMLSIM' / f'{prefix}_Patterns.txt')
    else:
        path = root / ('XPloreML/AMLdataset.csv' if dataset == 'XploreML' else 'archive/PaySim.csv')
    accounts, alerts, hits, transaction_types = {}, {}, {}, {}
    currencies = {'unknown': 0}
    parts = []
    scratch = out / '_chunks'
    scratch.mkdir()
    memberships = []
    offset = 0

    def pair_ids(left, right, mapping, dtype):
        # Row-interleaved discovery keeps old IDs stable when future rows append.
        for value in pd.unique(np.column_stack([left, right]).ravel()):
            mapping.setdefault(value, len(mapping))
        return left.map(mapping).to_numpy(dtype=dtype), right.map(mapping).to_numpy(dtype=dtype)

    required = (['Timestamp', 'From Bank', 'Account', 'To Bank', 'Account.1',
                 'Amount Received', 'Receiving Currency', 'Amount Paid',
                 'Payment Currency', 'Payment Format', 'Is Laundering'] if aml else
                ['TX_ID', 'SENDER_ACCOUNT_ID', 'RECEIVER_ACCOUNT_ID', 'TX_TYPE',
                 'TX_AMOUNT', 'TIMESTAMP', 'ALERT_ID', 'IS_FRAUD'] if dataset == 'XploreML' else
                list(PAYSIM_COLUMNS) + (list(PAYSIM_BALANCE_COLUMNS) if balance_features else []))
    source_stat = path.stat()
    usecols = (lambda name: name in required) if dataset == 'PaySim' else None
    reader = pd.read_csv(path, dtype=str, chunksize=chunksize, encoding='utf-8-sig', usecols=usecols)
    _readers.append(reader)
    for raw in reader:
        missing = set(required) - set(raw.columns)
        if missing:
            raise ValueError(f'{dataset}: missing required columns {sorted(missing)}')
        if aml and list(raw.columns) != required:
            raise ValueError('AML column order differs from expected schema')
        for column in required:
            raw[column] = raw[column].str.strip()
            if raw[column].isna().any() or raw[column].eq('').any():
                raise ValueError(f'{dataset}: missing {column} near row {offset}')
        n = len(raw)
        if not n:
            continue
        row_ids = np.arange(offset, offset + n, dtype=np.int64)
        if aml:
            if len(raw.columns) != 11:
                raise ValueError('Expected 11 AML columns')
            if raw.isna().any().any():
                raise ValueError('Missing AML field')
            if any(raw.iloc[:, i].str.contains(':', regex=False).any() for i in (1, 2, 3, 4)):
                raise ValueError('Colon in bank/account would make combined account IDs ambiguous')
            src = raw.iloc[:, 1] + ':' + raw.iloc[:, 2]
            dst = raw.iloc[:, 3] + ':' + raw.iloc[:, 4]
            ts = pd.to_datetime(raw.iloc[:, 0], format='%Y/%m/%d %H:%M', errors='raise').to_numpy(dtype='datetime64[s]').astype(np.int64)
            paid, received = raw.iloc[:, 7], raw.iloc[:, 5]
            pc, rc, kind = raw.iloc[:, 8], raw.iloc[:, 6], raw.iloc[:, 9]
            y = binary_column(raw.iloc[:, 10], 'Is Laundering')
            # Label-independent match, including both amounts and currencies.
            for j, row in enumerate(raw.itertuples(index=False, name=None)):
                key = transaction_key(row)
                if key in lookup:
                    hits[key] = hits.get(key, 0) + 1
                    if y[j] != 1:
                        raise ValueError('Pattern matched a non-positive transaction')
                    memberships.extend((offset + j, g) for g in lookup[key])
            txid = row_ids
        elif dataset == 'XploreML':
            src, dst = raw.SENDER_ACCOUNT_ID, raw.RECEIVER_ACCOUNT_ID
            ts = integer_column(raw.TIMESTAMP, 'TIMESTAMP', 0)
            paid = received = raw.TX_AMOUNT
            pc = rc = pd.Series('unknown', index=raw.index)
            kind = raw.TX_TYPE
            y = binary_column(raw.IS_FRAUD, 'IS_FRAUD')
            txid = integer_column(raw.TX_ID, 'TX_ID', 0)
            for j, a in enumerate(integer_column(raw.ALERT_ID, 'ALERT_ID', -1)):
                if a >= 0:
                    if y[j] != 1:
                        raise ValueError('ALERT_ID on non-positive transaction; reference semantics need review')
                    g = alerts.setdefault(int(a), len(alerts))
                    memberships.append((offset + j, g))
        else:
            src, dst = raw.nameOrig, raw.nameDest
            ts = integer_column(raw.step, 'step', 0)
            paid = received = raw.amount
            pc = rc = pd.Series('unknown', index=raw.index)
            kind = raw.type
            y = binary_column(raw.isFraud, 'isFraud')
            txid = row_ids
            if balance_features:
                balance = np.column_stack([
                    pd.to_numeric(raw.oldbalanceOrg, errors='raise'),
                    pd.to_numeric(raw.oldbalanceDest, errors='raise'),
                ]).astype(np.float64)
                if not np.isfinite(balance).all() or (balance < 0).any():
                    raise ValueError('PaySim pre-transaction balances must be finite and nonnegative')
                oldbalance_orig, oldbalance_dest = balance.T
            for value in pd.unique(kind):
                transaction_types.setdefault(value, len(transaction_types))
            transaction_type = kind.map(transaction_types).to_numpy(dtype=np.int32)
        if src.isna().any() or dst.isna().any() or kind.isna().any() or not np.isin(y, [0, 1]).all():
            raise ValueError('Invalid account, type, or label')
        amount = np.column_stack([pd.to_numeric(paid, errors='raise'), pd.to_numeric(received, errors='raise')]).astype(np.float64)
        if not np.isfinite(amount).all() or (amount < 0).any():
            raise ValueError('Nonfinite or negative amount')
        s, d = pair_ids(src, dst, accounts, np.int64)
        cats = np.column_stack([encode(kind), encode(pc), encode(rc)])
        pc_ids, rc_ids = pair_ids(pc, rc, currencies, np.int16)
        # Hash codes are categorical tensors, NOT continuous x features.
        x = np.column_stack([np.log1p(amount), s == d, pc.to_numpy() == rc.to_numpy()]).astype(np.float32)
        chunk = dict(src=s, dst=d, timestamp=ts, transaction_id=txid,
                          amount=amount, x=x, categories=cats, y=y,
                          currency_paid=pc_ids, currency_received=rc_ids)
        if dataset == 'PaySim':
            chunk['transaction_type'] = transaction_type
        if balance_features:
            chunk.update(oldbalance_orig=oldbalance_orig, oldbalance_dest=oldbalance_dest)
        folder = scratch / str(len(parts))
        folder.mkdir()
        for key, values in chunk.items():
            np.save(folder / f'{key}.npy', values)
        parts.append((folder, n))
        offset += n
        print(f'{dataset}: read {offset:,}', flush=True)
    if lookup and (set(hits) != set(lookup) or any(v != 1 for v in hits.values())):
        raise ValueError('Unmatched or ambiguous pattern transactions')
    if not offset:
        raise ValueError(f'{dataset}: empty dataset')
    if path.stat().st_size != source_stat.st_size or path.stat().st_mtime_ns != source_stat.st_mtime_ns:
        raise ValueError('Source changed during preprocessing')
    data = {}
    for key, values in chunk.items():
        merged = np.lib.format.open_memmap(scratch / f'{key}.npy', mode='w+',
                                          dtype=values.dtype, shape=(offset, *values.shape[1:]))
        _maps.append(merged)
        cursor = 0
        for folder, count in parts:
            merged[cursor:cursor + count] = np.load(folder / f'{key}.npy')
            cursor += count
        merged.flush()
        data[key] = merged
    del merged, chunk
    if len(np.unique(data['transaction_id'])) != offset:
        raise ValueError('Duplicate native transaction IDs')
    order = np.lexsort((data['transaction_id'], data['timestamp']))
    inverse = np.empty(offset, np.int64)
    inverse[order] = np.arange(offset)
    for k in data:
        original = data[k]
        sorted_array = np.lib.format.open_memmap(out / f'{k}.npy', mode='w+',
                                                dtype=original.dtype, shape=original.shape)
        _maps.append(sorted_array)
        for start in range(0, offset, chunksize):
            sorted_array[start:start + chunksize] = original[order[start:start + chunksize]]
        sorted_array.flush()
        data[k] = sorted_array
        original._mmap.close()
    del original, sorted_array
    if scratch.resolve().parent != out.resolve() or scratch.name != '_chunks':
        raise ValueError('Unsafe temporary chunk cleanup path')
    shutil.rmtree(scratch)
    times = data['timestamp']
    cuts = [int(np.searchsorted(times, times[min(int(offset * r), offset - 1)], side='left'))
            for r in (ratios[0], ratios[0] + ratios[1])]
    if not 0 < cuts[0] < cuts[1] < offset:
        raise ValueError('Insufficient distinct timestamps for temporal splits')
    split = np.zeros(offset, np.int8)
    split[cuts[0]:cuts[1]], split[cuts[1]:] = 1, 2
    data['split'] = split
    membership = np.asarray(memberships, np.int64).T.reshape(2, -1)
    if membership.size:
        membership[0] = inverse[membership[0]]
        membership = membership[:, np.lexsort((membership[1], membership[0]))]
    np.save(out / 'reference_membership.npy', membership)
    np.save(out / 'split.npy', split)
    with open(out / 'accounts.json', 'w', encoding='utf-8') as f:
        json.dump(list(accounts), f, ensure_ascii=False)
    if alerts:
        group_names = list(alerts)
    clean_paysim = dataset == 'PaySim' and not balance_features
    meta = dict(dataset=dataset, time_unit='step' if step else 'second', config=cfg,
                preprocessing_version=4 if clean_paysim else 3,
                feature_schema_version=3 if clean_paysim else 2,
                source=dict(path=str(path.resolve()), size_bytes=source_stat.st_size,
                            mtime_ns=source_stat.st_mtime_ns),
                feature_columns=['log1p_amount_paid', 'log1p_amount_received',
                                 'self_transfer', 'currency_equal_including_unknown'],
                pretransaction_balance_columns=list(PAYSIM_BALANCE_COLUMNS) if balance_features else [],
                transaction_types=list(transaction_types),
                normalization='none; training loader fits training-only statistics',
                excluded_features=['IS_FRAUD', 'ALERT_ID', 'isFraud', 'isFlaggedFraud',
                                   'Is Laundering', 'newbalanceOrig', 'newbalanceDest'] +
                                  (list(PAYSIM_BALANCE_COLUMNS) if clean_paysim else []),
                num_transactions=offset, num_accounts=len(accounts),
                positives=int((data['y'] == 1).sum()), num_reference_groups=len(group_names),
                reference_transactions=int(len(np.unique(membership[0]))),
                reference_supported=aml or dataset == 'XploreML', group_names=group_names,
                currencies=list(currencies), categorical_buckets=1024,
                splits={name: {'count': int((split == i).sum()),
                              'positive': int(((split == i) & (data['y'] == 1)).sum()),
                              'timestamp_min': int(times[split == i].min()),
                              'timestamp_max': int(times[split == i].max()),
                              'positive_ratio': float(data['y'][split == i].mean())}
                        for i, name in enumerate(['train', 'val', 'test'])})
    if clean_paysim:
        meta['feature_profile'] = 'paysim_no_balance'
    from .index import build_history, STRUCTURAL
    meta.update(build_history({k: data[k] for k in STRUCTURAL}, out, cfg))
    with open(out / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta.items() if k not in ('group_names', 'currencies')}, ensure_ascii=False, indent=2), flush=True)
    # Release Windows memory maps before the staging directory is renamed.
    for values in data.values():
        if isinstance(values, np.memmap):
            values._mmap.close()
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--ratios', type=float, nargs=3, default=(.7, .15, .15))
    parser.add_argument('--chunksize', type=int, default=200000)
    for name in ('flow-window', 'temporal-window', 'frequency-window'):
        parser.add_argument('--' + name, type=int)
    for name, default in [('top-k', 16), ('min-frequency', 3), ('dfs-depth', 3),
                          ('max-candidates', 6), ('dfs-neighbors', 16), ('max-group-size', 64)]:
        parser.add_argument('--' + name, type=int, default=default)
    prepare(**vars(parser.parse_args()))
