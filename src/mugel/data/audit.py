"""Streaming raw-to-prepared audit. Does not rewrite data or train a model."""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import read_patterns, transaction_key
from .preprocess import PAYSIM_COLUMNS, PAYSIM_BALANCE_COLUMNS, binary_column, integer_column, encode
from .features import fit_train_normalization


SOURCES = {'amlsim_hi_small': 'AMLSIM/HI-Small_Trans.csv',
           'amlsim_li_small': 'AMLSIM/LI-Small_Trans.csv',
           'XploreML': 'XPloreML/AMLdataset.csv', 'PaySim': 'archive/PaySim.csv'}


def audit_dataset(dataset, raw_root, folder, output, chunksize=100000):
    start = time.perf_counter()
    folder, output = Path(folder), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
    arrays = {p.stem: np.load(p, mmap_mode='r') for p in folder.glob('*.npy')}
    try:
        return _audit(dataset, Path(raw_root), folder, output, chunksize, meta, arrays, start)
    finally:
        for value in arrays.values():
            value._mmap.close()


def _audit(dataset, raw_root, folder, output, chunksize, meta, a, started):
    path = raw_root / SOURCES[dataset]
    clean = meta.get('feature_profile') == 'paysim_no_balance'
    uses_balance = dataset == 'PaySim' and bool(meta.get('pretransaction_balance_columns'))
    allowed = set(PAYSIM_COLUMNS) if clean else None
    if clean and (uses_balance or any('balance' in k.casefold() or k.casefold() == 'isflaggedfraud' for k in a)):
        raise ValueError('Unexpected balance or fraud flag in formal PaySim artifacts')
    read_options = dict(dtype=str, chunksize=chunksize, encoding='utf-8-sig', usecols=allowed)
    n = len(a['y'])
    account_names = np.array(json.loads((folder / 'accounts.json').read_text(encoding='utf-8')), dtype=object)
    order = np.argsort(a['transaction_id'], kind='stable')
    sorted_ids = a['transaction_id'][order]
    duplicate_ids = int(np.count_nonzero(sorted_ids[1:] == sorted_ids[:-1]))
    if duplicate_ids:
        raise ValueError(f'Duplicate prepared IDs: {duplicate_ids}')
    mismatches = Counter()
    missing = Counter()
    categories = [set(), set(), set()]
    seen_accounts = np.zeros(len(account_names), bool)
    next_account = 0
    seen_rows = np.zeros(n, bool)
    hashes = np.empty(n, np.uint64)
    group_expected = []
    lookup, names, hits = {}, [], Counter()
    aml = dataset.startswith('amlsim_')
    if aml:
        lookup, names = read_patterns(path.with_name(path.name.replace('_Trans.csv', '_Patterns.txt')))
        pattern_times, pattern_sources = {k[0] for k in lookup}, {k[2] for k in lookup}
    alert_mapping = {int(v): i for i, v in enumerate(meta['group_names'])} if dataset == 'XploreML' else {}
    offset, amount_min, amount_max, alert_negative = 0, float('inf'), 0., 0
    balance_columns = []
    with pd.read_csv(path, **read_options) as reader:
        for raw in reader:
            size = len(raw)
            for key in raw.columns:
                missing[key] += int((raw[key].isna() | raw[key].str.strip().eq('')).sum())
            hash_columns = [k for k in raw if not k.startswith('Unnamed:') and k != 'TX_ID']
            if offset+size > n:
                raise ValueError('Raw file has more rows than processed data')
            hashes[offset:offset+size] = pd.util.hash_pandas_object(raw[hash_columns], index=False).to_numpy()
            if aml:
                src, dst = raw.iloc[:, 1] + ':' + raw.iloc[:, 2], raw.iloc[:, 3] + ':' + raw.iloc[:, 4]
                timestamp = pd.to_datetime(raw.iloc[:, 0], format='%Y/%m/%d %H:%M').to_numpy(dtype='datetime64[s]').astype(np.int64)
                amount = raw.iloc[:, [7, 5]].to_numpy(dtype=np.float64)
                cat = [raw.iloc[:, 9], raw.iloc[:, 8], raw.iloc[:, 6]]
                label = binary_column(raw.iloc[:, 10], 'Is Laundering')
                native = np.arange(offset, offset+size)
            elif dataset == 'XploreML':
                src, dst = raw.SENDER_ACCOUNT_ID, raw.RECEIVER_ACCOUNT_ID
                timestamp = integer_column(raw.TIMESTAMP, 'TIMESTAMP', 0)
                amount = np.repeat(raw.TX_AMOUNT.to_numpy(dtype=np.float64)[:, None], 2, axis=1)
                cat = [raw.TX_TYPE, pd.Series('unknown', index=raw.index), pd.Series('unknown', index=raw.index)]
                label = binary_column(raw.IS_FRAUD, 'IS_FRAUD')
                native = integer_column(raw.TX_ID, 'TX_ID', 0)
            else:
                required = set(PAYSIM_COLUMNS) | (set(PAYSIM_BALANCE_COLUMNS) if uses_balance else set())
                if missing_columns := required - set(raw):
                    raise ValueError(f'PaySim raw input lacks columns: {sorted(missing_columns)}')
                for column in required:
                    raw[column] = raw[column].str.strip()
                src, dst = raw.nameOrig, raw.nameDest
                timestamp = integer_column(raw.step, 'step', 0)
                amount = np.repeat(raw.amount.to_numpy(dtype=np.float64)[:, None], 2, axis=1)
                cat = [raw.type, pd.Series('unknown', index=raw.index), pd.Series('unknown', index=raw.index)]
                label = binary_column(raw.isFraud, 'isFraud')
                native = np.arange(offset, offset+size)
                balance_columns = [k for k in raw if 'balance' in k]
                if uses_balance:
                    balances = np.column_stack([pd.to_numeric(raw[k], errors='raise')
                                                for k in PAYSIM_BALANCE_COLUMNS]).astype(np.float64)
                    if not np.isfinite(balances).all() or (balances < 0).any():
                        raise ValueError('PaySim pre-transaction balances must be finite and nonnegative')
            pos = np.searchsorted(sorted_ids, native)
            if np.any(pos >= n) or not np.array_equal(sorted_ids[pos], native):
                raise ValueError('Raw transaction IDs missing from processed data')
            rows = order[pos]
            mismatches['duplicate_raw_ids'] += size - len(np.unique(rows)) + int(seen_rows[rows].sum())
            seen_rows[rows] = True
            for key, expected in [('timestamp', timestamp), ('amount', amount), ('y', label)]:
                mismatches[key] += int(np.count_nonzero(a[key][rows] != expected))
            mismatches['source_account'] += int(np.count_nonzero(account_names[a['src'][rows]] != src.to_numpy()))
            mismatches['destination_account'] += int(np.count_nonzero(account_names[a['dst'][rows]] != dst.to_numpy()))
            discovery = pd.unique(np.column_stack([a['src'][rows], a['dst'][rows]]).ravel())
            new = discovery[~seen_accounts[discovery]]
            mismatches['account_discovery_order'] += int(np.count_nonzero(new != np.arange(next_account, next_account+len(new))))
            seen_accounts[new] = True
            next_account += len(new)
            expected_x = np.column_stack([np.log1p(amount), src.to_numpy() == dst.to_numpy(), cat[1].to_numpy() == cat[2].to_numpy()]).astype(np.float32)
            mismatches['core_features'] += int(np.count_nonzero(~np.isclose(a['x'][rows], expected_x, rtol=1e-6, atol=1e-7)))
            mismatches['categorical_features'] += int(np.count_nonzero(a['categories'][rows] != np.column_stack([encode(c) for c in cat])))
            if uses_balance:
                mismatches['oldbalance_orig'] += int(np.count_nonzero(a['oldbalance_orig'][rows] != balances[:, 0]))
                mismatches['oldbalance_dest'] += int(np.count_nonzero(a['oldbalance_dest'][rows] != balances[:, 1]))
            if clean or (dataset == 'PaySim' and 'transaction_type' in a):
                type_map = {name: code for code, name in enumerate(meta.get('transaction_types', []))}
                expected_types = raw.type.map(type_map)
                if expected_types.isna().any():
                    raise ValueError('PaySim raw type is absent from prepared type vocabulary')
                mismatches['transaction_type'] += int(np.count_nonzero(
                    a['transaction_type'][rows] != expected_types.to_numpy(dtype=np.int32)))
            for j, values in enumerate(cat):
                categories[j].update(values.dropna().unique().tolist())
            for j, key in enumerate(('currency_paid', 'currency_received')):
                vocab = np.asarray(meta['currencies'], dtype=object)
                mismatches[key] += int(np.count_nonzero(vocab[a[key][rows]] != cat[j+1].to_numpy()))
            mismatches['invalid_amount'] += int(np.count_nonzero(~np.isfinite(amount) | (amount < 0)))
            amount_min, amount_max = min(amount_min, float(np.nanmin(amount))), max(amount_max, float(np.nanmax(amount)))
            if aml:
                candidate = raw.iloc[:, 0].isin(pattern_times) & raw.iloc[:, 2].isin(pattern_sources)
                positions = np.flatnonzero(candidate)
                for j, record in zip(positions, raw.loc[candidate].itertuples(index=False, name=None)):
                    key = transaction_key(record)
                    if key in lookup:
                        hits[key] += 1
                        mismatches['pattern_on_negative'] += int(label[j] != 1)
                        group_expected.extend((int(rows[j]), g) for g in lookup[key])
            elif dataset == 'XploreML':
                alerts = integer_column(raw.ALERT_ID, 'ALERT_ID', -1)
                alert_negative += int(np.count_nonzero((alerts >= 0) & (label == 0)))
                for j in np.flatnonzero(alerts >= 0):
                    if int(alerts[j]) not in alert_mapping:
                        raise ValueError('Raw ALERT_ID missing from group mapping')
                    group_expected.append((int(rows[j]), alert_mapping[int(alerts[j])]))
            offset += size
            if offset % 1000000 == 0:
                print(f'{dataset}: audited {offset:,} raw rows', flush=True)
    mismatches['unseen_processed_rows'] = int((~seen_rows).sum())
    mapping_order_differences = mismatches.pop('account_discovery_order', 0)
    mismatches['duplicate_account_names'] = len(account_names)-len(set(account_names))
    mismatches['unused_account_ids'] = int((~seen_accounts).sum())
    if meta.get('preprocessing_version', 0) >= 2:
        mismatches['v2_account_discovery_order'] = mapping_order_differences
    mismatches['raw_count_difference'] = abs(offset-n)
    expected = sorted(group_expected)
    actual = sorted(map(tuple, a['reference_membership'].T.tolist()))
    mismatches['membership_pairs'] = len(set(expected) ^ set(actual)) + len(actual)-len(set(actual))
    if aml:
        mismatches['unmatched_pattern_records'] = len(set(lookup)-set(hits))
        mismatches['ambiguous_pattern_records'] = sum(v != 1 for v in hits.values())
    # Candidate hashes are only a screen; exact row comparisons verify duplicates.
    unique_hashes, counts = np.unique(hashes[:offset], return_counts=True)
    repeated = unique_hashes[counts > 1]
    exact_duplicates = 0
    if len(repeated):
        candidates = []
        with pd.read_csv(path, **read_options) as reader:
            for raw in reader:
                columns = [k for k in raw if not k.startswith('Unnamed:') and k != 'TX_ID']
                h = pd.util.hash_pandas_object(raw[columns], index=False).to_numpy()
                mask = np.isin(h, repeated)
                if mask.any():
                    candidates.append(raw.loc[mask, columns])
        if candidates:
            exact_duplicates = int(pd.concat(candidates).duplicated().sum())
    collisions = {}
    for name, values in zip(('type', 'paid_currency', 'received_currency'), categories):
        buckets = {}
        values = sorted(values)
        for value, bucket in zip(values, encode(pd.Series(values))):
            buckets.setdefault(int(bucket), []).append(value)
        collisions[name] = dict(unique_values=len(values), occupied_buckets=len(buckets),
                                collisions={str(k): v for k, v in buckets.items() if len(v) > 1})
    times, splits = a['timestamp'], a['split']
    split_report = {}
    monotonic = bool(np.all(times[1:] >= times[:-1]))
    tied_cross = int(np.count_nonzero((times[1:] == times[:-1]) & (splits[1:] != splits[:-1])))
    for i, name in enumerate(('train', 'val', 'test')):
        rows = np.flatnonzero(splits == i)
        split_report[name] = dict(count=len(rows), positive=int(a['y'][rows].sum()),
                                  positive_ratio=float(a['y'][rows].mean()),
                                  timestamp_min=int(times[rows].min()), timestamp_max=int(times[rows].max()))
    chronological_split = all(split_report[x]['timestamp_max'] < split_report[y]['timestamp_min']
                              for x, y in [('train', 'val'), ('val', 'test')])
    membership = a['reference_membership']
    group_rows = []
    for group in np.unique(membership[1]):
        rows = np.unique(membership[0, membership[1] == group])
        group_rows.append(dict(group_id=int(group), source_id=meta['group_names'][int(group)],
                               transactions=len(rows), accounts=len(np.unique(np.r_[a['src'][rows], a['dst'][rows]]))))
    (output / f'{dataset}_groups.json').write_text(json.dumps(group_rows, ensure_ascii=False, indent=2), encoding='utf-8')
    tx, multiplicity = np.unique(membership[0], return_counts=True)
    positive = int((a['y'] == 1).sum())
    group_report = dict(kind='pattern' if aml else 'alert_set' if dataset == 'XploreML' else 'unavailable',
                        groups=len(group_rows), matched_transactions=len(tx),
                        member_accounts=len(np.unique(np.r_[a['src'][tx], a['dst'][tx]])),
                        transactions_in_multiple_groups=int((multiplicity > 1).sum()),
                        unmatched_positive_unknown=positive-int((a['y'][tx] == 1).sum()),
                        trusted_negative_transactions=int((a['y'] == 0).sum()) if aml else 0,
                        group_state_unknown_transactions=positive-len(tx) if aml else n,
                        alert_on_negative=alert_negative,
                        real_group_auxiliary_eligible=aml)
    # Validate each reusable index is a complete permutation, account/time ordered.
    index_checks = {}
    for role in ('src', 'dst'):
        index = a[f'{role}_order']
        complete = len(index) == n and np.array_equal(np.sort(index), np.arange(n))
        ordered = True
        for begin in range(1, n, chunksize):
            ids = index[begin-1:min(begin+chunksize, n)]
            accounts, t = a[role][ids], times[ids]
            ordered &= bool(np.all((accounts[1:] > accounts[:-1]) | ((accounts[1:] == accounts[:-1]) & (t[1:] >= t[:-1]))))
        index_checks[role] = dict(complete_permutation=complete, account_time_sorted=ordered)
    invalid_labels = int(np.count_nonzero(~np.isin(a['y'], [0, 1])))
    invalid_balances = 0
    if uses_balance:
        invalid_balances = int(np.count_nonzero(~np.isfinite(a['oldbalance_orig'])
                                                 | ~np.isfinite(a['oldbalance_dest'])
                                                 | (a['oldbalance_orig'] < 0) | (a['oldbalance_dest'] < 0)))
    passed = (not any(mismatches.values()) and not any(missing.values()) and not invalid_balances
              and monotonic and not tied_cross
              and chronological_split and not invalid_labels and not alert_negative
              and all(all(v.values()) for v in index_checks.values()))
    result = dict(dataset=dataset, status='passed' if passed else 'failed', source=str(path),
                  prepared=str(folder), preprocessing_version=meta.get('preprocessing_version', 'legacy/unversioned'),
                  rows=n, accounts=len(account_names), positives=positive, duplicate_native_ids=duplicate_ids,
                  exact_duplicate_records_excluding_native_id=exact_duplicates,
                  duplicate_policy='retained; repeated transactions cannot be deleted without business identifiers',
                  account_mapping=dict(raw_to_prepared_consistent=not(mismatches['source_account'] or mismatches['destination_account']),
                                       differs_from_v2_discovery_order=mapping_order_differences,
                                       policy='frozen persisted vocabulary; v2 uses row-interleaved discovery; legacy may differ',
                                       stable_under='same source order/chunks for legacy; appended rows for v2; reuse frozen vocabulary across perturbations'),
                  mismatches=dict(mismatches), missing=dict(missing), amount_min=amount_min, amount_max=amount_max,
                  categories=collisions, invalid_labels=invalid_labels, splits=split_report,
                  monotonic_time=monotonic, same_timestamp_cross_split=tied_cross,
                  chronological_split=chronological_split, groups=group_report, history_indexes=index_checks,
                  normalization=fit_train_normalization(folder), balance_columns_available=balance_columns,
                  balance_columns_used=uses_balance, invalid_pretransaction_balances=invalid_balances,
                  feature_profile=meta.get('feature_profile'),
                  processed_bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
                  elapsed_seconds=time.perf_counter()-started)
    (output / f'{dataset}_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result
