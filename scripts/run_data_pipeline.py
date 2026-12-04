"""Build and validate causal feature and training-sampling artifacts."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mugel.data.audit import SOURCES, audit_dataset
from legacy.transaction_graph.dataset import TransactionDataset
from mugel.data.features import build_features
from mugel.data.sampling import SamplingConfig, TargetSampler
from mugel.data.dataset import Dataset
from scripts.run_phase1 import peak_memory


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def histogram(values):
    keys, counts = np.unique(values, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(keys, counts)}


def full_flow(ds):
    h = ds.history
    src, dst, ts = (h.data[k] for k in ('src', 'dst', 'timestamp'))
    n = len(ts)
    a, b = h.flow_src, h.flow_dst
    for start in range(0, len(a), 200_000):
        u, v = a[start:start+200_000], b[start:start+200_000]
        assert np.all((u >= 0) & (u < n) & (v >= 0) & (v < n))
        assert np.all((ts[v] > ts[u]) & (ts[v]-ts[u] <= h.config['flow_window']) & (dst[u] == src[v]))
    assert np.all(b[1:] >= b[:-1])
    out_degree = np.bincount(a, minlength=n)
    assert out_degree.max(initial=0) <= h.config['top_k']
    return dict(nodes=n, edges=len(a), in_degree=histogram(np.bincount(b, minlength=n)),
                out_degree=histogram(out_degree), time_and_account_checks='passed')


def record_graphs(tx, accounts, ids):
    distribution = {name: Counter() for name in ('tx_nodes', 'tx_edges', 'tx_temporal', 'tx_frequency',
        'tx_candidates', 'tx_temporal_size', 'tx_frequency_size', 'tx_candidate_size', 'candidate_risk',
        'candidate_member_label', 'account_nodes', 'account_edges', 'account_temporal', 'account_frequency',
        'account_candidates', 'account_temporal_size', 'account_frequency_size', 'account_candidate_transactions',
        'account_candidate_kind', 'account_aux_label', 'account_unique_out_neighbors')}
    densities = []
    for i in ids:
        s = tx.get_target_sample(int(i))  # Validates causal node times and every local index.
        a = accounts.sample(int(i))
        t = a['timestamp']; times = accounts.history.data['timestamp']
        assert np.all(times[a['evidence_ids']] < t)
        assert a['edge_index'].shape[1] == len(a['evidence_ids'])
        assert a['engineered_x'].numel() == s.engineered_x.shape[1]
        assert torch.equal(a['engineered_x'], s.engineered_x[s.target_mask][0])
        edges = a['edge_index'].numpy()
        n = len(a['x'])
        assert not edges.size or (edges.min() >= 0 and edges.max() < n)
        all_pairs = np.unique(edges.T[edges[0] != edges[1]], axis=0)
        densities.append(len(all_pairs)/max(1,n*(n-1)))
        distribution['account_unique_out_neighbors'].update(np.bincount(all_pairs[:, 0], minlength=n).tolist())
        for name, index in [('temporal', a['temporal']), ('frequency', a['frequency'])]:
            if index.numel():
                assert index.min() >= 0 and index[0].max() < n
            sizes = torch.bincount(index[1]).tolist()
            assert all(2 <= size <= accounts.max_accounts for size in sizes)
            assert len(a[name+'_records']) == len(sizes)
            assert all(np.all(times[r] < t) for r in a[name+'_records'])
            distribution['account_'+name][len(sizes)] += 1
            distribution['account_'+name+'_size'].update(sizes)
        for group, local in zip(a['group_ids'], a['groups']):
            assert np.all(times[group] < t) and np.array_equal(a['evidence_ids'][local], group)
        for name, value in [('tx_nodes', s.num_nodes), ('tx_edges', s.flow_edge_index.shape[1]),
                            ('tx_temporal', s.num_temporal), ('tx_frequency', s.num_frequency),
                            ('tx_candidates', s.num_candidates), ('account_nodes', n),
                            ('account_edges', edges.shape[1]), ('account_candidates', len(a['groups']))]:
            distribution[name][int(value)] += 1
        for name, index in [('tx_temporal_size', s.temporal_hyperedge_index),
                            ('tx_frequency_size', s.frequency_hyperedge_index),
                            ('tx_candidate_size', s.candidate_membership_index)]:
            distribution[name].update(torch.bincount(index[1]).tolist())
        distribution['candidate_risk'].update(s.candidate_risk_y.tolist())
        distribution['candidate_member_label'].update(torch.where(s.member_mask, s.member_y, -1).tolist())
        distribution['account_candidate_kind'].update(a['group_kinds'])
        distribution['account_candidate_transactions'].update(map(len, a['groups']))
        distribution['account_aux_label'].update(map(int, accounts.group_targets(a).tolist()))
    if len(ids):
        batch = next(iter(DataLoader(Subset(tx, ids[:4].tolist()), batch_size=4)))
        for i, restored in zip(ids, batch.to_data_list()):
            original = tx.get_target_sample(int(i))
            assert all(torch.equal(v, restored[k]) for k, v in original if torch.is_tensor(v))
    return dict(targets=len(ids), histograms={k: dict(v) for k, v in distribution.items()},
                mean_directed_account_density=float(np.mean(densities)) if densities else None,
                causal_indices_and_pyg_roundtrip='passed')


def report_sampling(tx, output, cfg):
    a = tx.arrays
    train = np.flatnonzero(a['split'] == 0)
    started = time.perf_counter()
    sampler = TargetSampler(train, a, tx.features, tx.meta, cfg)
    draw = sampler.draw(0)
    assert np.array_equal(draw, sampler.draw(0)) and np.all(a['split'][draw] == 0)
    np.save(output/'train_draw_epoch_1.npy', draw)
    rng = np.random.default_rng(cfg.seed)
    tickets = (np.repeat(sampler.pos, cfg.positive_max_repeats)
               if sampler.n_pos > len(sampler.pos) else sampler.pos)
    uniform_pos = rng.choice(tickets, sampler.n_pos, replace=False)
    uniform_neg = rng.choice(sampler.neg, sampler.n_neg, replace=False)
    sampling = dict(config=asdict(cfg), fit_and_draw_seconds=time.perf_counter()-started,
        hardness_calibration=sampler.calibration,
        before=dict(positive=len(sampler.pos), negative=len(sampler.neg), positive_fraction=float(sampler.labels.mean())),
        after=dict(positive=sampler.n_pos, negative=sampler.n_neg, positive_fraction=float(a['y'][draw].mean())),
        hardness_weighted=sampler.summarize(draw), uniform_random=sampler.summarize(train[np.r_[uniform_pos,uniform_neg]]),
        validation_and_test_unchanged=True)
    write(output/'sampling.json', sampling)
    print(f'{tx.meta["dataset"]}: sampling verified, {len(draw):,} weighted draws', flush=True)


def run(args):
    torch.set_num_threads(1)
    folder = args.processed_root / args.dataset
    output = args.output_root / args.dataset
    cfg = SamplingConfig(**{'seed': args.seed, **json.loads(args.sampling_config)})
    if args.sampling_only:
        report_sampling(TransactionDataset(folder, 'all', output/'features'), output, cfg)
        return
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    features = build_features(folder, output / 'features', args.long_window, args.short_window)
    feature_seconds = time.perf_counter() - start
    print(f'{args.dataset}: features ready in {feature_seconds:.1f}s', flush=True)
    audit = audit_dataset(args.dataset, args.raw_root, folder, output)
    if audit['status'] != 'passed':
        raise RuntimeError('Raw audit failed; inspect the saved audit JSON')
    print(f'{args.dataset}: raw audit passed', flush=True)
    tx = TransactionDataset(folder, 'all', output / 'features')
    account = Dataset(folder, dict(feature_dir=str(output/'features'), budget=64, depth=3, candidates=8,
                                   max_accounts=32, cache_size=0))
    report_sampling(tx, output, cfg)
    graph = {'full_transaction_flow': full_flow(tx), 'sample_size_per_stratum': args.samples, 'snapshots': {}}
    rng = np.random.default_rng(cfg.seed)
    a = tx.arrays
    for split, name in enumerate(('train','val','test')):
        ids = np.flatnonzero(a['split'] == split)
        positives = ids[a['y'][ids] == 1]
        for kind, pool in [('uniform', ids), ('positive_only', positives)]:
            chosen = np.sort(rng.choice(pool, min(len(pool), args.samples), replace=False))
            graph['snapshots'][f'{name}_{kind}'] = dict(target_row_ids=chosen.tolist(),
                **record_graphs(tx, account, chosen))
    write(output/'graph.json', graph)
    if peak_memory() is not None:
        rss = peak_memory()
    else:
        from resource import getrusage, RUSAGE_SELF
        rss = getrusage(RUSAGE_SELF).ru_maxrss * 1024
    result = dict(dataset=args.dataset, source=audit['source'], graph_config=tx.meta['config'],
        account_graph_config=account.options, processed_seconds=feature_seconds, total_seconds=time.perf_counter()-start,
        peak_rss_bytes=rss, prepared_bytes=audit['processed_bytes'],
        validation_artifact_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),
        base_numeric_features=a['x'].shape[1], categorical_features=a['categories'].shape[1],
        engineered_features=features['shape'][1], checks='passed')
    write(output/'result.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=SOURCES)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--processed-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=48)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--long-window', type=int)
    parser.add_argument('--short-window', type=int)
    parser.add_argument('--sampling-config', default='{}', help='JSON overrides for SamplingConfig')
    parser.add_argument('--sampling-only', action='store_true', help='Recompute sampling artifacts from an existing feature sidecar')
    args = parser.parse_args()
    if args.samples < 2:
        parser.error('--samples must be at least 2')
    run(args)
