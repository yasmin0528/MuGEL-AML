"""Account-node, transaction-target research prototype. No network/API calls.

Reuses the existing standardized arrays, causal account indexes and metrics.
PyG GATv2/HypergraphConv implement the backbone; this is NOT a Multi-GNN reproduction.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, HypergraphConv
from mugel.data.index import History
from mugel.evaluation import binary_metrics, choose_threshold


def incidence(groups):
    pairs = [(int(v), i) for i, group in enumerate(groups) for v in group]
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()


class AccountDataset:
    def __init__(self, folder, budget=128, depth=3, candidates=8, gap=None):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / 'meta.json').read_text(encoding='utf-8'))
        self.history = History(folder, self.meta['config'])
        self.a = {k: np.load(self.folder / (k + '.npy'), mmap_mode='r')
                  for k in ('x', 'categories', 'y', 'split', 'transaction_id')}
        self.budget, self.depth, self.k = budget, depth, candidates
        self.gap = gap or self.meta['config']['flow_window']
        if min(budget, depth, candidates, self.gap) < 1:
            raise ValueError('Search budgets must be positive')

    def sample(self, target, removed=()):
        d, cfg = self.history.data, self.meta['config']
        now = int(d['timestamp'][target])
        roots = [int(d[r][target]) for r in ('src', 'dst')]
        since = now - cfg['flow_window']
        # Bounded, deterministic neighborhood expansion; labels never used.
        selected, frontier, visited = set(), set(roots), set()
        excluded = set(map(int, removed))
        for _ in range(self.depth):
            next_frontier = set()
            for account in sorted(frontier - visited):
                visited.add(account)
                for role in ('src', 'dst'):
                    ids = self.history.account_history(account, role, now, since)
                    for tx in ids[::-1][:cfg['dfs_neighbors']]:
                        tx = int(tx)
                        if tx in excluded:
                            continue
                        if len(selected) >= self.budget:
                            break
                        selected.add(tx)
                        next_frontier.update((int(d['src'][tx]), int(d['dst'][tx])))
            frontier = next_frontier
        ids = np.array(sorted(selected), dtype=np.int64)
        accounts = np.unique(np.r_[roots, d['src'][ids], d['dst'][ids]])
        edges = np.vstack([np.searchsorted(accounts, d[r][ids]) for r in ('src', 'dst')])
        endpoints = np.searchsorted(accounts, roots)
        # Historical counts and standardized amount features; account IDs are indexes only.
        x = np.zeros((len(accounts), 4), np.float32)
        for role in range(2):
            np.add.at(x[:, role], edges[role], 1)
            np.add.at(x[:, role + 2], edges[role], self.a['x'][ids, role])
            x[:, role + 2] /= np.maximum(x[:, role], 1)
        x[:, :2] = np.log1p(x[:, :2])
        temporal = []
        for bucket in np.unique(d['timestamp'][ids] // cfg['temporal_window']):
            mask = d['timestamp'][ids] // cfg['temporal_window'] == bucket
            members = np.unique(edges[:, mask])
            if mask.sum() >= 2 and 2 <= len(members) <= cfg['max_group_size']:
                temporal.append(members)
        recent = d['timestamp'][ids] >= now - cfg['frequency_window']
        counts = np.bincount(edges[:, recent].ravel(), minlength=len(accounts))
        bins = np.floor(np.log2(np.maximum(counts, 1))).astype(int)
        frequency = [np.flatnonzero((bins == b) & (counts >= cfg['min_frequency']))
                     for b in np.unique(bins)]
        frequency = [g for g in frequency if 2 <= len(g) <= cfg['max_group_size']]
        groups, kinds, seen = [], [], set()

        def add(path, kind):
            key = tuple(sorted(path))
            if len(key) >= 2 and key not in seen and len(groups) < self.k:
                seen.add(key)
                groups.append(np.array(path, dtype=np.int64))
                kinds.append(kind)

        # Reserve capacity for stars before bounded monotone directed paths.
        for root in roots:
            for role, kind in [('src', 'fan_out'), ('dst', 'fan_in')]:
                group = ids[d[role][ids] == root]
                other = 'dst' if role == 'src' else 'src'
                if len(np.unique(d[other][group])) >= 2:
                    add(group[:cfg['max_group_size']], kind)

        def walk(root, account, path, last, nodes):
            if len(path) >= self.depth or len(groups) >= self.k:
                return
            possible = ids[(d['src'][ids] == account) & (d['timestamp'][ids] > last)]
            for tx in possible[:cfg['dfs_neighbors']]:
                t, nxt = int(d['timestamp'][tx]), int(d['dst'][tx])
                if path and t - last > self.gap:
                    continue
                extended = path + [int(tx)]
                if nxt == root:
                    add(extended, 'cycle')
                elif nxt not in nodes:
                    add(extended, 'chain')
                    walk(root, nxt, extended, t, nodes | {nxt})
        for root in roots:
            walk(root, root, [], since - 1, {root})
        del walk  # Release the recursive closure's reference to the dataset.
        edge_attr = np.column_stack([self.a['x'][ids], (now - d['timestamp'][ids]) / cfg['flow_window']])
        phase = now % 86400 / 86400 * 2*np.pi
        clock = [np.sin(phase), np.cos(phase)] if self.meta.get('time_unit') == 'second' else [0., 0.]
        target_x = np.r_[self.a['x'][target], clock]
        tensor = lambda v, dtype=torch.float32: torch.tensor(np.array(v, copy=True), dtype=dtype)
        return dict(x=tensor(x), edge_index=tensor(edges, torch.long), edge_attr=tensor(edge_attr),
                    temporal=incidence(temporal), frequency=incidence(frequency),
                    endpoints=tensor(endpoints, torch.long), target_x=tensor(target_x),
                    categories=tensor(self.a['categories'][target], torch.long),
                    groups=[tensor(np.searchsorted(ids, g), torch.long) for g in groups],
                    evidence_ids=ids, group_ids=groups, group_kinds=kinds, target=target,
                    timestamp=now, account_ids=accounts)


class AccountModel(nn.Module):
    def __init__(self, hidden=32, ablation='full'):
        super().__init__()
        self.ablation = ablation
        self.node = nn.Linear(4, hidden)
        self.flow = GATv2Conv(hidden, hidden, edge_dim=5, add_self_loops=False)
        self.hyper = nn.ModuleList([HypergraphConv(hidden, hidden) for _ in range(2)])
        self.view_score = nn.Linear(hidden, 1)
        self.cat = nn.ModuleList([nn.Embedding(1024, 4) for _ in range(3)])
        self.tx = nn.Linear(2*hidden + 18, hidden)
        self.group_conv = GATv2Conv(hidden, hidden, edge_dim=5, add_self_loops=False)
        self.group_score = nn.Linear(2*hidden, 1)
        self.head = nn.Linear(2*hidden, 1)
        self.gate = nn.Linear(2*hidden + 2, 1)
        self.correction = nn.Linear(1, 1)

    def forward(self, s, semantic=None):
        h = self.node(s['x']).relu()
        views, masks = [h], [torch.ones(len(h), dtype=torch.bool, device=h.device)]
        if self.ablation != 'mlp':
            v = self.flow(h, s['edge_index'], s['edge_attr']).relu()
            mask = torch.zeros(len(h), dtype=torch.bool, device=h.device)
            mask[s['edge_index'][1]] = True
            views.append(v); masks.append(mask)
            for i, key in enumerate(('temporal', 'frequency')):
                if self.ablation in ('gat', 'no_' + key) or not s[key].numel():
                    continue
                views.append(self.hyper[i](h, s[key]).relu())
                mask = torch.zeros(len(h), dtype=torch.bool, device=h.device)
                mask[s[key][0]] = True
                masks.append(mask)
        v = torch.stack(views, 1)
        weights = self.view_score(v).squeeze(-1).masked_fill(~torch.stack(masks, 1), -torch.inf).softmax(1)
        h = (v * weights.unsqueeze(-1)).sum(1)
        cat = torch.cat([e(s['categories'][i]) for i, e in enumerate(self.cat)])
        z = self.tx(torch.cat([h[s['endpoints']].flatten(), s['target_x'], cat])).relu()
        representations = []
        if self.ablation not in ('mlp', 'gat', 'no_groups'):
            for indices in s['groups']:
                edges = s['edge_index'][:, indices]
                members = edges.unique()
                g = self.group_conv(h, edges, s['edge_attr'][indices]).relu()
                representations.append((g[members] + h[members]).mean(0))
        context = torch.zeros_like(z)
        attention = z.new_empty(0)
        if representations:
            g = torch.stack(representations)
            attention = (torch.zeros(len(g), device=z.device) if self.ablation == 'uniform_groups'
                         else self.group_score(torch.cat([z.expand_as(g), g], 1)).flatten()).softmax(0)
            context = (attention[:, None] * g).sum(0)
        joint = torch.cat([z, context])
        initial = self.head(joint).squeeze(-1)
        final = initial
        if semantic is not None and self.ablation != 'no_semantic':
            score = initial.new_tensor(float(semantic))
            gate = self.gate(torch.cat([joint, initial.sigmoid().reshape(1), score.reshape(1)])).sigmoid().squeeze()
            final = initial + gate * self.correction(score.reshape(1)).tanh().squeeze()
        return dict(logit=final, initial=initial, attention=attention)


def validate_semantic(payload, records):
    """Fail closed. Caller passes only evidence records visible to this target."""
    if not isinstance(payload, dict) or payload.get('sufficient') is not True:
        return None
    score = payload.get('score')
    if type(score) not in (int, float) or not np.isfinite(score) or not 0 <= score <= 1:
        return None
    refs = payload.get('references')
    if not isinstance(refs, list) or not refs:
        return None
    for ref in refs:
        if not isinstance(ref, dict) or type(ref.get('transaction_id')) is not int:
            return None
        expected = records.get(ref['transaction_id'])
        if expected is None or any(ref.get(k) != expected[k] for k in ('src', 'dst', 'timestamp', 'amount')):
            return None
    return float(score)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--limit', type=int, default=0, help='0=full split; nonzero is development only')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ablation', choices=['full','mlp','gat','no_temporal','no_frequency','no_groups','uniform_groups','no_semantic'], default='full')
    args = p.parse_args()
    if args.epochs < 1 or args.limit < 0:
        p.error('epochs must be positive; limit must be nonnegative')
    torch.manual_seed(args.seed); torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    ds = AccountDataset(args.data_dir)
    run = Path(args.run_dir); run.mkdir(parents=True, exist_ok=False)
    (run/'config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    splits = [np.flatnonzero(ds.a['split'] == i) for i in range(3)]
    if args.limit:
        splits = [np.sort(rng.choice(v, min(args.limit, len(v)), replace=False)) for v in splits]
    np.savez(run/'sample_ids.npz', train=splits[0], val=splits[1], test=splits[2])
    labels = ds.a['y'][splits[0]]
    if set(np.unique(labels)) != {0, 1} or any(not len(s) for s in splits):
        raise ValueError('Both training classes and nonempty splits required; increase --limit')
    model = AccountModel(ablation=args.ablation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((labels == 0).sum()/(labels == 1).sum())))

    @torch.no_grad()
    def predict(ids):
        model.eval()
        return np.array([float(model(ds.sample(int(i)))['logit'].sigmoid()) for i in ids])

    best = -float('inf')
    for epoch in range(args.epochs):
        model.train(); losses = []
        for i in rng.permutation(splits[0]):
            optimizer.zero_grad()
            loss = criterion(model(ds.sample(int(i)))['logit'], torch.tensor(float(ds.a['y'][i])))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step(); losses.append(float(loss.detach()))
        val = predict(splits[1]); metrics = binary_metrics(ds.a['y'][splits[1]], val)
        score = metrics['auprc']
        if score is None:
            raise ValueError('Validation has no positives; increase --limit')
        if score > best:
            best = score; torch.save(model.state_dict(), run/'best.pt')
        print(json.dumps(dict(epoch=epoch+1, loss=float(np.mean(losses)), val=metrics)), flush=True)
    model.load_state_dict(torch.load(run/'best.pt', weights_only=True))
    val = predict(splits[1]); threshold = choose_threshold(ds.a['y'][splits[1]], val)
    test = predict(splits[2])
    np.savez(run/'predictions.npz', val=val, test=test)
    result = dict(development_only=bool(args.limit), semantic_calls=0, threshold=threshold,
                  validation=binary_metrics(ds.a['y'][splits[1]], val, threshold),
                  test=binary_metrics(ds.a['y'][splits[2]], test, threshold))
    (run/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
