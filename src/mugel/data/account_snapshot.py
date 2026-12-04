"""Deterministic bounded neighborhood and input fields for account graphs."""
import json
from pathlib import Path
import numpy as np
import torch
from .index import History


def incidence(groups):
    pairs = [(int(v), i) for i, group in enumerate(groups) for v in group]
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()


class AccountDataset:
    def __init__(self, folder, budget=128, depth=3, candidates=8, gap=None):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / 'meta.json').read_text(encoding='utf-8'))
        self.history = History(folder, self.meta['config'], load_flow=False)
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
        edge_attr = np.column_stack([self.a['x'][ids], (now - d['timestamp'][ids]) / cfg['flow_window']])
        phase = now % 86400 / 86400 * 2*np.pi
        clock = [np.sin(phase), np.cos(phase)] if self.meta.get('time_unit') == 'second' else [0., 0.]
        target_x = np.r_[self.a['x'][target], clock]
        tensor = lambda v, dtype=torch.float32: torch.tensor(np.array(v, copy=True), dtype=dtype)
        return dict(edge_index=tensor(edges, torch.long), edge_attr=tensor(edge_attr),
                    endpoints=tensor(endpoints, torch.long), target_x=tensor(target_x),
                    categories=tensor(self.a['categories'][target], torch.long), evidence_ids=ids,
                    target=target, timestamp=now, account_ids=accounts)
