"""Bounded label-free DFS over the visible account multigraph."""
import numpy as np


def build_candidates(history, target):
    d, cfg = history.data, history.config
    cutoff = int(d['timestamp'][target])
    since = cutoff - cfg['flow_window']
    candidates, seen = [], set()
    for root in dict.fromkeys([int(d['src'][target]), int(d['dst'][target])]):
        for limit in range(1, cfg['dfs_depth'] + 1):
            selected, visited = {target}, set()

            def dfs(account, depth):
                if depth >= limit or account in visited or len(selected) >= cfg['max_group_size']:
                    return
                visited.add(account)
                ids = history.visible_account(account, target, since)
                ids = ids[-cfg['dfs_neighbors']:][::-1]
                for tx in ids:
                    if len(selected) >= cfg['max_group_size']:
                        break
                    tx = int(tx)
                    selected.add(tx)
                    other = int(d['dst'][tx] if d['src'][tx] == account else d['src'][tx])
                    dfs(other, depth + 1)

            dfs(root, 0)
            del dfs  # Release the self-referencing closure and its memory-mapped history.
            key = tuple(sorted(selected))
            if len(key) >= 2 and key not in seen:
                candidates.append(np.asarray(key, np.int64))
                seen.add(key)
                if len(candidates) >= cfg['max_candidates']:
                    return candidates
    return candidates
