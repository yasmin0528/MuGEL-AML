"""Label-free time/frequency relationships and directed account DFS candidates."""
from collections.abc import Callable, Mapping

import numpy as np

from .account_snapshot import incidence


def account_views(d: Mapping[str, np.ndarray], cfg: dict, ids: np.ndarray, edges: np.ndarray,
                  accounts: np.ndarray, counts: list[int], max_accounts: int, history: Callable):
    # Sliding windows ending at observed events, with original record provenance.
    temporal=[]; temporal_records=[]; seen=set()
    for end in np.unique(d['timestamp'][ids]):
        mask=(d['timestamp'][ids]<=end)&(d['timestamp'][ids]>end-cfg['temporal_window'])
        members=np.unique(edges[:,mask]); signature=tuple(members)
        if mask.sum()>=2 and len(members)>=2 and signature not in seen:
            seen.add(signature)
            for start in range(0,len(members),max_accounts):
                chunk=members[start:start+max_accounts]
                if len(chunk)>=2:
                    temporal.append(chunk); temporal_records.append(ids[mask].tolist())
    bins=np.floor(np.log2(np.maximum(counts,1))).astype(int)
    frequency=[]
    for b in np.unique(bins):
        members=np.flatnonzero((bins==b)&(np.asarray(counts)>=cfg['min_frequency']))
        for start in range(0,len(members),max_accounts):
            chunk=members[start:start+max_accounts]
            if len(chunk)>=2: frequency.append(chunk)
    temporal_index,frequency_index=incidence(temporal),incidence(frequency)
    frequency_records=[np.unique(np.concatenate([history(accounts[a],cfg['frequency_window']) for a in g])).tolist() for g in frequency]
    return temporal_index, frequency_index, temporal_records, frequency_records


def account_groups(d: Mapping[str, np.ndarray], cfg: dict, ids: np.ndarray, roots: list[int], now: int, *,
                   max_accounts: int, k: int, depth: int, rules: bool, gap: int, types: set[str]):
    groups=[]; kinds=[]; found=set()
    per_type={k:[] for k in sorted(types)}
    def add(path,kind):
        signature=(kind,tuple(sorted(path)))
        if kind not in types or signature in found or len(path)<2: return
        if len(np.unique(np.r_[d['src'][path],d['dst'][path]]))>max_accounts: return
        if len(per_type[kind])>=k: return
        found.add(signature); per_type[kind].append(np.array(path,dtype=np.int64))
    for root in roots:
        for role,kind in [('src','fan_out'),('dst','fan_in')]:
            v=ids[d[role][ids]==root]
            other='dst' if role=='src' else 'src'
            v=v[:max_accounts-1]
            if len(np.unique(d[other][v]))>=2: add(v,kind)
        def walk(account,path,last,visited):
            if len(path)>=depth or all(len(v)>=k for v in per_type.values()): return
            possible=ids[d['src'][ids]==account]
            if rules: possible=possible[d['timestamp'][possible]>last]
            for tx in possible[:cfg['dfs_neighbors']]:
                tx=int(tx); nxt=int(d['dst'][tx]); t=int(d['timestamp'][tx])
                if tx in path or (rules and path and t-last>gap): continue
                extended=path+[tx]
                if nxt==root: add(extended,'cycle')
                elif nxt not in visited:
                    add(extended,'chain'); walk(nxt,extended,t,visited|{nxt})
        walk(root,[],now-cfg['flow_window']-1,{root})
        del walk  # Release the recursive closure's reference to the dataset.
    # Round-robin allocation prevents stars starving chains/cycles.
    for i in range(k):
        for kind in per_type:
            if i<len(per_type[kind]) and len(groups)<k:
                groups.append(per_type[kind][i]); kinds.append(kind)
    features=[]
    for g,kind in zip(groups,kinds):
        members=np.unique(np.r_[d['src'][g],d['dst'][g]])
        # Only compare amounts when every currency is known and identical.
        currencies=np.r_[d['currency_paid'][g],d['currency_received'][g]]
        comparable=bool(len(currencies) and currencies.min()>0 and len(np.unique(currencies))==1)
        ratio=np.log1p(d['amount'][g,1].sum()/max(d['amount'][g,0].sum(),1e-12)) if comparable else 0.
        features.append([np.log1p(len(members)),np.log1p(len(g)),
                         (d['timestamp'][g].max()-d['timestamp'][g].min())/cfg['flow_window'],ratio,float(comparable),
                         *[float(kind==k) for k in ('chain','cycle','fan_in','fan_out')],
                         float(roots[0] in members),float(roots[1] in members),
                         float(d['src'][g[0]]==roots[0]),float(d['dst'][g[-1]]==roots[1])])
    return groups, kinds, features
