"""Strict-history snapshots and supervision kept in separate interfaces."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from ..proposal import AccountDataset, incidence


class Dataset(AccountDataset):
    def __init__(self, folder, config=None):
        c = dict(config or {})
        super().__init__(folder, c.get('budget',128), c.get('depth',3), c.get('candidates',8), c.get('gap'))
        self.options = c
        self.max_accounts = c.get('max_accounts',32)
        self.rules = c.get('rules',True)
        self.types = set(c.get('types',['chain','cycle','fan_in','fan_out']))
        self.meta['config'] = dict(self.meta['config'])
        for k in ('flow_window','temporal_window','frequency_window'):
            if k in c:
                self.meta['config'][k] = c[k]
        if self.max_accounts < 2 or min(self.meta['config'][k] for k in ('flow_window','temporal_window','frequency_window')) <= 0:
            raise ValueError('Invalid graph parameters')
        self.history.config = self.meta['config']
        # Training-only fit. Recompute for alternative time splits via the preprocess command.
        count = 0; total = np.zeros(2); squared = np.zeros(2)
        for start in range(0,len(self.a['x']),100000):
            mask = self.a['split'][start:start+100000] == 0
            values = self.a['x'][start:start+100000,:2][mask].astype(np.float64)
            total += values.sum(0); squared += (values**2).sum(0); count += len(values)
        if not count:
            raise ValueError('Empty training split')
        self.mean = total/count
        self.std = np.sqrt(np.maximum(squared/count-self.mean**2,1e-12))
        self.membership = np.load(Path(folder)/'reference_membership.npy',mmap_mode='r')
        self.cache = {}
        self.cache_size = c.get('cache_size',512)
        manifest = json.dumps(dict(meta=self.meta,options=c,mean=self.mean.tolist(),std=self.std.tolist()),sort_keys=True)
        files = [(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(Path(folder).glob('*.npy'))]
        self.fingerprint = hashlib.sha256((manifest+repr(files)).encode()).hexdigest()

    def sample(self,target,removed=()):
        key = (int(target),tuple(sorted(map(int,removed))))
        if key in self.cache:
            return self.cache[key]
        # Parent provides bounded account-neighborhood expansion only.
        s = super().sample(target,removed)
        d,cfg = self.history.data,self.meta['config']
        now,accounts,ids = s['timestamp'],s['account_ids'],s['evidence_ids']
        excluded=set(map(int,removed))
        def history(account,window,role=None):
            v=np.unique(np.concatenate([self.history.account_history(int(account),r,now,now-window)
                                       for r in ([role] if role else ['src','dst'])]))
            return v[~np.isin(v,list(excluded))] if excluded else v
        # Account aggregate statistics use complete indexed windows, not sampled edges.
        x=np.zeros((len(accounts),4),np.float32); counts=[]; gaps=[]
        for i,a in enumerate(accounts):
            for j,r in enumerate(('src','dst')):
                v=history(a,cfg['flow_window'],r)
                x[i,j]=np.log1p(len(v))
                x[i,j+2]=float(((self.a['x'][v,j]-self.mean[j])/self.std[j]).mean()) if len(v) else 0
            counts.append(len(history(a,cfg['frequency_window'])))
        for a in accounts[s['endpoints'].numpy()]:
            v=history(a,cfg['flow_window'])
            gaps.append(np.log1p(now-int(d['timestamp'][v[-1]])) if len(v) else 0.)
        s['x']=torch.tensor(x)
        s['target_x']=torch.cat([s['target_x'],torch.tensor(gaps,dtype=torch.float32)])
        s['target_x'][:2]=(s['target_x'][:2]-torch.tensor(self.mean))/torch.tensor(self.std)
        s['edge_attr'][:,:2]=(s['edge_attr'][:,:2]-torch.tensor(self.mean))/torch.tensor(self.std)
        s['edge_categories']=torch.tensor(np.array(self.a['categories'][ids]),dtype=torch.long)
        # Sliding windows ending at observed events, with original record provenance.
        temporal=[]; temporal_records=[]; seen=set()
        edges=s['edge_index'].numpy()
        for end in np.unique(d['timestamp'][ids]):
            mask=(d['timestamp'][ids]<=end)&(d['timestamp'][ids]>end-cfg['temporal_window'])
            members=np.unique(edges[:,mask]); signature=tuple(members)
            if mask.sum()>=2 and len(members)>=2 and signature not in seen:
                seen.add(signature)
                for start in range(0,len(members),self.max_accounts):
                    chunk=members[start:start+self.max_accounts]
                    if len(chunk)>=2:
                        temporal.append(chunk); temporal_records.append(ids[mask].tolist())
        bins=np.floor(np.log2(np.maximum(counts,1))).astype(int)
        frequency=[]
        for b in np.unique(bins):
            members=np.flatnonzero((bins==b)&(np.asarray(counts)>=cfg['min_frequency']))
            for start in range(0,len(members),self.max_accounts):
                chunk=members[start:start+self.max_accounts]
                if len(chunk)>=2: frequency.append(chunk)
        s['temporal'],s['frequency']=incidence(temporal),incidence(frequency)
        s['temporal_records']=temporal_records
        s['frequency_records']=[np.unique(np.concatenate([history(accounts[a],cfg['frequency_window']) for a in g])).tolist() for g in frequency]
        groups=[]; kinds=[]; found=set(); roots=[int(d[r][target]) for r in ('src','dst')]
        per_type={k:[] for k in sorted(self.types)}
        def add(path,kind):
            signature=(kind,tuple(sorted(path)))
            if kind not in self.types or signature in found or len(path)<2: return
            if len(np.unique(np.r_[d['src'][path],d['dst'][path]]))>self.max_accounts: return
            if len(per_type[kind])>=self.k: return
            found.add(signature); per_type[kind].append(np.array(path,dtype=np.int64))
        for root in roots:
            for role,kind in [('src','fan_out'),('dst','fan_in')]:
                v=ids[d[role][ids]==root]
                other='dst' if role=='src' else 'src'
                v=v[:self.max_accounts-1]
                if len(np.unique(d[other][v]))>=2: add(v,kind)
            def walk(account,path,last,visited):
                if len(path)>=self.depth or all(len(v)>=self.k for v in per_type.values()): return
                possible=ids[d['src'][ids]==account]
                if self.rules: possible=possible[d['timestamp'][possible]>last]
                for tx in possible[:cfg['dfs_neighbors']]:
                    tx=int(tx); nxt=int(d['dst'][tx]); t=int(d['timestamp'][tx])
                    if tx in path or (self.rules and path and t-last>self.gap): continue
                    extended=path+[tx]
                    if nxt==root: add(extended,'cycle')
                    elif nxt not in visited:
                        add(extended,'chain'); walk(nxt,extended,t,visited|{nxt})
            walk(root,[],now-cfg['flow_window']-1,{root})
        # Round-robin allocation prevents stars starving chains/cycles.
        for i in range(self.k):
            for kind in per_type:
                if i<len(per_type[kind]) and len(groups)<self.k:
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
        s.update(groups=[torch.tensor(np.searchsorted(ids,g)) for g in groups],group_ids=groups,group_kinds=kinds,
                 group_features=torch.tensor(features,dtype=torch.float32).reshape(-1,13),
                 snapshot_truncated=len(ids)>=self.budget)
        if self.cache_size:
            if len(self.cache)>=self.cache_size: self.cache.pop(next(iter(self.cache)))
            self.cache[key]=s
        return s

    def group_targets(self,s):
        """Auxiliary event-cohesion supervision; training-only, unknown is -1."""
        result=[]; tx,event=self.membership
        for g in s['group_ids']:
            if not self.meta.get('reference_supported') or np.any(self.a['split'][g]!=0):
                result.append(-1.); continue
            sets=[set(event[np.searchsorted(tx,i,'left'):np.searchsorted(tx,i,'right')].tolist()) for i in g]
            common=set.intersection(*sets) if sets else set()
            if common: result.append(1.)
            elif np.all(self.a['y'][g]==0): result.append(0.)
            else: result.append(-1.)
        return torch.tensor(result)
