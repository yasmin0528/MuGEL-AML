"""Strict-history snapshots and supervision kept in separate interfaces."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .account_snapshot import AccountDataset
from .account_graph import account_groups, account_views
from .features import BASE_FEATURE_COUNT, FeatureStore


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
        if c.get('feature_profile') and not c.get('feature_dir'):
            raise ValueError('The configured feature profile requires data.feature_dir')
        self.features = FeatureStore(folder, c['feature_dir'], c.get('feature_profile')) if c.get('feature_dir') else None
        self.model_feature_names = () if self.features is None else self.features.names
        if str(self.meta.get('dataset', '')).startswith('amlsim_'):
            if self.features is not None and self.features.metadata.get('fit_split') != 'train':
                raise ValueError('AMLworld feature normalization must be fitted on the training split')
            self.model_feature_names = self.model_feature_names[:BASE_FEATURE_COUNT]
        self.cache = {}
        self.cache_size = c.get('cache_size',512)
        manifest = json.dumps(dict(meta=self.meta,options=c,mean=self.mean.tolist(),std=self.std.tolist()),sort_keys=True)
        paths = sorted(Path(folder).glob('*.npy'))
        if self.features is not None and c.get('feature_profile'):
            paths.extend(Path(c['feature_dir']) / name for name in ('features.json', 'features.npy'))
        files = [(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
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
        temporal, frequency, temporal_records, frequency_records = account_views(
            d, cfg, ids, s['edge_index'].numpy(), accounts, counts, self.max_accounts, history)
        s.update(temporal=temporal, frequency=frequency,
                 temporal_records=temporal_records, frequency_records=frequency_records)
        roots = [int(d[role][target]) for role in ('src', 'dst')]
        groups, kinds, features = account_groups(d, cfg, ids, roots, now, max_accounts=self.max_accounts,
            k=self.k, depth=self.depth, rules=self.rules, gap=self.gap, types=self.types)
        s.update(groups=[torch.tensor(np.searchsorted(ids,g)) for g in groups],group_ids=groups,group_kinds=kinds,
                 group_features=torch.tensor(features,dtype=torch.float32).reshape(-1,13),
                 snapshot_truncated=len(ids)>=self.budget)
        if self.features is not None and not excluded:
            s['engineered_x'] = torch.from_numpy(self.features.take([target])[0])
        if self.cache_size:
            if len(self.cache)>=self.cache_size: self.cache.pop(next(iter(self.cache)))
            self.cache[key]=s
        return s

    def group_targets(self,s):
        """Auxiliary event-cohesion supervision; training-only, unknown is -1."""
        result=[]; tx,event=self.membership
        for g in s['group_ids']:
            if (not self.meta.get('reference_supported') or self.meta.get('dataset') == 'XploreML'
                    or np.any(self.a['split'][g]!=0)):
                result.append(-1.); continue
            sets=[set(event[np.searchsorted(tx,i,'left'):np.searchsorted(tx,i,'right')].tolist()) for i in g]
            common=set.intersection(*sets) if sets else set()
            if common: result.append(1.)
            elif np.all(self.a['y'][g]==0): result.append(0.)
            else: result.append(-1.)
        return torch.tensor(result)
