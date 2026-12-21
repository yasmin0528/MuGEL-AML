"""Validate existing account data artifacts without materializing the full graph."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .audit import audit_dataset
from .collate import as_pyg, collate_accounts
from .dataset import Dataset
from .features import build_features
from .sampling import SamplingConfig, TargetSampler


def validate_data(config):
    out = Path(config['validation_dir']); out.mkdir(parents=True, exist_ok=False)
    options = dict(config.get('data', {}))
    if config.get('build_features'):
        if options.get('feature_dir'):
            raise ValueError('Choose an existing feature sidecar or build_features')
        sidecar = out/'features'
        build_features(config['data_dir'], sidecar, **config.get('feature_windows', {}))
        options['feature_dir'] = str(sidecar)
    ds = Dataset(config['data_dir'], options)
    if ds.meta.get('dataset') != config['dataset']:
        raise ValueError('Dataset configuration does not match prepared data')
    reports = {}
    for code, name in enumerate(('train','val','test')):
        ids = np.flatnonzero(ds.a['split'] == code)
        count = min(len(ids), config.get('validation_samples', 12))
        rows = ids[np.linspace(0,len(ids)-1,count,dtype=int)]
        snapshots = [ds.sample(int(i)) for i in rows]
        if not snapshots:
            raise ValueError(f'Empty {name} validation sample')
        times = ds.history.data['timestamp']
        for snap in snapshots:
            assert np.all(times[snap['evidence_ids']] < snap['timestamp'])
            assert all(np.all(times[group] < snap['timestamp']) for group in snap['group_ids'])
        batch = collate_accounts(snapshots)
        for original, restored in zip(map(as_pyg,snapshots),batch.to_data_list()):
            assert all(torch.equal(v,restored[k]) for k,v in original if torch.is_tensor(v))
        reports[name] = dict(targets=rows.tolist(), edges=sum(s['edge_index'].shape[1] for s in snapshots),
                            groups=sum(len(s['groups']) for s in snapshots), batch='passed')
    if config.get('sampling') is not None:
        if ds.features is None:
            raise ValueError('Sampling requires a feature sidecar')
        eligible = np.flatnonzero(ds.a['split']==0)
        sampler = TargetSampler(eligible,dict(ds.a,reference_membership=ds.membership),ds.features,ds.meta,
                                SamplingConfig(**{'seed':config.get('seed',42),**config['sampling']}))
        draw = sampler.draw()
        assert np.array_equal(draw,sampler.draw()) and np.all(ds.a['split'][draw]==0)
        _, repeats = np.unique(draw[ds.a['y'][draw] == 1], return_counts=True)
        negatives = draw[ds.a['y'][draw] == 0]
        if (len(draw) != sampler.n_pos + sampler.n_neg or len(negatives) != sampler.n_neg
                or len(np.unique(negatives)) != len(negatives)
                or repeats.max(initial=0) > sampler.config.positive_max_repeats):
            raise ValueError('Sample budget, uniqueness or repeat cap check failed')
        np.save(out/'train_draw_epoch_1.npy', draw)
        reports['sampling'] = sampler.summarize(draw)
    if config.get('audit_raw'):
        report = audit_dataset(config['dataset'],config['raw_root'],config['data_dir'],out)
        if report['status'] != 'passed':
            raise ValueError('Raw audit failed')
        reports['raw_audit'] = report['status']
    if options.get('feature_profile') == 'paysim_no_balance':
        reference = config['reference_split_sha256']
        for name in ('split', 'transaction_id', 'y'):
            if hashlib.sha256(ds.a[name]).hexdigest() != reference[name]:
                raise ValueError(f'Formal PaySim {name} differs from the reference split')
        reports['reference_split'] = 'passed'
        reports['feature_manifest'] = ds.features.metadata
    (out/'validation.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    return reports
