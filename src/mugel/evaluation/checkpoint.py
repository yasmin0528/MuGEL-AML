"""Frozen account-graph evaluation using the original sample IDs and feedback."""
import json
from pathlib import Path

import numpy as np
import torch

from .metrics import transaction_metrics
from ..data.dataset import Dataset
from ..models.model import MuGELAML
from ..training.checkpoint import load_checkpoint


@torch.no_grad()
def evaluate_checkpoint(path, config=None, split='test', output=None):
    path = Path(path)
    c = dict(config or {})
    device = c.get('device', 'cpu')
    checkpoint = load_checkpoint(path, device)
    if not {'state','config','threshold'} <= checkpoint.keys():
        raise ValueError('Expected an account-graph best.pt; use python -m legacy.transaction_graph.evaluate for archived transaction checkpoints')
    original = checkpoint['config']
    ds = Dataset(c.get('data_dir',original['data_dir']), {**original.get('data',{}),**c.get('data',{})})
    if 'model_feature_names' in original and list(ds.model_feature_names) != original['model_feature_names']:
        raise ValueError('Model feature columns differ from the frozen checkpoint')
    formal = original.get('data', {}).get('feature_profile') == 'paysim_no_balance'
    if formal and original['provenance']['data_fingerprint'] != ds.fingerprint:
        raise ValueError('Prepared data or sidecar differs from the frozen formal model')
    if checkpoint.get('model_config', {}).get('ablation') == 'no_rules':
        ds.rules = False
    split_code = ('train','val','test').index(split)
    ids_path = path.parent/'sample_ids.npz'
    if ids_path.exists():
        with np.load(ids_path) as seen:
            ids = seen[split]
    elif original.get('limit') or checkpoint.get('semantic_gate_selected'):
        raise ValueError('Keep sample_ids.npz alongside sampled or semantic checkpoints')
    else:
        ids = np.flatnonzero(ds.a['split']==split_code)
    if not len(ids) or ids.min()<0 or ids.max()>=len(ds.a['y']) or np.any(ds.a['split'][ids]!=split_code):
        raise ValueError('Saved evaluation rows do not match the requested split')
    predictions_path = path.parent/'predictions.npz'
    if predictions_path.exists() and split in ('val','test'):
        with np.load(predictions_path) as saved:
            if (not np.array_equal(saved['y_'+split],ds.a['y'][ids])
                    or split=='test' and not np.array_equal(saved['transaction_id'],ds.a['transaction_id'][ids])):
                raise ValueError('Prepared data does not match the checkpoint evaluation targets')
    scores = {}
    if checkpoint.get('semantic_gate_selected'):
        records = json.loads((path.parent/'semantic_records.json').read_text(encoding='utf-8'))
        scores = {int(i):r['detail']['payload']['score'] for i,r in records.items()
                  if r['split']==split and r['detail']['status']=='valid'}
    torch.set_num_threads(c.get('threads', original.get('threads',1)))
    model = MuGELAML(**checkpoint.get('model_config', {})).to(device).eval()
    model.load_state_dict(checkpoint['state'])
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
    prob = np.asarray([float(model(ds.sample(int(i)),scores.get(int(i)))['logit'].sigmoid()) for i in ids])
    threshold = checkpoint['threshold']
    y = ds.a['y'][ids]
    result = transaction_metrics(y,prob,threshold,f1_average=original.get('f1_average','binary'))
    if formal:
        from .paysim import report
        codes = np.load(ds.folder/'transaction_type.npy', mmap_mode='r')[ids]
        result = report(y, prob, threshold, codes, ds.meta['transaction_types'])
    if c.get('group_diagnostic_count',0):
        from .groups import candidate_diagnostics
        result['group_diagnostics'] = candidate_diagnostics(ds, ids[:c['group_diagnostic_count']])
    if output:
        from .paysim import save_evaluation
        save_evaluation(output, split, ids, ds.a['transaction_id'][ids], y, prob, result)
    return result
