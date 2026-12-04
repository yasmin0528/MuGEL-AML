"""Causal negative controls and explicit model-input perturbation diagnostics."""
import copy
import numpy as np
import torch


@torch.no_grad()
def diagnostics(ds,model,ids,check=lambda:None):
    model.eval(); rows=[]
    for target in ids:
        check(); s=ds.sample(int(target)); p=float(model(s)['initial'].sigmoid())
        timestamps=ds.history.data['timestamp'][s['evidence_ids']]
        if not np.all(timestamps<s['timestamp']): raise AssertionError('Future/same-time history leakage')
        # Counterfactual graph-input injection: no claim of a realistic bank simulator attack.
        injected=copy.deepcopy(s); n=len(s['x']); recipient=int(s['endpoints'][1])
        injected['x']=torch.cat([s['x'],torch.tensor([[np.log(2),0.,0.,0.]],dtype=torch.float32)])
        count=float(torch.expm1(injected['x'][recipient,1]))
        injected['x'][recipient,3]*=count/(count+1)
        injected['x'][recipient,1]=np.log1p(count+1)
        injected['edge_index']=torch.cat([s['edge_index'],torch.tensor([[n],[recipient]])],1)
        injected['edge_attr']=torch.cat([s['edge_attr'],torch.tensor([[0.,0.,0.,1.,.5]])])
        injected['edge_categories']=torch.cat([s['edge_categories'],torch.zeros((1,3),dtype=torch.long)])
        shifted=float(model(injected)['initial'].sigmoid())
        rows.append(dict(target=int(target),strict_history=True,base_probability=p,
                         injected_probability=shifted,absolute_shift=abs(shifted-p)))
    return dict(records=rows,mean_absolute_shift=float(np.mean([r['absolute_shift'] for r in rows])) if rows else None,
                scope='Single synthetic incoming-edge perturbation at model-input level. Not end-to-end adversarial raw-data evaluation; semantic disabled.')
