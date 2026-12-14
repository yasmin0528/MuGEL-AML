"""Rebuilt-evidence interventions, explicit semantic invalidation, structure diagnostics."""
import numpy as np
import torch
from ..models.semantic import evidence


@torch.no_grad()
def explain(ds,model,target,semantic=None,check=lambda:None,semantic_client=None):
    model.eval(); s=ds.sample(target); base=model(s); final=model(s,semantic)
    initial=float(base['initial'].sigmoid()); contributions=[]
    def add(kind,name,value,changed=None,model_kwargs=None,**extra):
        updated=changed if changed is not None else s
        pack=evidence(ds,updated)
        pack['intervention']=dict(kind=kind,evidence=name)
        if kind=='group': pack['candidates']=[g for i,g in enumerate(pack['candidates']) if i!=name]
        score=None; detail={'status':'invalidated_not_requested'}
        if semantic is not None and semantic_client is not None:
            check(); score,detail=semantic_client.score(pack)
        recalculated=model(updated,score,**(model_kwargs or {}))
        contributions.append(dict(kind=kind,evidence=name,probability_without=float(value),
                                  graph_probability_delta=initial-float(value),
                                  final_probability_without=float(recalculated['logit'].sigmoid()),
                                  final_probability_delta=float(final['logit'].sigmoid()-recalculated['logit'].sigmoid()),
                                  semantic_reverification=detail,**extra))
    for key in ('flow','temporal','frequency'):
        check(); add('view',key,model(s,drop_view=key)['initial'].sigmoid(),model_kwargs={'drop_view':key})
    for i in np.argsort(-base['attention'].cpu().numpy())[:3]:
        check(); add('group',int(i),model(s,drop_groups=(int(i),))['initial'].sigmoid(),model_kwargs={'drop_groups':(int(i),)})
    ranked=[]
    for i in np.argsort(-base['attention'].cpu().numpy()): ranked.extend(s['group_ids'][i].tolist())
    for i in list(dict.fromkeys(ranked))[:3]:
        check()
        reduced=ds.sample(target,removed=[i])
        fixed_features = getattr(model, 'feature_residual', None) is not None
        if fixed_features:
            # Measure the graph intervention while holding the precomputed covariates fixed.
            reduced = dict(reduced, engineered_x=s['engineered_x'])
        out=model(reduced)
        add('transaction',int(ds.a['transaction_id'][i]),out['initial'].sigmoid(),changed=reduced,
            recomputed_evidence=evidence(ds,reduced),semantic_cache_invalidated=True,
            **({'historical_features_held_fixed': True} if fixed_features else {}))
    return dict(target_transaction_id=int(ds.a['transaction_id'][target]),graph_probability=initial,
                final_probability=float(final['logit'].sigmoid()),semantic_delta=float(final['logit'].sigmoid())-initial,
                evidence=evidence(ds,s,base['attention'].cpu().numpy()),interventions=contributions,
                scope='Graph and final deltas reported separately. Changed evidence uses a new verified semantic response when a client is supplied; otherwise falls back to graph prediction with explicit invalidation status.')


def evaluate_structures(ds,ids):
    tx,event=ds.membership; counts={}; cover=[]; trunc=0
    for i in ids:
        s=ds.sample(int(i)); trunc+=int(s['snapshot_truncated'])
        for kind in s['group_kinds']: counts[kind]=counts.get(kind,0)+1
        targets=set(event[np.searchsorted(tx,i,'left'):np.searchsorted(tx,i,'right')].tolist())
        for group in targets:
            visible=set(tx[(event==group)&(ds.history.data['timestamp'][tx]<s['timestamp'])].tolist())
            if len(visible)>=2:
                cover.append(max([len(set(g)&visible)/len(set(g)|visible) for g in s['group_ids']]+[0.]))
    return dict(targets=len(ids),candidate_types=counts,truncated_snapshots=trunc,
                reference_event_target_pairs=len(cover),candidate_reference_jaccard=float(np.mean(cover)) if cover else None,
                note='Candidate overlap with available reference events, not proven group detection accuracy; missing references remain unknown.')
