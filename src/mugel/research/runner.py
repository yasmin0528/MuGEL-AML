"""Two-stage training with frozen backbone, validation-only selection and final test."""
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .data import Dataset
from .model import Model
from .semantic import Client,evidence,select_boundary
from ..evaluation import binary_metrics,choose_threshold
from ..training.losses import TransactionLoss


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def metrics(y,p,threshold,k=100):
    result=binary_metrics(y,p,threshold)
    top=np.argsort(-np.asarray(p),kind='stable')[:min(k,len(y))]
    result.update(precision_at_k=float(np.asarray(y)[top].mean()),k_effective=len(top))
    return result


def run(config,transport=None):
    c=copy.deepcopy(config); run_dir=Path(c['run_dir']); run_dir.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); timeout=c.get('timeout',1800)
    def check():
        if time.monotonic()-started>timeout: raise TimeoutError('Experiment hard timeout')
    seed=c.get('seed',42); torch.manual_seed(seed); random.seed(seed); np.random.seed(seed); torch.set_num_threads(c.get('threads',1))
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(seed)
    ds=Dataset(c['data_dir'],c.get('data',{}))
    ablation=c.get('model',{}).get('ablation','full')
    if ablation=='no_rules':
        ds.options['rules']=False; ds.rules=False
    device=torch.device(c.get('device','cpu'))
    model=Model(**c.get('model',{})).to(device)
    splits={name:np.flatnonzero(ds.a['split']==i) for i,name in enumerate(('train','val','test'))}
    limit=c.get('limit',0)
    for name,ids in splits.items():
        if limit and len(ids)>limit: splits[name]=np.sort(rng.choice(ids,limit,replace=False))
        if len(splits[name])==0: raise ValueError('Empty split: '+name)
    labels=ds.a['y'][splits['train']]
    # Optional training label sparsity, independent of labels. Evaluation untouched.
    fraction=c.get('label_fraction',1.)
    if not 0<fraction<=1: raise ValueError('label_fraction must be in (0,1]')
    train_ids=splits['train']
    if fraction<1: train_ids=np.sort(rng.choice(train_ids,max(1,int(len(train_ids)*fraction)),replace=False))
    ratio=c.get('train_negative_ratio')
    if ratio is not None:
        positive=train_ids[ds.a['y'][train_ids]==1]; negative=train_ids[ds.a['y'][train_ids]==0]
        if ratio<=0: raise ValueError('Negative ratio must be positive')
        train_ids=np.sort(np.r_[positive,rng.choice(negative,min(len(negative),int(len(positive)*ratio)),replace=False)])
    labels=ds.a['y'][train_ids]
    if set(np.unique(labels))!={0,1}: raise ValueError('Training requires both classes; enlarge development sample')
    if set(np.unique(ds.a['y'][splits['val']]))!={0,1}: raise ValueError('Validation requires both classes')
    # Group targets only use labeled training records under sparse supervision.
    allowed_labels=set(train_ids.tolist())
    pos_weight=float((labels==0).sum()/(labels==1).sum())
    criterion=TransactionLoss(pos_weight,c.get('loss','bce')).to(device)
    np.savez(run_dir/'sample_ids.npz',**splits,labeled_train=train_ids)
    source_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    c['provenance']=dict(data_fingerprint=ds.fingerprint,source_sha256=source_hash,
                          torch=str(torch.__version__),numpy=np.__version__,mean=ds.mean.tolist(),std=ds.std.tolist(),
                          development_only=bool(limit or transport or ds.meta.get('synthetic_fixture')),mock_transport=transport is not None)
    write(run_dir/'config.json',c)
    history=[]
    def log(item):
        history.append(item); write(run_dir/'history.json',history); print(json.dumps(item),flush=True)
    @torch.no_grad()
    def predict(ids,scores=None):
        model.eval(); result=[]
        for i in ids:
            check(); result.append(float(model(ds.sample(int(i)),None if scores is None else scores.get(int(i)))['logit'].sigmoid()))
        return np.asarray(result)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c.get('lr',1e-3),weight_decay=c.get('weight_decay',1e-4))
    best=-np.inf
    for epoch in range(c.get('epochs',5)):
        model.train(); total=0.; optimizer.zero_grad(); batch_size=c.get('batch_size',16)
        order=rng.permutation(train_ids)
        for step,i in enumerate(order):
            check(); s=ds.sample(int(i)); out=model(s)
            loss=criterion(out['logit'],torch.tensor(float(ds.a['y'][i]),device=device))
            if ablation!='no_ssl' and c.get('ssl_weight',.1): loss=loss+c.get('ssl_weight',.1)*model.ssl_loss(s)
            if ablation!='no_group_aux' and c.get('group_weight',.1) and out['group_logits'].numel():
                target=ds.group_targets(s)[out['group_indices']].to(device)
                for j,g in enumerate(s['group_ids']):
                    if not set(g.tolist())<=allowed_labels and fraction<1: target[j]=-1
                valid=target>=0
                if valid.any(): loss=loss+c.get('group_weight',.1)*F.binary_cross_entropy_with_logits(out['group_logits'][valid],target[valid])
            if not torch.isfinite(loss): raise ValueError('Nonfinite stage-one loss')
            actual=min(batch_size,len(order)-(step//batch_size)*batch_size)
            (loss/actual).backward(); total+=float(loss.detach())
            if (step+1)%batch_size==0 or step+1==len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True); optimizer.step(); optimizer.zero_grad()
            if (step+1)%c.get('log_every',1000)==0: print(f'stage1 epoch={epoch+1} samples={step+1}/{len(order)}',flush=True)
        val=predict(splits['val']); score=metrics(ds.a['y'][splits['val']],val,.5)['auprc']
        if score>best: best=score; torch.save(model.state_dict(),run_dir/'stage1.pt')
        log(dict(stage=1,epoch=epoch+1,loss=total/len(order),validation_ap=score))
    model.load_state_dict(torch.load(run_dir/'stage1.pt',map_location=device,weights_only=True))
    initial_val=predict(splits['val']); threshold=choose_threshold(ds.a['y'][splits['val']],initial_val)
    c['graph_threshold']=threshold
    semantic=c.get('semantic',{}); enabled=semantic.get('enabled',False) and ablation not in ('no_semantic','mlp','gat','sage')
    client=None; scores={}; semantic_records={}; width=0.
    if enabled:
        client=Client(semantic,semantic.get('cache_dir',str(run_dir/'semantic_cache')),transport)
        fraction_boundary=semantic.get('boundary_fraction',.2)
        if not 0<fraction_boundary<=1: raise ValueError('Invalid boundary fraction')
        width=float(np.quantile(abs(initial_val-threshold),fraction_boundary))
        budget=semantic.get('per_split_budget',100)
        @torch.no_grad()
        def collect(name,ids,prob):
            model.eval(); picked=select_boundary(prob,threshold,width,budget)
            for index in picked:
                check(); i=int(ids[index]); s=ds.sample(i); out=model(s)
                pack=evidence(ds,s,out['attention'].cpu().numpy()); score,detail=client.score(pack)
                semantic_records[str(i)]=dict(split=name,detail=detail)
                if score is not None: scores[i]=score
            write(run_dir/'semantic_records.json',semantic_records); write(run_dir/'semantic_usage.json',client.stats())
        collect('train',train_ids,predict(train_ids)); collect('val',splits['val'],initial_val)
        gate_ids=np.asarray([i for i in train_ids if int(i) in scores])
        if not len(gate_ids): raise ValueError('No verified training semantic responses; stage two cannot be claimed')
        model.freeze_backbone(); optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c.get('gate_lr',1e-3))
        # Baseline fallback is a valid validation candidate; never force a worse semantic checkpoint.
        best=metrics(ds.a['y'][splits['val']],initial_val,.5)['auprc']; best_gate=None
        for epoch in range(c.get('gate_epochs',5)):
            model.train(); losses=[]
            for i in rng.permutation(gate_ids):
                check(); optimizer.zero_grad(); out=model(ds.sample(int(i)),scores[int(i)])
                loss=criterion(out['logit'],torch.tensor(float(ds.a['y'][i]),device=device)); loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5,error_if_nonfinite=True)
                optimizer.step(); losses.append(float(loss.detach()))
            val=predict(splits['val'],scores); score=metrics(ds.a['y'][splits['val']],val,.5)['auprc']
            if score>best: best=score; best_gate=copy.deepcopy(model.state_dict())
            log(dict(stage=2,epoch=epoch+1,loss=float(np.mean(losses)),validation_ap=score))
        gate_selected=best_gate is not None
        if gate_selected: model.load_state_dict(best_gate)
        else: model.load_state_dict(torch.load(run_dir/'stage1.pt',map_location=device,weights_only=True))
        if not gate_selected: scores={}
        # Test is first accessed here, after all model and gate choices.
        base_test=predict(splits['test'])
        if gate_selected: collect('test',splits['test'],base_test)
    else:
        gate_selected=False; base_test=predict(splits['test'])
    val=predict(splits['val'],scores); final_threshold=choose_threshold(ds.a['y'][splits['val']],val)
    test=predict(splits['test'],scores)
    torch.save(dict(state=model.state_dict(),model_config=c.get('model',{}),threshold=final_threshold,
                    semantic_gate_selected=gate_selected,config=c),run_dir/'best.pt')
    np.savez(run_dir/'predictions.npz',val=val,test=test,base_val=initial_val,base_test=base_test,
             y_val=ds.a['y'][splits['val']],y_test=ds.a['y'][splits['test']],
             transaction_id=ds.a['transaction_id'][splits['test']])
    result=dict(development_only=c['provenance']['development_only'],semantic_enabled=enabled,
                gate_selected=gate_selected,boundary_threshold=threshold,boundary_width=width,
                validation=metrics(ds.a['y'][splits['val']],val,final_threshold),
                test=metrics(ds.a['y'][splits['test']],test,final_threshold),
                elapsed_seconds=time.monotonic()-started,semantic_usage=client.stats() if client else {})
    from .explain import explain,evaluate_structures
    explanation_ids=splits['test'][:c.get('explain_count',3)]
    explanation_client=None
    if client and gate_selected and c.get('explanation_semantic_budget',0):
        explanation_config=dict(semantic,budget=c['explanation_semantic_budget'])
        explanation_client=Client(explanation_config,semantic.get('cache_dir',str(run_dir/'semantic_cache')),transport)
    write(run_dir/'explanations.json',[explain(ds,model,int(i),scores.get(int(i)),check,explanation_client) for i in explanation_ids])
    result['explanation_semantic_usage']=explanation_client.stats() if explanation_client else {}
    write(run_dir/'structure_metrics.json',evaluate_structures(ds,explanation_ids))
    if c.get('diagnostic_count',0):
        from .diagnostics import diagnostics
        write(run_dir/'diagnostics.json',diagnostics(ds,model,splits['test'][:c['diagnostic_count']],check))
    write(run_dir/'metrics.json',result); print(json.dumps(result),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); args=p.parse_args()
    c=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    existed=Path(c['run_dir']).exists()
    try: run(c)
    except Exception as exc:
        path=Path(c['run_dir'])
        if path.exists() and not existed: write(path/'failure.json',dict(type=type(exc).__name__,message=str(exc)))
        raise


if __name__=='__main__': main()
