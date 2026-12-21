"""Two-stage training with frozen backbone, validation-only selection and final test."""
import copy
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ..data.dataset import Dataset
from ..models.model import MuGELAML
from ..llm.client import Client, load_api_key
from ..models.semantic import evidence,select_boundary
from ..data.sampling import SamplingConfig, TargetSampler
from ..evaluation.metrics import choose_threshold, transaction_metrics as metrics
from .losses import TransactionLoss
from .checkpoint import load_checkpoint, save_atomic
from .progress import Progress


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def run(config,transport=None):
    c=copy.deepcopy(config); run_dir=Path(c['run_dir']); run_dir.mkdir(parents=True,exist_ok=False)
    progress = Progress(run_dir/'progress.log', c.get('log_every',1000), c.get('progress_interval_seconds',60))
    semantic = c.get('semantic',{})
    ablation = c.get('model',{}).get('ablation','full')
    enabled = semantic.get('enabled',False) and ablation not in ('no_semantic','mlp','gat','sage')
    validation_only = c.get('validation_only', False)
    if validation_only and enabled:
        raise ValueError('Validation-only training requires semantic processing disabled')
    if enabled and semantic.get('backend') in ('tongji', 'soleapi') and transport is None:
        load_api_key(semantic)  # Catch missing credentials before an expensive graph run.
    progress.event('data_load',state='start')
    started=time.monotonic(); timeout=c.get('timeout',1800)
    def check():
        if time.monotonic()-started>timeout: raise TimeoutError('Experiment hard timeout')
    seed=c.get('seed',42); torch.manual_seed(seed); random.seed(seed); np.random.seed(seed); torch.set_num_threads(c.get('threads',1))
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(seed)
    ds=Dataset(c['data_dir'],c.get('data',{}))
    if c.get('model', {}).get('feature_residual') and ds.features is None:
        raise ValueError('Feature residual requires data.feature_dir')
    if c.get('model', {}).get('feature_residual'):
        dim = len(ds.model_feature_names)
        if c['model'].get('feature_dim', dim) != dim:
            raise ValueError('Configured feature_dim differs from the validated model features')
        c['model']['feature_dim'] = dim
        c['model_feature_names'] = list(ds.model_feature_names)
    if ablation=='no_rules':
        ds.options['rules']=False; ds.rules=False
    device=torch.device(c.get('device','cpu'))
    model=MuGELAML(**c.get('model',{})).to(device)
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
    sampler = None
    if c.get('sampling') is not None:
        if limit or ratio is not None or ds.features is None:
            raise ValueError('Sampling requires data.feature_dir, limit=0 and no train_negative_ratio')
        sc = SamplingConfig(**{'seed': seed, **c['sampling']})
        arrays = dict(ds.a, reference_membership=ds.membership)
        oof_scores = None
        if sc.paysim_type_sampling:
            path = c.get('sampling_oof')
            if not path:
                raise ValueError('Type sampling requires sampling_oof')
            arrays['transaction_type'] = np.load(ds.folder/'transaction_type.npy', mmap_mode='r')
            with np.load(path, allow_pickle=False) as oof:
                if (str(oof['data_identity']) != ds.features.metadata['data_identity']
                        or str(oof['feature_profile']) != ds.features.metadata['feature_profile']
                        or not np.array_equal(oof['ids'], train_ids)):
                    raise ValueError('Out-of-fold scores do not match the training pool')
                oof_scores = oof['scores']
            c['sampling_oof_sha256'] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        sampler = TargetSampler(train_ids, arrays, ds.features, ds.meta, sc, oof_scores=oof_scores)
        c['sampling'] = vars(sc)
        c['sampling_feature_manifest'] = ds.features.metadata
    if ratio is not None:
        positive=train_ids[ds.a['y'][train_ids]==1]; negative=train_ids[ds.a['y'][train_ids]==0]
        if ratio<=0: raise ValueError('Negative ratio must be positive')
        train_ids=np.sort(np.r_[positive,rng.choice(negative,min(len(negative),int(len(positive)*ratio)),replace=False)])
    labels=ds.a['y'][train_ids]
    if set(np.unique(labels))!={0,1}: raise ValueError('Training requires both classes; enlarge development sample')
    if set(np.unique(ds.a['y'][splits['val']]))!={0,1}: raise ValueError('Validation requires both classes')
    progress.event('data_load',state='complete',train=len(train_ids),val=len(splits['val']),test=len(splits['test']))
    # Group targets only use labeled training records under sparse supervision.
    allowed_labels = None
    if fraction < 1:
        allowed_labels = np.zeros(len(ds.a['y']), dtype=bool)
        allowed_labels[train_ids] = True
    pos_weight = c.get('pos_weight')
    if pos_weight is None:
        pos_weight = 1. if sampler else float((labels==0).sum()/(labels==1).sum())
    c['pos_weight'] = pos_weight
    c['focal_gamma'] = c.get('focal_gamma', 2.)
    criterion=TransactionLoss(pos_weight,c.get('loss','bce'),c['focal_gamma']).to(device)
    np.savez(run_dir/'sample_ids.npz',**splits,labeled_train=train_ids)
    package = Path(__file__).resolve().parents[1]
    source_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(package.rglob('*.py')))).hexdigest()
    try:
        git_commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=package,stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    c['provenance']=dict(data_fingerprint=ds.fingerprint,source_sha256=source_hash,
                          git_commit=git_commit,
                          torch=str(torch.__version__),numpy=np.__version__,mean=ds.mean.tolist(),std=ds.std.tolist(),
                          development_only=bool(limit or transport or ds.meta.get('synthetic_fixture')),mock_transport=transport is not None)
    write(run_dir/'config.json',c)
    history=[]
    def log(item):
        history.append(item); write(run_dir/'history.json',history); print(json.dumps(item),flush=True)
        with (run_dir/'train.log').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(item)+'\n')
    @torch.no_grad()
    def predict(ids,phase,scores=None,baseline=None,**fields):
        update = progress.start(phase,len(ids),**fields)
        model.eval(); result=[]
        if baseline is not None:
            result = np.array(baseline, copy=True)
            for j, i in enumerate(ids):
                if int(i) in scores:
                    check(); result[j] = float(model(ds.sample(int(i)),scores[int(i)])['logit'].sigmoid())
                update(j+1)
            return result
        for step,i in enumerate(ids,1):
            check(); result.append(float(model(ds.sample(int(i)),None if scores is None else scores.get(int(i)))['logit'].sigmoid()))
            update(step)
        return np.asarray(result)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c.get('lr',1e-3),weight_decay=c.get('weight_decay',1e-4))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,**c['scheduler']) if c.get('scheduler') else None
    best=-np.inf; best_f1=-np.inf; best_epoch=0; start_epoch=0; best_validation=None
    if c.get('resume_checkpoint'):
        resume = load_checkpoint(c['resume_checkpoint'],device)
        stable = ('seed','data','model','sampling','limit','label_fraction','train_negative_ratio',
                  'lr','weight_decay','batch_size','loss','pos_weight','focal_gamma',
                  'ssl_weight','group_weight','scheduler','early_stopping_patience',
                  'validation_only','sampling_oof_sha256')
        if (resume['fingerprint'] != ds.fingerprint or resume['source_hash'] != source_hash
                or any(resume['config'].get(key)!=c.get(key) for key in stable)):
            raise ValueError('Resume requires identical graph training inputs, code and hyperparameters')
        model.load_state_dict(resume['state']); optimizer.load_state_dict(resume['optimizer'])
        if scheduler:
            scheduler.load_state_dict(resume['scheduler'])
        rng.bit_generator.state = resume['rng']
        torch.random.set_rng_state(resume['torch_rng'].cpu())
        if resume.get('cuda_rng') is not None and device.type == 'cuda':
            torch.cuda.set_rng_state_all([value.cpu() for value in resume['cuda_rng']])
        best,best_epoch,start_epoch = resume['best'],resume['best_epoch'],resume['next_epoch']
        history = resume['history']
        best_f1 = resume.get('best_f1', -np.inf)
        write(run_dir/'history.json',history)
        torch.save(resume['best_state'],run_dir/'stage1.pt')
        progress.event('resume',next_epoch=start_epoch+1,best_epoch=best_epoch+1)
    for epoch in range(start_epoch,c.get('epochs',5)):
        model.train(); total=0.; optimizer.zero_grad(); batch_size=c.get('batch_size',16)
        order=sampler.draw(epoch) if sampler else rng.permutation(train_ids)
        if sampler:
            np.save(run_dir / f'train_draw_epoch_{epoch+1}.npy', order)
        update = progress.start('graph_train',len(order),epoch=epoch+1)
        for step,i in enumerate(order):
            check(); s=ds.sample(int(i)); out=model(s)
            loss=criterion(out['logit'],torch.tensor(float(ds.a['y'][i]),device=device))
            if ablation!='no_ssl' and c.get('ssl_weight',.1): loss=loss+c.get('ssl_weight',.1)*model.ssl_loss(s)
            if ablation!='no_group_aux' and c.get('group_weight',.1) and out['group_logits'].numel():
                target=ds.group_targets(s)[out['group_indices']].to(device)
                if allowed_labels is not None:
                    for j, g in enumerate(s['group_ids']):
                        if not allowed_labels[g].all():
                            target[j] = -1
                valid=target>=0
                if valid.any(): loss=loss+c.get('group_weight',.1)*F.binary_cross_entropy_with_logits(out['group_logits'][valid],target[valid])
            if not torch.isfinite(loss): raise ValueError('Nonfinite stage-one loss')
            actual=min(batch_size,len(order)-(step//batch_size)*batch_size)
            (loss/actual).backward(); total+=float(loss.detach())
            if (step+1)%batch_size==0 or step+1==len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True); optimizer.step(); optimizer.zero_grad()
            update(step+1)
        val=predict(splits['val'],'graph_validation',epoch=epoch+1)
        val_y = ds.a['y'][splits['val']]
        average = c.get('f1_average','binary')
        val_threshold = choose_threshold(val_y, val, average)
        validation = metrics(val_y, val, val_threshold, f1_average=average)
        score = validation['auprc']
        if (score, validation['f1']) > (best, best_f1):
            best=score; best_f1=validation['f1']; best_epoch=epoch; best_validation=val
            torch.save(model.state_dict(),run_dir/'stage1.pt')
            progress.event('graph_checkpoint',epoch=epoch+1,validation_ap=f'{score:.6f}')
        log(dict(stage=1,epoch=epoch+1,loss=total/len(order),validation_ap=score,
                 validation_f1=validation['f1'], validation_threshold=val_threshold,
                 validation_precision=validation['precision'], validation_recall=validation['recall']))
        if scheduler:
            scheduler.step()
        if c.get('save_resume') or c.get('resume_checkpoint'):
            save_atomic(dict(state=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict() if scheduler else None,rng=rng.bit_generator.state,
                torch_rng=torch.random.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
                best=best,best_f1=best_f1,best_epoch=best_epoch,next_epoch=epoch+1,history=history,config=c,
                fingerprint=ds.fingerprint,source_hash=source_hash,best_state=load_checkpoint(run_dir/'stage1.pt',device)),run_dir/'last_graph.pt')
        if c.get('early_stopping_patience') and epoch-best_epoch >= c['early_stopping_patience']:
            break
    model.load_state_dict(load_checkpoint(run_dir/'stage1.pt',device))
    f1_average = c.get('f1_average','binary')
    initial_val=best_validation if best_validation is not None else predict(splits['val'],'graph_validation_reload')
    threshold=choose_threshold(ds.a['y'][splits['val']],initial_val,f1_average)
    c['graph_threshold']=threshold
    if validation_only:
        from ..evaluation.paysim import report, save_evaluation
        val_ids = splits['val']
        labels = ds.a['y'][val_ids]
        result = metrics(labels, initial_val, threshold, f1_average=f1_average)
        if c.get('data', {}).get('feature_profile') == 'paysim_no_balance':
            codes = np.load(ds.folder/'transaction_type.npy', mmap_mode='r')[val_ids]
            result = report(labels, initial_val, threshold, codes, ds.meta['transaction_types'])
        save_atomic(dict(state=model.state_dict(), model_config=c.get('model', {}), threshold=threshold,
                         semantic_gate_selected=False, config=c), run_dir/'best.pt')
        save_evaluation(run_dir, 'validation', val_ids, ds.a['transaction_id'][val_ids],
                        labels, initial_val, result)
        result = dict(validation=result, best_epoch=best_epoch+1,
                      development_only=c['provenance']['development_only'],
                      elapsed_seconds=time.monotonic()-started)
        write(run_dir/'metrics.json', result)
        progress.event('run', state='complete', metrics='metrics.json')
        return result
    client=None; scores={}; semantic_records={}; width=0.; gate_status='disabled'
    if enabled:
        client=Client(semantic,semantic.get('cache_dir',str(run_dir/'semantic_cache')),transport)
        fraction_boundary=semantic.get('boundary_fraction',.2)
        if not 0<fraction_boundary<=1: raise ValueError('Invalid boundary fraction')
        width=float(np.quantile(abs(initial_val-threshold),fraction_boundary))
        budget=semantic.get('per_split_budget',100)
        @torch.no_grad()
        def collect(name,ids,prob):
            model.eval(); picked=select_boundary(prob,threshold,width,budget)
            update = progress.start('semantic_requests',len(picked),split=name)
            verified = 0
            for step,index in enumerate(picked,1):
                check(); i=int(ids[index]); s=ds.sample(i); out=model(s)
                pack=evidence(ds,s,out['attention'].cpu().numpy())
                progress.event('semantic_request',state='start',split=name,request=step,total=len(picked))
                try:
                    score,detail=client.score(pack)
                except OSError as exc:
                    if semantic.get('request_error_policy') != 'graph':
                        raise
                    score,detail=None,dict(status='request_error',error_type=type(exc).__name__)
                semantic_records[str(i)]=dict(split=name,detail=detail)
                if score is not None:
                    scores[i]=score
                    verified += 1
                update(step,force=True,status=detail['status'],verified=verified,
                       calls=client.calls,cache_hits=client.hits)
            write(run_dir/'semantic_records.json',semantic_records); write(run_dir/'semantic_usage.json',client.stats())
        gate_pool = np.unique(sampler.draw(best_epoch)) if sampler else train_ids
        collect('train',gate_pool,predict(gate_pool,'semantic_rank_train')); collect('val',splits['val'],initial_val)
        gate_ids=np.asarray([i for i in gate_pool if int(i) in scores])
        if not len(gate_ids) and semantic.get('empty_gate_policy','error') != 'graph':
            raise ValueError('No verified training semantic responses; stage two cannot be claimed')
        if len(gate_ids):
            model.freeze_backbone(); optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c.get('gate_lr',1e-3))
        # Baseline fallback is a valid validation candidate; never force a worse semantic checkpoint.
        best=metrics(ds.a['y'][splits['val']],initial_val,.5)['auprc']; best_gate=None
        for epoch in range(c.get('gate_epochs',5) if len(gate_ids) else 0):
            model.train(); losses=[]
            update = progress.start('gate_train',len(gate_ids),epoch=epoch+1)
            for step,i in enumerate(rng.permutation(gate_ids),1):
                check(); optimizer.zero_grad(); out=model(ds.sample(int(i)),scores[int(i)])
                loss=criterion(out['logit'],torch.tensor(float(ds.a['y'][i]),device=device)); loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5,error_if_nonfinite=True)
                optimizer.step(); losses.append(float(loss.detach()))
                update(step)
            val=predict(splits['val'],'gate_validation',scores,baseline=initial_val,epoch=epoch+1)
            score=metrics(ds.a['y'][splits['val']],val,.5)['auprc']
            if score>best: best=score; best_gate=copy.deepcopy(model.state_dict())
            log(dict(stage=2,epoch=epoch+1,loss=float(np.mean(losses)),validation_ap=score))
        gate_selected=best_gate is not None
        gate_status = 'selected' if gate_selected else 'no_validation_gain' if len(gate_ids) else 'no_verified_training_scores'
        progress.event('gate_selection',status=gate_status)
        if gate_selected: model.load_state_dict(best_gate)
        else: model.load_state_dict(load_checkpoint(run_dir/'stage1.pt',device))
        if not gate_selected: scores={}
        # Test is first accessed here, after all model and gate choices.
        base_test=predict(splits['test'],'graph_test')
        if gate_selected: collect('test',splits['test'],base_test)
    else:
        gate_selected=False; base_test=predict(splits['test'],'graph_test')
    val = predict(splits['val'],'final_validation',scores,baseline=initial_val) if gate_selected else initial_val
    final_threshold=choose_threshold(ds.a['y'][splits['val']],val,f1_average)
    test = predict(splits['test'],'final_test',scores,baseline=base_test) if gate_selected else base_test
    progress.event('save_predictions',state='start')
    torch.save(dict(state=model.state_dict(),model_config=c.get('model',{}),threshold=final_threshold,
                    semantic_gate_selected=gate_selected,config=c),run_dir/'best.pt')
    np.savez(run_dir/'predictions.npz',val=val,test=test,base_val=initial_val,base_test=base_test,
             y_val=ds.a['y'][splits['val']],y_test=ds.a['y'][splits['test']],
             transaction_id=ds.a['transaction_id'][splits['test']])
    progress.event('save_predictions',state='complete')
    result=dict(development_only=c['provenance']['development_only'],semantic_enabled=enabled,
                gate_selected=gate_selected,boundary_threshold=threshold,boundary_width=width,
                validation=metrics(ds.a['y'][splits['val']],val,final_threshold,f1_average=f1_average),
                test=metrics(ds.a['y'][splits['test']],test,final_threshold,f1_average=f1_average),
                elapsed_seconds=time.monotonic()-started,semantic_usage=client.stats() if client else {})
    if 'f1_average' in c:
        result.update(gate_status=gate_status, base_test=metrics(ds.a['y'][splits['test']],base_test,threshold,
                      f1_average=f1_average), train_targets=len(train_ids))
    from ..evaluation.explain import explain,evaluate_structures
    explanation_ids=splits['test'][:c.get('explain_count',3)]
    explanation_client=None
    if client and gate_selected and c.get('explanation_semantic_budget',0):
        explanation_config=dict(semantic,budget=c['explanation_semantic_budget'])
        explanation_client=Client(explanation_config,semantic.get('cache_dir',str(run_dir/'semantic_cache')),transport)
    update = progress.start('explanations',len(explanation_ids))
    explanations = []
    for step,i in enumerate(explanation_ids,1):
        explanations.append(explain(ds,model,int(i),scores.get(int(i)),check,explanation_client))
        update(step)
    write(run_dir/'explanations.json',explanations)
    result['explanation_semantic_usage']=explanation_client.stats() if explanation_client else {}
    write(run_dir/'structure_metrics.json',evaluate_structures(ds,explanation_ids))
    if c.get('diagnostic_count',0):
        from ..evaluation.diagnostics import diagnostics
        progress.event('diagnostics',state='start')
        write(run_dir/'diagnostics.json',diagnostics(ds,model,splits['test'][:c['diagnostic_count']],check))
        progress.event('diagnostics',state='complete')
    write(run_dir/'metrics.json',result); print(json.dumps(result),flush=True)
    progress.event('run',state='complete',metrics='metrics.json')
    return result


class Trainer:
    """Official trainer entry point with run-scoped failure reporting."""

    def __init__(self, config):
        self.config = config

    def fit(self, transport=None):
        path = Path(self.config['run_dir'])
        existed = path.exists()
        try:
            return run(self.config, transport)
        except Exception as exc:
            if path.exists() and not existed:
                write(path/'failure.json',dict(type=type(exc).__name__,message=str(exc)))
            raise
