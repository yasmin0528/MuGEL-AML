"""Minimal deterministic stage-one training and held-out evaluation."""
import json
import random
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from ..data.dataset import TransactionDataset
from ..models.model import MuGEL, model_inputs
from ..evaluation import binary_metrics, choose_threshold
from .losses import TransactionLoss


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def select_ids(ds, split, size, seed, train_positives=0):
    ids = np.flatnonzero(ds.arrays['split'] == split)
    rng = np.random.default_rng(seed)
    if size <= 0 or size >= len(ids):
        return ids
    if split == 0 and train_positives:
        pos = ids[ds.arrays['y'][ids] == 1]
        neg = ids[ds.arrays['y'][ids] == 0]
        count = min(train_positives, len(pos), size - 1)
        if size - count > len(neg):
            raise ValueError('Not enough negative training examples')
        return np.sort(np.r_[rng.choice(pos, count, replace=False), rng.choice(neg, size - count, replace=False)])
    # Validation/test selection is independent of labels and model results.
    return np.sort(rng.choice(ids, size, replace=False))


def make_loader(ds, ids, batch_size, seed, shuffle=False):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(Subset(ds, ids.tolist()), batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, generator=generator)


@torch.no_grad()
def predict(model, loader, criterion, device):
    model.eval()
    labels, logits, ids = [], [], []
    total_loss = total = 0
    for batch in loader:
        batch = batch.to(device)
        mask = batch.y_mask
        z = model(**model_inputs(batch))['transaction_logits'][mask]
        y = batch.y[mask]
        total_loss += float(criterion(z, y)) * len(y)
        total += len(y)
        labels.append(y.cpu().numpy())
        logits.append(z.cpu().numpy())
        ids.append(batch.transaction_id[mask].cpu().numpy())
    if not total:
        raise ValueError('Empty evaluation set')
    z = np.concatenate(logits)
    return dict(y=np.concatenate(labels), logits=z,
                probability=torch.from_numpy(z).sigmoid().numpy(),
                transaction_id=np.concatenate(ids), loss=total_loss / total)


def fit(config):
    if config.get('stage') == 2:
        return fit_joint(dict(config))
    config = dict(config)
    seed_everything(config['seed'])
    run = Path(config['run_dir'])
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device(config['device'])
    if device.type != 'cpu' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; use --device cpu')
    ds = TransactionDataset(config['data_dir'], 'all')
    selected = {name: select_ids(ds, i, config[f'{name}_size'], config['seed'] + i,
                                config['train_positives'] if i == 0 else 0)
                for i, name in enumerate(('train', 'val', 'test'))}
    np.savez(run / 'sample_ids.npz', **selected)
    train_y = ds.arrays['y'][selected['train']]
    positive = int((train_y == 1).sum())
    negative = int((train_y == 0).sum())
    if not positive or not negative:
        raise ValueError('Training subset must contain both classes')
    config['pos_weight'] = negative / positive
    config['train_counts'] = dict(positive=positive, negative=negative)
    config['data_config'] = ds.meta['config']
    config['versions'] = dict(torch=str(torch.__version__), numpy=np.__version__,
                              pandas=version('pandas'), pyg=version('torch-geometric'))
    config['stage'] = 1
    (run / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(json.dumps({'train': len(train_y), 'train_positives': positive,
                      'validation': len(selected['val']), 'test': len(selected['test']),
                      'device': str(device), 'seed': config['seed']}, indent=2), flush=True)
    loaders = {name: make_loader(ds, selected[name], config['batch_size'], config['seed'], name == 'train')
               for name in ('train', 'val')}
    model_config = {k: config[k] for k in ('hidden', 'embedding_dim', 'dropout')}
    model = MuGEL(**model_config).to(device)
    criterion = TransactionLoss(config['pos_weight'], config['loss'], config['gamma']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    best_score, best_validation, history = -float('inf'), None, []
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        total_loss = total = 0
        for batch in loaders['train']:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**model_inputs(batch))['transaction_logits'][batch.y_mask]
            loss = criterion(logits, batch.y[batch.y_mask])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(logits)
            total += len(logits)
        print(f'epoch {epoch}: train_loss={total_loss / total:.6f}; validating', flush=True)
        val = predict(model, loaders['val'], criterion, device)
        metrics = binary_metrics(val['y'], val['probability'])
        score = metrics['auprc'] if 0 < metrics['positives'] < metrics['count'] else -val['loss']
        record = dict(epoch=epoch, train_loss=total_loss / total, val_loss=val['loss'], val=metrics)
        history.append(record)
        print(json.dumps(record), flush=True)
        if score > best_score:
            best_score = score
            best_validation = val
            torch.save(dict(model_state=model.state_dict(), model_config=model_config,
                            config=config, best_epoch=epoch), run / 'best.pt')
    checkpoint = torch.load(run / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    val = best_validation
    threshold = choose_threshold(val['y'], val['probability'])
    checkpoint['threshold'] = threshold
    checkpoint['threshold_source'] = 'validation_f1' if len(np.unique(val['y'])) == 2 else 'fixed_0.5_single_class_validation'
    torch.save(checkpoint, run / 'best.pt')
    # The held-out test loader is used only after checkpoint and threshold selection.
    test = predict(model, make_loader(ds, selected['test'], config['batch_size'], config['seed']), criterion, device)
    results = dict(stage=1, smoke=config['smoke'], best_epoch=checkpoint['best_epoch'],
                   threshold_source=checkpoint['threshold_source'],
                   validation=binary_metrics(val['y'], val['probability'], threshold),
                   test=binary_metrics(test['y'], test['probability'], threshold))
    for name, predictions in [('validation', val), ('test', test)]:
        np.savez(run / f'{name}_predictions.npz', **predictions)
    (run / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    (run / 'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2), flush=True)
    return results


def evaluate_checkpoint(checkpoint_path, split='test', full=False):
    path = Path(checkpoint_path)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    config = ckpt['config']
    seed_everything(config['seed'])
    ds = TransactionDataset(config['data_dir'], 'all')
    split_no = ('train', 'val', 'test').index(split)
    if full:
        ids = np.flatnonzero(ds.arrays['split'] == split_no)
    elif 'sample_ids' in ckpt:
        ids = ckpt['sample_ids'][split].cpu().numpy()
    else:
        ids = np.load(path.parent / 'sample_ids.npz')[split]
    model = MuGEL(**ckpt['model_config'])
    model.load_state_dict(ckpt['model_state'])
    if config.get('stage') == 2:
        from ..evaluation import stage2_metrics
        records = joint_predict(model, ds, make_loader(ds, ids, config['batch_size'], config['seed']), 'cpu')
        metrics, _ = stage2_metrics(records, ckpt['thresholds'])
        print(json.dumps(metrics, indent=2))
        return metrics
    criterion = TransactionLoss(config['pos_weight'], config['loss'], config['gamma'])
    pred = predict(model, make_loader(ds, ids, config['batch_size'], config['seed']), criterion, 'cpu')
    metrics = binary_metrics(pred['y'], pred['probability'], ckpt['threshold'])
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def enriched_ids(ds, split, size, positives, seed):
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero(ds.arrays['split'] == split)
    if size == 0 or size >= len(ids):
        return ids
    pos = ids[ds.arrays['y'][ids] == 1]
    neg = ids[ds.arrays['y'][ids] == 0]
    if not 0 < positives < size or len(pos) < positives or len(neg) < size - positives:
        raise ValueError('Requested stratified subset exceeds available classes')
    chosen = []
    if split == 0 and positives >= 2:
        tagged = np.isin(pos, ds.arrays['reference_membership'][0])
        if tagged.any() and (~tagged).any():
            chosen = [rng.choice(pos[tagged]), rng.choice(pos[~tagged])]
    remaining = rng.choice(np.setdiff1d(pos, chosen), positives - len(chosen), replace=False)
    return np.sort(np.r_[np.asarray(chosen, dtype=int), remaining, rng.choice(neg, size - positives, replace=False)]).astype(np.int64)


@torch.no_grad()
def joint_predict(model, ds, loader, device, baseline=None):
    model.eval()
    records = []
    for batch in loader:
        batch = batch.to(device)
        output = model(**model_inputs(batch, 2))
        probabilities = [output[k].sigmoid().cpu().numpy() for k in
                         ('transaction_logits', 'candidate_risk_logits', 'member_logits')]
        base = baseline(**model_inputs(batch))['transaction_logits'].sigmoid().cpu().numpy() if baseline is not None else None
        batch = batch.cpu()
        ng = mg = 0
        for i, count in enumerate(batch.num_candidates.tolist()):
            lo, hi = batch.ptr[i:i + 2].tolist()
            the_target = lo + int(batch.target_mask[lo:hi].nonzero().item())
            target = int(batch.chronological_id[the_target])
            end = int(torch.searchsorted(batch.candidate_membership_index[1], ng + count))
            groups = slice(ng, ng + count)
            members = slice(mg, end)
            nodes = batch.candidate_membership_index[0, members]
            truth = batch.y[the_target:the_target+1].numpy()
            record = dict(tx=(truth, probabilities[0][the_target:the_target+1]), target=target,
                          candidate_risk=(batch.candidate_risk_y[groups].numpy(), probabilities[1][groups]),
                          member=(batch.member_y[members].numpy(), probabilities[2][members]),
                          ids=batch.chronological_id[nodes].numpy(), known_tx=batch.reference_membership_mask[nodes].numpy(),
                          group=batch.candidate_membership_index[1, members].numpy() - ng,
                          status=batch.match_status[groups].numpy(),
                          events={e: ds.events.visible(e, target) for e in ds.events.by_tx.get(target, ())})
            if base is not None:
                record['baseline'] = base[the_target:the_target+1]
            records.append(record)
            ng += count
            mg = end
    return records


def fit_joint(cfg):
    from ..evaluation import stage2_metrics
    from .losses import joint_losses
    seed_everything(cfg['seed'])
    run = Path(cfg['run_dir'])
    run.mkdir(parents=True, exist_ok=True)
    ds = TransactionDataset(cfg['data_dir'], 'all')
    init = torch.load(cfg['init_checkpoint'], map_location='cpu', weights_only=True)
    if init['config']['stage'] != 1 or init['config']['dataset'] != cfg['dataset']:
        raise ValueError('Expected stage-one checkpoint from the same dataset')
    arch = init['model_config']
    device = cfg['device']
    baseline = MuGEL(**arch).to(device).eval()
    baseline.load_state_dict(init['model_state'])
    model = MuGEL(**arch, stage=2).to(device)
    model.encoder.load_state_dict(baseline.encoder.state_dict())
    model.head.load_state_dict(baseline.head.state_dict())
    ids = {key: enriched_ids(ds, i, cfg[key+'_size'], cfg['train_positives'] if i == 0 else cfg['eval_positives'],
                             cfg['seed'] + i) for i, key in enumerate(('train','val','test'))}
    np.savez(run/'sample_ids.npz', **ids)
    labels = ds.arrays['y'][ids['train']]
    cfg['pos_weight'] = float((labels == 0).sum() / (labels == 1).sum())
    cfg['data_config'] = ds.meta['config']
    cfg['model_config'] = arch
    cfg['versions'] = dict(torch=str(torch.__version__), numpy=np.__version__,
                           pandas=version('pandas'), pyg=version('torch-geometric'))
    (run/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf8')
    criterion = TransactionLoss(cfg['pos_weight'],cfg['loss'],cfg['gamma']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    loaders = {k:make_loader(ds,v,cfg['batch_size'],cfg['seed'],k=='train') for k,v in ids.items()}
    best = -float('inf')
    history = []
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        sums, counts, grads = np.zeros(3), np.zeros(3,dtype=int), np.zeros(3,dtype=bool)
        for b in loaders['train']:
            b = b.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(**model_inputs(b,2))
            losses = joint_losses(out,b,criterion)
            (losses[0]+cfg['risk_weight']*losses[1]+cfg['member_weight']*losses[2]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            grads |= [any(p.grad is not None and p.grad.abs().sum().item()>0 for p in head.parameters())
                      for head in (model.head, model.group.risk, model.group.member)]
            optimizer.step()
            sums += [x.detach().item() for x in losses]
            counts += [int(x.sum()) for x in (b.y_mask,b.candidate_risk_mask,b.member_mask)]
        val = joint_predict(model,ds,loaders['val'],device,baseline if epoch==1 else None)
        if epoch == 1:
            y_val = np.concatenate([r['tx'][0] for r in val])
            base_val = np.concatenate([r['baseline'] for r in val])
            base_threshold = choose_threshold(y_val,base_val)
        vm, thresholds = stage2_metrics(val)
        score = vm['tx_auprc'] if vm['tx_auprc'] is not None else -float(np.mean(sums))
        entry = dict(epoch=epoch, mean_batch_losses=dict(zip(('tx','risk','member'),(sums/len(loaders['train'])).tolist())),
                     valid_counts=counts.tolist(), gradient_seen=grads.tolist(), validation=vm)
        history.append(entry)
        print('epoch',epoch,'losses',entry['mean_batch_losses'],'valid',counts,'grad',grads,'val AP',score,flush=True)
        if score>best:
            best=score
            best_val=vm
            torch.save(dict(config=cfg,model_config=dict(**arch,stage=2),model_state=model.state_dict(),
                            best_epoch=epoch,thresholds=thresholds,baseline_threshold=base_threshold,
                            sample_ids={k:torch.from_numpy(v) for k,v in ids.items()},
                            loss_weights=[1.,cfg['risk_weight'],cfg['member_weight']]),run/'best.pt')
    ck=torch.load(run/'best.pt',map_location=device,weights_only=True)
    model.load_state_dict(ck['model_state'])
    records=joint_predict(model,ds,loaders['test'],device,baseline)
    test,_=stage2_metrics(records,ck['thresholds'])
    baseline_test=binary_metrics(np.concatenate([r['tx'][0] for r in records]),
                                 np.concatenate([r['baseline'] for r in records]),base_threshold)
    results=dict(best_epoch=ck['best_epoch'],validation=best_val,test=test,baseline_test=baseline_test,
                 baseline_validation=binary_metrics(y_val,base_val,base_threshold))
    for filename,data in [('history',history),('metrics',results)]:
        (run/(filename+'.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps(results,indent=2),flush=True)
    return results
