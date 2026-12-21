"""Fit and evaluate an evidence-verified gate on a frozen account GNN."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..data.dataset import Dataset
from ..evaluation.metrics import choose_threshold, transaction_metrics
from ..llm.client import Client, load_api_key
from ..llm.prompts import COMPACT_VERSION
from ..models.model import MuGELAML
from ..models.semantic import evidence
from .checkpoint import load_checkpoint, save_atomic
from .progress import Progress
from .trainer import write


def select_targets(ids, probability, threshold, budget, sample, seed):
    """Alternate above/below threshold and high-ranked rows, balancing evidence types."""
    rng = np.random.default_rng(seed)
    pool = rng.permutation(len(ids))
    p = probability[pool]
    above, below = pool[p >= threshold], pool[p < threshold]
    bands = (pool[np.argsort(-p, kind='stable')],
             above[np.argsort(probability[above]-threshold, kind='stable')],
             below[np.argsort(threshold-probability[below], kind='stable')],
             pool)
    # Inspect a bounded shortlist per band, then round-robin over evidence types.
    groups = defaultdict(list)
    for band, order in enumerate(bands):
        for j in order[:4*budget]:
            row = int(ids[j])
            kinds = sample(row)['group_kinds']
            kind = 'path' if any(k in ('chain', 'cycle') for k in kinds) else 'group' if kinds else 'history'
            groups[band, kind].append(row)
    iterators = [iter(groups[key]) for key in sorted(groups)]
    picked = {}
    while iterators and len(picked) < budget:
        remaining = []
        for it in iterators:
            for row in it:
                if row not in picked:
                    picked[row] = None
                    remaining.append(it)
                    break
            if len(picked) == budget:
                break
        iterators = remaining
    return list(picked)


def coverage(records, scores, labels):
    statuses = Counter(r['status'] for r in records.values())
    n = len(records)
    positives = sum(int(labels[i]) for i in scores)
    return dict(requested=n, parsed_rate=sum(bool(r.get('parsed')) for r in records.values())/max(n,1),
                valid_rate=len(scores)/max(n,1), abstain_rate=statuses['insufficient']/max(n,1),
                valid=len(scores), positives=positives, negatives=len(scores)-positives,
                seconds=sum(r.get('seconds') or 0 for r in records.values()), statuses=dict(statuses))


def enough(report):
    return report['valid'] >= 64 and min(report['positives'], report['negatives']) >= 5


def evaluate(y, scores, threshold):
    return transaction_metrics(y, scores, threshold, f1_average='macro')


def frozen_stage(checkpoint_path, config, phase, transport=None):
    path = Path(checkpoint_path)
    ckpt = load_checkpoint(path)
    original = ckpt['config']
    if original.get('limit') or (phase != 'test' and ckpt.get('semantic_gate_selected')):
        raise ValueError('Use a full-split GNN checkpoint for initial semantic scoring')
    out = Path(config['run_dir'])
    options = {**original.get('data', {}), **config.get('data', {})}
    ds = Dataset(config.get('data_dir', original['data_dir']), options)
    if ds.meta['dataset'] != original['dataset']:
        raise ValueError('Semantic data does not match the checkpoint dataset')
    if 'model_feature_names' in original and list(ds.model_feature_names) != original['model_feature_names']:
        raise ValueError('Semantic model feature columns differ from the checkpoint')
    if phase != 'pilot' and ds.fingerprint != original['provenance']['data_fingerprint']:
        raise ValueError('Semantic fitting/evaluation requires the original prepared data and graph options')
    device = torch.device(config.get('device', original.get('device', 'cpu')))
    torch.set_num_threads(config.get('threads', original.get('threads', 1)))
    seed = original.get('seed', 42)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = MuGELAML(**ckpt['model_config']).to(device).eval()
    model.load_state_dict(ckpt['state'])
    if model.ablation == 'no_rules':
        ds.rules = False
    selected_gate = ckpt.get('semantic_gate_selected', False)
    semantic = config['semantic'] if phase != 'test' else ckpt.get('semantic_config')
    protocol = {k:(semantic or {}).get(k) for k in
                ('backend','model','base_url','max_tokens','temperature','reasoning_effort')}
    protocol['evidence_schema'] = COMPACT_VERSION
    if phase == 'fit':
        pilot = json.loads(Path(config['pilot_metrics']).read_text(encoding='utf-8'))
        if not pilot['passed'] or pilot['dataset'] != ds.meta['dataset'] or pilot['protocol'] != protocol:
            raise ValueError('Semantic fitting requires a passing pilot for this dataset and provider configuration')
    if phase != 'test' or selected_gate:
        if semantic is None:
            raise ValueError('A selected gate requires its frozen semantic configuration')
        if not transport:
            load_api_key(semantic)
    out.mkdir(parents=True, exist_ok=False)
    progress = Progress(out/'progress.log', 1000, 60)
    client = None
    if phase != 'test' or selected_gate:
        client = Client({**semantic, 'budget': 30 if phase == 'pilot' else 1024 if phase == 'fit' else 512},
                        semantic.get('cache_dir', out/'semantic_cache'), transport)
    y = ds.a['y']
    records = {}

    @torch.no_grad()
    def predict(ids, name):
        update = progress.start(name, len(ids))
        scores = np.empty(len(ids), np.float64)
        for j, i in enumerate(ids, 1):
            scores[j-1] = float(model(ds.sample(int(i)))['initial'].sigmoid())
            update(j)
        return scores

    @torch.no_grad()
    def collect(split, ids, prob, threshold, budget, fixed_ids=None):
        selected = select_targets(ids, prob, threshold, budget, ds.sample, seed) if fixed_ids is None else fixed_ids
        dump = out/f'{split}_selected_ids.npy'
        np.save(dump, selected)
        scores = {}
        update = progress.start('semantic_requests', len(selected), split=split)
        with (out/f'{split}_requests.jsonl').open('w', encoding='utf-8') as stream:
            for count, i in enumerate(selected, 1):
                snap = ds.sample(i)
                graph = model(snap)
                pack = evidence(ds, snap, graph['attention'].cpu().numpy(), compact=True)
                score, detail = client.score(pack)
                records[str(i)] = dict(split=split, detail=detail)
                stream.write(json.dumps(dict(row_id=i, detail=detail), ensure_ascii=False)+'\n')
                stream.flush()
                if score is not None:
                    scores[i] = score
                update(count, force=True, status=detail['status'], verified=len(scores))
        return scores, coverage({k:v['detail'] for k,v in records.items() if v['split']==split}, scores, y)

    @torch.no_grad()
    def fuse(ids, base, scores):
        result = base.copy()
        rows = np.fromiter(scores, dtype=np.int64)
        indices = np.searchsorted(ids, rows)
        for i, j in zip(rows, indices):
            result[j] = float(model(ds.sample(int(i)), scores[int(i)])['logit'].sigmoid())
        return result, indices

    base_threshold = ckpt.get('semantic_base_threshold', ckpt['threshold'])
    if phase == 'fit':
        val = np.flatnonzero(ds.a['split']==1)
        with np.load(path.parent/'validation_predictions.npz') as saved:
            if (not np.array_equal(saved['row_id'],val) or not np.array_equal(saved['y'],y[val])
                    or not np.array_equal(saved['transaction_id'], ds.a['transaction_id'][val])):
                raise ValueError('Need saved predictions for the complete checkpoint validation split')
            val_p = saved['score']
        if choose_threshold(y[val],val_p,'macro') != base_threshold:
            raise ValueError('Saved validation predictions do not match the frozen cutoff')
    if phase in ('pilot', 'fit'):
        epoch = int(original.get('semantic_train_epoch', 1))
        history = path.parent/'history.json'
        if history.exists():
            graph = [r for r in json.loads(history.read_text(encoding='utf-8')) if r['stage'] == 1]
            if graph:
                epoch = max(graph, key=lambda r:(r['validation_ap'], r.get('validation_f1', -1)))['epoch']
        train_path = path.parent/f'train_draw_epoch_{epoch}.npy'
        train = np.unique(np.load(train_path))
        if not len(train) or train[0] < 0 or train[-1] >= len(y) or np.any(ds.a['split'][train] != 0):
            raise ValueError('Semantic training pool must consist of valid sampled training rows')
        if phase == 'pilot':
            train = np.sort(np.random.default_rng(seed).choice(train, min(1024,len(train)), replace=False))
        fixed_ids = None
        if phase == 'pilot' and config.get('pilot_ids'):
            fixed_ids = np.load(config['pilot_ids']).tolist()
            if len(fixed_ids) != 30 or len(set(fixed_ids)) != 30 or not np.isin(fixed_ids, train).all():
                raise ValueError('Pilot replay requires the 30 saved ranking-pool rows in their original order')
        train_p = predict(train, 'semantic_rank_train') if fixed_ids is None else None
        train_scores, train_report = collect('train', train, train_p, base_threshold,
                                             30 if phase == 'pilot' else 512, fixed_ids)
        if phase == 'pilot':
            result = dict(dataset=ds.meta['dataset'], protocol=protocol, train=train_report, passed=train_report['requested']==30
                          and train_report['parsed_rate']>=.90 and train_report['valid_rate']>=.70)
        else:
            val_scores, val_report = collect('val', val, val_p, base_threshold, 512)
            base = evaluate(y[val],val_p,base_threshold)
            best, best_state, best_p, threshold = base, None, val_p, base_threshold
            status = ('insufficient_training_coverage' if not enough(train_report) else
                      'insufficient_validation_coverage' if not enough(val_report) else 'no_validation_gain')
            covered = None
            gate_history = []
            if status == 'no_validation_gain':
                model.freeze_backbone()
                optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-3)
                rng = np.random.default_rng(seed)
                for epoch in range(1,3):
                    for i in rng.permutation(list(train_scores)):
                        optimizer.zero_grad()
                        logits = model(ds.sample(int(i)),train_scores[int(i)])['logit']
                        F.binary_cross_entropy_with_logits(logits,logits.new_tensor(float(y[i]))).backward()
                        optimizer.step()
                    prob, ix = fuse(val,val_p,val_scores)
                    cut = choose_threshold(y[val],prob,'macro')
                    candidate = evaluate(y[val],prob,cut)
                    paired = dict(base=evaluate(y[val[ix]],val_p[ix],base_threshold),
                                  fused=evaluate(y[val[ix]],prob[ix],cut))
                    gate_history.append(dict(epoch=epoch,validation=candidate,covered=paired))
                    if candidate['auprc'] > best['auprc'] and candidate['f1'] >= base['f1']:
                        best, best_p, threshold, covered = candidate, prob, cut, paired
                        best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                        status = 'selected'
            ckpt.update(semantic_gate_selected=best_state is not None, threshold=threshold,
                        semantic_base_threshold=base_threshold, semantic_config=semantic)
            if best_state is not None:
                ckpt['state'] = best_state
            save_atomic(ckpt,out/'best.pt')
            np.savez(out/'validation_predictions.npz', row_id=val, transaction_id=ds.a['transaction_id'][val],
                     y=y[val], score=best_p, base_score=val_p)
            result = dict(status=status, train_coverage=train_report, validation_coverage=val_report,
                          base_validation=base, validation=best, covered=covered, gate_history=gate_history)
    else:
        test = np.flatnonzero(ds.a['split']==2)
        base = predict(test,'graph_test')
        scores, report = ({}, {})
        if selected_gate:
            scores, report = collect('test',test,base,base_threshold,512)
        final, _ = fuse(test,base,scores)
        result = dict(base_test=evaluate(y[test],base,base_threshold),
                      test=evaluate(y[test],final,ckpt['threshold']), coverage=report,
                      semantic_gate_selected=selected_gate,
                      validation_run=str(path.parent.resolve()))
        result['goal_met'] = result['test']['auprc'] > .80 and result['test']['f1'] > .90
        save_atomic(ckpt,out/'best.pt')
        np.savez(out/'test_predictions.npz', row_id=test, transaction_id=ds.a['transaction_id'][test],
                 y=y[test], score=final, base_score=base)
    write(out/'semantic_records.json',records)
    write(out/'metrics.json',dict(result,usage=client.stats() if client else {}))
    progress.event('run',state='complete',metrics='metrics.json')
    return result
