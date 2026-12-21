"""Select boundary transactions, pack causal evidence and verify citations."""
import numpy as np
from ..llm.prompts import COMPACT_VERSION, PROMPT_VERSION


def record(ds,i):
    d=ds.history.data
    return dict(transaction_id=int(ds.a['transaction_id'][i]),src=int(d['src'][i]),dst=int(d['dst'][i]),
                timestamp=int(d['timestamp'][i]),amount=float(d['amount'][i,0]),
                received=float(d['amount'][i,1]),paid_currency=int(d['currency_paid'][i]),
                received_currency=int(d['currency_received'][i]))


def evidence(ds,s,attention=None,*,compact=False):
    order=np.argsort(-np.asarray(attention)) if attention is not None and len(attention) else np.arange(len(s['groups']))
    candidates=[dict(kind=s['group_kinds'][i],transactions=[int(ds.a['transaction_id'][j]) for j in s['group_ids'][i]],
                     features=s['group_features'][i].tolist()) for i in order]
    ids=sorted(set([s['target']]+s['evidence_ids'].tolist()))
    if compact:
        for path_id, candidate in enumerate(candidates):
            if candidate['kind'] in ('chain', 'cycle'):
                candidate['path_id'] = path_id
    return dict(schema=COMPACT_VERSION if compact else PROMPT_VERSION,
                dataset=ds.fingerprint,target=record(ds,s['target']),
                as_of=s['timestamp'],records=[record(ds,i) for i in ids],candidates=candidates,
                account_statistics=s['x'].tolist(),account_ids=s['account_ids'].tolist(),
                business_context=None,history_truncated=s['snapshot_truncated'],
                statistics_definition='training-standardized amounts and full historical-window counts; no external business documents supplied')


def verify(payload,pack):
    if not isinstance(payload,dict) or type(payload.get('sufficient')) is not bool:
        return None, 'payload_schema'
    if not payload['sufficient']:
        return None, 'insufficient'
    score=payload.get('score')
    if type(score) not in (int,float) or not np.isfinite(score) or not 0<=score<=1: return None,'score'
    if not isinstance(payload.get('explanation'),str): return None,'explanation'
    refs=payload.get('references'); records={r['transaction_id']:r for r in pack['records']}
    paths=payload.get('paths')
    if pack.get('schema') == COMPACT_VERSION:
        ref_ids = payload.get('reference_ids')
        path_ids = payload.get('path_ids')
        if not isinstance(ref_ids, list) or any(type(i) is not int or i not in records for i in ref_ids):
            return None, 'reference_mismatch'
        historical = [records[i] for i in ref_ids if records[i]['timestamp'] < pack['as_of']]
        if not historical:
            return None, 'no_historical_reference'
        endpoints = {pack['target']['src'], pack['target']['dst']}
        if not any({r['src'], r['dst']} & endpoints for r in historical):
            return None, 'unrelated_reference'
        candidates = {c['path_id']:c['transactions'] for c in pack['candidates']
                      if c['kind'] in ('chain', 'cycle') and 'path_id' in c}
        if not isinstance(path_ids, list) or any(type(i) is not int or i not in candidates for i in path_ids):
            return None, 'path_not_candidate'
        refs = [records[i] for i in ref_ids]
        paths = [candidates[i] for i in path_ids]
    if not isinstance(refs,list) or not refs: return None,'references'
    cited=set()
    for ref in refs:
        if not isinstance(ref,dict) or type(ref.get('transaction_id')) is not int: return None,'reference_format'
        expected=records.get(ref['transaction_id'])
        if expected is None or any(type(ref.get(k)) is bool or ref.get(k)!=v for k,v in expected.items()): return None,'reference_mismatch'
        if expected['timestamp']>=pack['as_of'] and expected['transaction_id']!=pack['target']['transaction_id']: return None,'future_reference'
        cited.add(ref['transaction_id'])
    if not isinstance(paths,list): return None,'paths'
    candidate_paths=[c['transactions'] for c in pack['candidates'] if c['kind'] in ('chain','cycle')]
    for path in paths:
        if not isinstance(path,list) or len(path)<2 or any(type(i) is not int or i not in cited for i in path): return None,'path_references'
        if path not in candidate_paths: return None,'path_not_candidate'
        for a,b in zip(path,path[1:]):
            if records[a]['dst']!=records[b]['src'] or records[a]['timestamp']>=records[b]['timestamp']: return None,'path_connection'
    return float(score),'valid'


def select_boundary(probabilities,threshold,width,budget):
    p=np.asarray(probabilities)
    eligible=np.flatnonzero(abs(p-threshold)<=width)
    order=np.argsort(abs(p[eligible]-threshold),kind='stable')
    return eligible[order[:max(0,int(budget))]]
