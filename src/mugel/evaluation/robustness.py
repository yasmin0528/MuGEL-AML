"""Inject unlabeled records into an independent data copy; evaluate a fixed checkpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ..data.index import build_history,STRUCTURAL
from ..data.dataset import Dataset
from ..models.model import MuGELAML as Model
from ..training.trainer import metrics,write


def inject(source,output,target_id,count=4,offset=-1):
    source,output=Path(source),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    keys=(*STRUCTURAL,'x','categories','y','split','transaction_id')
    a={k:np.load(source/(k+'.npy'),mmap_mode='r') for k in keys}
    matches=np.flatnonzero(a['transaction_id']==target_id)
    if len(matches)!=1 or count<1: raise ValueError('Unique source target and positive injection count required')
    target=int(matches[0])
    if a['split'][target]!=2: raise ValueError('Only test targets may be attacked')
    when=int(a['timestamp'][target])+offset
    train_end=int(a['timestamp'][a['split']==0].max())
    if when<=train_end: raise ValueError('Injection must not modify training history')
    n=len(a['y']); account_count=int(max(a['src'].max(),a['dst'].max()))+1
    amount=np.tile(a['amount'][target],(count,1))
    extra=dict(src=np.arange(account_count,account_count+count),dst=np.full(count,a['dst'][target]),
               timestamp=np.full(count,when),amount=amount,
               currency_paid=np.full(count,a['currency_paid'][target]),currency_received=np.full(count,a['currency_received'][target]),
               x=np.column_stack([np.log1p(amount),np.zeros(count),np.full(count,a['currency_paid'][target]==a['currency_received'][target])]).astype(np.float32),
               categories=np.tile(a['categories'][target],(count,1)),y=np.full(count,-1,dtype=np.int8),split=np.full(count,-1,dtype=np.int8),
               transaction_id=np.arange(int(a['transaction_id'].max())+1,int(a['transaction_id'].max())+1+count))
    merged={k:np.concatenate([a[k],extra[k]]) for k in keys}
    order=np.lexsort((merged['transaction_id'],merged['timestamp'])); inverse=np.empty(len(order),dtype=np.int64); inverse[order]=np.arange(len(order))
    for k in keys:
        merged[k]=merged[k][order]; np.save(output/(k+'.npy'),merged[k])
    membership=np.array(np.load(source/'reference_membership.npy'),copy=True); membership[0]=inverse[membership[0]]
    membership=membership[:,np.lexsort((membership[1],membership[0]))]; np.save(output/'reference_membership.npy',membership)
    meta=json.loads((source/'meta.json').read_text(encoding='utf-8'))
    meta.update(num_transactions=n+count,num_accounts=account_count+count,
                perturbation=dict(kind='synthetic_incoming_transfers',target_id=target_id,count=count,offset=offset,
                                  injected_ids=extra['transaction_id'].tolist(),labels='unknown; excluded from targets'))
    build_history({k:merged[k] for k in STRUCTURAL},output,meta['config']); write(output/'meta.json',meta)
    if (source/'accounts.json').exists():
        names=json.loads((source/'accounts.json').read_text(encoding='utf-8'))
        names.extend(['__injected_'+str(i) for i in range(count)]); write(output/'accounts.json',names)
    return output


@torch.no_grad()
def evaluate(checkpoint,folder,output,transaction_ids=None):
    torch.set_num_threads(1)
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
    ds=Dataset(folder,ckpt['config'].get('data',{})); model=Model(**ckpt['model_config']); model.load_state_dict(ckpt['state']); model.eval()
    if transaction_ids is None:
        original=Path(checkpoint).parent/'predictions.npz'
        transaction_ids=np.load(original)['transaction_id']
    lookup={int(v):i for i,v in enumerate(ds.a['transaction_id']) if ds.a['split'][i]==2}
    ids=np.array([lookup[int(v)] for v in transaction_ids]); p=np.array([float(model(ds.sample(int(i)))['initial'].sigmoid()) for i in ids])
    result=dict(scope='Fixed graph-backbone robustness; semantic responses invalidated by changed data',
                test=metrics(ds.a['y'][ids],p,ckpt['config'].get('graph_threshold',ckpt['threshold'])),
                transaction_ids=list(map(int,transaction_ids)),probabilities=p.tolist(),perturbation=ds.meta.get('perturbation'))
    write(output,result); return result


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('inject'); a.add_argument('--source',required=True); a.add_argument('--output',required=True)
    a.add_argument('--target-id',type=int,required=True); a.add_argument('--count',type=int,default=4); a.add_argument('--offset',type=int,default=-1)
    a=sub.add_parser('evaluate'); a.add_argument('--checkpoint',required=True); a.add_argument('--data-dir',required=True); a.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='inject': inject(a.source,a.output,a.target_id,a.count,a.offset)
    else: evaluate(a.checkpoint,a.data_dir,a.output)

if __name__=='__main__': main()
