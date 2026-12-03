"""Generate independent experiment configs and aggregate only compatible completed runs."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np

BASE=dict(data_dir='D:/科研/MuGEL-AML-mvp/amlsim_hi_small',run_dir='outputs/research_hi42',seed=42,
          device='cpu',threads=1,epochs=10,gate_epochs=5,batch_size=16,lr=.001,gate_lr=.001,
          loss='bce',ssl_weight=.1,group_weight=.1,limit=0,timeout=86400,explain_count=10,diagnostic_count=10,explanation_semantic_budget=30,
          data=dict(budget=128,depth=3,candidates=8,max_accounts=32,cache_size=512),
          model=dict(hidden=32,ablation='full',eta=1.),
          semantic=dict(enabled=True,base_url='https://api.deepseek.com',model='deepseek-flash',
                        api_key_file='configs/deepseek.local.json',budget=300,per_split_budget=100,boundary_fraction=.2,
                        max_tokens=2048,timeout=90,cache_dir='outputs/deepseek_cache'))


def generate(folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    variants={'full':{},'graph_only':{'model':{'ablation':'no_semantic'}},'focal':{'loss':'focal'}}
    for a in ('mlp','gat','sage','no_temporal','no_frequency','no_groups','uniform_groups','no_rules','no_gate','no_ssl','no_group_aux'):
        variants[a]={'model':{'ablation':a}}
    for budget in (32,64,256): variants['budget_'+str(budget)]={'data':{'budget':budget}}
    for depth in (2,4): variants['depth_'+str(depth)]={'data':{'depth':depth}}
    for fraction in (.1,.5): variants['labels_'+str(fraction)]={'label_fraction':fraction}
    for ratio in (10,100): variants['negative_ratio_'+str(ratio)]={'train_negative_ratio':ratio}
    for kind in ('chain','cycle','fan_in','fan_out'): variants['only_'+kind]={'data':{'types':[kind]}}
    for fraction in (.1,.4): variants['semantic_fraction_'+str(fraction)]={'semantic':{'boundary_fraction':fraction}}
    for dataset in ('amlsim_li_small','PaySim','XploreML'):
        variants[dataset]={'data_dir':'D:/科研/MuGEL-AML-mvp/'+dataset}
    commands=[]
    for name,patch in variants.items():
        for seed in (42,43,44):
            c=copy.deepcopy(BASE)
            for k,v in patch.items():
                if isinstance(v,dict): c[k].update(v)
                else: c[k]=v
            c['seed']=seed; c['run_dir']='outputs/research_'+name+'_'+str(seed)
            path=folder/(name+'_'+str(seed)+'.json')
            if path.exists(): raise FileExistsError(path)
            path.write_text(json.dumps(c,indent=2),encoding='utf-8')
            commands.append(f'python -m mugel.research.runner --config "{path.resolve().as_posix()}"')
    (folder/'commands.txt').write_text('\n'.join(commands)+'\n',encoding='utf-8')
    return len(commands)


def aggregate(root,out):
    groups={}; excluded=[]
    for path in Path(root).glob('*/metrics.json'):
        config_path=path.parent/'config.json'
        if not config_path.exists(): continue
        m=json.loads(path.read_text()); c=json.loads(config_path.read_text())
        if m.get('development_only',True) or 'provenance' not in c:
            excluded.append(str(path)); continue
        identity={k:v for k,v in c.items() if k not in ('seed','run_dir','provenance')}
        identity['source_sha256']=c['provenance']['source_sha256']; identity['data_fingerprint']=c['provenance']['data_fingerprint']
        key=json.dumps(identity,sort_keys=True); groups.setdefault(key,[]).append((c['seed'],m['test']))
    result=[]
    for key,values in groups.items():
        seeds=[s for s,_ in values]
        if len(seeds)!=len(set(seeds)): raise ValueError('Duplicate seed in same experiment')
        stats={}
        for metric in ('auprc','roc_auc','precision','recall','f1','precision_at_k'):
            v=[m[metric] for _,m in values if m.get(metric) is not None]
            stats[metric]=dict(mean=float(np.mean(v)),std=float(np.std(v,ddof=1)) if len(v)>1 else None,n=len(v)) if v else None
        result.append(dict(experiment=json.loads(key),seeds=seeds,metrics=stats))
    Path(out).write_text(json.dumps(dict(results=result,excluded_development=excluded),indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    gen=sub.add_parser('generate'); gen.add_argument('--output',required=True)
    agg=sub.add_parser('aggregate'); agg.add_argument('--root',required=True); agg.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='generate': print(generate(a.output))
    else: aggregate(a.root,a.output)

if __name__=='__main__': main()
