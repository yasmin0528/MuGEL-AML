"""Account/edge encoder, candidate attention, self-supervision and bounded fusion."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, SAGEConv, HypergraphConv

ABLATIONS=('full','mlp','gat','sage','no_temporal','no_frequency','no_groups','uniform_groups',
           'no_rules','no_semantic','no_gate','no_ssl','no_group_aux')


class Model(nn.Module):
    def __init__(self,hidden=32,ablation='full',eta=1.):
        super().__init__()
        if ablation not in ABLATIONS or eta<=0: raise ValueError('Invalid model configuration')
        self.ablation,self.eta=ablation,eta
        self.node=nn.Linear(4,hidden)
        self.cat=nn.ModuleList([nn.Embedding(1024,4) for _ in range(3)])
        self.flow=GATv2Conv(hidden,hidden,edge_dim=17,add_self_loops=False)
        self.reverse=GATv2Conv(hidden,hidden,edge_dim=17,add_self_loops=False)
        self.sage=SAGEConv(hidden,hidden)
        self.hyper=nn.ModuleList([HypergraphConv(hidden,hidden) for _ in range(2)])
        self.view_score=nn.Linear(hidden,1)
        self.tx=nn.Linear(2*hidden+20,hidden)
        self.group_conv=GATv2Conv(hidden,hidden,edge_dim=17,add_self_loops=False)
        self.group_features=nn.Linear(13,hidden)
        self.group_readout=nn.Linear(hidden,1)
        self.group_score=nn.Sequential(nn.Linear(3*hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))
        self.head=nn.Linear(2*hidden,1)
        self.group_head=nn.Linear(hidden,1)
        self.recover=nn.Linear(hidden,2)
        self.order=nn.Linear(2*hidden,1)
        self.gate=nn.Linear(2*hidden+2,1)
        self.correction=nn.Linear(1,1)

    def categories(self,c):
        return torch.cat([e(c[...,i]) for i,e in enumerate(self.cat)],-1)

    def forward(self,s,semantic=None,attribute_mask=False,drop_view=None,drop_groups=()):
        device=next(self.parameters()).device
        x=s['x'].to(device); edge=s['edge_index'].to(device)
        attr=torch.cat([s['edge_attr'].to(device),self.categories(s['edge_categories'].to(device))],-1)
        h0=self.node(x).relu(); views=[h0]; masks=[torch.ones(len(x),dtype=torch.bool,device=device)]
        if self.ablation!='mlp':
            if self.ablation=='sage':
                flow=self.sage(h0,edge).relu()
            else:
                flow=(self.flow(h0,edge,attr)+self.reverse(h0,edge.flip(0),attr)).relu()
            if drop_view!='flow':
                mask=torch.zeros(len(x),dtype=torch.bool,device=device); mask[edge.flatten()]=True
                views.append(flow); masks.append(mask)
            for i,key in enumerate(('temporal','frequency')):
                index=s[key].to(device)
                if self.ablation in ('gat','sage','no_'+key) or drop_view==key or not index.numel(): continue
                views.append(self.hyper[i](h0,index).relu())
                mask=torch.zeros(len(x),dtype=torch.bool,device=device); mask[index[0]]=True; masks.append(mask)
        v=torch.stack(views,1)
        weights=self.view_score(v).squeeze(-1).masked_fill(~torch.stack(masks,1),-torch.inf).softmax(1)
        h=(v*weights.unsqueeze(-1)).sum(1)
        target=s['target_x'].to(device).clone()
        if attribute_mask: target[:2]=0
        z=self.tx(torch.cat([h[s['endpoints'].to(device)].flatten(),target,self.categories(s['categories'].to(device))])).relu()
        vectors=[]; active=[]
        if self.ablation not in ('mlp','gat','sage','no_groups'):
            for i,ix in enumerate(s['groups']):
                if i in drop_groups: continue
                ix=ix.to(device); e=edge[:,ix]; members=e.unique()
                local=(self.group_conv(h,e,attr[ix])+h).relu()[members]
                readout=(local*self.group_readout(local).softmax(0)).sum(0)
                vectors.append(readout+self.group_features(s['group_features'][i].to(device)).relu()); active.append(i)
        context=torch.zeros_like(z); attention=z.new_empty(0); group_logits=z.new_empty(0)
        if vectors:
            g=torch.stack(vectors)
            scores=self.group_score(torch.cat([z.expand_as(g),g,z.expand_as(g)*g],1)).flatten()
            if self.ablation=='uniform_groups': scores=torch.zeros_like(scores)
            attention=scores.softmax(0); context=(attention[:,None]*g).sum(0); group_logits=self.group_head(g).flatten()
        joint=torch.cat([z,context]); initial=self.head(joint).squeeze()
        final=initial; delta=initial*0
        if semantic is not None and self.ablation not in ('no_semantic','mlp','gat','sage'):
            score=torch.as_tensor(float(semantic),device=device)
            if not torch.isfinite(score) or not 0<=float(score)<=1: raise ValueError('Invalid semantic score')
            gate=self.gate(torch.cat([joint,initial.sigmoid().reshape(1),score.reshape(1)])).sigmoid().squeeze()
            if self.ablation=='no_gate': gate=torch.ones_like(gate)
            delta=self.eta*gate*self.correction(score.reshape(1)).tanh().squeeze(); final=initial+delta
        return dict(logit=final,initial=initial,delta=delta,attention=attention,group_logits=group_logits,
                    group_indices=active,embedding=z,reconstruction=self.recover(z),view_weights=weights)

    def freeze_backbone(self):
        for name,p in self.named_parameters(): p.requires_grad_(name.startswith(('gate.','correction.')))

    def ssl_loss(self,s):
        # Attribute recovery cannot see the masked target amounts through history (target isn't an edge).
        out=self(s,attribute_mask=True)
        loss=F.mse_loss(out['reconstruction'],s['target_x'][:2].to(out['logit'].device))
        # Distinct-time account representations in edge endpoints, ordered vs reversed pair.
        edge=s['edge_index'].to(out['logit'].device)
        if edge.shape[1]>=2:
            age=s['edge_attr'][:,4].to(edge.device)
            order=torch.argsort(age,descending=True)
            valid=age[order[:-1]]>age[order[1:]]
            a,b=order[:-1][valid],order[1:][valid]
            if len(a):
                h=self.node(s['x'].to(edge.device)).relu()
                u=h[edge[0,a]]; v=h[edge[1,b]]
                logits=self.order(torch.cat([torch.cat([u,v],1),torch.cat([v,u],1)],0)).flatten()
                labels=torch.cat([torch.ones(len(a),device=edge.device),torch.zeros(len(a),device=edge.device)])
                loss=loss+F.binary_cross_entropy_with_logits(logits,labels)
        return loss
