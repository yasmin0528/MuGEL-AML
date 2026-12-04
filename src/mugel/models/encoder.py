"""Module 1: three-view account encoding and target representation."""
import torch


def encode(self, s, attribute_mask, drop_view):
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
    return h, edge, attr, z, weights
