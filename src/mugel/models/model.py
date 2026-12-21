"""Account/edge encoder, candidate attention, self-supervision and bounded fusion."""
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, SAGEConv, HypergraphConv

from ..data.features import FEATURE_NAMES
from .encoder import encode
from .group import enhance
from .fusion import fuse

ABLATIONS=('full','mlp','gat','sage','no_temporal','no_frequency','no_groups','uniform_groups',
           'no_rules','no_semantic','no_gate','no_ssl','no_group_aux')


class MuGELAML(nn.Module):
    def __init__(self,hidden=32,ablation='full',eta=1.,feature_residual=False,feature_dim=None):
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
        feature_dim = len(FEATURE_NAMES) if feature_dim is None else feature_dim
        self.feature_dim = feature_dim
        self.feature_residual_mlp = feature_residual == 'mlp'
        if self.feature_residual_mlp:
            self.feature_residual = nn.Sequential(nn.Linear(feature_dim+5, 32), nn.ReLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.feature_residual[-1].weight)
            nn.init.zeros_(self.feature_residual[-1].bias)
        elif feature_residual in (True, 'linear'):
            self.feature_residual = nn.Linear(feature_dim, 1, bias=False)
            nn.init.zeros_(self.feature_residual.weight)
        elif feature_residual is False:
            self.feature_residual = None
        else:
            raise ValueError('Expected feature_residual false, true, linear or mlp')

    def categories(self,c):
        return torch.cat([e(c[...,i]) for i,e in enumerate(self.cat)],-1)

    def forward(self, s: dict[str, Any], semantic: float | None = None, attribute_mask: bool = False,
                drop_view: str | None = None, drop_groups: tuple[int, ...] = ()) -> dict[str, Any]:
        """Consume one causal snapshot plus an optional verified semantic score."""
        h, edge, attr, z, weights = encode(self, s, attribute_mask, drop_view)
        context, attention, group_logits, active = enhance(self, s, h, edge, attr, z, drop_groups)
        feature_delta = None
        if self.feature_residual is not None and not attribute_mask:
            if 'engineered_x' not in s:
                raise ValueError('Feature residual requires data.feature_dir and engineered_x')
            engineered = s['engineered_x'][:self.feature_dim].to(device=z.device, dtype=z.dtype)
            if self.feature_residual_mlp:
                amount = s['target_x'][:1].to(device=z.device, dtype=z.dtype)
                kind = self.cat[0](s['categories'][0].to(device=z.device))
                engineered = torch.cat((engineered, amount, kind))
            feature_delta = self.feature_residual(engineered).squeeze()
        final, initial, delta = fuse(self, z, context, semantic, feature_delta)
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
