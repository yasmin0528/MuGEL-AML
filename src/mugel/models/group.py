"""Module 2: candidate encoding, readout and transaction–group attention."""
import torch


def enhance(self, s, h, edge, attr, z, drop_groups):
    device = h.device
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
    return context, attention, group_logits, active
