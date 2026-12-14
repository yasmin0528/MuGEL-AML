"""Module 4: final graph score and bounded semantic logit residual."""
import torch


def fuse(self, z, context, semantic, feature_delta=None):
    device = z.device
    joint=torch.cat([z,context]); initial=self.head(joint).squeeze()
    if feature_delta is not None:
        initial = initial + feature_delta
    final=initial; delta=initial*0
    if semantic is not None and self.ablation not in ('no_semantic','mlp','gat','sage'):
        score=torch.as_tensor(float(semantic),device=device)
        if not torch.isfinite(score) or not 0<=float(score)<=1: raise ValueError('Invalid semantic score')
        gate=self.gate(torch.cat([joint,initial.sigmoid().reshape(1),score.reshape(1)])).sigmoid().squeeze()
        if self.ablation=='no_gate': gate=torch.ones_like(gate)
        delta=self.eta*gate*self.correction(score.reshape(1)).tanh().squeeze(); final=initial+delta
    return final, initial, delta
