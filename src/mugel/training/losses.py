"""Binary losses consume logits, including for focal modulation."""
import torch
from torch import nn
from torch.nn import functional as F


class TransactionLoss(nn.Module):
    def __init__(self, pos_weight=1., kind='bce', gamma=2.):
        super().__init__()
        if kind not in ('bce', 'focal') or pos_weight <= 0 or gamma < 0:
            raise ValueError('Invalid loss configuration')
        self.register_buffer('pos_weight', torch.tensor(float(pos_weight)))
        self.kind, self.gamma = kind, gamma

    def forward(self, logits, labels):
        labels = labels.float()
        loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_weight, reduction='none')
        if self.kind == 'focal':
            p = logits.sigmoid()
            pt = torch.where(labels == 1, p, 1 - p)
            loss = loss * (1 - pt).pow(self.gamma)
        return loss.mean()


def grouped_mean(values, ids, size):
    sums = values.new_zeros(size).index_add_(0, ids, values)
    counts = torch.bincount(ids, minlength=size)
    return sums / counts.clamp_min(1), counts > 0


def joint_losses(output, batch, criterion):
    mask = batch.y_mask
    tx = criterion(output['transaction_logits'][mask], batch.y[mask])
    zero = tx * 0
    owner = torch.repeat_interleave(torch.arange(batch.num_graphs, device=tx.device), batch.num_candidates)
    group = batch.candidate_membership_index[1]
    losses = [tx, zero, zero]
    for slot, name, target, valid in [(1, 'candidate_risk', batch.candidate_risk_y, batch.candidate_risk_mask),
                                      (2, 'member', batch.member_y, batch.member_mask)]:
        if valid.any():
            values = F.binary_cross_entropy_with_logits(output[name + '_logits'][valid], target[valid].float(), reduction='none')
            if slot == 2:
                values, valid = grouped_mean(values, group[valid], len(owner))
                values = values[valid]
            means, present = grouped_mean(values, owner[valid], batch.num_graphs)
            losses[slot] = means[present].mean()
    return losses
