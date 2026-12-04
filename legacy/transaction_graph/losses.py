"""Transaction graph candidate and member loss."""
import torch
from torch.nn import functional as F
from mugel.training.losses import TransactionLoss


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
