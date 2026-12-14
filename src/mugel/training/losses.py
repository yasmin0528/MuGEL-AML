"""Binary losses consume logits, including for focal modulation."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class TransactionLoss(nn.Module):
    def __init__(self, pos_weight=1., kind='bce', gamma=2.):
        super().__init__()
        if (kind not in ('bce', 'focal') or not math.isfinite(pos_weight) or pos_weight <= 0
                or not math.isfinite(gamma) or gamma < 0):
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
