"""Sparse attention on transaction-to-candidate incidences."""
import torch
from torch import nn
from torch_geometric.utils import softmax


class GroupEncoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        def score(width):
            return nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.pool = score(hidden)
        self.context = score(2 * hidden)
        self.project = nn.Linear(hidden, hidden, bias=False)
        nn.init.zeros_(self.project.weight)
        self.risk = score(hidden)
        self.member = score(3 * hidden)

    def forward(self, h, incidence):
        nodes, groups = incidence
        if not nodes.numel():
            return h, h.new_empty(0), h.new_empty(0)
        local = h[nodes]
        weights = softmax(self.pool(local), groups)
        pooled = h.new_zeros(int(groups.max()) + 1, h.size(1)).index_add_(0, groups, weights * local)
        group = pooled[groups]
        pair = torch.cat((local, group), dim=1)
        weights = softmax(self.context(pair), nodes, num_nodes=len(h))
        context = torch.zeros_like(h).index_add_(0, nodes, weights * group)
        member = self.member(torch.cat((pair, local * group), dim=1)).flatten()
        return h + self.project(context), self.risk(pooled).flatten(), member
