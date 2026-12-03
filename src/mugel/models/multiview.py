"""Sparse transaction encoders and node-wise view attention."""
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, HypergraphConv


class MultiViewEncoder(nn.Module):
    def __init__(self, hidden=32, embedding_dim=8, dropout=.1):
        super().__init__()
        if hidden % 2:
            raise ValueError('hidden must be divisible by two attention heads')
        self.embeddings = nn.ModuleList([nn.Embedding(1024, embedding_dim) for _ in range(3)])
        self.project = nn.Sequential(nn.Linear(4 + 3 * embedding_dim, hidden), nn.ReLU())
        self.flow = GATv2Conv(hidden, hidden // 2, heads=2, edge_dim=3, dropout=dropout)
        self.temporal = HypergraphConv(hidden, hidden)
        self.frequency = HypergraphConv(hidden, hidden)
        self.attention = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, categories, flow_edge_index, flow_edge_attr,
                temporal_hyperedge_index, frequency_hyperedge_index):
        h = self.project(torch.cat([x] + [emb(categories[:, i]) for i, emb in enumerate(self.embeddings)], dim=-1))
        flow = self.flow(h, flow_edge_index, flow_edge_attr)
        temporal = self.temporal(h, temporal_hyperedge_index) if temporal_hyperedge_index.numel() else torch.zeros_like(h)
        frequency = self.frequency(h, frequency_hyperedge_index) if frequency_hyperedge_index.numel() else torch.zeros_like(h)
        views = torch.stack([flow, temporal, frequency], dim=1).relu()
        available = torch.zeros((len(h), 3), dtype=torch.bool, device=h.device)
        available[flow_edge_index[1], 0] = True
        available[temporal_hyperedge_index[0], 1] = True
        available[frequency_hyperedge_index[0], 2] = True
        scores = self.attention(views).squeeze(-1).masked_fill(~available, -1e9)
        weights = scores.softmax(dim=1) * available
        # Fully isolated targets use their own features, never an invented edge.
        fused = self.norm(h + self.dropout((views * weights.unsqueeze(-1)).sum(dim=1)))
        return fused, weights
