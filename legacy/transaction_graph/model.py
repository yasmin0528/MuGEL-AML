"""Stage one only: transaction logits; no group or semantic heads."""
from torch import nn
from .multiview import MultiViewEncoder

INPUT_FIELDS = ('x', 'categories', 'flow_edge_index', 'flow_edge_attr',
                'temporal_hyperedge_index', 'frequency_hyperedge_index')


def model_inputs(batch, stage=1):
    # Deliberate allowlist: supervision and identifiers cannot reach the model.
    return {name: batch[name] for name in INPUT_FIELDS + (('candidate_membership_index',) if stage == 2 else ())}


class MuGEL(nn.Module):
    def __init__(self, hidden=32, embedding_dim=8, dropout=.1, stage=1):
        super().__init__()
        self.stage = stage
        if stage == 2:
            from .group_encoder import GroupEncoder
            self.group = GroupEncoder(hidden)
        self.encoder = MultiViewEncoder(hidden, embedding_dim, dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, categories, flow_edge_index, flow_edge_attr,
                temporal_hyperedge_index, frequency_hyperedge_index, candidate_membership_index=None):
        h, attention = self.encoder(x, categories, flow_edge_index, flow_edge_attr,
                                    temporal_hyperedge_index, frequency_hyperedge_index)
        outputs = {'view_attention': attention}
        if self.stage == 2:
            h, outputs['candidate_risk_logits'], outputs['member_logits'] = self.group(h, candidate_membership_index)
        outputs['transaction_logits'] = self.head(h).squeeze(-1)
        return outputs
