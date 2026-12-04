"""Pack account snapshots in PyG without changing the single-target trainer."""
import torch
from torch_geometric.data import Batch, Data


class AccountGraph(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key.endswith('_hyperedge_index'):
            return value.new_tensor([[self.num_nodes], [int(self[key.replace('_index', '_count')])]])
        if key == 'group_membership_index':
            return value.new_tensor([[self.edge_index.shape[1]], [len(self.group_features)]])
        return super().__inc__(key, value, *args, **kwargs)


def as_pyg(sample):
    """Model fields only. Account, edge, temporal/frequency and group IDs have separate offsets."""
    groups = sample['groups']
    members = (torch.stack((torch.cat(groups), torch.repeat_interleave(torch.arange(len(groups)),
                                                                       torch.tensor(list(map(len, groups))))))
               if groups else torch.empty((2, 0), dtype=torch.long))
    graph = AccountGraph(x=sample['x'], edge_index=sample['edge_index'], edge_attr=sample['edge_attr'],
        edge_categories=sample['edge_categories'], target_x=sample['target_x'][None],
        categories=sample['categories'][None], endpoint_index=sample['endpoints'][:,None],
        account_id=torch.as_tensor(sample['account_ids']), edge_transaction_row=torch.as_tensor(sample['evidence_ids']),
        target_row=torch.tensor([sample['target']]), group_features=sample['group_features'],
        group_membership_index=members)
    for view in ('temporal', 'frequency'):
        index = sample[view]
        graph[view+'_hyperedge_index'] = index
        graph[view+'_hyperedge_count'] = int(index[1].max())+1 if index.numel() else 0
    if 'engineered_x' in sample:
        graph.engineered_x = sample['engineered_x'][None]
    return graph


def collate_accounts(samples):
    return Batch.from_data_list([as_pyg(sample) for sample in samples])
