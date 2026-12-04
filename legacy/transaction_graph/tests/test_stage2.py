import unittest
import numpy as np
import torch
from torch_geometric.data import Batch
from test_stage1 import graph
from legacy.transaction_graph.labels import EventIndex, make_member_targets
from legacy.transaction_graph.model import MuGEL, model_inputs
from legacy.transaction_graph.losses import joint_losses, TransactionLoss
from legacy.transaction_graph.evaluation import stage2_metrics


class StageTwoTests(unittest.TestCase):
    def test_as_of_match(self):
        ts = np.array([0,1,2,3,4,5,5,6])
        labels = np.array([1,1,1,0,1,1,1,1])
        membership = np.array([[0,1,1,2,5,6,7],[1,1,2,2,1,2,2]])
        candidate = np.arange(6)
        for table in (membership, membership[:,:5]):
            index = EventIndex(table,ts)
            y,mask,event,status = make_member_targets([candidate],5,index,labels)
            self.assertEqual(event.tolist(),[1])
            self.assertEqual(y.tolist(),[1,1,0,0,-1,1])
            self.assertEqual(mask.tolist(),[True,True,True,True,False,True])
            self.assertEqual(index.visible(2,5),{1,2})
        index = EventIndex(np.array([[0,2],[1,2]]),ts)
        y,mask,_,status = make_member_targets([candidate,np.array([3,4])],5,index,labels)
        self.assertEqual(status.tolist(),[2,0])
        self.assertFalse(mask.any())
        self.assertFalse(make_member_targets([candidate],5,EventIndex(np.empty((2,0),int),ts),labels)[1].any())

    def test_joint_forward_masks_and_batch(self):
        base = MuGEL(hidden=8,dropout=0).eval()
        joint = MuGEL(hidden=8,dropout=0,stage=2).eval()
        joint.encoder.load_state_dict(base.encoder.state_dict())
        joint.head.load_state_dict(base.head.state_dict())
        a,b = graph(),graph(empty=True)
        for sample, pairs in [(a,[[0,1,1,2],[0,0,1,1]]),(b,[[],[]])]:
            sample.candidate_membership_index=torch.tensor(pairs,dtype=torch.long)
            sample.num_candidates=2 if sample is a else 0
            sample.candidate_risk_y=torch.ones(sample.num_candidates,dtype=torch.long)
            sample.candidate_risk_mask=sample.candidate_risk_y.bool()
            sample.member_y=torch.tensor([1,-1,0,1] if sample is a else [],dtype=torch.long)
            sample.member_mask=sample.member_y>=0
        batch=Batch.from_data_list([a,b,a])
        out=joint(**model_inputs(batch,2))
        torch.testing.assert_close(out['transaction_logits'],base(**model_inputs(batch))['transaction_logits'])
        torch.testing.assert_close(out['member_logits'][:4],out['member_logits'][4:])
        batch.matched_event_id=torch.arange(4)
        batch.member_y[0]=0
        torch.testing.assert_close(joint(**model_inputs(batch,2))['member_logits'],out['member_logits'])
        for value in out.values():
            value.retain_grad()
        sum(joint_losses(out,batch,TransactionLoss())).backward()
        self.assertTrue((out['member_logits'].grad[~batch.member_mask]==0).all())
        self.assertTrue((out['transaction_logits'].grad[~batch.y_mask]==0).all())
        empty=Batch.from_data_list([b])
        losses=joint_losses(joint(**model_inputs(empty,2)),empty,TransactionLoss())
        self.assertEqual([float(v.detach()) for v in losses[1:]],[0.,0.])

    def test_recovery_includes_missing_candidates(self):
        r=dict(tx=(np.array([1]),np.array([.8])),candidate_risk=(np.array([1]),np.array([.9])),
               member=(np.array([1,1,-1]),np.array([.9,.9,.9])),group=np.zeros(3,int),
               known_tx=np.array([True,True,False]),ids=np.array([2,3,4]),events={5:{2,3,6}},
               status=np.array([1]))
        empty=dict(r,events={5:{2,3}},status=np.empty(0,int),group=np.empty(0,int),
                   candidate_risk=(np.array([]),np.array([])),member=(np.array([]),np.array([])),
                   ids=np.empty(0,int),known_tx=np.empty(0,bool))
        metrics,_=stage2_metrics([r,empty],dict(tx=.5,candidate_risk=.5,member=.5))
        self.assertEqual(metrics['event_recovery_dfs_coverage'],.5)
        self.assertAlmostEqual(metrics['event_recovery_mean_jaccard'],1/3)
        self.assertEqual(metrics['event_recovery_unique_events'],1)
