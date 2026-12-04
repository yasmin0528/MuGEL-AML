import unittest
import tempfile
import gc
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from legacy.transaction_graph.dataset import MultiViewTransactionData
from legacy.transaction_graph.model import MuGEL, model_inputs
from mugel.training.losses import TransactionLoss
from legacy.transaction_graph.trainer import seed_everything, fit, evaluate_checkpoint
from mugel.evaluation import binary_metrics, choose_threshold


def graph(empty=False):
    return MultiViewTransactionData(
        x=torch.ones(3, 4), categories=torch.zeros(3, 3, dtype=torch.long),
        flow_edge_index=torch.empty(2, 0, dtype=torch.long) if empty else torch.tensor([[0, 1], [1, 2]]),
        flow_edge_attr=torch.empty(0, 3) if empty else torch.ones(2, 3),
        temporal_hyperedge_index=torch.empty(2, 0, dtype=torch.long) if empty else torch.tensor([[0, 1, 2], [0, 0, 0]]),
        frequency_hyperedge_index=torch.empty(2, 0, dtype=torch.long) if empty else torch.tensor([[0, 1, 2], [0, 0, 0]]),
        num_temporal=0 if empty else 1, num_frequency=0 if empty else 1,
        num_candidates=0, num_reference=0, target_mask=torch.tensor([False, False, True]),
        y=torch.tensor([-1, -1, 1]), y_mask=torch.tensor([False, False, True]))


class StageOneTests(unittest.TestCase):
    def setUp(self):
        seed_everything(42)

    def test_metrics_ties_and_missing_class(self):
        y, p = np.array([0, 1, 0, 1]), np.array([.1, .4, .35, .8])
        m = binary_metrics(y, p, choose_threshold(y, p))
        self.assertEqual(m['auprc'], 1.)
        self.assertEqual(m['roc_auc'], 1.)
        self.assertEqual(m['f1'], 1.)
        self.assertEqual(binary_metrics(y, np.ones(4))['roc_auc'], .5)
        self.assertEqual(binary_metrics(y, np.ones(4))['auprc'], .5)
        self.assertIsNone(binary_metrics(np.zeros(4), p)['auprc'])
        self.assertEqual(choose_threshold(np.zeros(4), p), .5)

    def test_sparse_forward_backward_and_empty_views(self):
        model = MuGEL(hidden=16, dropout=0)
        batch = Batch.from_data_list([graph(), graph(empty=True)])
        output = model(**model_inputs(batch))
        self.assertTrue(torch.isfinite(output['transaction_logits']).all())
        self.assertEqual(output['transaction_logits'].shape, (6,))
        self.assertTrue(torch.equal(output['view_attention'][3:], torch.zeros(3, 3)))
        loss = TransactionLoss(2.)(output['transaction_logits'][batch.y_mask], batch.y[batch.y_mask])
        loss.backward()
        for module in (model.encoder.flow, model.encoder.temporal, model.encoder.frequency, model.encoder.attention):
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in module.parameters()))

    def test_no_supervision_input_and_batch_independence(self):
        model = MuGEL(dropout=0).eval()
        a = graph()
        original = model(**model_inputs(a))['transaction_logits']
        a.y.fill_(0)
        a.reference_membership = torch.tensor([[0, 1], [0, 0]])
        a.candidate_risk_y = torch.ones(2)
        self.assertTrue(torch.equal(original, model(**model_inputs(a))['transaction_logits']))
        b = graph()
        batch = Batch.from_data_list([b, graph(empty=True)])
        torch.testing.assert_close(original, model(**model_inputs(batch))['transaction_logits'][:3], rtol=1e-5, atol=1e-6)

    def test_losses_and_seed(self):
        z = torch.tensor([-100., 100., 0.], requires_grad=True)
        y = torch.tensor([0., 1., 1.])
        bce = TransactionLoss(2.)(z, y)
        focal_zero = TransactionLoss(2., 'focal', 0)(z, y)
        torch.testing.assert_close(bce, focal_zero)
        focal = TransactionLoss(2., 'focal')(z, y)
        self.assertTrue(torch.isfinite(focal))
        focal.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        seed_everything(42)
        a = MuGEL().state_dict()
        seed_everything(42)
        b = MuGEL().state_dict()
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        states = []
        for _ in range(2):
            seed_everything(42)
            model = MuGEL(hidden=16)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            sample = graph()
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                z = model(**model_inputs(sample))['transaction_logits'][sample.y_mask]
                loss = TransactionLoss(2.)(z, sample.y[sample.y_mask])
                loss.backward()
                optimizer.step()
            states.append(model.state_dict())
        self.assertTrue(all(torch.equal(states[0][k], states[1][k]) for k in states[0]))

    def test_training_checkpoint_and_frozen_threshold(self):
        from test_data_mvp import fixture
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = fixture(root / 'data')
            del dataset
            for name, values in [('split', [0, 0, 0, 1, 1, 2, 2]), ('y', [0, 1, 0, 0, 1, 0, 1])]:
                array = np.load(root / 'data' / f'{name}.npy', mmap_mode='r+')
                array[:] = values
                array.flush()
                del array
            config = dict(seed=42, data_dir=str(root / 'data'), run_dir=str(root / 'run'),
                          device='cpu', train_size=0, val_size=0, test_size=0, train_positives=0,
                          batch_size=2, hidden=8, embedding_dim=2, dropout=0., loss='bce', gamma=2.,
                          lr=.001, weight_decay=0., epochs=2, smoke=True)
            result = fit(config)
            restored = evaluate_checkpoint(root / 'run/best.pt')
            self.assertEqual(result['test'], restored)
            self.assertEqual(result['threshold_source'], 'validation_f1')
            self.assertTrue((root / 'run/sample_ids.npz').exists())
            gc.collect()


if __name__ == '__main__':
    unittest.main()
