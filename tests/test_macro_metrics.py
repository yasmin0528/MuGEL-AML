import unittest

import numpy as np

from mugel.evaluation.metrics import choose_threshold, transaction_metrics


class MacroMetricsTests(unittest.TestCase):
    def test_rank_ties_and_macro_f1_hand_calculation(self):
        # The tied third-positive/first-negative score contributes half a ROC win.
        labels = [1, 1, 0, 1, 0, 0, 0]
        scores = [.9, .8, .8, .4, .3, .2, .1]
        result = transaction_metrics(labels, scores, .8, f1_average='macro')
        self.assertEqual(result['confusion_matrix'], dict(tp=2, fp=1, fn=1, tn=3))
        self.assertAlmostEqual(result['f1'], (4/6+6/8)/2)
        self.assertAlmostEqual(result['auprc'], (1+2/3+3/4)/3)
        self.assertAlmostEqual(result['roc_auc'], 10.5/12)

    def test_macro_threshold_can_select_all_negative(self):
        y = np.array([0, 0, 0, 1])
        p = np.array([.9, .9, .9, .9])
        cutoff = choose_threshold(y, p, 'macro')
        self.assertGreater(cutoff, .9)
        self.assertAlmostEqual(transaction_metrics(y,p,cutoff,f1_average='macro')['f1'], 3/7)

    def test_macro_cutoff_matches_exhaustive_threshold_search(self):
        y = np.array([1,0,1,0,0,0,1])
        p = np.array([.2,.3,.7,.7,.4,.1,.5])
        candidates = np.r_[np.nextafter(p.max(),np.inf),np.unique(p)[::-1]]
        f1 = [transaction_metrics(y,p,cutoff,f1_average='macro')['f1'] for cutoff in candidates]
        self.assertEqual(choose_threshold(y,p,'macro'), candidates[np.argmax(f1)])
