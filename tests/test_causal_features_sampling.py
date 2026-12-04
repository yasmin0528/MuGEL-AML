import unittest

import numpy as np

from mugel.data.features import FEATURE_NAMES, compute_features
from mugel.data.sampling import SamplingConfig, TargetSampler


class Features:
    def __init__(self, raw):
        self.raw = raw

    def take(self, rows):
        return self.raw[rows]


def example(future=False):
    src = np.array([0, 2, 0, 0, 0, 0] + ([0] if future else []))
    dst = np.array([1, 0, 1, 1, 2, 1] + ([1] if future else []))
    times = np.array([0, 1, 2, 3, 3, 4] + ([5] if future else []))
    currency = np.array([1, 1, 2, 1, 1, 1] + ([1] if future else []))
    amounts = np.repeat(np.exp(np.arange(1, len(src)+1))[:, None]-1, 2, axis=1)
    output = np.empty((len(src), len(FEATURE_NAMES)), np.float32)
    compute_features(src, dst, times, amounts, currency, currency, np.argsort(src, kind='stable'),
                     np.argsort(dst, kind='stable'), output, 3, 2, True)
    return output


class CausalFeatureTests(unittest.TestCase):
    def test_ties_bounds_currency_and_future(self):
        x = example()
        names = {name: i for i, name in enumerate(FEATURE_NAMES)}
        self.assertAlmostEqual(x[3, names['sender_count']], np.log1p(2))
        self.assertAlmostEqual(x[3, names['sender_short_count']], np.log1p(1))
        self.assertAlmostEqual(x[3, names['sender_opposite_count']], np.log1p(1))
        self.assertAlmostEqual(x[3, names['sender_amount_mean']], 1.)
        self.assertEqual(x[3, names['sender_amount_deviation']], 0.)
        self.assertAlmostEqual(x[4, names['sender_recent_neighbors']], np.log1p(1))
        self.assertAlmostEqual(x[5, names['sender_amount_mean']], 4.5)
        self.assertAlmostEqual(x[5, names['sender_amount_deviation']], 3.)
        self.assertAlmostEqual(x[5, names['pair_share']], 2/3)
        self.assertAlmostEqual(x[5, names['sender_recent_neighbors']], np.log1p(2))
        np.testing.assert_allclose(x, example(future=True)[:len(x)])

    def test_sampler_training_labels_only_replay_and_repeat_bound(self):
        n = 30
        rng = np.random.default_rng(15)
        data = dict(split=np.r_[np.zeros(24), np.ones(3), np.full(3, 2)],
                    y=np.zeros(n, dtype=int), x=rng.uniform(size=(n,4)),
                    categories=np.repeat(np.arange(n)[:, None] % 3, 3, axis=1))
        data['y'][[2, 5, 12]] = 1
        features = Features(rng.uniform(size=(n, len(FEATURE_NAMES))))
        cfg = SamplingConfig(epoch_size=20, positive_fraction=.30, positive_max_repeats=2)
        train = np.arange(24)
        sampler = TargetSampler(train, data, features, {}, cfg)
        sampled = sampler.draw(0)
        np.testing.assert_array_equal(sampled, sampler.draw(0))
        self.assertEqual(int(data['y'][sampled].sum()), 6)
        self.assertLess(sampled.max(), 24)
        self.assertEqual(np.unique(sampled[data['y'][sampled] == 0]).size, 14)
        self.assertEqual(np.bincount(sampled).max(), 2)
        self.assertEqual(sum(e['draws'] for e in sampler.summarize(sampled).values()), 20)
        with self.assertRaisesRegex(ValueError, 'training IDs'):
            TargetSampler(np.arange(n), data, features, {}, cfg)
        data['y'][24:] = 1
        other = TargetSampler(train, data, features, {}, cfg)
        np.testing.assert_array_equal(sampled, other.draw(0))
        np.testing.assert_array_equal(sampler.weights(), other.weights())
        np.testing.assert_array_equal(sampler.weights(np.ones(24), 1.), np.full(24, 2.))
