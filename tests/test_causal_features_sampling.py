import unittest

import numpy as np

from mugel.data.features import FEATURE_NAMES, NO_BALANCE_NAMES, NO_BALANCE_PROFILE, compute_features
from mugel.data.sampling import PAYSIM_COLUMNS, SamplingConfig, TargetSampler


class Features:
    def __init__(self, raw):
        self.raw = raw

    def take(self, rows):
        return self.raw[rows]


def example(future=False, same_step_peer=False):
    src = np.array([0, 2, 0, 0, 0, 0] + ([0] if future else []))
    dst = np.array([1, 0, 1, 1, 2, 1] + ([1] if future else []))
    times = np.array([0, 1, 2, 3, 3, 4] + ([5] if future else []))
    currency = np.array([1, 1, 2, 1, 1, 1] + ([1] if future else []))
    type_codes = np.array([1, 2, 1, 2, 1, 2] + ([1] if future else []))
    if same_step_peer:
        src = np.insert(src, 5, 0)
        dst = np.insert(dst, 5, 2)
        times = np.insert(times, 5, 3)
        currency = np.insert(currency, 5, 1)
        type_codes = np.insert(type_codes, 5, 1)
    amounts = np.repeat(np.exp(np.arange(1, len(src)+1))[:, None]-1, 2, axis=1)
    oldbalance_orig = np.arange(len(src), dtype=np.float64)
    oldbalance_dest = np.arange(len(src), dtype=np.float64) * 2
    output = np.empty((len(src), len(FEATURE_NAMES)), np.float32)
    compute_features(src, dst, times, amounts, currency, currency, np.argsort(src, kind='stable'),
                     np.argsort(dst, kind='stable'), output, 3, 2, True,
                     type_codes=type_codes, transfer_code=1, cash_out_code=2,
                     oldbalance_orig=oldbalance_orig, oldbalance_dest=oldbalance_dest)
    return output


class CausalFeatureTests(unittest.TestCase):
    def test_formal_windows_ignore_other_accounts_and_future_steps(self):
        src = np.array([0, 1, 0, 0, 0])
        dst = np.array([2, 2, 2, 2, 2])
        time = np.array([0, 1, 2, 2, 3])
        type_codes = np.array([0, 0, 1, 1, 1])
        currency = np.zeros(len(time), dtype=np.int64)

        def compute(values):
            out = np.empty((len(time), len(NO_BALANCE_NAMES)), np.float32)
            amount = np.column_stack((values, values))
            compute_features(src, dst, time, amount, currency, currency,
                             np.argsort(src, kind='stable'), np.argsort(dst, kind='stable'),
                             out, 24, 4, False, type_codes=type_codes, transfer_code=0,
                             cash_out_code=1, no_balance=True)
            return out

        original = compute([10., 20., 30., 40., 50.])
        index = {name: i for i, name in enumerate(NO_BALANCE_NAMES)}
        self.assertAlmostEqual(original[2, index['sender_transfer_count_24']], np.log1p(1))
        self.assertAlmostEqual(original[2, index['sender_amount_sum_72']], np.log1p(10), places=6)
        np.testing.assert_array_equal(original[2], compute([10., 20., 30., 999., 999.])[2])

    def test_type_sampler_applies_quotas_and_respects_missing_oof(self):
        n = 180
        kinds = np.arange(n) % 3
        y = np.zeros(n, dtype=np.int8)
        y[[0, 1, 3, 4, 6, 7]] = 1
        arrays = dict(transaction_type=kinds, split=np.zeros(n), y=y,
                      x=np.ones((n, 4)), categories=np.tile(kinds[:, None], (1, 3)))
        features = Features(np.zeros((n, len(NO_BALANCE_NAMES))))
        features.names = NO_BALANCE_NAMES
        meta = dict(feature_profile=NO_BALANCE_PROFILE, transaction_types=['TRANSFER', 'CASH_OUT', 'PAYMENT'])
        cfg = SamplingConfig(epoch_size=100, positive_fraction=.1, positive_max_repeats=2,
                             feature_columns=PAYSIM_COLUMNS, paysim_type_sampling=True)
        scores = np.linspace(0, 1, n)
        scores[:9] = np.nan
        sampler = TargetSampler(np.arange(n), arrays, features, meta, cfg, oof_scores=scores)
        draw = sampler.draw()
        np.testing.assert_array_equal(draw, sampler.draw())
        pos, neg = draw[y[draw] == 1], draw[y[draw] == 0]
        np.testing.assert_array_equal(np.bincount(kinds[pos]), [5, 5])
        np.testing.assert_array_equal(np.bincount(kinds[neg]), [36, 36, 18])
        self.assertEqual(len(np.unique(neg)), 90)
        self.assertLessEqual(np.bincount(pos).max(), 2)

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
        self.assertAlmostEqual(x[5, names['sender_transfer_count_24']], np.log1p(3))
        self.assertAlmostEqual(x[5, names['sender_cash_out_count_24']], np.log1p(1))
        self.assertAlmostEqual(x[5, names['receiver_transfer_count_24']], np.log1p(2))
        self.assertAlmostEqual(x[5, names['receiver_cash_out_count_24']], np.log1p(1))
        self.assertEqual(x[0, names['oldbalance_orig_zero']], 1.)
        self.assertEqual(x[0, names['oldbalance_dest_zero']], 1.)
        self.assertAlmostEqual(x[5, names['oldbalance_orig_log']], np.log1p(5))
        expected_sum = (np.exp(3)-1) + (np.exp(4)-1) + (np.exp(5)-1)
        self.assertAlmostEqual(x[5, names['sender_amount_sum_short']], np.log1p(expected_sum), places=5)
        np.testing.assert_allclose(x, example(future=True)[:len(x)])
        np.testing.assert_allclose(x[3], example(same_step_peer=True)[3])

    def test_invalid_balance_inputs_are_rejected(self):
        src = np.array([0, 0, 0])
        dst = np.array([1, 1, 1])
        times = np.array([0, 1, 2])
        amount = np.ones((3, 2))
        output = np.empty((3, len(FEATURE_NAMES)), np.float32)
        kwargs = dict(type_codes=np.array([1, 2, 1]), transfer_code=1, cash_out_code=2,
                      oldbalance_orig=np.array([0., -1., 2.]), oldbalance_dest=np.ones(3))
        with self.assertRaisesRegex(ValueError, 'finite and nonnegative'):
            compute_features(src, dst, times, amount, np.ones(3), np.ones(3),
                             np.argsort(src, kind='stable'), np.argsort(dst, kind='stable'),
                             output, 2, 1, False, **kwargs)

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
