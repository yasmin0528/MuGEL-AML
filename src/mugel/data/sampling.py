"""Train-only target sampling. Historical graph nodes are never resampled."""
from dataclasses import dataclass

import numpy as np
from .features import FEATURE_NAMES, NO_BALANCE_PROFILE


STATIC_COLUMNS = ('sender_count', 'sender_short_count', 'sender_amount_deviation',
                  'receiver_count', 'receiver_short_count', 'receiver_amount_deviation', 'pair_count')
PAYSIM_COLUMNS = STATIC_COLUMNS + ('sender_count_72', 'receiver_count_72',
                                   'type_amount_percentile', 'type_amount_iqr_deviation')


@dataclass(frozen=True)
class SamplingConfig:
    positive_fraction: float = .05
    epoch_size: int | None = None
    positive_max_repeats: int = 4
    strength: float = 1.
    min_weight: float = .5
    max_weight: float = 2.
    hard_quantile: float = .8
    positive_components: tuple = (.30, .50, .20)
    negative_components: tuple = (.55, .30, .15)
    seed: int = 42
    feature_columns: tuple = STATIC_COLUMNS
    paysim_type_sampling: bool = False

    def __post_init__(self):
        if not (0 < self.positive_fraction < 1 and 0 < self.min_weight <= 1 <= self.max_weight
                and 0 <= self.strength <= 3 and 0 < self.hard_quantile < 1
                and isinstance(self.positive_max_repeats, int) and self.positive_max_repeats >= 1
                and (self.epoch_size is None or isinstance(self.epoch_size, int) and self.epoch_size >= 2)
                and np.isfinite([self.min_weight, self.max_weight]).all()):
            raise ValueError('Invalid sampling limits')
        for coeff in (self.positive_components, self.negative_components):
            if len(coeff) != 3 or min(coeff) < 0 or not np.isclose(sum(coeff), 1):
                raise ValueError('Each hardness mixture needs three nonnegative weights summing to one')
        if not self.feature_columns or len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError('Sampler requires distinct feature names')


def _rarity(ids, types, membership, meta):
    """Frequency of a positive's source mode, using only eligible positives."""
    _, inv, count = np.unique(types[ids], return_inverse=True, return_counts=True)
    result = 1 - np.sqrt(count[inv] / count.max())
    if not str(meta.get('dataset', '')).startswith('amlsim_') or not len(ids) or not membership.size:
        return result
    rows, groups = membership
    keep = np.isin(rows, ids)
    rows, groups = rows[keep], groups[keep]
    if len(rows):
        families = np.array([str(x).split(':', 1)[0].strip().casefold() for x in meta['group_names']])
        # Count distinct transaction/family pairs, not distinct event IDs.
        keys, family_id = np.unique(families[groups], return_inverse=True)
        pairs = np.unique(np.column_stack((rows, family_id)), axis=0)
        count = np.bincount(pairs[:, 1], minlength=len(keys))
        known = np.full(len(ids), -1.)
        np.maximum.at(known, np.searchsorted(ids, pairs[:, 0]), 1 - np.sqrt(count[pairs[:, 1]] / count.max()))
        result = np.where(known >= 0, known, result)
    return result


class TargetSampler:
    def __init__(self, eligible, arrays, features, meta, config=SamplingConfig(), oof_scores=None):
        self.config = config
        self.ids = np.asarray(eligible, dtype=np.int64)
        if (self.ids.ndim != 1 or not len(self.ids) or self.ids[0] < 0
                or self.ids[-1] >= len(arrays['split']) or np.any(np.diff(self.ids) <= 0)
                or np.any(arrays['split'][self.ids] != 0)):
            raise ValueError('Sampler requires unique sorted training IDs only')
        self.labels = arrays['y'][self.ids]
        if not np.array_equal(np.unique(self.labels), [0, 1]):
            raise ValueError('Sampler requires both training classes')
        self.pos = np.flatnonzero(self.labels == 1)
        self.neg = np.flatnonzero(self.labels == 0)
        names = tuple(getattr(features, 'names', FEATURE_NAMES))
        self.columns = [names.index(name) for name in config.feature_columns]
        self.activity = [names.index(name) for name in ('sender_count', 'receiver_count')]
        amount = arrays['x'][self.ids, 0].astype(np.float64)
        self.amount_center = (amount.mean(), max(amount.std(), 1e-6))
        del amount
        self.centers = self._centers(arrays, features)
        self.redundancy = self._redundancy(arrays, features)
        self.hardness = np.empty(len(self.ids), np.float32)
        for start in range(0, len(self.ids), 200_000):
            rows = self.ids[start:start+200_000]
            v = self._embedding(rows, arrays, features)
            d0, d1 = [np.sqrt(np.mean((v-c)**2, axis=1)) for c in self.centers]
            raw = features.raw[rows]
            isolation = np.exp(-.5 * raw[:, self.activity].sum(1))
            pos_h = config.positive_components[0]*isolation + config.positive_components[1]*np.exp(-d0)
            signatures = self._signature(rows, v, raw, arrays)
            unique = 1. / np.sqrt(np.maximum(self.redundancy[signatures], 1))
            neg_h = (config.negative_components[0] * d0/(d0+d1+1e-8)
                     + config.negative_components[1]*(1-np.exp(-d0))
                     + config.negative_components[2]*unique*(1-isolation*np.exp(-d0)))
            block = self.labels[start:start+len(rows)]
            self.hardness[start:start+len(rows)] = np.where(block == 1, pos_h, neg_h)
        membership = arrays.get('reference_membership', np.empty((2, 0), np.int64))
        self.hardness[self.pos] += config.positive_components[2] * _rarity(
            self.ids[self.pos], arrays['categories'][:, 0], membership, meta)
        # Mixed component scales differ across datasets; keep the ranking within
        # each class and prevent raw score compression from flattening weights.
        self.hard = np.zeros(len(self.ids), bool)
        self.calibration = {}
        for name, indices in (('negative', self.neg), ('positive', self.pos)):
            values = self.hardness[indices]
            low, high, cut = np.quantile(values, [.05, .95, config.hard_quantile])
            self.calibration[name] = dict(q05=float(low), q95=float(high), hard_cut=float(cut))
            if high-low > 1e-6:
                self.hard[indices] = values >= cut
                self.hardness[indices] = np.clip((values-low)/(high-low), 0, 1)
            else:
                self.hardness[indices] = .5

        size = config.epoch_size
        if size is None:
            nominal_positives = len(self.pos) * min(2, config.positive_max_repeats)
            size = max(2, min(round(nominal_positives / config.positive_fraction),
                              int(len(self.neg) / (1-config.positive_fraction))))
        self.n_pos = max(1, min(size-1, round(size * config.positive_fraction)))
        self.n_neg = size - self.n_pos
        if self.n_neg > len(self.neg) or self.n_pos > len(self.pos)*config.positive_max_repeats:
            raise ValueError('Requested epoch size/ratio exceeds the available negatives or positive repeat cap')
        self.type_pools = None
        if config.paysim_type_sampling:
            if meta.get('feature_profile') != NO_BALANCE_PROFILE:
                raise ValueError('PaySim type sampling requires the formal no-balance profile')
            self._prepare_type_pools(arrays['transaction_type'][self.ids], meta['transaction_types'], oof_scores)
        elif oof_scores is not None:
            raise ValueError('Out-of-fold scores require PaySim type sampling')

    def _embedding(self, rows, arrays, features):
        mean, std = self.amount_center
        amount = np.clip((arrays['x'][rows, 0]-mean)/std, -8, 8)
        return np.column_stack([amount, features.take(rows)[:, self.columns]])

    def _centers(self, arrays, features):
        sums = np.zeros((2, 1 + len(self.columns)))
        for idx in (self.neg, self.pos):
            for start in range(0, len(idx), 200_000):
                rows = self.ids[idx[start:start+200_000]]
                sums[int(arrays['y'][rows[0]])] += self._embedding(rows, arrays, features).sum(0, dtype=np.float64)
        return sums / np.array([[len(self.neg)], [len(self.pos)]])

    def _signature(self, rows, vectors, raw, arrays):
        amount_bin = np.floor(np.clip(vectors[:, 0]+8, 0, 15)).astype(np.int64)
        count_bin = np.floor(np.clip(raw[:, self.activity].sum(1), 0, 7)).astype(np.int64)
        return (arrays['categories'][rows, 0]*16 + amount_bin)*8 + count_bin

    def _redundancy(self, arrays, features):
        count = np.zeros(1024*16*8, np.int64)
        for start in range(0, len(self.neg), 200_000):
            rows = self.ids[self.neg[start:start+200_000]]
            signatures = self._signature(rows, self._embedding(rows, arrays, features), features.raw[rows], arrays)
            count += np.bincount(signatures, minlength=len(count))
        return count

    def weights(self, model_hardness=None, blend=0.):
        """Optional future input: per-training-target confidence difficulty in [0,1]."""
        h = self.hardness
        if model_hardness is not None:
            values = np.asarray(model_hardness)
            if values.shape != h.shape or not np.isfinite(values).all() or not 0 <= blend <= 1 or np.any((values < 0) | (values > 1)):
                raise ValueError('Invalid aligned training confidence difficulty')
            h = (1-blend)*h + blend*values
        c = self.config
        return np.clip(1 + c.strength*(2*h-1), c.min_weight, c.max_weight)

    def _prepare_type_pools(self, codes, vocabulary, scores):
        if scores is None:
            raise ValueError('PaySim type sampling requires aligned out-of-fold scores')
        scores = np.asarray(scores)
        if (scores.shape != self.labels.shape or np.isinf(scores).any()
                or np.any((scores < 0) | (scores > 1))):
            raise ValueError('Expected aligned probabilities or NaN for training rows without out-of-fold scores')
        transfer, cash_out = (vocabulary.index(name) for name in ('TRANSFER', 'CASH_OUT'))
        groups = (codes == transfer, codes == cash_out, (codes != transfer) & (codes != cash_out))
        if (self.labels[groups[2]] == 1).any():
            raise ValueError('Unexpected fraud type in PaySim training targets')
        positive_counts = (self.n_pos//2, self.n_pos-self.n_pos//2)
        first = round(.4*self.n_neg)
        negative_counts = (first, first, self.n_neg-2*first)
        self.type_pools = []
        self.oof_hardness = self.hardness.copy()
        for group, count in zip(groups[:2], positive_counts):
            rows = self.pos[group[self.pos]]
            if len(rows)*self.config.positive_max_repeats < count:
                raise ValueError('Insufficient PaySim positives for the per-type repeat cap')
            known = rows[np.isfinite(scores[rows])]
            order = np.argsort(-scores[known], kind='stable')
            if len(known):
                self.oof_hardness[known[order]] = np.linspace(0, 1, len(known)) if len(known) > 1 else .5
            self.type_pools.append((rows, count, None))
        for group, count in zip(groups, negative_counts):
            rows = self.neg[group[self.neg]]
            if len(rows) < count:
                raise ValueError('Insufficient PaySim negatives for the per-type quota')
            known = rows[np.isfinite(scores[rows])]
            hard = known[np.argsort(-scores[known], kind='stable')[:int(np.ceil(.2*len(known)))]]
            self.type_pools.append((rows, count, hard))

    def draw(self, epoch=0, model_hardness=None, blend=0.):
        rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, epoch]))
        weight = self.weights(model_hardness, blend)

        def draw_class(indices, count):
            if not count:
                return indices[:0]
            if count > len(indices):
                indices = np.repeat(indices, self.config.positive_max_repeats)
            p = weight[indices].astype(np.float64)
            # Draw positions so repeated positive tickets enforce a hard per-row cap.
            return indices[rng.choice(len(indices), count, replace=False, p=p/p.sum())]

        if self.type_pools is None:
            selected = np.r_[draw_class(self.pos, self.n_pos), draw_class(self.neg, self.n_neg)]
        else:
            c = self.config
            weight = np.clip(1+c.strength*(2*self.oof_hardness-1), c.min_weight, c.max_weight)
            draws = []
            for rows, count, hard in self.type_pools:
                if hard is None:
                    draws.append(draw_class(rows, count))
                    continue
                hard_draw = rng.choice(hard, min(count//2, len(hard)), replace=False)
                random_pool = np.setdiff1d(rows, hard_draw, assume_unique=True)
                random_draw = rng.choice(random_pool, count-len(hard_draw), replace=False)
                draws.extend((hard_draw, random_draw))
            selected = np.concatenate(draws)
        return self.ids[rng.permutation(selected)]

    def summarize(self, drawn):
        freq = np.bincount(np.searchsorted(self.ids, drawn), minlength=len(self.ids))
        result = {}
        weights = self.weights()
        for label, name in enumerate(('negative', 'positive')):
            for hard in (False, True):
                mask = (self.labels == label) & (self.hard == hard)
                w = weights[mask]
                result[('hard_' if hard else 'ordinary_') + name] = dict(count=int(mask.sum()),
                    draws=int(freq[mask].sum()), weights_min_mean_max=[float(w.min()), float(w.mean()), float(w.max())] if len(w) else None,
                    draws_per_target_histogram=np.bincount(freq[mask]).tolist())
        return result
