"""Binary evaluation without sklearn; AUPRC uses average precision (step area)."""
import numpy as np


def ranked_counts(y, probability):
    y, probability = np.asarray(y), np.asarray(probability, dtype=float)
    if y.ndim != 1 or not len(y) or y.shape != probability.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(probability).all():
        raise ValueError('Expected nonempty binary labels and finite probabilities')
    y = y.astype(np.int64, copy=False)
    order = np.argsort(-probability, kind='stable')
    scores, labels = probability[order], y[order]
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(y) - 1]
    tp = labels.cumsum()[ends]
    fp = ends + 1 - tp
    return scores[ends], tp, fp, int(y.sum()), len(y) - int(y.sum())


def choose_threshold(y, probability, average='binary'):
    scores, tp, fp, positive, negative = ranked_counts(y, probability)
    if average not in ('binary', 'macro'):
        raise ValueError('Expected binary or macro F1')
    if not positive or not negative:
        return .5
    if average == 'macro':
        # The first cutoff predicts every example negative. Score ties stay grouped.
        scores = np.r_[np.nextafter(scores[0], np.inf), scores]
        tp, fp = np.r_[0, tp], np.r_[0, fp]
        positive_f1, negative_f1 = f1_by_class(tp, fp, positive-tp, negative-fp)
        return float(scores[np.argmax((positive_f1+negative_f1)*.5)])
    f1 = 2 * tp / np.maximum(tp + fp + positive, 1)
    # Descending thresholds: the highest threshold wins equal-F1 ties.
    return float(scores[int(np.argmax(f1))])


def binary_metrics(y, probability, threshold=.5):
    y, probability = np.asarray(y), np.asarray(probability)
    _, tp_curve, fp_curve, positive, negative = ranked_counts(y, probability)
    pred = probability >= threshold
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = positive - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(positive, 1)
    ap = None
    if positive:
        rec = tp_curve / positive
        ap = float(np.sum(np.diff(np.r_[0., rec]) * tp_curve / np.maximum(tp_curve + fp_curve, 1)))
    auc = None
    if positive and negative:
        auc = float(np.trapezoid(np.r_[0., tp_curve / positive], np.r_[0., fp_curve / negative]))
    return dict(count=len(y), positives=positive, positive_ratio=positive / len(y),
                auprc=ap, roc_auc=auc, precision=precision, recall=recall,
                f1=2 * tp / max(2 * tp + fp + fn, 1), threshold=float(threshold))


def f1_by_class(tp, fp, fn, tn):
    return 2*tp/np.maximum(2*tp+fp+fn,1), 2*tn/np.maximum(2*tn+fp+fn,1)


def transaction_metrics(y, probabilities, threshold, k=100, *, f1_average='binary'):
    if f1_average not in ('binary', 'macro'):
        raise ValueError('Expected binary or macro F1')
    result = binary_metrics(y, probabilities, threshold)
    if f1_average == 'macro':
        labels = np.asarray(y) == 1
        predicted = np.asarray(probabilities) >= threshold
        tp, fp = int((labels & predicted).sum()), int((~labels & predicted).sum())
        fn, tn = int((labels & ~predicted).sum()), int((~labels & ~predicted).sum())
        positive_f1, negative_f1 = f1_by_class(tp,fp,fn,tn)
        result.update(f1=float((positive_f1+negative_f1)*.5), f1_positive=float(positive_f1),
                      f1_negative=float(negative_f1), f1_average='macro',
                      confusion_matrix=dict(tp=tp,fp=fp,fn=fn,tn=tn))
    top = np.argsort(-np.asarray(probabilities), kind='stable')[:min(k,len(y))]
    result.update(precision_at_k=float(np.asarray(y)[top].mean()), k_effective=len(top))
    return result
