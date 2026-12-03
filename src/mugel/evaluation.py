"""Binary evaluation without sklearn; AUPRC uses average precision (step area)."""
import numpy as np


def ranked_counts(y, probability):
    y, probability = np.asarray(y, dtype=np.int64), np.asarray(probability, dtype=float)
    if len(y) == 0 or y.shape != probability.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(probability).all():
        raise ValueError('Expected nonempty binary labels and finite probabilities')
    order = np.argsort(-probability, kind='stable')
    scores, labels = probability[order], y[order]
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(y) - 1]
    tp = labels.cumsum()[ends]
    fp = ends + 1 - tp
    return scores[ends], tp, fp, int(y.sum()), len(y) - int(y.sum())


def choose_threshold(y, probability):
    scores, tp, fp, positive, negative = ranked_counts(y, probability)
    if not positive or not negative:
        return .5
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


def stage2_metrics(records, thresholds=None):
    """Records are separate target snapshots. Event sets use chronological IDs."""
    thresholds = {} if thresholds is None else dict(thresholds)
    result = {}
    for name in ('tx', 'candidate_risk', 'member'):
        y = np.concatenate([r[name][0] for r in records])
        p = np.concatenate([r[name][1] for r in records])
        valid = y >= 0
        y, p = y[valid], p[valid]
        if name not in thresholds:
            thresholds[name] = choose_threshold(y, p) if len(np.unique(y)) == 2 else .5
        metrics = binary_metrics(y, p, thresholds[name]) if len(y) else dict(
            count=0, positives=0, positive_ratio=None, auprc=None, roc_auc=None,
            precision=None, recall=None, f1=None, threshold=thresholds[name])
        result.update({name + '_' + k: v for k, v in metrics.items()})
    macro, recovery, covered, events = [], [], [], set()
    status = np.bincount(np.concatenate([r['status'] for r in records]), minlength=3)
    result.update(match_no_intersection=int(status[0]), match_success=int(status[1]), match_tie=int(status[2]))
    unknown = 0
    for record in records:
        labels, prob = record['member']
        risks = record['candidate_risk'][1]
        unknown += int((labels < 0).sum())
        predictions, proposals = [], []
        for g in range(len(risks)):
            indices = record['group'] == g
            known = indices & (labels >= 0)
            if known.any():
                truth = labels[known] == 1
                pred = prob[known] >= thresholds['member']
                macro.append(2 * (truth & pred).sum() / max(1, truth.sum() + pred.sum()))
            if record['events']:
                proposals.append(set(record['ids'][indices].tolist()))
                keep = indices & record['known_tx'] & (prob >= thresholds['member'])
                if risks[g] >= thresholds['candidate_risk']:
                    predictions.append(set(record['ids'][keep].tolist()))
        for event, visible in record['events'].items():
            if len(visible) >= 2:
                events.add(event)
                covered.append(any(len(c & visible) >= 2 for c in proposals))
                recovery.append(max((len(c & visible) / len(c | visible) for c in predictions), default=0.))
    result.update(member_macro_f1=float(np.mean(macro)) if macro else None,
                  member_masked_associations=unknown,
                  member_unknown_annotations=sum(int((~r['known_tx']).sum()) for r in records),
                  event_recovery_target_pairs=len(recovery), event_recovery_unique_events=len(events),
                  event_recovery_dfs_coverage=float(np.mean(covered)) if covered else None,
                  event_recovery_mean_jaccard=float(np.mean(recovery)) if recovery else None,
                  event_recovery_at_05=float(np.mean(np.asarray(recovery) >= .5)) if recovery else None)
    return result, thresholds
