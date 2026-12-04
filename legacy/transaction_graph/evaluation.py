"""Archived joint candidate and membership metrics."""
import numpy as np
from mugel.evaluation.metrics import binary_metrics, choose_threshold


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
