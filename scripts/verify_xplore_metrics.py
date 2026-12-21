"""Independently recompute metrics from saved full-split predictions."""
import argparse
import json
from pathlib import Path

import numpy as np


def recompute(y, scores, threshold):
    tn, fp, fn, tp = map(int, np.bincount(2*y+(scores >= threshold), minlength=4))
    f1_pos = 2*tp/max(2*tp+fn+fp,1)
    f1_neg = 2*tn/max(2*tn+fn+fp,1)
    score_values, buckets, counts = np.unique(scores, return_inverse=True, return_counts=True)
    positives = np.bincount(buckets, weights=y, minlength=len(score_values))
    npos = positives.sum(); nneg = len(y)-npos
    if npos <= 0 or nneg <= 0:
        raise ValueError('XploreML verification requires both classes')
    precision = positives[::-1].cumsum()/counts[::-1].cumsum()
    ap = float(np.dot(precision,positives[::-1])/npos)
    midpoint = np.cumsum(counts) - (counts-1)/2
    auc = float((np.dot(positives,midpoint)-npos*(npos+1)/2)/(npos*nneg))
    return dict(f1=(f1_pos+f1_neg)/2,f1_positive=f1_pos,f1_negative=f1_neg,auprc=ap,roc_auc=auc,
                confusion_matrix=dict(tn=tn,fp=fp,fn=fn,tp=tp))


def validation_cutoff(y, p):
    values, inverse, counts = np.unique(p,return_inverse=True,return_counts=True)
    positives = np.bincount(inverse,weights=y,minlength=len(values))
    tp = np.r_[0,positives[::-1].cumsum()]
    fp = np.r_[0,(counts-positives)[::-1].cumsum()]
    fn,tn = y.sum()-tp,len(y)-y.sum()-fp
    objective = tp/np.maximum(2*tp+fp+fn,1) + tn/np.maximum(2*tn+fn+fp,1)
    return float(np.r_[np.nextafter(values[-1],np.inf),values[::-1]][np.argmax(objective)])


def verify(run, dataset='XploreML'):
    result = json.loads((run/'metrics.json').read_text(encoding='utf-8'))
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    folder = Path(config['data_dir'])
    split = np.load(folder/'split.npy',mmap_mode='r')
    labels = np.load(folder/'y.npy',mmap_mode='r')
    native = np.load(folder/'transaction_id.npy',mmap_mode='r')
    meta = json.loads((folder/'meta.json').read_text(encoding='utf-8'))
    if meta['dataset'] != dataset or config.get('limit') or config.get('f1_average') != 'macro':
        raise ValueError(f'Expected the full {dataset} macro-F1 experiment')
    report = {'rows':{},'scores':{},'gate_status':result['gate_status']}
    with np.load(run/'sample_ids.npz') as ids, np.load(run/'predictions.npz') as pred:
        for code,name in enumerate(('train','val','test')):
            expected = np.flatnonzero(split == code)
            np.testing.assert_array_equal(ids[name],expected)
            report['rows'][name] = len(expected)
        np.testing.assert_array_equal(ids['train'],ids['labeled_train'])
        np.testing.assert_array_equal(native[ids['test']],pred['transaction_id'])
        for short, name in (('val','validation'),('test','test')):
            y = pred['y_'+short].astype(np.int64)
            np.testing.assert_array_equal(y,labels[ids[short]])
            threshold = validation_cutoff(pred['y_val'],pred['val'])
            assert threshold == result[name]['threshold']
            observed = recompute(y,pred[short],threshold)
            assert observed['confusion_matrix'] == result[name]['confusion_matrix']
            for key in ('f1','f1_positive','f1_negative','auprc','roc_auc'):
                np.testing.assert_allclose(observed[key],result[name][key],rtol=1e-12,atol=1e-14)
            report['scores'][name] = observed
        base = recompute(pred['y_test'].astype(np.int64),pred['base_test'],validation_cutoff(pred['y_val'],pred['base_val']))
        for key in ('f1','auprc','roc_auc'):
            np.testing.assert_allclose(base[key],result['base_test'][key],rtol=1e-12,atol=1e-14)
        report['scores']['base_test'] = base
    report['verified'] = True
    (run/'metrics_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def verify_frozen(run, validation_run=None):
    """Independently check the frozen AMLworld validation cutoff and test scores."""
    report = json.loads((run/'metrics.json').read_text(encoding='utf-8'))
    validation_run = validation_run or Path(report['validation_run'])
    selected = json.loads((validation_run/'metrics.json').read_text(encoding='utf-8'))
    with np.load(validation_run/'validation_predictions.npz') as val, np.load(run/'test_predictions.npz') as test:
        if np.intersect1d(val['row_id'],test['row_id']).size:
            raise ValueError('Validation and test targets overlap')
        result = {}
        for test_name, val_name, key in [('test','validation','score'),('base_test','base_validation','base_score')]:
            val_key = key if key in val.files else 'score'
            val_result = selected.get(val_name, selected['validation'])
            threshold = validation_cutoff(val['y'],val[val_key])
            if threshold != val_result['threshold'] or threshold != report[test_name]['threshold']:
                raise ValueError('Test threshold differs from frozen validation cutoff')
            actual = recompute(test['y'].astype(np.int64),test[key],threshold)
            declared = report[test_name]
            assert int(test['y'].sum())==declared['positives'] and len(test['y'])==declared['count']
            assert actual['confusion_matrix']==declared['confusion_matrix']
            for name in ('f1','auprc','roc_auc','f1_positive'):
                np.testing.assert_allclose(actual[name],declared[name],rtol=1e-12,atol=1e-14)
            result[test_name] = actual
    result['verified'] = True
    (run/'metrics_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir',type=Path)
    p.add_argument('--dataset',default='XploreML')
    p.add_argument('--frozen-semantic',action='store_true')
    p.add_argument('--validation-run',type=Path)
    args = p.parse_args()
    print(json.dumps(verify_frozen(args.run_dir,args.validation_run) if args.frozen_semantic
                     else verify(args.run_dir,args.dataset),indent=2))
