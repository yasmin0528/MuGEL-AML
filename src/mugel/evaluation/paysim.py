"""Metrics and ordered prediction artifacts shared by the formal PaySim runs."""
import json
from pathlib import Path

import numpy as np

from .metrics import transaction_metrics


def report(labels, scores, threshold, codes, vocabulary):
    result = transaction_metrics(labels, scores, threshold, f1_average='macro')
    result['by_type'] = {}
    for code, name in enumerate(vocabulary):
        mask = codes == code
        if mask.any():
            result['by_type'][name] = transaction_metrics(
                labels[mask], scores[mask], threshold, f1_average='macro')
    return result


def save_evaluation(folder, split, ids, transaction_ids, labels, scores, result):
    folder = Path(folder)
    prediction_path = folder / f'{split}_predictions.npz'
    np.savez(prediction_path, row_id=ids, transaction_id=transaction_ids, y=labels, score=scores)
    (folder / f'{split}_metrics.json').write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
