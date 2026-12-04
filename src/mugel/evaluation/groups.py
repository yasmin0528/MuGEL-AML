"""Separate risk prevalence and reference coverage for deterministic account candidates."""
from .explain import evaluate_structures


def candidate_diagnostics(dataset, ids):
    labels = dataset.a['y']
    positive = negative = unknown = 0
    for row in ids:
        for group in dataset.sample(int(row))['group_ids']:
            values = labels[group]
            if (values == 1).any():
                positive += 1
            elif (values == 0).all():
                negative += 1
            else:
                unknown += 1
    name = dataset.meta.get('dataset', '')
    kind = 'Alert' if name == 'XploreML' else 'Pattern' if name.startswith('amlsim_') else 'unavailable'
    return dict(candidate_risk_labels=dict(positive=positive, negative=negative, unknown=unknown),
                reference_kind=kind, reference_coverage=evaluate_structures(dataset,ids))
