"""Supervision only: never imported by graph or candidate builders."""
import csv
from decimal import Decimal
from collections import defaultdict
import numpy as np


def transaction_key(row):
    fields = list(row[:10])
    for i in (5, 7):
        fields[i] = str(Decimal(str(fields[i])).normalize())
    return tuple(fields)


def read_patterns(path):
    lookup = defaultdict(list)
    names = []
    active = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("BEGIN"):
                if active is not None:
                    raise ValueError("Nested pattern block")
                active = len(names)
                names.append(line.split(" - ", 1)[1])
            elif line.startswith("END"):
                if active is None:
                    raise ValueError("Unexpected pattern end")
                active = None
            else:
                if active is None:
                    raise ValueError("Pattern transaction outside block")
                key = transaction_key(next(csv.reader([line])))
                if active in lookup[key]:
                    raise ValueError("Duplicate transaction inside pattern")
                lookup[key].append(active)
    if active is not None:
        raise ValueError("Unclosed pattern block")
    return dict(lookup), names


def candidate_labels(candidates, y):
    values = []
    for members in candidates:
        labels = y[members]
        values.append(1 if np.any(labels == 1) else 0 if np.all(labels == 0) else -1)
    values = np.asarray(values, dtype=np.int64)
    return values, values >= 0


def reference_labels(nodes, membership, y, supported):
    """Sparse positive membership plus node-level known/unknown mask.

    Missing entries are negatives ONLY for nodes with a true mask. Global event
    IDs are remapped locally; absence of an event in this sample is not a target.
    """
    if not supported:
        return np.empty((2, 0), np.int64), np.zeros(len(nodes), bool), np.empty(0, np.int64)
    left = np.searchsorted(membership[0], nodes, side="left")
    right = np.searchsorted(membership[0], nodes, side="right")
    pairs = [(i, int(g)) for i, (a, b) in enumerate(zip(left, right))
             for g in membership[1, a:b]]
    groups = np.unique([g for _, g in pairs]).astype(np.int64)
    mask = (y[nodes] == 0) | (right > left)
    index = np.array([(i, np.searchsorted(groups, g)) for i, g in pairs], dtype=np.int64)
    return index.T.reshape(2, -1), mask, groups


class EventIndex:
    def __init__(self, membership, timestamp):
        self.timestamp = timestamp
        self.by_tx = defaultdict(set)
        self.by_event = defaultdict(list)
        for tx, event in membership.T.tolist():
            self.by_tx[tx].add(event)
            self.by_event[event].append(tx)
        self.by_event = {e: np.unique(ids) for e, ids in self.by_event.items()}

    def visible(self, event, target):
        ids = self.by_event[event]
        return set(ids[(self.timestamp[ids] < self.timestamp[target]) | (ids == target)].tolist())


def make_member_targets(candidates, target, events, labels):
    from fractions import Fraction
    values, matched, status = [], [], []
    for candidate in candidates:
        members = set(candidate.tolist())
        relevant = set().union(*(events.by_tx.get(i, ()) for i in members))
        scores = {}
        for event in relevant:
            visible = events.visible(event, target)
            scores[event] = Fraction(len(visible & members), len(visible | members))
        winners = [e for e in scores if scores[e] == max(scores.values())]
        event = winners[0] if len(winners) == 1 else -1
        matched.append(event)
        status.append(1 if event >= 0 else 2 if winners else 0)
        for i in candidate:
            known = events.by_tx.get(i, ())
            values.append(int(event in known) if event >= 0 and (known or labels[i] == 0) else -1)
    y = np.asarray(values, dtype=np.int64)
    return y, y >= 0, np.array(matched, dtype=np.int64), np.array(status, dtype=np.int64)
