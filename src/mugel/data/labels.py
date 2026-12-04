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
