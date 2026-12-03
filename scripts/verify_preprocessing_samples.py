"""Smoke-test all four adapters using sparse samples across the local raw files.

This validates plumbing, not dataset-wide quality or model performance.
Original data and existing processed datasets are never modified.
"""
import csv
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from mugel.data.preprocess import ROOT, prepare
from mugel.data.labels import read_patterns, transaction_key


def main():
    report = {}
    sources = {
        'amlsim_hi_small': 'AMLSIM/HI-Small_Trans.csv',
        'amlsim_li_small': 'AMLSIM/LI-Small_Trans.csv',
        'XploreML': 'XPloreML/AMLdataset.csv',
        'PaySim': 'archive/PaySim.csv',
    }
    with tempfile.TemporaryDirectory(prefix='mugel-source-smoke-') as tmp:
        root = Path(tmp)
        for dataset, relative in sources.items():
            original = ROOT / 'data' / relative
            pieces, total = [], 0
            with pd.read_csv(original, dtype=str, chunksize=200000) as reader:
                for chunk in reader:
                    total += len(chunk)
                    # Positional sampling does not select on outcome labels.
                    pieces.append(chunk.iloc[np.linspace(0, len(chunk) - 1, min(100, len(chunk)), dtype=int)])
            frame = pd.concat(pieces, ignore_index=True)
            target = root / 'raw' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if dataset.startswith('amlsim_'):
                pattern = original.with_name(original.name.replace('_Trans.csv', '_Patterns.txt'))
                lookup, names = read_patterns(pattern)
                groups = {}
                for row in frame.itertuples(index=False, name=None):
                    for group in lookup.get(transaction_key(row), []):
                        groups.setdefault(group, []).append(row)
                lines = io.StringIO()
                for group, rows in groups.items():
                    lines.write(f'BEGIN LAUNDERING ATTEMPT - {names[group]}\n')
                    csv.writer(lines, lineterminator='\n').writerows(rows)
                    lines.write(f'END LAUNDERING ATTEMPT - {names[group]}\n')
                target.with_name(pattern.name).write_text(lines.getvalue(), encoding='utf-8')
                # Restore the duplicate Account header expected in the source CSV.
                frame = frame.rename(columns={'Account.1': 'Account'})
            frame.to_csv(target, index=False)
            with redirect_stdout(io.StringIO()):
                output = prepare(dataset, root / 'raw', root / 'processed', chunksize=137)
            meta = json.loads((output / 'meta.json').read_text(encoding='utf-8'))
            times, split = np.load(output / 'timestamp.npy'), np.load(output / 'split.npy')
            assert all(times[split == i].max() < times[split == i + 1].min() for i in (0, 1))
            report[dataset] = dict(source=str(original), source_rows_read=total,
                                   sampled_rows=len(frame), sample_positives=meta['positives'],
                                   sample_reference_groups=meta['num_reference_groups'],
                                   splits=meta['splits'], status='passed')
            print(f'{dataset}: passed, {len(frame)} sampled / {total} raw rows', flush=True)
    destination = ROOT / 'outputs' / 'preprocessing_source_smoke.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(dict(scope='sparse source sample; not full preprocessing',
                                          datasets=report), indent=2), encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
