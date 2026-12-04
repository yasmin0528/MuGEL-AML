"""Data audit and causal PyG smoke only. No model imports, training, or API calls."""
import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mugel.data.audit import audit_dataset
from legacy.phase1 import CausalDataset, SamplerConfig

ROOT = Path(__file__).resolve().parents[1]


def peak_memory():
    if os.name != 'nt':
        return None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in
            ('peak_working', 'working', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    ok = query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return int(counters.peak_working) if ok else None


def smoke(folder, config):
    results = {}
    for split in ('train', 'val', 'test'):
        started = time.perf_counter()
        ds = CausalDataset(folder, split, config)
        try:
            indices = np.linspace(0, len(ds)-1, 6, dtype=int)
            samples, latency = [], []
            for index in indices:
                before = time.perf_counter()
                samples.append(ds[int(index)])
                latency.append(time.perf_counter()-before)
            batch = next(iter(DataLoader(Subset(ds, indices.tolist()), batch_size=6, num_workers=0)))
            for original, restored in zip(samples, batch.to_data_list()):
                for key, value in original:
                    if torch.is_tensor(value):
                        assert torch.equal(value, restored[key]), key
            account_offset = tx_offset = edge_offset = 0
            for s in samples:
                actual = batch.flow_edge_index[:, edge_offset:edge_offset+s.num_nodes]
                assert torch.equal(actual, s.flow_edge_index+account_offset)
                account_offset += len(s.account_id)
                tx_offset += s.num_nodes
                edge_offset += s.num_nodes
            results[split] = dict(samples=len(samples), targets=[int(s.id[s.target_mask][0]) for s in samples],
                                 latency_ms_p50=float(np.median(latency)*1000),
                                 latency_ms_max=float(max(latency)*1000),
                                 max_accounts=max(len(s.account_id) for s in samples),
                                 max_history=max(s.num_nodes-1 for s in samples),
                                 tensor_bytes=sum(v.numel()*v.element_size() for s in samples for _, v in s if torch.is_tensor(v)),
                                 batch_roundtrip='passed', elapsed_seconds=time.perf_counter()-started)
        finally:
            ds.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'legacy/config_snapshots/phase1.json')
    parser.add_argument('--mode', choices=['all', 'audit', 'smoke'], default='all')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    def resolve(path):
        p = Path(path)
        return p if p.is_absolute() else ROOT / p
    output = resolve(cfg['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    results = dict(config=cfg, mode=args.mode, datasets={})
    for dataset, windows in cfg['datasets'].items():
        print(f'Start {dataset}', flush=True)
        folder = resolve(cfg['processed_root']) / dataset
        entry = {}
        if args.mode in ('all', 'audit'):
            entry['audit'] = audit_dataset(dataset, resolve(cfg['raw_root']), folder, output)
            if entry['audit']['status'] != 'passed':
                raise RuntimeError(f'Audit failed: {dataset}; inspect saved report')
        if args.mode in ('all', 'smoke'):
            entry['smoke'] = smoke(folder, SamplerConfig(**cfg['sampler'], **windows))
        results['datasets'][dataset] = entry
        results['process_peak_working_set_bytes'] = peak_memory()
        (output / f'{args.mode}_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Passed {dataset}', flush=True)
    print(output, flush=True)


if __name__ == '__main__':
    main()
