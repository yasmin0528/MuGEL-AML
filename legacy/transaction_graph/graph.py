"""Archived target-causal transaction-node graph extraction."""
import numpy as np
from mugel.data.index import History


class TransactionHistory(History):
    def predecessors(self, target):
        # Match dtype: NumPy can otherwise copy the entire int32 edge index.
        query = np.asarray(target, dtype=self.flow_dst.dtype)
        a = np.searchsorted(self.flow_dst, query, side='left')
        b = np.searchsorted(self.flow_dst, query, side='right')
        return self.flow_src[a:b]

    def views(self, target, anchors):
        """Exact visible hyperedges touching anchors; one incoming flow hop.

        This is a local training sample, not the complete historical graph.
        Hyperedges included here retain all visible members; no clique expansion.
        """
        d, cfg = self.data, self.config
        cutoff = int(d['timestamp'][target])
        anchors = np.unique(np.r_[anchors, target]).astype(np.int64)
        if np.any((d['timestamp'][anchors] >= cutoff) & (anchors != target)):
            raise ValueError('Noncausal anchor')
        temporal, frequency = {}, {}
        for node in anchors:
            for role in ('src', 'dst'):
                account = int(d[role][node])
                w = int(d['timestamp'][node] // cfg['temporal_window'])
                key = (account, w, role)
                if key not in temporal:
                    ids = self.visible_account(account, target, w * cfg['temporal_window'], role)
                    temporal[key] = ids[d['timestamp'][ids] < (w + 1) * cfg['temporal_window']]
            s, r = int(d['src'][node]), int(d['dst'][node])
            w = int(d['timestamp'][node] // cfg['frequency_window'])
            key = (s, r, w)
            if key not in frequency:
                ids = self.visible_account(s, target, w * cfg['frequency_window'], 'src')
                frequency[key] = ids[(d['dst'][ids] == r) & (d['timestamp'][ids] < (w + 1) * cfg['frequency_window'])]
        temporal = [v for v in temporal.values() if len(v) >= 2]
        frequency = [v for v in frequency.values() if len(v) >= cfg['min_frequency']]
        predecessors = [self.predecessors(int(i)) for i in anchors]
        nodes = np.unique(np.concatenate([anchors] + temporal + frequency + predecessors)).astype(np.int64)
        # Include every global flow edge whose endpoints are both in this sample.
        queries = nodes.astype(self.flow_dst.dtype, copy=False)
        starts = np.searchsorted(self.flow_dst, queries, side='left')
        stops = np.searchsorted(self.flow_dst, queries, side='right')
        lengths = stops - starts
        targets = np.repeat(np.arange(len(nodes)), lengths)
        positions = np.arange(len(targets)) + np.repeat(starts - (lengths.cumsum() - lengths), lengths)
        incoming = self.flow_src[positions]
        sources = np.searchsorted(nodes, incoming)
        valid = nodes[sources.clip(max=len(nodes)-1)] == incoming
        edges = np.vstack((sources[valid], targets[valid]))
        a, b = nodes[edges[0]], nodes[edges[1]]
        known = (d['currency_received'][a] != 0) & (d['currency_paid'][b] != 0)
        comparable = known & (d['currency_received'][a] == d['currency_paid'][b]) & (d['amount'][a, 1] > 0)
        ratio = np.zeros(len(a), dtype=np.float64)
        ratio[comparable] = np.log1p(d['amount'][b[comparable], 0] / d['amount'][a[comparable], 1])
        attr = np.column_stack([(d['timestamp'][b] - d['timestamp'][a]) / cfg['flow_window'], ratio, comparable]).astype(np.float32)

        def incidence(groups):
            if not groups:
                return np.empty((2, 0), np.int64)
            return np.vstack([np.concatenate([np.searchsorted(nodes, g) for g in groups]),
                              np.repeat(np.arange(len(groups)), [len(g) for g in groups])])
        return nodes, edges, attr, incidence(temporal), incidence(frequency), len(temporal), len(frequency)
