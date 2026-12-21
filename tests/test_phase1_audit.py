"""Audit must detect corruption, rather than merely echoing metadata."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from mugel.data.audit import audit_dataset
from mugel.data.preprocess import prepare


class AuditTests(unittest.TestCase):
    def test_roundtrip_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root/'raw/archive').mkdir(parents=True)
            pd.DataFrame(dict(step=np.arange(20), nameOrig=['001']*20, nameDest=['002']*20,
                              amount=np.arange(20), type=['TRANSFER']*20,
                              oldbalanceOrg=np.arange(20, dtype=float),
                              oldbalanceDest=np.arange(20, dtype=float)*2,
                              isFraud=[0, 1]*10)).to_csv(root/'raw/archive/PaySim.csv', index=False)
            folder = prepare('PaySim', root/'raw', root/'prepared', chunksize=3)
            first = audit_dataset('PaySim', root/'raw', folder, root/'audit', chunksize=7)
            self.assertEqual(first['status'], 'passed')
            self.assertEqual(first['account_mapping']['differs_from_v2_discovery_order'], 0)
            self.assertEqual(first['groups']['group_state_unknown_transactions'], 20)
            x = np.load(folder/'x.npy')
            x[0, 0] = 999
            np.save(folder/'x.npy', x)
            second = audit_dataset('PaySim', root/'raw', folder, root/'audit', chunksize=7)
            self.assertEqual(second['status'], 'failed')
            self.assertEqual(second['mismatches']['core_features'], 1)

    def test_duplicate_record_retention(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root/'raw/archive').mkdir(parents=True)
            pd.DataFrame(dict(step=np.repeat(np.arange(10), 2), nameOrig=['a']*20, nameDest=['b']*20,
                              amount=np.ones(20), type=['TRANSFER']*20,
                              oldbalanceOrg=np.zeros(20), oldbalanceDest=np.ones(20),
                              isFraud=[0]*20)).to_csv(root/'raw/archive/PaySim.csv', index=False)
            folder = prepare('PaySim', root/'raw', root/'prepared', chunksize=3)
            result = audit_dataset('PaySim', root/'raw', folder, root/'audit', chunksize=7)
            self.assertEqual(result['status'], 'passed')
            self.assertEqual(result['exact_duplicate_records_excluding_native_id'], 10)
            self.assertEqual(result['rows'], 20)


if __name__ == '__main__':
    unittest.main()
