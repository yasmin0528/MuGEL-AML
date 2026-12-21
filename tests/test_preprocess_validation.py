"""Regression tests for source validation, chunking, and safe publication."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from mugel.data.features import FeatureStore, NO_BALANCE_NAMES, NO_BALANCE_PROFILE, build_features
from mugel.data.preprocess import prepare


class PreprocessValidation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'archive').mkdir()
        self.raw = pd.DataFrame(dict(step=np.repeat(np.arange(10), 2),
                                    nameOrig=['001'] * 20, nameDest=['002'] * 20,
                                    amount=np.arange(20), type=['TRANSFER', 'CASH_OUT'] * 10,
                                    oldbalanceOrg=np.arange(20, dtype=float),
                                    oldbalanceDest=np.arange(20, dtype=float) * 2,
                                    isFraud=[0, 1] * 10))

    def tearDown(self):
        self.temp.cleanup()

    def run_data(self, name='output', chunksize=3, **kwargs):
        self.raw.to_csv(self.root / 'archive/PaySim.csv', index=False)
        return prepare('PaySim', self.root, self.root / name, chunksize=chunksize, **kwargs)

    def test_chunk_invariance_ties_and_excluded_features(self):
        a = self.run_data('a', 3)
        self.raw['isFlaggedFraud'] = 999
        self.raw['newbalanceOrig'] = -1000000
        self.raw['oldbalanceOrg'] = 'invalid ignored value'
        self.raw = self.raw.drop(columns='oldbalanceDest')
        b = self.run_data('b', 50)
        for file in a.glob('*.npy'):
            np.testing.assert_array_equal(np.load(file), np.load(b / file.name))
        time, split = np.load(a / 'timestamp.npy'), np.load(a / 'split.npy')
        for i in (0, 1):
            self.assertLess(time[split == i].max(), time[split == i + 1].min())
        self.assertEqual(json.loads((a / 'accounts.json').read_text()), ['001', '002'])

    def test_invalid_inputs_leave_no_published_output(self):
        original = self.raw.copy()
        for column, value in [('isFraud', 256), ('step', '1.5'),
                              ('step', '9223372036854775808'), ('nameOrig', ' '),
                              ('amount', 'inf'), ('amount', -1)]:
            with self.subTest(column=column, value=value):
                self.raw = original.astype(object)
                self.raw.loc[0, column] = value
                with self.assertRaises(ValueError):
                    self.run_data()
                self.assertEqual(list((self.root / 'output').iterdir()), [])

    def test_invalid_pretransaction_balances_fail_closed(self):
        original = self.raw.copy()
        for value in (-1, 'nan', 'inf', ''):
            with self.subTest(value=value):
                self.raw = original.astype(object)
                self.raw.loc[0, 'oldbalanceOrg'] = value
                with self.assertRaises(ValueError):
                    self.run_data(balance_features=True)
                self.assertEqual(list((self.root / 'output').iterdir()), [])
        self.raw = original.drop(columns='oldbalanceDest')
        with self.assertRaisesRegex(ValueError, 'oldbalanceDest'):
            self.run_data(balance_features=True)

    def test_formal_profile_rejects_legacy_balance_artifacts(self):
        folder = self.run_data('legacy', balance_features=True)
        build_features(folder, self.root/'legacy_features')
        with self.assertRaisesRegex(ValueError, 'requires prepared feature profile'):
            FeatureStore(folder, self.root/'legacy_features', NO_BALANCE_PROFILE)

    def test_feature_sidecar_builds_formal_causal_features(self):
        folder = self.run_data('prepared', chunksize=3)
        inventory = build_features(folder, self.root / 'features', long_window=24, short_window=4)
        values = np.load(self.root / 'features/features.npy')
        names = {name: index for index, name in enumerate(NO_BALANCE_NAMES)}
        self.assertEqual(values.shape, (20, 35))
        self.assertEqual(inventory['fit_split'], 'train')
        self.assertEqual(inventory['feature_profile'], NO_BALANCE_PROFILE)
        self.assertEqual(values[10, names['sender_count_72']], np.float32(np.log1p(10)))
        self.assertAlmostEqual(values[10, names['sender_transfer_count_24']], np.log1p(5))
        # Both transactions at step 5 see only steps 0 through 4 as history.
        self.assertAlmostEqual(values[10, names['sender_transfer_count_24']],
                               values[11, names['sender_transfer_count_24']])
        self.assertTrue(np.isfinite(values).all())
        self.assertFalse(any('balance' in p.stem for p in folder.glob('*.npy')))
        store = FeatureStore(folder, self.root/'features', NO_BALANCE_PROFILE)
        self.assertEqual(store.names, NO_BALANCE_NAMES)

    def test_existing_output_preserved(self):
        path = self.run_data()
        manifest = (path / 'meta.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_data()
        self.assertEqual((path / 'meta.json').read_bytes(), manifest)

    def test_empty_and_single_timestamp_fail_cleanly(self):
        original = self.raw.copy()
        self.raw = original.iloc[:0]
        with self.assertRaisesRegex(ValueError, 'empty'):
            self.run_data()
        self.raw = original
        self.raw['step'] = 1
        with self.assertRaisesRegex(ValueError, 'distinct timestamps'):
            self.run_data()
        self.assertEqual(list((self.root / 'output').iterdir()), [])

    def test_xplore_native_ids_and_reference_validation(self):
        folder = self.root / 'XPloreML'
        folder.mkdir()
        raw = pd.DataFrame(dict(TX_ID=np.arange(10), SENDER_ACCOUNT_ID=['a'] * 10,
                                RECEIVER_ACCOUNT_ID=['b'] * 10, TX_TYPE=['TRANSFER'] * 10,
                                TX_AMOUNT=np.ones(10), TIMESTAMP=np.arange(10),
                                ALERT_ID=[5] + [-1] * 9, IS_FRAUD=[True] + [False] * 9))
        path = folder / 'AMLdataset.csv'
        for invalid in ('duplicate', 'reference'):
            frame = raw.copy()
            if invalid == 'duplicate':
                frame.loc[1, 'TX_ID'] = 0
            else:
                frame.loc[0, 'IS_FRAUD'] = False
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                prepare('XploreML', self.root, self.root / 'output', chunksize=2)
            self.assertEqual(list((self.root / 'output').iterdir()), [])


if __name__ == '__main__':
    unittest.main()
