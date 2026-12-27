import base64
import copy
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from project.src.teacher_shards import manifest_identity, validate_catalog
from project.src.teacher_extract import checkpoint_bytes, read_checkpoint


class TeacherTransferTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'track_id':[1,2,3], 'genre':['a','b','a'],
                                   'split':['training','validation','test'], 'artist_id':[10,20,30]})
        self.catalog = {'manifest_identity_sha256':manifest_identity(self.frame),
                        'parts':[{'id':'train','split':'training','track_ids':[1]},
                                 {'id':'val','split':'validation','track_ids':[2]},
                                 {'id':'test','split':'test','track_ids':[3]}],
                        'extract_ids':['train','val']}

    def test_manifest_cross_platform_and_order(self):
        csv = self.frame.to_csv(index=False)
        other = pd.read_csv(io.StringIO(csv.replace('\n','\r\n'))).iloc[::-1]
        self.assertEqual(manifest_identity(self.frame),manifest_identity(other))
        validate_catalog(self.catalog,self.frame)

    def test_test_and_missing_tracks_rejected(self):
        for selected in [['train','val','test'],['train'],['train','val','val']]:
            broken = copy.deepcopy(self.catalog)
            broken['extract_ids'] = selected
            with self.assertRaises(ValueError):
                validate_catalog(broken,self.frame)

    def test_encrypted_partial_checkpoint_and_wrong_identity(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.runtime/runner_lib'))
        from nacl.secret import SecretBox
        from nacl.exceptions import CryptoError
        box = SecretBox(bytes(range(32)))
        ids = np.array([1,2],dtype=np.int64)
        features = np.zeros((2,768),dtype=np.float32)
        features[0] = 3
        done = np.array([True,False])
        encrypted = checkpoint_bytes(box,features,ids,done,'fixed-identity')
        actual, mask = read_checkpoint(box,encrypted,ids,'fixed-identity')
        np.testing.assert_array_equal(actual,features)
        np.testing.assert_array_equal(mask,done)
        with self.assertRaises(ValueError):
            read_checkpoint(box,encrypted,ids,'another-identity')
        with self.assertRaises(CryptoError):
            read_checkpoint(SecretBox(bytes(32)),encrypted,ids,'fixed-identity')


if __name__ == '__main__':
    unittest.main()
