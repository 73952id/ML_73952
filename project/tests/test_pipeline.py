import io, tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from project.src.audio import spectrogram, load_segment, sf
from project.src.data import manifest, validate, sampling_weights, Features
from project.src.model import GenreCNN
from project.src.evaluate import metrics, choose_threshold

class PipelineTests(unittest.TestCase):

    def test_real_splits(self):
        validate(manifest())

    def test_existing_cache_contract(self):
        try:
            data = Features(manifest().iloc[:1])
        except FileNotFoundError:
            self.skipTest('Local training cache not provided')
        x, y = data[0]
        self.assertEqual(tuple(x.shape), (3, 1, 64, 216))
        self.assertTrue(torch.isfinite(x).all())
        self.assertIn(y, range(8))

    def test_duplicate_rejected(self):
        f = manifest().iloc[:2].copy()
        f.loc[f.index[1], 'track_id'] = f.iloc[0].track_id
        with self.assertRaises(ValueError):
            validate(f)

    def test_artist_leak_rejected(self):
        f = manifest().copy()
        a = f.index[f.split == 'training'][0]
        b = f.index[f.split == 'test'][0]
        f.loc[b, 'artist_id'] = f.loc[a, 'artist_id']
        with self.assertRaises(ValueError):
            validate(f)

    def test_artist_sampling_mass(self):
        f = pd.DataFrame({'split': ['training'] * 4, 'genre': ['A'] * 3 + ['B'], 'artist_id': [1, 1, 2, 3], 'track_id': [1, 2, 3, 4]})
        f.index = [10, 20, 30, 40]
        w = sampling_weights(f).numpy()
        self.assertAlmostEqual(w[0] + w[1], w[2])
        self.assertAlmostEqual(w[:3].sum(), w[3])

    def test_no_validation_sampling(self):
        with self.assertRaises(ValueError):
            sampling_weights(manifest().query("split=='validation'"))

    def test_audio_shape_and_silence(self):
        stream = io.BytesIO()
        sf.write(stream, np.zeros(22050, dtype=np.float32), 22050, format='WAV')
        stream.seek(0)
        x = spectrogram(load_segment(stream))
        self.assertEqual(tuple(x.shape), (1, 64, 216))
        self.assertTrue(torch.isfinite(x).all())

    def test_model_gradient_and_roundtrip(self):
        torch.manual_seed(42)
        m = GenreCNN().eval()
        x = torch.randn(2, 3, 1, 64, 216)
        y = m(x)
        self.assertEqual(tuple(y.shape), (2, 8))
        torch.nn.functional.cross_entropy(y, torch.tensor([0, 7])).backward()
        self.assertTrue(all((p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'm.pt'
            torch.jit.trace(m, x).save(str(path))
            torch.testing.assert_close(torch.jit.load(str(path))(x), m(x))

    def test_metric_denominators(self):
        p = np.zeros((4, 8))
        p[:, 0] = [0.9, 0.8, 0.6, 0.51]
        p[:, 1] = 1 - p[:, 0]
        q = metrics(p, np.array([0, 1, 0, 1]), 0.7)
        self.assertEqual(q['accepted'], 2)
        self.assertEqual(q['coverage'], 0.5)
        self.assertEqual(q['accuracy_among_accepted'], 0.5)
        self.assertIsNone(metrics(p, np.zeros(4, dtype=int), 1.01)['accuracy_among_accepted'])

    def test_threshold_rejects_bad_predictions(self):
        p = np.zeros((80, 8))
        p[:, 0] = 0.9
        p[:, 1] = 0.1
        self.assertEqual(choose_threshold(p, np.ones(80, dtype=int)), 1.01)
    def test_invalid_predictions_rejected(self):
        p=np.zeros((2,8));p[:,0]=1;p[0,0]=np.nan
        with self.assertRaises(ValueError):metrics(p,np.array([0,1]),.5)
        with self.assertRaises(ValueError):metrics(np.ones((2,8)),np.array([0,1]),.5)
    def test_threshold_accepts_reliable_predictions(self):
        p=np.zeros((80,8));p[:,0]=.9;p[:,1]=.1
        self.assertAlmostEqual(choose_threshold(p,np.zeros(80,dtype=int)),.9)
if __name__ == '__main__':
    unittest.main()
